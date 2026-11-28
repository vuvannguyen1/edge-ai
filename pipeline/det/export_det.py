"""Export TFLite INT8 từ một run đã train + đo mAP50 của chính file INT8. Luôn chạy trên backend TensorFlow (CPU).

train_det.py tự gọi bước này sau khi train. Khi train bằng backend PyTorch (GPU trên Windows), nó được chạy ở
tiến trình riêng với KERAS_BACKEND=tensorflow. Chạy tay khi cần export lại:

  set KERAS_BACKEND=tensorflow && python det/export_det.py --data . --run runs/det
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import numpy as np
import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import IMGSZ_STR, DET_K, run_meta
from det.data import load_train, load_extra, extra_source, preprocess, read_label
from det.post import decode, KAGGLE
from det.metrics import map50


def export_run(data, run, seed=42, limit=0, extra=None, ids=None, imgs=None, f32=False,
               extra_data="", extra_holdout="", weights=""):
    """f32=True: xuất TFLite float32 (det_f32.tflite, summary_f32.json) thay cho INT8 - chỉ cho bài nộp vòng loại."""
    assert keras.backend.backend() == "tensorflow", "export cần KERAS_BACKEND=tensorflow"
    from tflite_utils import export_det_int8, export_det_f32, list_ops, TFLiteRunner
    run = Path(run)
    if imgs is None:
        ids, imgs, _ = load_train(data)
        if limit:
            ids, imgs = ids[:limit], imgs[:limit]
    val_ids = json.load(open(run / "split.json"))["val_ids"]
    n_tr = len(ids) - len(val_ids)

    from det.model import load_det                         # file lưu bằng Keras khác phiên bản vẫn nạp được
    model = load_det(run / (weights or ("best.keras" if val_ids else "last.keras")))
    shape = "x".join(str(v) for v in model.input_shape[2:0:-1])
    assert shape == IMGSZ_STR, f"Mô hình trong {run} nhận ảnh {shape} nhưng EDGE_IMGSZ đang là {IMGSZ_STR}: set EDGE_IMGSZ={shape}"
    rng = np.random.default_rng(0)                         # cùng cách chọn ảnh đại diện như các run trước
    rep = np.asarray([preprocess(imgs[k]) for k in rng.choice(n_tr, min(300, n_tr), replace=False)])
    hold = None
    if extra_data:                                         # Việc 13: ảnh hiệu chỉnh nửa BTC nửa ảnh thật
        xn, xi, xl = load_extra(extra_data, ["train", "valid"])
        n_valid = len(list((Path(extra_data) / "valid" / "images").glob("*.jpg")))
        hold = [k for k, n in enumerate(xn) if (k >= len(xn) - n_valid if extra_holdout == "valid"
                                                else extra_source(n) == extra_holdout)]
        use = [k for k in range(len(xn)) if k not in set(hold)]
        # ảnh BTC lấy ngoài val (không hiệu chỉnh trên chính ảnh sẽ đem chấm)
        btc = [k for k, n in enumerate(ids) if n not in set(val_ids)]
        if (extra or {}).get("extra_only"):                # train chỉ ảnh thật -> hiệu chỉnh chỉ bằng ảnh thật
            btc = []
        rep = np.asarray([preprocess(imgs[k]) for k in rng.choice(btc or [0], min(150, len(btc)), replace=False)]
                         + [preprocess(xi[k]) for k in rng.choice(use, 150 if btc else 300, replace=False)])
    tfl = export_det_f32(model, run / "det_f32.tflite") if f32 else export_det_int8(model, rep, run / "det_int8.tflite")
    if extra and "det_k" in extra:   # K quyết định cách decode box: phải giống lúc train (EDGE_DET_K)
        assert abs(extra["det_k"] - DET_K) < 1e-9, f"Run train với K={extra['det_k']} nhưng đang K={DET_K}: đặt EDGE_DET_K"
    summary = {"imgsz": IMGSZ_STR, "dtype": "float32" if f32 else "int8", **run_meta(), "params": model.count_params(), "tflite_kb": len(tfl) / 1024,
               "ops": list_ops(tfl)}
    summary.update(extra or {})                            # train_det.py truyền git_commit/argv của lệnh train, đè lên

    if val_ids:
        by_id = dict(zip(ids, imgs))
        runner = TFLiteRunner(tfl)
        preds = [decode(runner(preprocess(by_id[i]).astype(np.float32) / 255.0), **KAGGLE) for i in val_ids]
        gts = [read_label(Path(data) / "train" / "labels" / f"{i}.txt") for i in val_ids]
        m_q, aps_q = map50(preds, gts)
        sfx = "f32" if f32 else "int8"
        summary.update({f"val_map50_{sfx}": m_q, f"ap_{sfx}": [round(x, 4) for x in aps_q]})
    if hold:
        runner = TFLiteRunner(tfl)
        m_x, aps_x = map50([decode(runner(preprocess(xi[k]).astype(np.float32) / 255.0), **KAGGLE) for k in hold],
                           [xl[k] for k in hold])
        summary.update({"val_map50_extra": m_x, "ap_extra": [round(x, 4) for x in aps_x]})
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(run / ("summary_f32.json" if f32 else "summary.json"), "w"), indent=1)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--f32", action="store_true", help="xuất TFLite float32 (vòng loại) thay cho INT8")
    ap.add_argument("--extra", default="", help="JSON gộp thêm vào summary.json (mặc định: train_meta.json của run nếu có)")
    ap.add_argument("--extra-data", default="", help="dữ liệu ngoài: trộn vào ảnh hiệu chỉnh INT8 (Việc 13)")
    ap.add_argument("--extra-holdout", default="", help="nguồn ảnh ngoài (hoặc 'valid' = thư mục valid/) giữ làm val: không hiệu chỉnh trên đó, chấm mAP INT8")
    ap.add_argument("--weights", default="", help='đè file trọng số, ví dụ "last.keras"')
    a = ap.parse_args()
    meta = Path(a.run) / "train_meta.json"                 # do train_det.py --no-export ghi (run train ở Kaggle)
    extra = json.loads(a.extra) if a.extra else (json.load(open(meta)) if meta.exists() else {})
    export_run(a.data, a.run, a.seed, a.limit, extra, f32=a.f32,
               extra_data=a.extra_data, extra_holdout=a.extra_holdout, weights=a.weights)
