"""Bước 0: kiểm tra run khớp code hiện tại, dựng lại val, tái tạo mAP50 INT8, lưu dự đoán vào cache."""
import json
from pathlib import Path

import numpy as np

import ec
from ec import CLASSES, DET_IN, KAGGLE, decode, map50, preprocess, read_image, read_label


def run(data, det_path, tol=0.002):
    det_path = Path(det_path)
    run_dir = det_path.parent
    summary = json.load(open(run_dir / "summary.json"))
    ids, tr_ids, val_ids, split = ec.split_val(data, run_dir)
    if split["matches_split_json"] is False:
        raise SystemExit("DỪNG: phép chia val dựng lại từ code hiện tại KHÔNG trùng split.json của run.")

    gts = [read_label(ec.lab_path(data, i)) for i in val_ids]
    raw_p, pred_p = ec.CACHE / "raw_outputs.npz", ec.CACHE / "preds_int8.json"
    info = {}
    if raw_p.exists():
        z = np.load(raw_p)
        raw = {k: [z[f"{k}_s8"], z[f"{k}_s16"]] for k in ("int8", "float")}
        info = json.load(open(ec.CACHE / "model_info.json"))
    else:
        import keras
        from tflite_utils import TFLiteRunner
        vx = np.asarray([preprocess(read_image(ec.img_path(data, i))) for i in val_ids], np.float32) / 255.0
        runner = TFLiteRunner(det_path)
        o = [runner(x) for x in vx]                                   # y hệt train_det / tune_post
        raw = {"int8": [np.stack([a[0] for a in o]), np.stack([a[1] for a in o])]}
        fpath = run_dir / "best.keras"
        model = keras.models.load_model(fpath, compile=False)
        of = model.predict(vx, batch_size=128, verbose=0)             # y hệt EMAEval.evaluate
        raw["float"] = [np.asarray(of[0]), np.asarray(of[1])]
        info = dict(tflite_input=[int(v) for v in runner.inp["shape"]], float_weights=str(fpath.name),
                    float_params=int(model.count_params()), float_input=list(model.input_shape[1:]))
        np.savez_compressed(raw_p, int8_s8=raw["int8"][0], int8_s16=raw["int8"][1],
                            float_s8=raw["float"][0], float_s16=raw["float"][1])
        ec.jdump(info, ec.CACHE / "model_info.json")

    # --- run có khớp code hiện tại không (input size, số tham số)
    from det.model import build_model
    code_params = int(build_model().count_params())
    ok_code = (info["tflite_input"][1] == DET_IN and info["float_params"] == code_params
               and summary.get("params") == code_params and summary.get("imgsz", DET_IN) == DET_IN)
    if not ok_code:
        raise SystemExit(f"DỪNG: run không khớp code hiện tại (code: {DET_IN}px/{code_params} tham số; "
                         f"run: {info['tflite_input']}/{info['float_params']}).")

    preds, res = {}, {}
    for k in ("int8", "float"):
        preds[k] = [decode([raw[k][0][n], raw[k][1][n]], **KAGGLE) for n in range(len(val_ids))]
        m, aps = map50(preds[k], gts)
        res[k] = dict(map50=m, ap={c: a for c, a in zip(CLASSES, aps)})
        ec.jdump({i: np.round(p, 4) for i, p in zip(val_ids, preds[k])}, ec.CACHE / f"preds_{k}.json")

    tgt_q, tgt_f = summary["val_map50_int8"], summary["val_map50_float"]
    d = abs(res["int8"]["map50"] - tgt_q)
    out = dict(run_dir=str(run_dir), code=dict(imgsz=DET_IN, strides=list(ec.STRIDES), params=code_params,
               size_ranges={str(k): list(v) for k, v in ec.SIZE_RANGES.items()}, KAGGLE=KAGGLE, FINAL=ec.FINAL),
               split=split, summary_target=dict(int8=tgt_q, float=tgt_f, ap_int8=summary["ap_int8"]),
               reproduced=res, abs_diff_int8=d, summary_has_imgsz="imgsz" in summary, model_info=info,
               n_train=len(tr_ids), n_val=len(val_ids), preds_format="[x1,y1,x2,y2,score,class_id] pixel ảnh gốc")
    ec.say("Bước 0", [
        f"Run {run_dir.name}: input {DET_IN}x{DET_IN}, {code_params:,} tham số, khớp code hiện tại.",
        f"Val dựng lại: {len(val_ids)} ảnh (seed {split['seed']}, val_frac {split['val_frac']}), trùng split.json: {split['matches_split_json']}.",
        f"mAP50 INT8 tái tạo {res['int8']['map50']:.4f} (mục tiêu {tgt_q:.4f}, lệch {d:.4f}); float {res['float']['map50']:.4f} (mục tiêu {tgt_f:.4f}).",
        "AP INT8: " + ", ".join(f"{c} {a:.3f}" for c, a in res["int8"]["ap"].items()),
    ])
    if d > tol:
        raise SystemExit(f"DỪNG: mAP50 INT8 tái tạo lệch {d:.4f} > {tol} so với summary.json.")
    return dict(metrics=out, ids=ids, tr_ids=tr_ids, val_ids=val_ids, gts=gts, raw=raw, preds=preds)
