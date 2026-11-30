"""Một vòng fine-tune detection trên ảnh OV7670 (vòng lặp chụp -> sửa nhãn -> train -> cập nhật trọng số).

Các bước (mỗi bước là tiến trình con, log ghi vào runs/loop/rNN/round.log):
  1. Gộp dữ liệu: runs/loop/rNN/data/train = ảnh thực (du_lieu_ngoai/roboflow_edgeai_v2/train) + ảnh OV7670 train x --ov-repeat;
     runs/loop/rNN/data/valid = ảnh OV7670 valid (giữ riêng, không train).
  2. Train: pipeline/det/train_det.py (KERAS_BACKEND=torch, GPU), khởi tạo từ last.keras của model hiện tại,
     cùng cấu hình v14 (arch 64,64,72, --extra-only). Không export trong lúc train.
  3. Export INT8: pipeline/det/export_det.py (KERAS_BACKEND=tensorflow), weights last.keras, ảnh hiệu chỉnh = ảnh train.
  4. Đánh giá trên ảnh OV7670 valid: mAP50 + đếm đúng của model CŨ và MỚI; chọn ngưỡng theo lớp (nếu >= 20 ảnh).
  5. Đóng gói model cho board: runs/loop/rNN/model.pkg (header EDGM + .tflite), xem model_pkg.py.

Chạy:  .venv-torch/Scripts/python.exe pipeline/loop/train_round.py --epochs 20
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                  # thư mục EdgeAI
PIPE = ROOT / "pipeline"
LOOP = Path(os.environ.get("EDGE_LOOP_DIR", ROOT / "runs" / "loop"))          # đè bằng biến môi trường khi chạy thử
OV = Path(os.environ.get("EDGE_OV_DIR", ROOT / "du_lieu_ngoai" / "ov7670"))  # ảnh OV7670 đã gán nhãn (studio.py ghi vào đây)
REAL = ROOT / "du_lieu_ngoai" / "roboflow_edgeai_v2"        # ảnh thực Roboflow (v14 đã train trên train/)
BASE_RUN = ROOT / "runs" / "v14_real"                       # model khởi đầu
PY = sys.executable
ENV = {**os.environ, "EDGE_IMGSZ": "320x240", "EDGE_STRIDES": "4,8,16", "PYTHONIOENCODING": "utf-8",
       "TF_CPP_MIN_LOG_LEVEL": "3"}


def state():
    p = LOOP / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"current": str(BASE_RUN.relative_to(ROOT))}


def save_state(st):
    LOOP.mkdir(parents=True, exist_ok=True)
    (LOOP / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def next_round():
    n = [int(p.name[1:]) for p in LOOP.glob("r[0-9]*") if p.name[1:].isdigit()]
    return LOOP / f"r{(max(n) + 1) if n else 1:02d}"


def count(split):
    return len(list((OV / split / "images").glob("*.jpg")))


def build_data(out, ov_repeat):
    """train = ảnh thực + ảnh OV7670 x ov_repeat (chép, đổi tên); valid = ảnh OV7670 valid."""
    for sp in ("train", "valid"):
        for sub in ("images", "labels"):
            (out / sp / sub).mkdir(parents=True, exist_ok=True)
    n = 0
    for img in (REAL / "train" / "images").glob("*.jpg"):
        shutil.copy2(img, out / "train" / "images" / img.name)
        lbl = REAL / "train" / "labels" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, out / "train" / "labels" / lbl.name)
        n += 1
    m = 0
    for img in (OV / "train" / "images").glob("*.jpg"):
        lbl = OV / "train" / "labels" / (img.stem + ".txt")
        for k in range(ov_repeat):
            shutil.copy2(img, out / "train" / "images" / f"{img.stem}_x{k}.jpg")
            if lbl.exists():
                shutil.copy2(lbl, out / "train" / "labels" / f"{img.stem}_x{k}.txt")
        m += 1
    v = 0
    for img in (OV / "valid" / "images").glob("*.jpg"):
        shutil.copy2(img, out / "valid" / "images" / img.name)
        lbl = OV / "valid" / "labels" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, out / "valid" / "labels" / lbl.name)
        v += 1
    return n, m, v


def run(cmd, log, env):
    log.write(f"\n$ {' '.join(map(str, cmd))}\n"); log.flush()
    r = subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"lệnh lỗi (mã {r.returncode}), xem {log.name}")


def evaluate(tflite, thr):
    """mAP50 (KAGGLE decode) + tỉ lệ đếm đúng (ngưỡng thr) của 1 file .tflite trên ảnh OV7670 valid."""
    sys.path.insert(0, str(PIPE))
    os.environ.update({"EDGE_IMGSZ": "320x240", "EDGE_STRIDES": "4,8,16"})
    from det.tune_class_thresh import load, count_acc
    from det.post import KAGGLE, decode
    from det.metrics import map50
    import numpy as np, cv2
    from tflite_utils import TFLiteRunner
    preds, gts = load([str(OV / "valid")], str(tflite))          # decode ngưỡng thấp (để đếm theo thr)
    runner = TFLiteRunner(str(tflite))
    full = []
    for f in sorted((OV / "valid" / "images").glob("*.jpg")):
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        full.append(decode(runner(im.astype(np.float32) / 255.0), **KAGGLE))
    m, ap = map50(full, gts)
    cell, allc, _ = count_acc(preds, gts, thr, np.arange(len(preds)))
    return {"map50": float(m), "ap": [round(float(x), 4) for x in ap], "count_acc": float(cell),
            "count_acc_all_classes": float(allc), "n": len(preds)}


def thresholds_of(run_dir):
    p = Path(run_dir) / "class_thresh.json"
    names = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
    t = json.loads(p.read_text(encoding="utf-8"))["thresholds"] if p.exists() else {}
    return [float(t.get(n, 0.35)) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ov-repeat", type=int, default=0, help="lặp ảnh OV7670; 0 = tự chọn để ảnh OV ~1/3 tập train")
    ap.add_argument("--btc-weight", type=float, default=0.3,
                    help="double loss: (1-w)*L(ảnh thực: Roboflow + OV7670) + w*L(ảnh render BTC train/); 0 = chỉ ảnh thực")
    a = ap.parse_args()

    n_tr, n_va = count("train"), count("valid")
    assert n_tr >= 5, f"cần ít nhất 5 ảnh OV7670 train đã gán nhãn trong {OV}/train (đang có {n_tr})"
    st = state()
    cur = ROOT / st["current"]
    out = next_round(); out.mkdir(parents=True)
    log = open(out / "round.log", "w", encoding="utf-8", buffering=1)
    rep = a.ov_repeat or max(1, min(20, round(0.5 * len(list((REAL / "train" / "images").glob("*.jpg"))) / n_tr)))
    report = {"round": out.name, "init": st["current"], "epochs": a.epochs, "lr": a.lr, "btc_weight": a.btc_weight,
              "ov_train": n_tr,
              "ov_valid": n_va, "ov_repeat": rep, "t_start": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        log.write(f"[1/5] Gộp dữ liệu (ảnh OV x{rep})\n")
        n_real, n_ov, n_v = build_data(out / "data", rep)
        log.write(f"      ảnh thực {n_real} + ảnh OV {n_ov} x{rep}; OV valid {n_v}\n")

        log.write(f"[2/5] Train (GPU)" + (f", double loss: thực {1 - a.btc_weight:g} / BTC {a.btc_weight:g}\n"
                                           if a.btc_weight else ", chỉ ảnh thực\n"))
        run([PY, PIPE / "det" / "train_det.py", "--data", ".", "--out", out, "--epochs", a.epochs, "--batch", a.batch,
             "--lr", a.lr, "--eval-every", 5, "--empty-p", 0.05, "--arch", "64,64,72", "--no-export", "--workers", 2,
             "--init-weights", cur / "last.keras", "--extra-data", out / "data", "--extra-splits", "train",
             *(["--btc-weight", a.btc_weight] if a.btc_weight else ["--extra-only"])],
            log, {**ENV, "KERAS_BACKEND": "torch"})

        log.write("[3/5] Export INT8\n")
        run([PY, PIPE / "det" / "export_det.py", "--data", ".", "--run", out, "--weights", "last.keras",
             "--extra-data", out / "data"], log, {**ENV, "KERAS_BACKEND": "tensorflow"})

        log.write("[4/5] Đánh giá trên ảnh OV7670 valid\n")
        old_thr = thresholds_of(cur)
        if n_va:
            report["old"] = evaluate(cur / "det_int8.tflite", old_thr)
            new_thr = old_thr
            if n_va >= 20:                                   # đủ ảnh mới chọn lại ngưỡng theo lớp
                run([PY, PIPE / "det" / "tune_class_thresh.py", "--tflite", out / "det_int8.tflite",
                     "--data", OV / "valid", "--out", out / "class_thresh.json", "--folds", min(5, n_va)],
                    log, {**ENV, "KERAS_BACKEND": "tensorflow"})
                new_thr = thresholds_of(out)
            else:
                shutil.copy2(cur / "class_thresh.json", out / "class_thresh.json") if (cur / "class_thresh.json").exists() else None
            report["new"] = evaluate(out / "det_int8.tflite", new_thr)
            log.write(f"      CŨ  mAP50 {report['old']['map50']:.4f}  đếm đúng {report['old']['count_acc']:.3f}\n")
            log.write(f"      MỚI mAP50 {report['new']['map50']:.4f}  đếm đúng {report['new']['count_acc']:.3f}\n")
        else:
            log.write("      chưa có ảnh OV7670 valid -> bỏ qua đánh giá\n")
            if (cur / "class_thresh.json").exists():
                shutil.copy2(cur / "class_thresh.json", out / "class_thresh.json")

        log.write("[5/5] Đóng gói model cho board\n")
        sys.path.insert(0, str(Path(__file__).parent))
        from model_pkg import make_pkg
        pkg = make_pkg(out)
        (out / "model.pkg").write_bytes(pkg)
        log.write(f"      {out / 'model.pkg'} ({len(pkg)} byte)\n")
        shutil.rmtree(out / "data", ignore_errors=True)          # bản chép, dựng lại được
        report["ok"] = True
    except Exception as e:                                       # noqa: BLE001 - ghi lỗi cho studio
        report["ok"] = False
        report["error"] = str(e)
        log.write(f"LỖI: {e}\n")
    report["t_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "round.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log.write("XONG\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
