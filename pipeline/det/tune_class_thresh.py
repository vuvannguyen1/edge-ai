"""Chọn ngưỡng score RIÊNG cho từng lớp (chung kết: đếm / có-không / vị trí), thay cho 1 ngưỡng chung 0.35.

NMS trên thiết bị tách theo lớp và mỗi ô chỉ lấy 1 nhãn, nên ngưỡng của lớp c chỉ đổi box lớp c:
tối ưu từng lớp độc lập là chính xác. Lọc sau NMS = lọc trước NMS (NMS tham lam theo score giảm dần).

Tiêu chí cho lớp c: tỉ lệ ảnh có số box lớp c ĐẾM ĐÚNG bằng nhãn; hòa -> F1 (IoU 0.5) cao hơn -> gần 0.35 hơn.
Ước lượng mức lợi thật bằng K-fold (chọn ngưỡng trên K-1 phần, đo trên phần còn lại), rồi chọn lại trên toàn bộ.

Chạy (từ EdgeAI, .venv-tf):
  set EDGE_IMGSZ=320x240 & set EDGE_STRIDES=4,8,16
  python pipeline/det/tune_class_thresh.py --tflite runs/v14_real/det_int8.tflite \
      --data du_lieu_ngoai/roboflow_edgeai_v2/valid --out runs/v14_real/class_thresh.json
  (--data nhận nhiều thư mục images/ + labels/, ví dụ thêm ảnh OV7670 đã gán nhãn)
"""
import argparse, glob, json, os, sys
from pathlib import Path

os.environ.setdefault("EDGE_IMGSZ", "320x240")
os.environ.setdefault("EDGE_STRIDES", "4,8,16")
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tflite_utils import TFLiteRunner
from det.post import decode
from det.metrics import box_iou

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
GRID = np.round(np.arange(0.10, 0.801, 0.025), 3)
BASE = 0.35
MAX_DET = 20


def load(dirs, tfl):
    run = TFLiteRunner(tfl)
    preds, gts = [], []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/images/*")):
            im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
            assert im.shape == (240, 320, 3), (f, im.shape)
            # ngưỡng thấp nhất của lưới, giữ nhiều box; lọc theo lớp + cắt MAX_DET làm sau (giống firmware)
            preds.append(decode(run(im.astype(np.float32) / 255.0), conf=GRID[0], iou=0.5, max_det=300,
                                multi_label=False))
            lbl = Path(d) / "labels" / (Path(f).stem + ".txt")
            a = np.loadtxt(lbl, ndmin=2) if lbl.exists() and lbl.stat().st_size else np.zeros((0, 5))
            c, cx, cy, w, h = a.T if len(a) else [np.zeros(0)] * 5
            gts.append(np.stack([c, (cx - w / 2) * 320, (cy - h / 2) * 240, (cx + w / 2) * 320, (cy + h / 2) * 240], 1))
    return preds, gts


def apply(p, thr):
    """Lọc box theo ngưỡng lớp rồi giữ MAX_DET box điểm cao nhất (= decode_levels trên ESP32)."""
    keep = p[p[:, 4] > np.asarray(thr)[p[:, 5].astype(int)]]
    return keep[np.argsort(-keep[:, 4], kind="stable")][:MAX_DET]


def class_stats(preds, gts, c, t, idx):
    """-> (tỉ lệ ảnh đếm đúng lớp c, F1 lớp c) trên các ảnh idx, ngưỡng t (bỏ qua cắt MAX_DET: hiếm)."""
    ok, tp, n_p, n_g = 0, 0, 0, 0
    for i in idx:
        p = preds[i][(preds[i][:, 5] == c) & (preds[i][:, 4] > t)]
        g = gts[i][gts[i][:, 0] == c, 1:]
        ok += len(p) == len(g)
        n_p += len(p); n_g += len(g)
        if len(p) and len(g):
            iou = box_iou(p[:, :4], g)
            used = set()
            for r in np.argsort(-p[:, 4]):
                j = int(np.argmax(np.where([k in used for k in range(len(g))], -1, iou[r])))
                if iou[r, j] >= 0.5 and j not in used:
                    used.add(j); tp += 1
    f1 = 2 * tp / (n_p + n_g) if n_p + n_g else 1.0
    return ok / len(idx), f1


def pick(preds, gts, idx):
    thr = []
    for c in range(len(NAMES)):
        best = max(GRID, key=lambda t: (*class_stats(preds, gts, c, t, idx), -abs(t - BASE)))
        thr.append(float(best))
    return thr


def count_acc(preds, gts, thr, idx):
    """Tỉ lệ (ảnh, lớp) đếm đúng và tỉ lệ ảnh đếm đúng MỌI lớp, sau lọc theo ngưỡng + cắt MAX_DET."""
    cell, full = [], []
    for i in idx:
        pc = np.bincount(apply(preds[i], thr)[:, 5].astype(int), minlength=7)
        gc = np.bincount(gts[i][:, 0].astype(int), minlength=7)
        cell.append(pc == gc); full.append((pc == gc).all())
    cell = np.array(cell)
    return cell.mean(), np.mean(full), cell.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="runs/v14_real/det_int8.tflite")
    ap.add_argument("--data", nargs="+", default=["du_lieu_ngoai/roboflow_edgeai_v2/valid"])
    ap.add_argument("--out", default="runs/v14_real/class_thresh.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    preds, gts = load(a.data, a.tflite)
    n = len(preds)
    perm = np.random.default_rng(a.seed).permutation(n)
    folds = np.array_split(perm, a.folds)
    oof_cell, oof_full, oof_cls = [], [], []
    base_cell, base_full, base_cls = [], [], []
    for k in range(a.folds):
        tr = np.concatenate([folds[j] for j in range(a.folds) if j != k])
        thr = pick(preds, gts, tr)
        c1, f1, cl1 = count_acc(preds, gts, thr, folds[k])
        c0, f0, cl0 = count_acc(preds, gts, [BASE] * 7, folds[k])
        oof_cell.append(c1 * len(folds[k])); oof_full.append(f1 * len(folds[k])); oof_cls.append(cl1 * len(folds[k]))
        base_cell.append(c0 * len(folds[k])); base_full.append(f0 * len(folds[k])); base_cls.append(cl0 * len(folds[k]))
    thr = pick(preds, gts, np.arange(n))

    res = {
        "tflite": a.tflite, "data": a.data, "n_images": n, "criterion": "dem dung theo lop, hoa -> F1 IoU0.5",
        "thresholds": dict(zip(NAMES, thr)),
        "cv_folds": a.folds,
        "cv_count_acc_cell": {"global_0.35": sum(base_cell) / n, "per_class": sum(oof_cell) / n},
        "cv_count_acc_all_classes": {"global_0.35": sum(base_full) / n, "per_class": sum(oof_full) / n},
        "cv_count_acc_by_class": {nm: {"global_0.35": float(b), "per_class": float(p)}
                                  for nm, b, p in zip(NAMES, sum(base_cls) / n, sum(oof_cls) / n)},
    }
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
