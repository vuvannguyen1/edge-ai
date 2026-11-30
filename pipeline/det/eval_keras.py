"""Chấm mAP50 (float, decode như KAGGLE) của một hay nhiều file .keras trên các thư mục ảnh YOLO 320x240.

Dùng để so các run trên cùng tập (vd. ảnh thực Roboflow valid và COCO+Open Images valid = vật thể lạ).
  KERAS_BACKEND=torch EDGE_IMGSZ=320x240 EDGE_STRIDES=4,8,16 \
  python pipeline/det/eval_keras.py --weights runs/a/last.keras runs/b/last.keras \
      --sets real=du_lieu_ngoai/roboflow_edgeai_v2/valid general=external/general7/valid --out eval.json
Mỗi thư mục trong --sets chứa images/*.jpg + labels/*.txt.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np                                               # noqa: E402
import keras                                                     # noqa: E402
from det.data import load_extra, preprocess                      # noqa: E402
from det.model import load_det                                   # noqa: E402
from det.post import decode, KAGGLE                              # noqa: E402
from det.metrics import map50                                    # noqa: E402
from common import DET_W, DET_H                                  # noqa: E402

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="tên=thư_mục (thư mục có images/ và labels/)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    bs = max(4, 64 * 160 * 160 // (DET_W * DET_H))
    data = {}
    for s in a.sets:
        name, d = s.split("=", 1)
        d = Path(d)
        _, imgs, labs = load_extra(d.parent, [d.name])
        data[name] = (np.asarray([preprocess(im) for im in imgs], np.float32) / 255.0, labs)
        print(f"{name}: {len(labs)} ảnh ({d})", flush=True)
    res = {}
    for w in a.weights:
        net = load_det(w)
        res[w] = {}
        for name, (x, g) in data.items():
            outs = net.predict(x, batch_size=bs, verbose=0)
            outs = outs if isinstance(outs, (list, tuple)) else [outs]
            preds = [decode([o[k] for o in outs], **KAGGLE) for k in range(len(x))]
            m, ap_ = map50(preds, g)
            res[w][name] = {"map50": round(float(m), 4), "ap": dict(zip(NAMES, (round(float(v), 4) for v in ap_)))}
        del net
    names = list(data)
    print(f"\n{'trọng số':<48}" + "".join(f"{n:>12}" for n in names))
    for w, r in res.items():
        print(f"{w[-48:]:<48}" + "".join(f"{r[n]['map50']:>12.4f}" for n in names))
    for n in names:
        print(f"\nAP từng lớp trên {n}:")
        print(f"{'':<48}" + "".join(f"{c:>9}" for c in NAMES))
        for w, r in res.items():
            print(f"{w[-48:]:<48}" + "".join(f"{r[n]['ap'][c]:>9.3f}" for c in NAMES))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
