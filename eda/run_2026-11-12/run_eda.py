"""EDA + phân tích lỗi sau train. Chỉ đọc train/ và run đã có; KHÔNG dùng test/, không ghi vào runs/.

  python eda/run_2026-11-12/run_eda.py --data . --det runs/det_194k/det_int8.tflite [--parts 0ABCD]

Kết quả: figs/*.png, metrics.json, cache/ (cùng thư mục với script). REPORT.md viết tay từ metrics.json.
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np

import ec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--det", default="runs/det_194k/det_int8.tflite")
    ap.add_argument("--parts", default="ABCD")
    a = ap.parse_args()
    random.seed(0); np.random.seed(0)

    mp = ec.OUT / "metrics.json"
    M = json.load(open(mp, encoding="utf-8")) if mp.exists() else {}
    t0 = time.time()
    import step0
    S = step0.run(a.data, a.det)                 # tự DỪNG nếu run không khớp code hoặc mAP lệch > 0.002
    M["step0"] = S["metrics"]
    for p in a.parts.upper():
        mod = __import__({"A": "part_a", "B": "part_b", "C": "part_c", "D": "part_d"}[p])
        M[p] = mod.run(a.data, S)
        ec.jdump(M, mp)
        print(f"  [xong phần {p}, {time.time()-t0:.0f}s]", flush=True)
    ec.jdump(M, mp)


if __name__ == "__main__":
    main()
