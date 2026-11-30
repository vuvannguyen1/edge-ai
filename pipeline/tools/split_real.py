"""Việc 14: chia 8/2 ảnh thật thành thư mục riêng external/edgeai_v14/{train,valid}/{images,labels} (chép, không sửa nguồn).

Val = một khối LIÊN TIẾP theo số thứ tự ảnh của nguồn IMG_xxxx (nguồn v13_x3 chưa học), đủ 20% tổng số ảnh. Lấy liên tiếp
để các ảnh chụp sát nhau (gần giống nhau) không bị chia sang cả train lẫn val. Trong hai đầu dãy, chọn đầu có phân bố lớp
gần với phần train hơn.
"""
import collections, re, shutil, sys
from pathlib import Path
import numpy as np

SRC, DST = Path("external/edgeai_v2_btc"), Path("external/edgeai_v14")
assert not DST.exists(), f"{DST} đã tồn tại"
fs = sorted(SRC.glob("*/images/*.jpg"))
lab = lambda f: f.parents[1] / "labels" / f"{f.stem}.txt"
num = lambda f: int(re.match(r"IMG_(\d{4})_", f.name).group(1)) if re.match(r"IMG_\d{4}_", f.name) else None
img4 = sorted([f for f in fs if num(f) is not None], key=lambda f: (num(f), f.name))
n = round(0.2 * len(fs))


def dist(v):
    c = collections.Counter(int(l.split()[0]) for f in v for l in lab(f).read_text().splitlines() if l.strip())
    a = np.array([c[k] for k in range(7)], float)
    return a, a / a.sum()


cand = {"dau": img4[:n], "cuoi": img4[-n:]}
gap = {k: np.abs(dist(v)[1] - dist([f for f in fs if f not in set(v)])[1]).sum() for k, v in cand.items()}
key = min(gap, key=gap.get)
val = set(cand[key])
print("lech phan bo lop:", {k: round(float(v), 3) for k, v in gap.items()}, "-> chon", key)
for f in fs:
    sp = "valid" if f in val else "train"
    for src, d in ((f, "images"), (lab(f), "labels")):
        o = DST / sp / d
        o.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, o / src.name)
for sp in ("train", "valid"):
    v = sorted((DST / sp / "images").iterdir())
    print(sp, len(v), "anh | vat moi lop (bottle,cup,phone,book,mouse,box,toy_car):", dist(v)[0].astype(int).tolist())
vn = [num(f) for f in cand[key]]
print("val: IMG_%d .. IMG_%d" % (min(vn), max(vn)), "| img4 con lai trong train:", len(img4) - n)
