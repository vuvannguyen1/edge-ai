"""Bước 1 (Việc 12): đổi nhãn bộ Roboflow "Edge AI v2" (thứ tự chữ cái) sang thứ tự lớp của BTC.

  python pipeline/tools/convert_roboflow.py --src external/roboflow_v2_raw --dst external/edgeai_v2_btc

Đối chiếu theo TÊN lớp trong data.yaml với classes.txt, không viết cứng số. Ảnh chép nguyên, thư mục nguồn chỉ đọc.
Bỏ box có cạnh ngắn < --min-side px (mẩu vật bị cắt ở mép; box nhỏ nhất của BTC là 8 px).
"""
import argparse, ast, collections, re, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="external/roboflow_v2_raw")
ap.add_argument("--dst", default="external/edgeai_v2_btc")
ap.add_argument("--classes", default="classes.txt")
ap.add_argument("--min-side", type=float, default=4)
a = ap.parse_args()
src, dst = Path(a.src), Path(a.dst)
assert not dst.exists(), f"{dst} đã tồn tại: xóa hoặc đổi --dst (tránh đổi nhãn chồng lên bản cũ)"
names = ast.literal_eval(re.search(r"^names:\s*(\[.*\])", (src / "data.yaml").read_text(), re.M).group(1))
btc = Path(a.classes).read_text().split()
assert sorted(names) == sorted(btc), (names, btc)
remap = [btc.index(n) for n in names]
print("Đổi nhãn:", ", ".join(f"{n} {i}->{remap[i]}" for i, n in enumerate(names)))
for sp in ("train", "valid"):
    (dst / sp / "images").mkdir(parents=True)
    (dst / sp / "labels").mkdir(parents=True)
    before, after, drop = collections.Counter(), collections.Counter(), collections.Counter()
    for im in sorted((src / sp / "images").glob("*.jpg")):
        out = []
        for r in (src / sp / "labels" / f"{im.stem}.txt").read_text().splitlines():
            c, *v = r.split()
            if not v:
                continue
            assert len(v) == 4, f"{im.name}: không phải box YOLO"
            n = names[int(c)]
            before[n] += 1
            if min(float(v[2]) * 320, float(v[3]) * 240) < a.min_side:
                drop[n] += 1
                continue
            out.append(" ".join([str(remap[int(c)]), *v]))
            after[btc[remap[int(c)]]] += 1
        shutil.copyfile(im, dst / sp / "images" / im.name)
        (dst / sp / "labels" / f"{im.stem}.txt").write_text("\n".join(out) + ("\n" if out else ""))
    assert before - drop == after
    print(sp, len(list((dst / sp / "images").iterdir())), "ảnh |", dict(after), "| bỏ", dict(drop))
