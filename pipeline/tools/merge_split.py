"""Gộp một hay nhiều thư mục dữ liệu YOLO ({train,valid}/{images,labels}) rồi chia lại train/valid theo tỉ lệ.

Chia theo băm md5 tên file (cố định, không phụ thuộc thứ tự đọc). Chép ảnh + nhãn sang thư mục mới, giữ nguyên tên;
chép manifest.csv (nếu có) với cột file trỏ tới vị trí mới. Không sửa thư mục nguồn.

  python pipeline/tools/merge_split.py --src external/coco_oi7 --out external/general7 --valid-frac 0.2
"""
import argparse, csv, hashlib, json, shutil
from pathlib import Path

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid-frac", type=float, default=0.2)
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists() or not any(out.rglob("*.jpg")), f"{out} đã có ảnh, xóa trước khi gộp lại"
    for sp in ("train", "valid"):
        for sub in ("images", "labels"):
            (out / sp / sub).mkdir(parents=True, exist_ok=True)

    moved, man_rows, n_box = {}, [], {"train": [0] * 7, "valid": [0] * 7}
    for src in map(Path, a.src):
        for old in ("train", "valid"):
            for img in sorted((src / old / "images").glob("*.jpg")):
                lbl = src / old / "labels" / f"{img.stem}.txt"
                if not lbl.exists():
                    continue
                assert img.name not in moved, f"trùng tên {img.name}"
                sp = "valid" if int(hashlib.md5(img.stem.encode()).hexdigest(), 16) % 1000 < a.valid_frac * 1000 else "train"
                shutil.copy2(img, out / sp / "images" / img.name)
                shutil.copy2(lbl, out / sp / "labels" / lbl.name)
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    n_box[sp][int(line.split()[0])] += 1
                moved[img.name] = f"{sp}/images/{img.name}"
        man = src / "manifest.csv"
        if man.exists():
            for r in csv.DictReader(open(man, encoding="utf-8")):
                name = Path(r["file"]).name
                if name in moved:
                    man_rows.append({**r, "file": moved[name]})
    if man_rows:
        with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, list(man_rows[0])); wr.writeheader(); wr.writerows(man_rows)
    summ = {sp: {"images": sum(v.startswith(sp) for v in moved.values()), "boxes": dict(zip(NAMES, n_box[sp]))}
            for sp in ("train", "valid")}
    summ["src"], summ["valid_frac"] = a.src, a.valid_frac
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
