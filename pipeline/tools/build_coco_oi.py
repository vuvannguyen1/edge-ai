"""Tạo bộ dữ liệu tổng quát 7 lớp BTC từ COCO 2017 + Open Images V7 (đã có nhãn box sẵn, bỏ mọi nhãn khác).

Ánh xạ lớp (BTC: 0 bottle, 1 cup, 2 phone, 3 book, 4 mouse, 5 box, 6 toy_car):
  COCO        : bottle->0, cup->1, cell phone->2, book->3, mouse->4         (COCO không có box, toy car)
  Open Images : Bottle->0, Coffee cup/Mug->1, Mobile phone->2, Book->3, Computer mouse->4, Box->5
                toy_car (OI không có lớp box riêng) = box "Toy" trùng (IoU >= 0.5) với box Car/Land vehicle/Vehicle/Truck
                trong cùng ảnh; ảnh val/test có nhãn cấp ảnh "Toy vehicle"/"Model car"/"Radio-controlled car" thì
                box xe trong ảnh cũng tính là toy_car (thêm --oi-imagelabels-train để dùng cả phần train, tải 2,7 GB).
  Box "Toy" không phải xe (gấu bông...) và xe thật bị bỏ (thành nền), đúng ý nghĩa lớp.

Lọc (trước khi tải ảnh, theo toạ độ chuẩn hóa):
  - bỏ ảnh có box nhóm (iscrowd / IsGroupOf) hoặc hình vẽ (IsDepiction) của lớp cần dùng
  - cần >= 1 box chiếm >= --min-big diện tích ảnh (cảnh gần, giống bàn thi), <= --max-tiny box quá nhỏ (kệ sách...)
  - cân bằng: mỗi lớp tối đa --cap ảnh, ưu tiên ảnh chứa lớp hiếm (toy_car, mouse) trước
Xử lý ảnh: cắt khung 4:3 (chọn vị trí giữ được nhiều box nhất) -> resize 320x240 -> box bị cắt còn < 50% thì bỏ,
box < 6 px thì bỏ; ảnh không còn box nào thì bỏ.

Ra: <out>/{train,valid}/{images,labels} (YOLO chuẩn hóa, đọc được bằng det.data.load_extra / --extra-data),
     <out>/manifest.csv (nguồn, id gốc, url, giấy phép), <out>/summary.json.
Chạy lại được (bỏ qua ảnh đã có). Thử nhanh:  --sources oi --oi-splits validation --limit 50

  .venv-torch/Scripts/python.exe pipeline/tools/build_coco_oi.py --out external/coco_oi7
"""
import argparse, csv, hashlib, io, json, random, sys, time, urllib.request, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
W, H = 320, 240
COCO_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_MAP = {"bottle": 0, "cup": 1, "cell phone": 2, "book": 3, "mouse": 4}
OI_BBOX = {"train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
           "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
           "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"}
OI_ILAB = {"train": "https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv",
           "validation": "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv",
           "test": "https://storage.googleapis.com/openimages/v7/oidv7-test-annotations-human-imagelabels.csv"}
OI_IMG = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
OI_MAP = {"/m/04dr76w": 0, "/m/02p5f1q": 1, "/m/02jvh9": 1, "/m/050k8": 2, "/m/0bt_c3": 3, "/m/020lf": 4,
          "/m/025dyy": 5}                                         # Bottle, Coffee cup, Mug, Mobile phone, Book, Computer mouse, Box
OI_TOY = "/m/0138tl"
OI_VEH = {"/m/0k4j", "/m/01prls", "/m/07yv9", "/m/07r04"}         # Car, Land vehicle, Vehicle, Truck
OI_TOYVEH_IMG = {"/m/0h8lhhb", "/m/0lyw6", "/m/0lyyx"}            # Toy vehicle, Model car, Radio-controlled car (nhãn cấp ảnh)
LICENSE = {"coco": "COCO 2017: nhãn CC BY 4.0; ảnh Flickr theo giấy phép từng ảnh (cocodataset.org/#termsofuse)",
           "oi": "Open Images V7: nhãn CC BY 4.0; ảnh CC BY 2.0 (storage.googleapis.com/openimages/web/factsfigures_v7.html)"}
UA = {"User-Agent": "dataset-builder/1.0"}


def fetch(url, timeout=60, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:                                         # noqa: BLE001 - mạng chập chờn: thử lại
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def download(url, dst):
    """Tải file lớn về cache (bỏ qua nếu đã có đủ)."""
    dst = Path(dst)
    if dst.exists():
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"  tải {url} ...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dst)
    return dst


def stream_filter(url, dst, keep_col, keep_vals, extra=None):
    """Đọc CSV lớn dạng luồng, chỉ giữ dòng có cột keep_col thuộc keep_vals -> dst (cache, có file .done)."""
    dst = Path(dst)
    if dst.exists() and dst.with_suffix(".done").exists():
        return dst
    print(f"  lọc luồng {url} ...", flush=True)
    n = k = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, \
            open(dst, "w", newline="", encoding="utf-8") as f:
        rd = csv.reader(io.TextIOWrapper(r, encoding="utf-8"))
        head = next(rd); ci = head.index(keep_col)
        wr = csv.writer(f); wr.writerow(head)
        for row in rd:
            n += 1
            if row[ci] in keep_vals and (extra is None or extra(head, row)):
                wr.writerow(row); k += 1
            if n % 2_000_000 == 0:
                print(f"    {n:,} dòng, giữ {k:,}", flush=True)
    dst.with_suffix(".done").write_text(str(k))
    return dst


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


# ---------------------------------------------------------------- nguồn: COCO
def coco_records(cache):
    z = zipfile.ZipFile(download(COCO_ZIP, cache / "annotations_trainval2017.zip"))
    recs = []
    for split in ("train2017", "val2017"):
        js = json.loads(z.read(f"annotations/instances_{split}.json"))
        cat = {c["id"]: COCO_MAP[c["name"]] for c in js["categories"] if c["name"] in COCO_MAP}
        imgs = {im["id"]: im for im in js["images"]}
        per, bad = defaultdict(list), set()
        for a in js["annotations"]:
            if a["category_id"] not in cat:
                continue
            if a.get("iscrowd"):
                bad.add(a["image_id"]); continue
            im = imgs[a["image_id"]]
            x, y, w, h = a["bbox"]
            per[a["image_id"]].append((cat[a["category_id"]], x / im["width"], y / im["height"],
                                       (x + w) / im["width"], (y + h) / im["height"]))
        for iid, bx in per.items():
            if iid not in bad:
                recs.append({"src": "coco", "id": f"{iid:012d}", "url": imgs[iid]["coco_url"], "boxes": bx})
        print(f"  COCO {split}: {len(per):,} ảnh có lớp cần dùng ({len(bad):,} ảnh crowd bị bỏ)", flush=True)
    return recs


# ---------------------------------------------------------------- nguồn: Open Images
def oi_records(cache, splits, ilab_train):
    want = set(OI_MAP) | {OI_TOY} | OI_VEH
    recs = []
    for sp in splits:
        f = stream_filter(OI_BBOX[sp], cache / f"oi_{sp}_bbox_7cls.csv", "LabelName", want)
        toyimg = set()
        if sp != "train" or ilab_train:
            g = stream_filter(OI_ILAB[sp], cache / f"oi_{sp}_imglabel_toyveh.csv", "LabelName", OI_TOYVEH_IMG,
                              extra=lambda h, r: r[h.index("Confidence")] == "1")
            with open(g, encoding="utf-8") as fh:
                toyimg = {r["ImageID"] for r in csv.DictReader(fh)}
        per = defaultdict(list)
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                per[r["ImageID"]].append(r)
        n_toy = 0
        for iid, rows in per.items():
            box = lambda r: (float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"]))
            veh = [box(r) for r in rows if r["LabelName"] in OI_VEH]
            toys = [box(r) for r in rows if r["LabelName"] == OI_TOY]
            out, bad = [], False
            for r in rows:
                if r["LabelName"] in OI_MAP:
                    if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                        bad = True; break
                    out.append((OI_MAP[r["LabelName"]], *box(r)))
            if bad:
                continue
            cars = [t for t in toys if veh and max(iou(t, v) for v in veh) >= 0.5]
            if iid in toyimg:                                     # ảnh được xác nhận là có xe đồ chơi
                cars += [v for v in veh if not any(iou(v, c) >= 0.5 for c in cars)]
            if cars and any(r["IsGroupOf"] == "1" for r in rows if r["LabelName"] in OI_VEH | {OI_TOY}):
                continue
            out += [(6, *c) for c in cars]
            n_toy += bool(cars)
            if out:
                recs.append({"src": "oi", "id": iid, "url": OI_IMG.format(split=sp, id=iid), "boxes": out})
        print(f"  Open Images {sp}: {sum(1 for r in recs if r['url'].split('/')[-2] == sp):,} ảnh dùng được, "
              f"{n_toy:,} ảnh có toy_car", flush=True)
    return recs


# ---------------------------------------------------------------- lọc + cân bằng
def prefilter(recs, min_big, tiny, max_tiny):
    out = []
    for r in recs:
        areas = [(x2 - x1) * (y2 - y1) for _, x1, y1, x2, y2 in r["boxes"]]
        if max(areas) >= min_big and sum(a < tiny for a in areas) <= max_tiny:
            out.append(r)
    return out


def balance(recs, cap, seed):
    rng = random.Random(seed)
    rng.shuffle(recs)
    freq = defaultdict(int)
    for r in recs:
        for c in {b[0] for b in r["boxes"]}:
            freq[c] += 1
    recs.sort(key=lambda r: min(freq[c] for c in {b[0] for b in r["boxes"]}))   # ảnh có lớp hiếm trước
    cnt, keep = defaultdict(int), []
    for r in recs:
        cls = {b[0] for b in r["boxes"]}
        if any(cnt[c] < cap for c in cls):
            keep.append(r)
            for c in cls:
                cnt[c] += 1
    return keep, freq


# ---------------------------------------------------------------- tải + cắt 4:3 + resize
def best_crop(w, h, boxes_px):
    """Khung 4:3 lớn nhất trong ảnh, vị trí giữ được nhiều diện tích box nhất (box bị cắt nhiều thì bị trừ điểm)."""
    if abs(w / h - W / H) < 1e-3:
        return 0, 0, w, h
    if w / h > W / H:
        cw, ch = h * W / H, h; cands = [(x, 0) for x in np.linspace(0, w - cw, 9)]
    else:
        cw, ch = w, w * H / W; cands = [(0, y) for y in np.linspace(0, h - ch, 9)]

    def score(x0, y0):
        s = 0.0
        for _, x1, y1, x2, y2 in boxes_px:
            a = (x2 - x1) * (y2 - y1)
            v = max(0, min(x2, x0 + cw) - max(x1, x0)) * max(0, min(y2, y0 + ch) - max(y1, y0))
            s += a if v >= 0.9 * a else (-a if v > 0.05 * a else 0)
        return s
    x0, y0 = max(cands, key=lambda c: score(*c))
    return x0, y0, cw, ch


def process(rec, out, valid_frac):
    name = f"{rec['src']}_{rec['id']}"
    sp = "valid" if int(hashlib.md5(name.encode()).hexdigest(), 16) % 1000 < valid_frac * 1000 else "train"
    dst = out / sp / "images" / f"{name}.jpg"
    if dst.exists():
        return sp, "đã có", None
    im = cv2.imdecode(np.frombuffer(fetch(rec["url"]), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return sp, "ảnh lỗi", None
    h, w = im.shape[:2]
    bpx = [(c, x1 * w, y1 * h, x2 * w, y2 * h) for c, x1, y1, x2, y2 in rec["boxes"]]
    x0, y0, cw, ch = best_crop(w, h, bpx)
    crop = im[int(round(y0)):int(round(y0 + ch)), int(round(x0)):int(round(x0 + cw))]
    crop = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
    sx, sy = W / cw, H / ch
    lines, cls = [], []
    for c, x1, y1, x2, y2 in bpx:
        a = (x2 - x1) * (y2 - y1)
        cx1, cy1 = max(x1, x0), max(y1, y0); cx2, cy2 = min(x2, x0 + cw), min(y2, y0 + ch)
        if cx2 <= cx1 or cy2 <= cy1 or (cx2 - cx1) * (cy2 - cy1) < 0.5 * a:
            continue
        bx1, by1, bx2, by2 = (cx1 - x0) * sx, (cy1 - y0) * sy, (cx2 - x0) * sx, (cy2 - y0) * sy
        if bx2 - bx1 < 6 or by2 - by1 < 6:
            continue
        lines.append(f"{c} {(bx1 + bx2) / 2 / W:.6f} {(by1 + by2) / 2 / H:.6f} {(bx2 - bx1) / W:.6f} {(by2 - by1) / H:.6f}")
        cls.append(c)
    if not lines:
        return sp, "không còn box", None
    (out / sp / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return sp, "ok", {"file": f"{sp}/images/{name}.jpg", "source": rec["src"], "orig_id": rec["id"], "url": rec["url"],
                      "classes": " ".join(NAMES[c] for c in sorted(set(cls))), "license": LICENSE[rec["src"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="external/coco_oi7")
    ap.add_argument("--cache", default="external/_cache_coco_oi", help="file nhãn gốc / đã lọc (chạy lại không tải lại)")
    ap.add_argument("--sources", default="coco,oi")
    ap.add_argument("--oi-splits", default="train,validation,test")
    ap.add_argument("--oi-imagelabels-train", action="store_true", help="dùng nhãn cấp ảnh phần train OI (tải 2,7 GB)")
    ap.add_argument("--cap", type=int, default=2500, help="tối đa số ảnh chứa mỗi lớp")
    ap.add_argument("--min-big", type=float, default=0.01, help="box lớn nhất phải chiếm >= tỉ lệ này diện tích ảnh")
    ap.add_argument("--tiny", type=float, default=0.0015, help="box nhỏ hơn tỉ lệ này coi là quá nhỏ")
    ap.add_argument("--max-tiny", type=int, default=3, help="bỏ ảnh có nhiều hơn số box quá nhỏ này")
    ap.add_argument("--valid-frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="chỉ tải N ảnh (thử nhanh)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out, cache = Path(a.out), Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "valid"):
        for sub in ("images", "labels"):
            (out / sp / sub).mkdir(parents=True, exist_ok=True)

    print("[1/3] Đọc nhãn", flush=True)
    recs = []
    if "coco" in a.sources:
        recs += coco_records(cache)
    if "oi" in a.sources:
        recs += oi_records(cache, a.oi_splits.split(","), a.oi_imagelabels_train)
    n0 = len(recs)
    recs = prefilter(recs, a.min_big, a.tiny, a.max_tiny)
    recs, freq = balance(recs, a.cap, a.seed)
    if a.limit:
        recs = recs[:a.limit]
    print(f"  {n0:,} ảnh có lớp cần dùng -> lọc + cân bằng còn {len(recs):,} ảnh sẽ tải", flush=True)
    print("  số ảnh chứa mỗi lớp (sau lọc, trước cân bằng): " + ", ".join(f"{NAMES[c]} {freq[c]:,}" for c in range(7)))

    print("[2/3] Tải + cắt 4:3 + resize 320x240", flush=True)
    stat, rows = defaultdict(int), []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, r, out, a.valid_frac) for r in recs]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                sp, st, row = fu.result()
            except Exception as e:                                # noqa: BLE001 - ảnh không tải được: bỏ qua
                sp, st, row = "-", f"lỗi tải ({type(e).__name__})", None
            stat[st] += 1
            if row:
                rows.append(row)
            if k % 500 == 0 or k == len(futs):
                print(f"  {k:,}/{len(futs):,}  " + ", ".join(f"{s} {n:,}" for s, n in stat.items()), flush=True)

    print("[3/3] Ghi manifest + thống kê", flush=True)
    man = out / "manifest.csv"
    old = list(csv.DictReader(open(man, encoding="utf-8"))) if man.exists() else []
    seen = {r["file"] for r in rows}
    allrows = rows + [r for r in old if r["file"] not in seen]
    with open(man, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, ["file", "source", "orig_id", "url", "classes", "license"])
        wr.writeheader(); wr.writerows(allrows)
    summ = {}
    for sp in ("train", "valid"):
        n_img, n_box = 0, [0] * 7
        for p in (out / sp / "labels").glob("*.txt"):
            n_img += 1
            for line in p.read_text(encoding="utf-8").splitlines():
                n_box[int(line.split()[0])] += 1
        summ[sp] = {"images": n_img, "boxes": dict(zip(NAMES, n_box))}
    summ["args"] = vars(a)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("train", "valid")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
