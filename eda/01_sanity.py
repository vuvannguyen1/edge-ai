"""01_sanity.py – Kiểm tra tính hợp lệ của dữ liệu thô (chỉ đọc, chỉ in bảng).

Chạy từ thư mục gốc dự án:
    .\\.venv\\Scripts\\python.exe eda\\01_sanity.py

Script KHÔNG sửa bất kỳ file nào trong train/, test/ hay các file csv/txt gốc.
Với tập test chỉ lấy thống kê ảnh (đọc được, kích thước, mode) và ID.
Chi tiết các dòng lỗi (nếu có) được lưu vào eda/outputs/sanity_*.csv.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "eda" / "outputs"

TRAIN_IMG_DIR = ROOT / "train" / "images"
TRAIN_LBL_DIR = ROOT / "train" / "labels"
TEST_IMG_DIR = ROOT / "test" / "images"

EXPECTED_SIZE = (320, 240)  # (rộng, cao)
NUM_CLASSES = 7
EXPECTED_CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
EXPECTED_INTENTS = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
MAX_SHOW = 20  # số ví dụ tối đa in ra cho mỗi loại lỗi
EPS = 1e-6  # dung sai khi so sánh biên [0, 1]

OK, WARN, ERR, INFO = "ĐẠT", "CẢNH BÁO", "LỖI", "THÔNG TIN"

# Bảng tổng kết cuối cùng: (mục kiểm tra, trạng thái, chi tiết)
SUMMARY: list[tuple[str, str, str]] = []

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)


# ----------------------------------------------------------------------------
# Tiện ích in ấn
# ----------------------------------------------------------------------------
def header(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def show(df: pd.DataFrame, indent: str = "    ") -> None:
    """In DataFrame có thụt lề."""
    if df.empty:
        print(indent + "(trống)")
        return
    for line in df.to_string(index=False).splitlines():
        print(indent + line)


def record(name: str, status: str, detail: str = "") -> None:
    SUMMARY.append((name, status, detail))


def check(name: str, bad, level: str = ERR, save_as: str | None = None) -> int:
    """Ghi nhận một mục kiểm tra.

    bad: DataFrame hoặc list các trường hợp vi phạm. Rỗng -> ĐẠT.
    In số lượng + tối đa MAX_SHOW ví dụ; nếu có vi phạm và save_as được đặt
    thì lưu toàn bộ ra eda/outputs/<save_as>.csv.
    """
    df = bad if isinstance(bad, pd.DataFrame) else pd.DataFrame({"giá trị": list(bad)})
    n = len(df)
    if n == 0:
        print(f"  [{OK}] {name}: 0")
        record(name, OK, "0")
        return 0
    print(f"  [{level}] {name}: {n}")
    show(df.head(MAX_SHOW))
    if n > MAX_SHOW:
        print(f"    ... còn {n - MAX_SHOW} dòng nữa")
    detail = str(n)
    if save_as:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"{save_as}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"    -> đã lưu đầy đủ: {path.relative_to(ROOT)}")
        detail += f" (xem {path.relative_to(ROOT)})"
    record(name, level, detail)
    return n


# ----------------------------------------------------------------------------
# 1. Ảnh
# ----------------------------------------------------------------------------
def check_images(img_dir: Path, tag: str) -> pd.DataFrame:
    """Mở từng ảnh, trả về DataFrame: file, stem, ok, width, height, mode, format, error."""
    header(f"1. ẢNH – {tag} ({img_dir.relative_to(ROOT)})")
    if not img_dir.is_dir():
        print(f"  [{ERR}] Không tìm thấy thư mục {img_dir}")
        record(f"[{tag}] thư mục ảnh tồn tại", ERR, str(img_dir))
        return pd.DataFrame(columns=["file", "stem", "ok", "width", "height", "mode", "format", "error"])

    files = sorted(p for p in img_dir.iterdir() if p.is_file())
    ext_count = Counter(p.suffix.lower() for p in files)
    img_files = [p for p in files if p.suffix.lower() in IMG_EXTS]
    other_files = [p.name for p in files if p.suffix.lower() not in IMG_EXTS]
    sub_dirs = [p.name for p in img_dir.iterdir() if p.is_dir()]

    print(f"  Số file: {len(files)} | số ảnh: {len(img_files)} | phần mở rộng: {dict(ext_count)}")
    record(f"[{tag}] số ảnh", INFO, str(len(img_files)))
    if sub_dirs:
        print(f"  [{WARN}] Có thư mục con (không được quét): {sub_dirs[:MAX_SHOW]}")
    check(f"[{tag}] file không phải ảnh trong thư mục ảnh", other_files, WARN)

    rows = []
    for i, p in enumerate(img_files, 1):
        row = {"file": p.name, "stem": p.stem, "ok": True, "width": None, "height": None,
               "mode": None, "format": None, "error": ""}
        try:
            # verify() kiểm tra cấu trúc file; sau verify phải mở lại mới đọc được pixel
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()  # giải mã toàn bộ -> bắt được ảnh bị cắt cụt
                row["width"], row["height"] = im.size
                row["mode"] = im.mode
                row["format"] = im.format
        except Exception as e:  # noqa: BLE001 – muốn bắt mọi lỗi giải mã
            row["ok"] = False
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
        if i % 2000 == 0:
            print(f"    ... đã đọc {i}/{len(img_files)} ảnh")

    df = pd.DataFrame(rows, columns=["file", "stem", "ok", "width", "height", "mode", "format", "error"])

    check(f"[{tag}] ảnh lỗi / không mở được", df.loc[~df["ok"], ["file", "error"]],
          ERR, f"sanity_{tag}_anh_loi")

    good = df[df["ok"]]
    print("  Phân bố kích thước / mode / định dạng:")
    if len(good):
        show(good.groupby(["width", "height", "mode", "format"]).size().reset_index(name="số ảnh"))
    wrong = good[(good["width"] != EXPECTED_SIZE[0]) | (good["height"] != EXPECTED_SIZE[1])]
    check(f"[{tag}] ảnh khác {EXPECTED_SIZE[0]}×{EXPECTED_SIZE[1]}",
          wrong[["file", "width", "height", "mode"]], ERR, f"sanity_{tag}_sai_kich_thuoc")

    # Trùng stem với phần mở rộng khác nhau (vd a.png và a.jpg) sẽ làm hỏng việc ghép label / ID
    dup = df[df["stem"].duplicated(keep=False)]
    check(f"[{tag}] trùng tên ảnh (khác phần mở rộng)", dup[["file"]], ERR)
    return df


# ----------------------------------------------------------------------------
# 2. Ghép cặp ảnh <-> label
# ----------------------------------------------------------------------------
def check_pairing(train_imgs: pd.DataFrame) -> list[Path]:
    header("2. GHÉP CẶP ẢNH ↔ LABEL (train)")
    if not TRAIN_LBL_DIR.is_dir():
        print(f"  [{ERR}] Không tìm thấy thư mục {TRAIN_LBL_DIR}")
        record("thư mục label tồn tại", ERR, str(TRAIN_LBL_DIR))
        return []

    all_files = sorted(p for p in TRAIN_LBL_DIR.iterdir() if p.is_file())
    lbl_files = [p for p in all_files if p.suffix.lower() == ".txt"]
    others = [p.name for p in all_files if p.suffix.lower() != ".txt"]
    print(f"  Số file label (.txt): {len(lbl_files)} | số ảnh train: {len(train_imgs)}")
    record("số file label train", INFO, str(len(lbl_files)))
    check("file không phải .txt trong train/labels", others, WARN)

    img_stems = set(train_imgs["stem"])
    lbl_stems = {p.stem for p in lbl_files}
    check("ảnh không có file label", sorted(img_stems - lbl_stems), ERR, "sanity_anh_khong_label")
    check("label không có ảnh", sorted(lbl_stems - img_stems), ERR, "sanity_label_khong_anh")
    return lbl_files


# ----------------------------------------------------------------------------
# 3. Định dạng label
# ----------------------------------------------------------------------------
def check_labels(lbl_files: list[Path], class_names: list[str]) -> None:
    header("3. ĐỊNH DẠNG LABEL (kỳ vọng YOLO chuẩn hóa: cls cx cy w h)")
    if not lbl_files:
        print("  Không có file label để kiểm tra.")
        return

    empty_files: list[str] = []      # file rỗng = ảnh nền
    unreadable: list[dict] = []      # không đọc được (encoding...)
    bad_lines: list[dict] = []       # dòng sai định dạng
    blank_line_files: list[str] = [] # file có dòng trống xen giữa các box
    rows: list[tuple] = []           # các box parse được
    field_count = Counter()          # số trường mỗi dòng

    for p in lbl_files:
        try:
            text = p.read_text(encoding="utf-8-sig")
        except Exception as e:  # noqa: BLE001
            unreadable.append({"file": p.name, "error": f"{type(e).__name__}: {e}"})
            continue
        if not text.strip():
            empty_files.append(p.name)
            continue
        has_blank = False
        for ln, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line:
                has_blank = True
                continue
            parts = line.split()
            field_count[len(parts)] += 1
            if len(parts) != 5:
                bad_lines.append({"file": p.name, "line": ln, "lý do": f"{len(parts)} trường (cần 5)", "nội dung": line[:80]})
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                bad_lines.append({"file": p.name, "line": ln, "lý do": "không phải số", "nội dung": line[:80]})
                continue
            if not all(math.isfinite(v) for v in vals):
                bad_lines.append({"file": p.name, "line": ln, "lý do": "NaN/inf", "nội dung": line[:80]})
                continue
            # class phải viết dạng số nguyên (vd "3", không phải "3.0" hay "3.5")
            if not parts[0].lstrip("+-").isdigit():
                bad_lines.append({"file": p.name, "line": ln, "lý do": "class_id không phải số nguyên", "nội dung": line[:80]})
                if vals[0] != int(vals[0]):
                    continue
            rows.append((p.name, ln, int(vals[0]), vals[1], vals[2], vals[3], vals[4]))
        if has_blank:
            blank_line_files.append(p.name)

    df = pd.DataFrame(rows, columns=["file", "line", "cls", "cx", "cy", "w", "h"])
    n_files = len(lbl_files)
    n_box = len(df)

    # --- file rỗng (ảnh nền): là thông tin, không phải lỗi ---
    pct = 100 * len(empty_files) / n_files
    print(f"  [{INFO}] File label rỗng (ảnh nền): {len(empty_files)} / {n_files} ({pct:.2f}%)")
    if empty_files:
        print(f"    ví dụ: {empty_files[:10]}")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / "sanity_label_rong.csv"
        pd.DataFrame({"file": empty_files}).to_csv(path, index=False, encoding="utf-8")
        print(f"    -> đã lưu danh sách: {path.relative_to(ROOT)}")
    record("file label rỗng (ảnh nền)", INFO, f"{len(empty_files)} ({pct:.2f}%)")

    check("file label không đọc được", pd.DataFrame(unreadable), ERR, "sanity_label_khong_doc_duoc")
    print(f"  Số trường trên mỗi dòng: {dict(sorted(field_count.items()))}")
    check("dòng label sai định dạng", pd.DataFrame(bad_lines), ERR, "sanity_label_sai_dinh_dang")
    check("file label có dòng trống xen kẽ", blank_line_files, WARN)

    if n_box == 0:
        print("  Không có box nào parse được.")
        return

    coords = ["cx", "cy", "w", "h"]
    print(f"\n  Tổng số box parse được: {n_box}")
    print("  Thống kê tọa độ thô:")
    show(df[coords].describe().loc[["min", "mean", "max"]].round(6).reset_index().rename(columns={"index": ""}))

    # --- có chuẩn hóa không? ---
    over1 = df[(df[coords] > 1 + EPS).any(axis=1)]
    if len(over1) == 0:
        print(f"  [{OK}] Mọi giá trị cx, cy, w, h đều ≤ 1 -> đúng dạng YOLO chuẩn hóa")
        record("label là YOLO chuẩn hóa (không có giá trị > 1)", OK, "")
    else:
        frac = len(over1) / n_box
        note = "nghi là tọa độ PIXEL" if frac > 0.5 else "phần lớn chuẩn hóa, một số box vượt 1"
        print(f"  [{ERR}] {len(over1)} box ({100 * frac:.2f}%) có giá trị > 1 -> {note}")
        record("label là YOLO chuẩn hóa (không có giá trị > 1)", ERR, f"{len(over1)} box > 1 ({note})")

    # --- class_id ---
    check(f"class_id ngoài 0–{NUM_CLASSES - 1}", df[(df["cls"] < 0) | (df["cls"] >= NUM_CLASSES)],
          ERR, "sanity_box_sai_class")

    # --- tọa độ ngoài [0, 1] ---
    out01 = df[((df[coords] < -EPS) | (df[coords] > 1 + EPS)).any(axis=1)]
    check("box có cx/cy/w/h ngoài [0,1]", out01, ERR, "sanity_box_ngoai_01")

    # --- w/h = 0 hoặc âm ---
    check("box có w ≤ 0 hoặc h ≤ 0", df[(df["w"] <= 0) | (df["h"] <= 0)], ERR, "sanity_box_wh_0")

    # --- góc box vượt khung ảnh (tâm hợp lệ nhưng cx±w/2 tràn ra ngoài) ---
    x1, x2 = df["cx"] - df["w"] / 2, df["cx"] + df["w"] / 2
    y1, y2 = df["cy"] - df["h"] / 2, df["cy"] + df["h"] / 2
    # label làm tròn 6 chữ số nên cho dung sai 1e-5 để không báo nhầm do làm tròn
    tol = 1e-5
    spill = df[(x1 < -tol) | (y1 < -tol) | (x2 > 1 + tol) | (y2 > 1 + tol)].copy()
    spill["x1"], spill["y1"] = x1[spill.index].round(6), y1[spill.index].round(6)
    spill["x2"], spill["y2"] = x2[spill.index].round(6), y2[spill.index].round(6)
    check("box có góc vượt khung ảnh (cx±w/2, cy±h/2 ngoài [0,1])", spill, WARN, "sanity_box_tran_khung")

    # --- box trùng lặp trong cùng một file ---
    dup_full = df[df.duplicated(subset=["file", "cls"] + coords, keep=False)].sort_values(["file", "cx", "cy"])
    check("box trùng lặp hoàn toàn (cùng file, cùng class, cùng tọa độ)", dup_full, ERR, "sanity_box_trung")
    n_extra = int(df.duplicated(subset=["file", "cls"] + coords, keep="first").sum())
    if n_extra:
        print(f"    (số box thừa nếu khử trùng: {n_extra}, trong {dup_full['file'].nunique()} file)")

    g = df.groupby(["file"] + coords)["cls"].transform("nunique")
    dup_diff_cls = df[g > 1].sort_values(["file", "cx", "cy"])
    check("box cùng tọa độ nhưng khác class", dup_diff_cls, WARN, "sanity_box_trung_khac_class")

    # --- thông tin phụ: phân bố lớp, số box/ảnh ---
    print("\n  Số box theo lớp:")
    per_cls = df["cls"].value_counts().sort_index().rename_axis("class_id").reset_index(name="số box")
    per_cls["tên"] = per_cls["class_id"].map(lambda c: class_names[c] if 0 <= c < len(class_names) else "?")
    per_cls["số ảnh chứa"] = per_cls["class_id"].map(df.groupby("cls")["file"].nunique())
    per_cls["%"] = (100 * per_cls["số box"] / n_box).round(2)
    show(per_cls[["class_id", "tên", "số box", "%", "số ảnh chứa"]])

    per_img = df.groupby("file").size()
    # tính cả ảnh nền (0 box) vào thống kê số box/ảnh
    all_counts = np.concatenate([per_img.to_numpy(), np.zeros(len(empty_files), dtype=int)])
    print(f"  Số box/ảnh (tính cả ảnh nền): min={all_counts.min()}, "
          f"trung bình={all_counts.mean():.2f}, trung vị={np.median(all_counts):.0f}, max={all_counts.max()}")
    record("tổng số box train", INFO, str(n_box))


# ----------------------------------------------------------------------------
# 4. Các file CSV / classes.txt
# ----------------------------------------------------------------------------
def read_csv(name: str) -> pd.DataFrame | None:
    path = ROOT / name
    if not path.is_file():
        print(f"  [{ERR}] Không tìm thấy {name}")
        record(f"{name} tồn tại", ERR, "")
        return None
    # dtype=str + keep_default_na=False: giữ nguyên văn bản, không tự đổi "NA"/"null" thành NaN
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def describe_csv(name: str, df: pd.DataFrame, id_col: str, expected_cols: list[str]) -> None:
    print(f"\n  --- {name} ---")
    print(f"  Số dòng: {len(df)} | cột: {list(df.columns)}")
    if list(df.columns) == expected_cols:
        print(f"  [{OK}] Cột đúng như kỳ vọng {expected_cols}")
        record(f"{name}: tên cột", OK, ", ".join(df.columns))
    else:
        print(f"  [{ERR}] Cột khác kỳ vọng {expected_cols}")
        record(f"{name}: tên cột", ERR, f"thực tế {list(df.columns)}")
    print("  3 dòng đầu:")
    show(df.head(3))
    empties = {c: int((df[c].str.strip() == "").sum()) for c in df.columns}
    status = OK if sum(empties.values()) == 0 else ERR
    print(f"  [{status}] Số ô rỗng mỗi cột: {empties}")
    record(f"{name}: ô rỗng", status, str(empties))
    if id_col in df.columns:
        check(f"{name}: {id_col} trùng lặp", df.loc[df[id_col].duplicated(keep=False), [id_col]], ERR)


def check_csvs() -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, list[str]]:
    header("4. CÁC FILE CSV / classes.txt")

    # classes.txt
    class_names: list[str] = []
    cpath = ROOT / "classes.txt"
    if cpath.is_file():
        class_names = [l.strip() for l in cpath.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        print(f"  classes.txt: {class_names}")
        if class_names == EXPECTED_CLASSES:
            print(f"  [{OK}] classes.txt đúng {NUM_CLASSES} lớp, đúng thứ tự")
            record("classes.txt đúng 7 lớp, đúng thứ tự", OK, "")
        else:
            print(f"  [{ERR}] classes.txt khác kỳ vọng {EXPECTED_CLASSES}")
            record("classes.txt đúng 7 lớp, đúng thứ tự", ERR, str(class_names))
    else:
        print(f"  [{ERR}] Không tìm thấy classes.txt")
        record("classes.txt tồn tại", ERR, "")

    tr = read_csv("intent_train.csv")
    te = read_csv("intent_test.csv")
    sub = read_csv("sample_submission.csv")

    if tr is not None:
        describe_csv("intent_train.csv", tr, "question_id", ["question_id", "question", "intent"])
        if "intent" in tr.columns:
            print("  Phân bố nhãn intent:")
            vc = tr["intent"].value_counts().rename_axis("intent").reset_index(name="số câu")
            vc["%"] = (100 * vc["số câu"] / len(tr)).round(2)
            show(vc)
            labels = set(tr["intent"])
            check("intent_train.csv: nhãn lạ (ngoài 5 nhãn)", sorted(labels - EXPECTED_INTENTS), ERR)
            check("intent_train.csv: nhãn bị thiếu (không xuất hiện)", sorted(EXPECTED_INTENTS - labels), ERR)
        if {"question", "intent"} <= set(tr.columns):
            dup_q = tr[tr["question"].duplicated(keep=False)].sort_values("question")
            check("intent_train.csv: câu hỏi trùng lặp nguyên văn", dup_q, WARN, "sanity_intent_train_cau_trung")
            conflict = tr[tr.groupby("question")["intent"].transform("nunique") > 1].sort_values("question")
            check("intent_train.csv: cùng câu hỏi nhưng khác nhãn", conflict, ERR, "sanity_intent_train_mau_thuan")

    if te is not None:
        describe_csv("intent_test.csv", te, "question_id", ["question_id", "question"])

    if sub is not None:
        describe_csv("sample_submission.csv", sub, "sample_id", ["task_type", "sample_id", "prediction"])

    return tr, te, sub, class_names


# ----------------------------------------------------------------------------
# 5. sample_submission <-> tập test
# ----------------------------------------------------------------------------
def compare_ids(name: str, sub_ids: pd.Series, ref_ids: set[str], ref_name: str) -> None:
    s = set(sub_ids)
    check(f"{name}: sample_id có trong submission nhưng không có trong {ref_name}", sorted(s - ref_ids), ERR)
    check(f"{name}: {ref_name} không có dòng trong submission", sorted(ref_ids - s), ERR)
    check(f"{name}: sample_id xuất hiện nhiều hơn 1 lần", sorted(sub_ids[sub_ids.duplicated()].unique()), ERR)


def check_submission(sub: pd.DataFrame | None, te: pd.DataFrame | None, test_imgs: pd.DataFrame) -> None:
    header("5. sample_submission.csv ↔ TẬP TEST")
    if sub is None or not {"task_type", "sample_id", "prediction"} <= set(sub.columns):
        print("  Bỏ qua: sample_submission.csv thiếu hoặc sai cột.")
        return

    n_test_img = len(test_imgs)
    n_test_q = len(te) if te is not None else 0
    counts = sub["task_type"].value_counts()
    print("  Số dòng theo task_type:")
    show(counts.rename_axis("task_type").reset_index(name="số dòng"))
    check("task_type lạ (ngoài DETECTION/INTENT)", sorted(set(counts.index) - {"DETECTION", "INTENT"}), ERR)

    det = sub[sub["task_type"] == "DETECTION"]
    itt = sub[sub["task_type"] == "INTENT"]

    for name, n_sub, n_ref, ref in [("DETECTION", len(det), n_test_img, "số ảnh test"),
                                    ("INTENT", len(itt), n_test_q, "số câu intent_test")]:
        status = OK if n_sub == n_ref else ERR
        print(f"  [{status}] Số dòng {name} = {n_sub} | {ref} = {n_ref}")
        record(f"số dòng {name} khớp {ref}", status, f"{n_sub} so với {n_ref}")

    # --- DETECTION: sample_id so với tên file ảnh test ---
    print("\n  DETECTION – sample_id so với tên file ảnh test")
    print(f"    ví dụ sample_id: {det['sample_id'].head(3).tolist()} | ví dụ file: {test_imgs['file'].head(3).tolist()}")
    with_ext = det[det["sample_id"].str.lower().str.endswith(tuple(IMG_EXTS))]
    if len(det) and len(with_ext) == len(det):
        print("    sample_id CÓ kèm phần mở rộng -> so với tên file đầy đủ")
        compare_ids("DETECTION", det["sample_id"], set(test_imgs["file"]), "ảnh test")
        record("quy ước sample_id DETECTION", INFO, "tên file kèm phần mở rộng")
    else:
        if len(with_ext):
            print(f"    [{WARN}] {len(with_ext)} sample_id kèm phần mở rộng, còn lại thì không (không nhất quán)")
        print("    sample_id KHÔNG kèm phần mở rộng -> so với tên file bỏ đuôi (stem)")
        compare_ids("DETECTION", det["sample_id"], set(test_imgs["stem"]), "ảnh test")
        record("quy ước sample_id DETECTION", INFO, "tên file bỏ phần mở rộng (vd img_0001)")

    # --- INTENT: sample_id so với question_id ---
    print("\n  INTENT – sample_id so với question_id của intent_test.csv")
    if te is not None and "question_id" in te.columns:
        compare_ids("INTENT", itt["sample_id"], set(te["question_id"]), "question_id intent_test")
    else:
        print("    Bỏ qua: không có intent_test.csv / cột question_id.")

    # --- định dạng cột prediction trong file mẫu ---
    print("\n  Định dạng prediction trong file mẫu")
    bad_json = []
    n_box_list = []
    for sid, pred in zip(det["sample_id"], det["prediction"]):
        try:
            obj = json.loads(pred)
            assert isinstance(obj, list)
            for b in obj:
                assert set(b) == {"class_id", "score", "bbox"} and len(b["bbox"]) == 4
            n_box_list.append(len(obj))
        except Exception as e:  # noqa: BLE001
            bad_json.append({"sample_id": sid, "lỗi": type(e).__name__, "prediction": pred[:80]})
    check("DETECTION: prediction mẫu không đúng JSON [{class_id, score, bbox[4]}]", pd.DataFrame(bad_json), WARN)
    if n_box_list:
        print(f"    số box/ảnh trong file mẫu: min={min(n_box_list)}, max={max(n_box_list)}, "
              f"số ảnh '[]' = {sum(1 for n in n_box_list if n == 0)}")
    check("INTENT: prediction mẫu ngoài 5 nhãn", sorted(set(itt["prediction"]) - EXPECTED_INTENTS), WARN)

    # --- thứ tự dòng (thông tin) ---
    det_sorted = det["sample_id"].tolist() == sorted(det["sample_id"])
    itt_sorted = itt["sample_id"].tolist() == sorted(itt["sample_id"])
    det_first = bool(len(det) and len(itt) and det.index.max() < itt.index.min())
    msg = (f"DETECTION trước INTENT: {'có' if det_first else 'không'}; "
           f"DETECTION xếp theo ID: {'có' if det_sorted else 'không'}; "
           f"INTENT xếp theo ID: {'có' if itt_sorted else 'không'}")
    print(f"  [{INFO}] Thứ tự dòng – {msg}")
    if te is not None and "question_id" in te.columns:
        same = itt["sample_id"].tolist() == te["question_id"].tolist()
        print(f"  [{INFO}] Thứ tự INTENT trùng thứ tự intent_test.csv: {'có' if same else 'không'}")
    record("thứ tự dòng submission", INFO, msg)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> int:
    # Console Windows mặc định không phải UTF-8 -> ép để in được tiếng Việt
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Thư mục gốc: {ROOT}")
    print(f"Python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} | Pillow {Image.__version__}")

    train_imgs = check_images(TRAIN_IMG_DIR, "train")
    test_imgs = check_images(TEST_IMG_DIR, "test")
    lbl_files = check_pairing(train_imgs)
    tr, te, sub, class_names = check_csvs()  # đọc trước để có tên lớp cho phần label
    check_labels(lbl_files, class_names or EXPECTED_CLASSES)
    check_submission(sub, te, test_imgs)

    header("TỔNG KẾT")
    summ = pd.DataFrame(SUMMARY, columns=["mục kiểm tra", "trạng thái", "chi tiết"])
    # tự căn trái từng cột (to_string của pandas căn phải nên khó đọc)
    w0 = max(summ["mục kiểm tra"].str.len().max(), len("mục kiểm tra"))
    w1 = max(summ["trạng thái"].str.len().max(), len("trạng thái"))
    print(f"{'mục kiểm tra'.ljust(w0)}  {'trạng thái'.ljust(w1)}  chi tiết")
    print(f"{'-' * w0}  {'-' * w1}  {'-' * 30}")
    for name, status, detail in SUMMARY:
        print(f"{name.ljust(w0)}  {status.ljust(w1)}  {detail}")
    n_err = int((summ["trạng thái"] == ERR).sum())
    n_warn = int((summ["trạng thái"] == WARN).sum())
    n_ok = int((summ["trạng thái"] == OK).sum())
    print(f"\n=> {n_ok} mục ĐẠT, {n_warn} CẢNH BÁO, {n_err} LỖI")
    return 0


if __name__ == "__main__":
    sys.exit(main())
