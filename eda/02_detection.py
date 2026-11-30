"""02_detection.py – EDA cho bài toán object detection (7 lớp).

Chạy từ thư mục gốc dự án:
    .\\.venv\\Scripts\\python.exe eda\\02_detection.py

Chỉ ĐỌC dữ liệu. Hình (det_*.png) và bảng (det_*.csv) lưu vào eda/outputs/.
Với tập test chỉ tính thống kê ảnh (độ sáng, màu trung bình) – không đụng tới nhãn.

Giả định (đã xác nhận bằng 01_sanity.py): mọi ảnh là 320×240 RGB, label là YOLO
chuẩn hóa `cls cx cy w h`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # không cần màn hình
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "eda" / "outputs"
TRAIN_IMG_DIR = ROOT / "train" / "images"
TRAIN_LBL_DIR = ROOT / "train" / "labels"
TEST_IMG_DIR = ROOT / "test" / "images"

IMG_W, IMG_H = 320, 240
RESIZE_SIZES = (96, 128, 160)   # các kích thước input đang cân nhắc
SMALL_THRESHOLDS = (8, 16)      # ngưỡng "box nhỏ" tính theo cạnh ngắn (px)
IOU_THR = 0.3
N_SAMPLES = 16                  # số ảnh mỗi lưới minh họa

# --- Bảng màu (cố định theo lớp: màu đi theo lớp, không theo thứ hạng) ---
SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
CLASS_TEXT = ["#ffffff", "#ffffff", "#ffffff", "#0b0b0b", "#ffffff", "#ffffff", "#ffffff"]
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_LIGHT = "#cde2fb"
# thang tuần tự 1 màu (nhạt -> đậm) cho heatmap
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
def header(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def show(df: pd.DataFrame, index: bool = False) -> None:
    for line in df.to_string(index=index).splitlines():
        print("  " + line)


def save_fig(fig, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> hình: {path.relative_to(ROOT)}")


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    path = OUT_DIR / name
    df.to_csv(path, index=index, encoding="utf-8")
    print(f"  -> bảng: {path.relative_to(ROOT)}")


def annot_heatmap(ax, mat: np.ndarray, rows: list[str], cols: list[str], fmt: str,
                  vmin: float = 0.0, vmax: float | None = None):
    """Heatmap có ghi số trong từng ô, khe trắng 2px giữa các ô."""
    mat = np.asarray(mat, dtype=float)
    vmax = float(np.nanmax(mat)) if vmax is None else vmax
    vmax = vmax if vmax > vmin else vmin + 1.0
    im = ax.imshow(mat, cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            dark = (v - vmin) / (vmax - vmin) > 0.5
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9,
                    color="#ffffff" if dark else INK)
    return im


# ----------------------------------------------------------------------------
# Đọc dữ liệu
# ----------------------------------------------------------------------------
def load_classes() -> list[str]:
    return [l.strip() for l in (ROOT / "classes.txt").read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def load_labels() -> tuple[pd.DataFrame, list[str]]:
    """Trả về (bảng box, danh sách stem của mọi ảnh train). Tọa độ box đổi sang pixel."""
    stems = sorted(p.stem for p in TRAIN_IMG_DIR.glob("*.png"))
    rows = []
    for stem in stems:
        p = TRAIN_LBL_DIR / f"{stem}.txt"
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if len(parts) == 5:
                rows.append((stem, int(parts[0]), *map(float, parts[1:])))
    df = pd.DataFrame(rows, columns=["img", "cls", "cx", "cy", "w", "h"])
    df["cx_px"], df["cy_px"] = df["cx"] * IMG_W, df["cy"] * IMG_H
    df["w_px"], df["h_px"] = df["w"] * IMG_W, df["h"] * IMG_H
    df["x1"], df["x2"] = df["cx_px"] - df["w_px"] / 2, df["cx_px"] + df["w_px"] / 2
    df["y1"], df["y2"] = df["cy_px"] - df["h_px"] / 2, df["cy_px"] + df["h_px"] / 2
    df["area_px"] = df["w_px"] * df["h_px"]
    df["aspect"] = df["w_px"] / df["h_px"]  # tỉ lệ khung = rộng / cao
    return df, stems


# ----------------------------------------------------------------------------
# 1. Phân bố lớp
# ----------------------------------------------------------------------------
def class_distribution(df: pd.DataFrame, names: list[str], n_img: int) -> None:
    header("1. PHÂN BỐ LỚP")
    k = len(names)
    inst = df["cls"].value_counts().reindex(range(k), fill_value=0)
    imgs = df.groupby("cls")["img"].nunique().reindex(range(k), fill_value=0)
    tab = pd.DataFrame({
        "class_id": range(k), "tên": names,
        "số instance": inst.values, "% instance": (100 * inst.values / max(len(df), 1)).round(2),
        "số ảnh chứa": imgs.values, "% ảnh chứa": (100 * imgs.values / n_img).round(2),
        "instance/ảnh chứa": (inst.values / np.maximum(imgs.values, 1)).round(2),
    })
    show(tab)
    print(f"  Tỉ lệ lớp nhiều nhất / ít nhất (instance): {inst.max() / max(inst.min(), 1):.2f}")
    save_table(tab, "det_class_distribution.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    y = np.arange(k)
    for ax, vals, title, total in [
        (axes[0], inst.values, "Số instance (box) mỗi lớp", len(df)),
        (axes[1], imgs.values, "Số ảnh chứa mỗi lớp", n_img),
    ]:
        ax.barh(y, vals, height=0.6, color=BLUE)
        for yi, v in zip(y, vals):
            ax.text(v + vals.max() * 0.01, yi, f"{v:,} ({100 * v / total:.1f}%)", va="center", fontsize=9, color=INK2)
        ax.set_title(title)
        ax.set_xlim(0, vals.max() * 1.22)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [f"{i} {n}" for i, n in enumerate(names)])
    axes[0].invert_yaxis()
    fig.suptitle(f"Phân bố lớp – train ({n_img:,} ảnh, {len(df):,} box)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "det_01_class_distribution.png")


# ----------------------------------------------------------------------------
# 2. Số vật / ảnh
# ----------------------------------------------------------------------------
def objects_per_image(df: pd.DataFrame, stems: list[str]) -> None:
    header("2. SỐ VẬT / ẢNH")
    n_img = len(stems)
    per_img = df.groupby("img").size().reindex(stems, fill_value=0)
    n_empty = int((per_img == 0).sum())
    counts = per_img.value_counts().reindex(range(0, int(per_img.max()) + 1), fill_value=0)
    tab = pd.DataFrame({"số vật": counts.index, "số ảnh": counts.values,
                        "%": (100 * counts.values / n_img).round(2)})
    show(tab)
    print(f"  min={per_img.min()}, trung bình={per_img.mean():.2f}, trung vị={per_img.median():.0f}, max={per_img.max()}")
    print(f"  Ảnh không có vật: {n_empty} / {n_img} ({100 * n_empty / n_img:.2f}%)")
    n_cls = df.groupby("img")["cls"].nunique().reindex(stems, fill_value=0)
    print(f"  Số lớp khác nhau / ảnh: trung bình={n_cls.mean():.2f}, max={n_cls.max()}")
    save_table(tab, "det_objects_per_image.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values, width=0.7, color=BLUE)
    for x, v in zip(counts.index, counts.values):
        if v:
            ax.text(x, v + counts.max() * 0.01, f"{v}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(counts.index)
    ax.set_xlabel("Số vật trong ảnh")
    ax.set_ylabel("Số ảnh")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Số vật mỗi ảnh – trung bình {per_img.mean():.2f}, "
                 f"ảnh không có vật: {n_empty}/{n_img} ({100 * n_empty / n_img:.2f}%)")
    save_fig(fig, "det_02_objects_per_image.png")


# ----------------------------------------------------------------------------
# 3. Kích thước box theo lớp (pixel trên ảnh gốc 320×240)
# ----------------------------------------------------------------------------
def box_sizes(df: pd.DataFrame, names: list[str]) -> None:
    header("3. KÍCH THƯỚC BOX THEO LỚP (pixel, ảnh gốc 320×240)")
    metrics = [("w_px", "Chiều rộng w (px)", False), ("h_px", "Chiều cao h (px)", False),
               ("area_px", "Diện tích (px², thang log)", True), ("aspect", "Tỉ lệ khung w/h (thang log)", True)]
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    parts = []
    for col, _, _ in metrics:
        g = df.groupby("cls")[col]
        t = g.quantile(qs).unstack()
        t.columns = [f"p{int(q * 100)}" for q in qs]
        t.insert(0, "min", g.min())
        t.insert(1, "mean", g.mean())
        t["max"] = g.max()
        all_row = pd.DataFrame([[df[col].min(), df[col].mean(), *df[col].quantile(qs), df[col].max()]],
                               columns=t.columns, index=["tất cả"])
        t.index = [names[i] for i in t.index]
        t = pd.concat([t, all_row]).round(2)
        t.insert(0, "đại lượng", col)
        print(f"\n  {col}:")
        show(t.drop(columns="đại lượng"), index=True)
        parts.append(t.rename_axis("lớp").reset_index())
    save_table(pd.concat(parts), "det_box_size_by_class.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
    k = len(names)
    for ax, (col, title, log) in zip(axes.ravel(), metrics):
        data = [df.loc[df["cls"] == c, col].to_numpy() for c in range(k)]
        ax.boxplot(data, orientation="horizontal", positions=range(k), widths=0.55, patch_artist=True,
                   whis=(5, 95), showfliers=False,
                   boxprops=dict(facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=1.2),
                   medianprops=dict(color=INK, linewidth=1.6),
                   whiskerprops=dict(color=BLUE, linewidth=1.2), capprops=dict(color=BLUE, linewidth=1.2))
        if log:
            ax.set_xscale("log")
        if col == "aspect":
            ax.axvline(1.0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(range(k), names)
    axes[0, 0].invert_yaxis()
    fig.suptitle("Kích thước box theo lớp – hộp = p25–p75, vạch đen = trung vị, râu = p5–p95",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "det_03_box_size_by_class.png")


# ----------------------------------------------------------------------------
# 4. Box nhỏ sau khi resize
# ----------------------------------------------------------------------------
def resize_analysis(df: pd.DataFrame, names: list[str]) -> None:
    header("4. KÍCH THƯỚC BOX SAU KHI RESIZE VỀ 96 / 128 / 160")
    print("  'Nhỏ hơn T px' = cạnh NGẮN của box < T sau khi resize.")
    print("  kéo giãn  : ảnh 320×240 -> S×S (w nhân S/320, h nhân S/240, méo tỉ lệ)")
    print("  letterbox : giữ tỉ lệ, cạnh dài -> S (cả w và h nhân S/320, ảnh thật S×0.75S)")

    def scaled_min_side(s: int, mode: str) -> pd.Series:
        sx = s / IMG_W
        sy = s / IMG_H if mode == "kéo giãn" else s / IMG_W
        return np.minimum(df["w_px"] * sx, df["h_px"] * sy)

    rows = []
    native = np.minimum(df["w_px"], df["h_px"])
    row = {"input": "320×240 (gốc)", "cách resize": "-", "cạnh ngắn trung vị (px)": round(native.median(), 1)}
    for t in SMALL_THRESHOLDS:
        row[f"% box < {t}px"] = round(100 * (native < t).mean(), 2)
    rows.append(row)
    per_cls_parts = []
    for mode in ("kéo giãn", "letterbox"):
        for s in RESIZE_SIZES:
            m = scaled_min_side(s, mode)
            row = {"input": f"{s}×{s}", "cách resize": mode, "cạnh ngắn trung vị (px)": round(m.median(), 1)}
            for t in SMALL_THRESHOLDS:
                row[f"% box < {t}px"] = round(100 * (m < t).mean(), 2)
                pc = (m < t).groupby(df["cls"]).mean().mul(100).round(1)
                per_cls_parts.append(pc.rename((mode, s, f"<{t}px")))
            rows.append(row)
    tab = pd.DataFrame(rows)
    show(tab)
    save_table(tab, "det_resize_small_boxes.csv")

    per_cls = pd.concat(per_cls_parts, axis=1)
    per_cls.index = [names[i] for i in per_cls.index]
    per_cls.columns = pd.MultiIndex.from_tuples(per_cls.columns, names=["cách resize", "input", "ngưỡng"])
    print("\n  % box nhỏ theo từng lớp:")
    show(per_cls, index=True)
    flat = per_cls.copy()
    flat.columns = [f"{m}_{s}_{t}" for m, s, t in per_cls.columns]
    save_table(flat.rename_axis("lớp").reset_index(), "det_resize_small_boxes_by_class.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(RESIZE_SIZES))
    bw = 0.34
    for ax, mode in zip(axes, ("kéo giãn", "letterbox")):
        sub = tab[tab["cách resize"] == mode]
        for i, (t, color) in enumerate(zip(SMALL_THRESHOLDS, (BLUE, ORANGE))):
            vals = sub[f"% box < {t}px"].to_numpy()
            pos = x + (i - 0.5) * (bw + 0.03)
            ax.bar(pos, vals, width=bw, color=color, label=f"cạnh ngắn < {t}px")
            for p, v in zip(pos, vals):
                ax.text(p, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_xticks(x, [f"{s}×{s}" for s in RESIZE_SIZES])
        ax.set_ylim(0, 108)
        ax.set_title(f"Resize kiểu {mode}")
        ax.set_xlabel("Kích thước input")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% số box")
    axes[0].legend(loc="upper right")
    fig.suptitle("Tỉ lệ box nhỏ sau khi resize (tính theo cạnh ngắn của box)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "det_04_resize_small_boxes.png")


# ----------------------------------------------------------------------------
# 5. Vị trí tâm box
# ----------------------------------------------------------------------------
def center_analysis(df: pd.DataFrame, names: list[str]) -> None:
    header("5. VỊ TRÍ TÂM BOX – HEATMAP VÀ VÙNG TRÁI / GIỮA / PHẢI")
    zones = ["trái", "giữa", "phải"]
    # chia 3 đều theo chiều ngang, đúng luật LOCATION của vòng chung kết
    zone = pd.cut(df["cx_px"], bins=[-np.inf, IMG_W / 3, 2 * IMG_W / 3, np.inf], labels=zones, right=False)
    tab = pd.crosstab(df["cls"], zone, normalize="index").mul(100).reindex(columns=zones)
    tab.index = [names[i] for i in tab.index]
    overall = zone.value_counts(normalize=True).mul(100).reindex(zones)
    tab.loc["tất cả"] = overall
    tab = tab.round(2)
    print("  % box có tâm rơi vào mỗi vùng (ranh giới x = 106,7 và 213,3 px):")
    show(tab, index=True)
    # box nằm sát ranh giới: dịch tâm vài px là đổi câu trả lời LOCATION
    near = np.minimum((df["cx_px"] - IMG_W / 3).abs(), (df["cx_px"] - 2 * IMG_W / 3).abs())
    for d in (4, 8):
        print(f"  Box có tâm cách ranh giới < {d}px: {100 * (near < d).mean():.2f}%")
    print(f"  Tâm x: min={df['cx_px'].min():.1f}, max={df['cx_px'].max():.1f} | "
          f"tâm y: min={df['cy_px'].min():.1f}, max={df['cy_px'].max():.1f}")
    save_table(tab.rename_axis("lớp").reset_index(), "det_center_zones.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    cell = 10  # ô 10×10 px
    hist, _, _ = np.histogram2d(df["cy_px"], df["cx_px"], bins=[IMG_H // cell, IMG_W // cell],
                                range=[[0, IMG_H], [0, IMG_W]])
    im = ax.imshow(hist, cmap=SEQ_CMAP, extent=[0, IMG_W, IMG_H, 0], vmin=0, aspect="equal", interpolation="nearest")
    for xb in (IMG_W / 3, 2 * IMG_W / 3):
        ax.axvline(xb, color=INK, linewidth=1, linestyle="--")
    for i, z in enumerate(zones):
        ax.text((i + 0.5) * IMG_W / 3, 8, f"{z}: {overall[z]:.1f}%", ha="center", va="top", fontsize=10,
                color=INK, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2, alpha=0.9))
    ax.grid(False)
    ax.set_xlabel("x tâm box (px)")
    ax.set_ylabel("y tâm box (px)")
    ax.set_title(f"Mật độ tâm box (ô {cell}×{cell} px)")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="số box / ô")

    annot_heatmap(axes[1], tab.to_numpy(), list(tab.index), zones, ".1f", vmin=0, vmax=max(50.0, tab.to_numpy().max()))
    axes[1].set_title("% box theo vùng ngang, từng lớp")
    fig.tight_layout()
    save_fig(fig, "det_05_center_heatmap.png")


# ----------------------------------------------------------------------------
# 6. Đồng xuất hiện và chồng lấn
# ----------------------------------------------------------------------------
def cooccurrence(df: pd.DataFrame, names: list[str], n_img: int) -> None:
    header("6a. MA TRẬN ĐỒNG XUẤT HIỆN GIỮA CÁC LỚP")
    k = len(names)
    present = (pd.crosstab(df["img"], df["cls"]).reindex(columns=range(k), fill_value=0) > 0).astype(int)
    co = present.T.to_numpy() @ present.to_numpy()  # co[i, j] = số ảnh có cả lớp i và j
    diag = np.maximum(np.diag(co), 1)
    cond = 100 * co / diag[:, None]                 # cond[i, j] = P(có j | có i)
    co_df = pd.DataFrame(co, index=names, columns=names)
    cond_df = pd.DataFrame(cond, index=names, columns=names).round(1)
    print("  Số ảnh chứa đồng thời 2 lớp (đường chéo = số ảnh chứa lớp đó):")
    show(co_df, index=True)
    print("\n  P(có lớp cột | có lớp hàng), %:")
    show(cond_df, index=True)
    off = cond[~np.eye(k, dtype=bool)]
    print(f"  Ngoài đường chéo: min={off.min():.1f}%, max={off.max():.1f}% "
          f"(nếu các lớp độc lập thì ≈ % ảnh chứa lớp cột)")
    save_table(co_df.rename_axis("lớp").reset_index(), "det_cooccurrence_counts.csv")
    save_table(cond_df.rename_axis("lớp hàng").reset_index(), "det_cooccurrence_conditional.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    annot_heatmap(axes[0], co, names, names, ",.0f")
    axes[0].set_title(f"Số ảnh chứa đồng thời 2 lớp (trên {n_img:,} ảnh)")
    annot_heatmap(axes[1], cond, names, names, ".0f", vmin=0, vmax=100)
    axes[1].set_title("P(có lớp cột | có lớp hàng), %")
    axes[1].set_ylabel("lớp hàng (điều kiện)")
    fig.tight_layout()
    save_fig(fig, "det_06_cooccurrence.png")


def overlap(df: pd.DataFrame, names: list[str], n_img: int) -> None:
    header(f"6b. CHỒNG LẤN GIỮA CÁC BOX (IoU > {IOU_THR}) – ƯỚC LƯỢNG MỨC CHE KHUẤT")
    k = len(names)
    pair_iou, pair_a, pair_b = [], [], []
    box_max_iou = np.zeros(len(df))
    box_max_cov = np.zeros(len(df))  # phần diện tích box bị 1 box khác phủ lên (lớn nhất)
    pos = 0
    for _, g in df.groupby("img", sort=False):
        n = len(g)
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        c = g["cls"].to_numpy()
        idx = np.arange(pos, pos + n)  # groupby giữ thứ tự dòng trong từng ảnh; df đã xếp theo ảnh
        pos += n
        if n < 2:
            continue
        iw = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        ih = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        inter = iw * ih
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area[:, None] + area[None, :] - inter)
        cov = inter / area[:, None]
        np.fill_diagonal(iou, 0)
        np.fill_diagonal(cov, 0)
        box_max_iou[idx] = iou.max(axis=1)
        box_max_cov[idx] = cov.max(axis=1)
        i, j = np.triu_indices(n, 1)
        pair_iou.append(iou[i, j])
        pair_a.append(c[i])
        pair_b.append(c[j])
    pair_iou = np.concatenate(pair_iou)
    pair_a, pair_b = np.concatenate(pair_a), np.concatenate(pair_b)
    n_pairs = len(pair_iou)

    img_has = pd.Series(box_max_iou > IOU_THR).groupby(df["img"].to_numpy()).any()
    stats = [
        ("số cặp box trong cùng ảnh", f"{n_pairs:,}"),
        ("% cặp có giao nhau (IoU > 0)", f"{100 * (pair_iou > 0).mean():.2f}"),
        (f"% cặp có IoU > {IOU_THR}", f"{100 * (pair_iou > IOU_THR).mean():.3f}"),
        ("% cặp có IoU > 0.5", f"{100 * (pair_iou > 0.5).mean():.3f}"),
        ("% box chạm ít nhất 1 box khác (IoU > 0)", f"{100 * (box_max_iou > 0).mean():.2f}"),
        (f"% box có IoU > {IOU_THR} với ít nhất 1 box khác", f"{100 * (box_max_iou > IOU_THR).mean():.2f}"),
        ("% box bị 1 box khác phủ > 50% diện tích", f"{100 * (box_max_cov > 0.5).mean():.2f}"),
        (f"% ảnh có ít nhất 1 cặp IoU > {IOU_THR}", f"{100 * img_has.sum() / n_img:.2f}"),
        ("IoU lớn nhất giữa 2 box", f"{pair_iou.max():.3f}"),
    ]
    stats_df = pd.DataFrame(stats, columns=["chỉ số", "giá trị"])
    show(stats_df)
    save_table(stats_df, "det_overlap_stats.csv")

    # theo cặp lớp: tỉ lệ cặp box (lớp i, lớp j) có IoU > ngưỡng
    total = np.zeros((k, k))
    over = np.zeros((k, k))
    hit = pair_iou > IOU_THR
    np.add.at(total, (pair_a, pair_b), 1)
    np.add.at(over, (pair_a[hit], pair_b[hit]), 1)
    total = total + total.T - np.diag(np.diag(total))  # gộp (i, j) và (j, i)
    over = over + over.T - np.diag(np.diag(over))
    rate = np.where(total > 0, 100 * over / np.maximum(total, 1), np.nan)
    rate_df = pd.DataFrame(rate, index=names, columns=names).round(2)
    print(f"\n  % cặp box có IoU > {IOU_THR}, theo cặp lớp:")
    show(rate_df, index=True)
    per_cls = pd.DataFrame({
        "lớp": names,
        f"% box có IoU > {IOU_THR} với box khác": (pd.Series(box_max_iou > IOU_THR).groupby(df["cls"].to_numpy()).mean() * 100)
        .reindex(range(k)).round(2).to_numpy(),
        "% box bị phủ > 50%": (pd.Series(box_max_cov > 0.5).groupby(df["cls"].to_numpy()).mean() * 100)
        .reindex(range(k)).round(2).to_numpy(),
    })
    print("\n  Theo lớp:")
    show(per_cls)
    save_table(rate_df.rename_axis("lớp").reset_index(), "det_overlap_rate_by_class_pair.csv")
    save_table(per_cls, "det_overlap_by_class.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    pos_iou = pair_iou[pair_iou > 0]
    if len(pos_iou):
        ax.hist(pos_iou, bins=np.linspace(0, 1, 41), color=BLUE)
        ax.set_yscale("log")
    ax.axvline(IOU_THR, color=INK, linewidth=1, linestyle="--")
    ax.text(IOU_THR + 0.01, 0.97, f"IoU = {IOU_THR}", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=INK2)
    ax.set_xlabel("IoU của cặp box (chỉ các cặp có giao nhau)")
    ax.set_ylabel("Số cặp (thang log)")
    ax.set_title(f"Phân bố IoU – {100 * (pair_iou > 0).mean():.1f}% cặp giao nhau, "
                 f"{100 * hit.mean():.2f}% cặp IoU > {IOU_THR}")
    annot_heatmap(axes[1], rate, names, names, ".1f")
    axes[1].set_title(f"% cặp box có IoU > {IOU_THR}, theo cặp lớp")
    fig.tight_layout()
    save_fig(fig, "det_07_overlap.png")


# ----------------------------------------------------------------------------
# 7. Ảnh minh họa
# ----------------------------------------------------------------------------
def draw_grid(df: pd.DataFrame, names: list[str], stems: list[str], title: str, fname: str,
              focus_cls: int | None = None) -> None:
    """Lưới 4×4 ảnh kèm box + tên lớp. Nếu focus_cls: box lớp đó tô màu, lớp khác vẽ mảnh màu trắng."""
    by_img = {s: g for s, g in df[df["img"].isin(stems)].groupby("img")}
    fig, axes = plt.subplots(4, 4, figsize=(16, 12.6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, stem in zip(axes.ravel(), stems):
        with Image.open(TRAIN_IMG_DIR / f"{stem}.png") as im:
            ax.imshow(im.convert("RGB"), interpolation="nearest")
        g = by_img.get(stem)
        if g is not None:
            for r in g.itertuples():
                focused = focus_cls is None or r.cls == focus_cls
                color = CLASS_COLORS[r.cls] if focused else "#ffffff"
                ax.add_patch(Rectangle((r.x1, r.y1), r.w_px, r.h_px, fill=False, edgecolor=color,
                                       linewidth=1.8 if focused else 0.8, alpha=1.0 if focused else 0.7))
                if focused:
                    # nhãn đặt phía trên box; nếu sát mép trên thì đặt vào trong
                    ty, va = (r.y1 - 1, "bottom") if r.y1 > 14 else (r.y1 + 1, "top")
                    ax.text(r.x1, ty, names[r.cls], fontsize=7, color=CLASS_TEXT[r.cls], va=va, ha="left",
                            bbox=dict(facecolor=CLASS_COLORS[r.cls], edgecolor="none", pad=1.2))
        ax.set_title(f"{stem}.png – {0 if g is None else len(g)} box", fontsize=9, fontweight="normal", color=INK2)
        ax.set_xlim(0, IMG_W)
        ax.set_ylim(IMG_H, 0)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    save_fig(fig, fname)


def sample_grids(df: pd.DataFrame, names: list[str], stems: list[str]) -> None:
    header("7. ẢNH MINH HỌA KÈM BOX")
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(stems, size=min(N_SAMPLES, len(stems)), replace=False))
    draw_grid(df, names, pick, f"{len(pick)} ảnh train ngẫu nhiên (seed={SEED})", "det_08_samples_random.png")
    for c, name in enumerate(names):
        cand = sorted(df.loc[df["cls"] == c, "img"].unique())
        if not cand:
            print(f"  (lớp {c} {name}: không có ảnh)")
            continue
        pick = sorted(rng.choice(cand, size=min(N_SAMPLES, len(cand)), replace=False))
        draw_grid(df, names, pick,
                  f"Lớp {c} – {name}: {len(pick)} ảnh ngẫu nhiên (box lớp này tô màu, lớp khác viền trắng mảnh)",
                  f"det_09_samples_class{c}_{name}.png", focus_cls=c)


# ----------------------------------------------------------------------------
# 8. Độ sáng / màu: train so với test
# ----------------------------------------------------------------------------
def image_stats(img_dir: Path, tag: str) -> pd.DataFrame:
    """Thống kê mức ảnh: độ sáng, tương phản, màu trung bình, độ bão hòa. Không dùng nhãn."""
    rows = []
    files = sorted(img_dir.glob("*.png"))
    for i, p in enumerate(files, 1):
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB"), dtype=np.float32)
        luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        mx, mn = a.max(axis=2), a.min(axis=2)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)  # S của HSV, 0–1
        rows.append((p.stem, luma.mean(), luma.std(), a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean(), sat.mean()))
        if i % 2000 == 0:
            print(f"    ... {tag}: {i}/{len(files)} ảnh")
    out = pd.DataFrame(rows, columns=["img", "độ sáng", "tương phản", "R", "G", "B", "bão hòa"])
    out.insert(0, "tập", tag)
    return out


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Thống kê Kolmogorov–Smirnov 2 mẫu (khoảng cách lớn nhất giữa 2 hàm phân phối tích lũy)."""
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, allv, side="right") / len(a)
                        - np.searchsorted(b, allv, side="right") / len(b)).max())


def train_vs_test() -> None:
    header("8. ĐỘ SÁNG / MÀU TRUNG BÌNH: TRAIN so với TEST (chỉ thống kê ảnh)")
    tr = image_stats(TRAIN_IMG_DIR, "train")
    te = image_stats(TEST_IMG_DIR, "test")
    both = pd.concat([tr, te], ignore_index=True)
    save_table(both.round(4), "det_image_stats.csv")

    cols = ["độ sáng", "tương phản", "R", "G", "B", "bão hòa"]
    desc = {"độ sáng": "Độ sáng trung bình (luma, 0–255)", "tương phản": "Tương phản (độ lệch chuẩn luma)",
            "R": "Kênh R trung bình", "G": "Kênh G trung bình", "B": "Kênh B trung bình",
            "bão hòa": "Độ bão hòa trung bình (0–1)"}
    rows = []
    for c in cols:
        a, b = tr[c].to_numpy(), te[c].to_numpy()
        pooled = np.sqrt((a.var() + b.var()) / 2)
        rows.append({"đại lượng": c, "train mean": a.mean(), "train std": a.std(),
                     "test mean": b.mean(), "test std": b.std(),
                     "chênh lệch (test−train)": b.mean() - a.mean(),
                     "chênh / std gộp": (b.mean() - a.mean()) / pooled if pooled > 0 else 0.0,
                     "KS": ks_stat(a, b)})
    tab = pd.DataFrame(rows).round(3)
    show(tab)
    print("  Đọc bảng: |chênh / std gộp| < 0,1 và KS < 0,05 ≈ hai phân phối gần như trùng nhau.")
    save_table(tab, "det_train_vs_test_stats.csv")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, c in zip(axes.ravel(), cols):
        a, b = tr[c].to_numpy(), te[c].to_numpy()
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        bins = np.linspace(lo, hi if hi > lo else lo + 1, 51)
        for vals, color, label in [(a, BLUE, f"train ({len(a):,} ảnh)"), (b, ORANGE, f"test ({len(b):,} ảnh)")]:
            h, _ = np.histogram(vals, bins=bins, density=True)
            ax.stairs(h, bins, color=color, linewidth=2, label=label)
        ax.set_title(desc[c])
        ax.set_ylabel("mật độ")
        ax.grid(axis="x", visible=False)
    axes[0, 0].legend(loc="best")
    fig.suptitle("Train so với test – phân bố thống kê mức ảnh (mỗi ảnh là 1 điểm dữ liệu)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "det_10_train_vs_test_brightness.png")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    names = load_classes()
    df, stems = load_labels()
    n_img = len(stems)
    print(f"Thư mục gốc: {ROOT}")
    print(f"Train: {n_img} ảnh, {len(df)} box, {len(names)} lớp: {names}")

    class_distribution(df, names, n_img)
    objects_per_image(df, stems)
    box_sizes(df, names)
    resize_analysis(df, names)
    center_analysis(df, names)
    cooccurrence(df, names, n_img)
    overlap(df, names, n_img)
    sample_grids(df, names, stems)
    train_vs_test()

    print(f"\nXong. Hình và bảng nằm trong {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
