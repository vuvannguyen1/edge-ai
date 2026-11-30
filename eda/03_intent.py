"""03_intent.py – EDA cho bài toán phân loại intent (TextCNN, 5 nhãn).

Chạy từ thư mục gốc dự án:
    .\\.venv\\Scripts\\python.exe eda\\03_intent.py

Chỉ ĐỌC dữ liệu. Bảng (intent_*.csv) và hình (intent_*.png) lưu vào eda/outputs/.
Với intent_test.csv chỉ tính thống kê văn bản (độ dài, ký tự, từ vựng, OOV) –
không gán nhãn, không pseudo-label.
"""

from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "eda" / "outputs"
LABELS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
IN_SCOPE_OBJ = ["COUNT", "EXIST", "LOCATION"]  # các nhãn mà câu hỏi nhắc tới 1 vật thể cụ thể
TOP_N = 20
SIZE_LIMIT = 1_500_000  # 1,5 MB

# Từ loại (classifier) có thể đứng trước tên vật
CLASSIFIER = r"(?:(?:cai|chiec|con|cuon|quyen) )?"
# Mẫu tên gọi của 7 lớp vật thể trên văn bản ĐÃ chuẩn hóa (lowercase, không dấu).
# Mẫu được viết rộng hơn những gì thấy trong train (vd "dt") để bắt cả biến thể hiếm;
# bảng in ra chỉ liệt kê những cách gọi THỰC SỰ xuất hiện.
OBJECT_PATTERNS = {
    "bottle": r"(?:chai|binh)(?: (?:nuoc|nhua))*",
    "cup": r"(?:coc|ly|tach)(?: uong nuoc)?",
    "phone": r"dien thoai(?: di dong)?|smartphone|dt",
    "book": r"sach",
    "mouse": r"chuot(?: may tinh)?",
    "box": r"(?:hop|thung)(?: giay)?",
    "toy_car": r"xe (?:oto|o to)(?: do choi)?|xe do choi|(?:oto|o to) do choi|xe hoi(?: do choi)?|xe|oto",
}
# Cụm từ chỉ vị trí cần đếm (đã chuẩn hóa)
POSITION_PHRASES = [
    "ben trai", "ben phai", "o giua", "chinh giua", "phan giua", "hai ben",
    "mep trai", "mep phai", "gan mep", "trai", "giua", "phai",
    "ben nao", "phia nao", "phia ben nao", "phan nao", "vung nao", "vi tri", "vi tri nao",
    "vi tri ngang", "chieu ngang", "o dau", "nam", "phia",
]

# Âm tiết tiếng Việt không dấu: [phụ âm đầu] + 1–3 nguyên âm + [phụ âm cuối]
SYLLABLE_RE = re.compile(
    r"^(?:ngh|ng|nh|gh|gi|kh|ph|th|tr|ch|qu|[bcdghklmnprstvx])?[aeiouy]{1,3}(?:ng|nh|ch|[cmnpt])?$")

# --- kiểu hình (giống 02_detection.py) ---
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, BLUE_LIGHT = "#2a78d6", "#eb6834", "#cde2fb"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 90)


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
def header(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def show(df: pd.DataFrame, index: bool = False) -> None:
    if df.empty:
        print("  (trống)")
        return
    for line in df.to_string(index=index).splitlines():
        print("  " + line)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> None:
    path = OUT_DIR / name
    df.to_csv(path, index=index, encoding="utf-8")
    print(f"  -> bảng: {path.relative_to(ROOT)}")


def strip_accents(s: str) -> str:
    """Bỏ dấu tiếng Việt: đ -> d, tách tổ hợp rồi bỏ dấu phụ."""
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize(s: str) -> str:
    """Chuẩn hóa dùng cho mô hình: lowercase, bỏ dấu, chỉ giữ [a-z0-9], cách nhau 1 dấu cách."""
    return " ".join(re.findall(r"[a-z0-9]+", strip_accents(s).lower()))


def has_diacritics(s: str) -> bool:
    return strip_accents(s) != s


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


# ----------------------------------------------------------------------------
# 1. Phân bố nhãn
# ----------------------------------------------------------------------------
def label_distribution(tr: pd.DataFrame) -> None:
    header("1. PHÂN BỐ 5 NHÃN (train)")
    vc = tr["intent"].value_counts().reindex(LABELS, fill_value=0)
    tab = pd.DataFrame({"intent": vc.index, "số câu": vc.values, "%": (100 * vc.values / len(tr)).round(2)})
    show(tab)
    extra = sorted(set(tr["intent"]) - set(LABELS))
    if extra:
        print(f"  [CẢNH BÁO] Có nhãn ngoài 5 nhãn chuẩn: {extra}")
    print(f"  Tổng: {len(tr)} câu | tỉ lệ nhãn nhiều nhất / ít nhất: {vc.max() / max(vc.min(), 1):.2f}")
    save_table(tab, "intent_label_distribution.csv")


# ----------------------------------------------------------------------------
# 2. Độ dài câu
# ----------------------------------------------------------------------------
def length_stats(tr: pd.DataFrame, te: pd.DataFrame) -> dict:
    header("2. ĐỘ DÀI CÂU (ký tự và số từ sau chuẩn hóa)")

    def row(name: str, d: pd.DataFrame) -> dict:
        c, w = d["n_char"], d["n_word"]
        return {"nhóm": name, "số câu": len(d),
                "ký tự TB": round(c.mean(), 1), "ký tự p50": int(c.median()), "ký tự p95": int(c.quantile(0.95)),
                "ký tự max": int(c.max()),
                "từ TB": round(w.mean(), 2), "từ min": int(w.min()), "từ p50": int(w.median()),
                "từ p95": int(math.ceil(w.quantile(0.95))), "từ p99": int(math.ceil(w.quantile(0.99))),
                "từ max": int(w.max())}

    rows = [row(lab, tr[tr["intent"] == lab]) for lab in LABELS]
    rows += [row("train (tất cả)", tr), row("test (tất cả)", te)]
    tab = pd.DataFrame(rows)
    show(tab)
    save_table(tab, "intent_length_stats.csv")

    both = pd.concat([tr["n_word"], te["n_word"]])
    out = {"p95": int(math.ceil(both.quantile(0.95))), "p99": int(math.ceil(both.quantile(0.99))), "max": int(both.max())}
    print(f"  Số từ, gộp train + test: p95 = {out['p95']}, p99 = {out['p99']}, max = {out['max']}")

    # --- hình ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    vc = tr["intent"].value_counts().reindex(LABELS, fill_value=0)
    ax = axes[0]
    ax.barh(range(len(LABELS)), vc.values, height=0.6, color=BLUE)
    for i, v in enumerate(vc.values):
        ax.text(v + vc.max() * 0.01, i, f"{v:,} ({100 * v / len(tr):.0f}%)", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, vc.max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_title("Số câu mỗi nhãn (train)")

    ax = axes[1]
    ax.boxplot([tr.loc[tr["intent"] == lab, "n_word"] for lab in LABELS], orientation="horizontal",
               positions=range(len(LABELS)), widths=0.55, patch_artist=True, whis=(1, 99), showfliers=False,
               boxprops=dict(facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=1.2),
               medianprops=dict(color=INK, linewidth=1.6),
               whiskerprops=dict(color=BLUE, linewidth=1.2), capprops=dict(color=BLUE, linewidth=1.2))
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Số từ / câu")
    ax.set_title("Số từ theo nhãn (hộp p25–p75, râu p1–p99)")

    ax = axes[2]
    bins = np.arange(0.5, out["max"] + 1.5)
    for d, color, label in [(tr, BLUE, f"train ({len(tr):,} câu)"), (te, ORANGE, f"test ({len(te):,} câu)")]:
        h, _ = np.histogram(d["n_word"], bins=bins, density=True)
        ax.stairs(100 * h, bins, color=color, linewidth=2, label=label)
    ax.axvline(out["p99"], color=MUTED, linewidth=1, linestyle="--")
    ax.text(out["p99"] + 0.2, 0.97, f"p99 = {out['p99']}", transform=ax.get_xaxis_transform(), va="top", fontsize=9, color=INK2)
    ax.set_xlabel("Số từ / câu")
    ax.set_ylabel("% số câu")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Số từ / câu: train so với test")
    fig.tight_layout()
    path = OUT_DIR / "intent_01_labels_length.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  -> hình: {path.relative_to(ROOT)}")
    return out


# ----------------------------------------------------------------------------
# 3. Đặc điểm bề mặt: dấu, chữ hoa, ký tự đặc biệt, lỗi gõ
# ----------------------------------------------------------------------------
def surface_stats(tr: pd.DataFrame, te: pd.DataFrame) -> None:
    header("3. CÓ DẤU / KHÔNG DẤU, CHỮ HOA, KÝ TỰ ĐẶC BIỆT, LỖI GÕ")

    def flags(q: pd.Series) -> dict:
        letters = q.map(lambda s: [c for c in s if c.isalpha()])
        return {
            "có dấu tiếng Việt": q.map(has_diacritics).mean(),
            "không dấu": 1 - q.map(has_diacritics).mean(),
            "có ký tự ngoài ASCII": q.map(lambda s: any(ord(c) > 127 for c in s)).mean(),
            "viết hoa chữ đầu câu": q.map(lambda s: s.lstrip()[:1].isupper()).mean(),
            "có chữ hoa ngoài chữ đầu câu": q.map(lambda s: any(c.isupper() for c in s.lstrip()[1:])).mean(),
            "viết HOA toàn bộ": letters.map(lambda l: bool(l) and all(c.isupper() for c in l)).mean(),
            "viết thường toàn bộ": letters.map(lambda l: bool(l) and all(c.islower() for c in l)).mean(),
            "có chữ số": q.map(lambda s: any(c.isdigit() for c in s)).mean(),
            "có ký tự đặc biệt (không phải chữ/số/dấu cách)": q.map(lambda s: any(not c.isalnum() and c != " " for c in s)).mean(),
            "kết thúc bằng '?'": q.map(lambda s: s.rstrip().endswith("?")).mean(),
            "kết thúc bằng '.'": q.map(lambda s: s.rstrip().endswith(".")).mean(),
            "không có dấu kết câu": q.map(lambda s: s.rstrip()[-1:].isalnum()).mean(),
            "có khoảng trắng thừa (đầu/cuối/đôi/tab)": q.map(lambda s: s != " ".join(s.split())).mean(),
        }

    ftr, fte = flags(tr["question"]), flags(te["question"])
    tab = pd.DataFrame({"đặc điểm": list(ftr), "train %": [round(100 * v, 2) for v in ftr.values()],
                        "test %": [round(100 * v, 2) for v in fte.values()]})
    show(tab)
    save_table(tab, "intent_surface_stats.csv")

    # --- ký tự đặc biệt ---
    def special_counter(q: pd.Series) -> Counter:
        return Counter(c for s in q for c in s if not c.isalnum() and c != " ")

    ctr, cte = special_counter(tr["question"]), special_counter(te["question"])
    chars = sorted(set(ctr) | set(cte), key=lambda c: -(ctr[c] + cte[c]))
    sp = pd.DataFrame({"ký tự": [repr(c) for c in chars], "train": [ctr[c] for c in chars], "test": [cte[c] for c in chars]})
    print("\n  Tần suất ký tự đặc biệt:")
    show(sp)

    # --- dấu kết câu theo nhãn: nếu lệch mạnh thì mô hình có thể 'học tắt' từ dấu câu ---
    end = tr["question"].map(lambda s: s.rstrip()[-1:] if not s.rstrip()[-1:].isalnum() else "(không)")
    print("\n  Dấu kết câu theo nhãn (train, % theo hàng):")
    show(pd.crosstab(tr["intent"], end, normalize="index").mul(100).round(1).reindex(LABELS), index=True)

    # --- từ viết hoa ở giữa câu ---
    mid_caps = Counter(w for s in tr["question"] for w in s.split()[1:] if any(c.isupper() for c in w))
    print(f"\n  Từ có chữ hoa không đứng đầu câu (train): {dict(mid_caps.most_common(15)) or 'không có'}")

    # --- lỗi gõ ---
    print("\n  Dò lỗi gõ (trên từ đã chuẩn hóa):")
    vtr = Counter(w for s in tr["norm"] for w in s.split())
    vte = Counter(w for s in te["norm"] for w in s.split())
    rare = {w: n for w, n in vtr.items() if n <= 2}
    print(f"    Từ hiếm trong train (xuất hiện ≤ 2 lần): {len(rare)} {dict(sorted(rare.items())) if rare else ''}")
    print(f"    Tần suất thấp nhất của một từ trong train: {min(vtr.values())}")
    stretched = sorted({w for w in set(vtr) | set(vte) if re.search(r"(.)\1\1", w)})
    print(f"    Từ có ký tự lặp ≥ 3 lần liên tiếp (train + test): {stretched or 'không có'}")
    mixed = sorted({w for w in set(vtr) | set(vte) if re.search(r"[a-z]", w) and re.search(r"[0-9]", w)})
    print(f"    Từ lẫn chữ và số (train + test): {mixed or 'không có'}")
    # Từ không đúng cấu trúc âm tiết tiếng Việt không dấu (phụ âm đầu + vần + phụ âm cuối):
    # là từ mượn / viết tắt hoặc lỗi gõ. (Không dùng khoảng cách sửa giữa các từ: âm tiết tiếng Việt
    # không dấu ngắn và dày đặc nên hầu hết từ hợp lệ đều cách nhau đúng 1 ký tự.)
    rows = []
    for w in sorted(set(vtr) | set(vte)):
        if not SYLLABLE_RE.match(w):
            rows.append({"từ": w, "train": vtr[w], "test": vte[w]})
    odd = pd.DataFrame(rows)
    print(f"    Từ không đúng cấu trúc âm tiết tiếng Việt (từ mượn, viết tắt hoặc lỗi gõ): {len(odd)}")
    show(odd)
    print("    (Từ OOV của test: xem mục 4.)")


# ----------------------------------------------------------------------------
# 4. Từ vựng và OOV
# ----------------------------------------------------------------------------
def vocab_stats(tr: pd.DataFrame, te: pd.DataFrame) -> Counter:
    header("4. TỪ VỰNG SAU CHUẨN HÓA (lowercase, bỏ dấu) VÀ OOV CỦA TEST")
    raw_tr = Counter(w for s in tr["question"] for w in s.split())
    low_tr = Counter(w for s in tr["question"] for w in s.lower().split())
    vtr = Counter(w for s in tr["norm"] for w in s.split())
    vte = Counter(w for s in te["norm"] for w in s.split())
    print(f"  Train – tách theo dấu cách, giữ nguyên : {len(raw_tr)} từ")
    print(f"  Train – lowercase (còn dính dấu câu)  : {len(low_tr)} từ")
    print(f"  Train – chuẩn hóa đầy đủ              : {len(vtr)} từ ({sum(vtr.values()):,} lượt từ)")
    print(f"  Test  – chuẩn hóa đầy đủ              : {len(vte)} từ ({sum(vte.values()):,} lượt từ)")

    freq = np.array(sorted(vtr.values(), reverse=True))
    cum = np.cumsum(freq) / freq.sum()
    cov = pd.DataFrame({
        "top-K từ": [k for k in (25, 50, 100, 150, 200, len(freq)) if k <= len(freq)],
    })
    cov["% lượt từ train phủ được"] = [round(100 * cum[k - 1], 2) for k in cov["top-K từ"]]
    show(cov)
    mf = pd.DataFrame({"tần suất tối thiểu": [1, 2, 5, 10, 20]})
    mf["số từ còn lại"] = [int((freq >= m).sum()) for m in mf["tần suất tối thiểu"]]
    show(mf)

    # --- OOV ---
    oov = {w: n for w, n in vte.items() if w not in vtr}
    tok_rate = sum(oov.values()) / max(sum(vte.values()), 1)
    sent_has = te["norm"].map(lambda s: any(w not in vtr for w in s.split()))
    print(f"\n  OOV của test so với train:")
    print(f"    Số từ (loại) OOV        : {len(oov)} / {len(vte)} ({pct(len(oov) / max(len(vte), 1))})")
    print(f"    Tỉ lệ lượt từ OOV       : {pct(tok_rate)}")
    print(f"    Tỉ lệ câu có ≥ 1 từ OOV : {pct(sent_has.mean())} ({int(sent_has.sum())} câu)")
    only_train = [w for w in vtr if w not in vte]
    print(f"    Từ có trong train nhưng không có trong test: {len(only_train)}")
    if oov:
        words = sorted(vtr)
        rows = []
        for w, n in sorted(oov.items(), key=lambda x: -x[1]):
            near = min(words, key=lambda v: (edit_distance(w, v), -vtr[v]))
            d = edit_distance(w, near)
            rows.append({"từ OOV": w, "số lần trong test": n, "số câu test": int(te["norm"].map(lambda s: w in s.split()).sum()),
                         "từ train gần nhất": near, "khoảng cách sửa": d,
                         "đúng cấu trúc âm tiết": "có (từ mới hợp lệ)" if SYLLABLE_RE.match(w) else "không (nghi lỗi gõ / từ mượn)"})
        oov_df = pd.DataFrame(rows)
        show(oov_df.head(50))
        save_table(oov_df, "intent_test_oov.csv")

    vocab_df = pd.DataFrame(sorted(vtr.items(), key=lambda x: -x[1]), columns=["từ", "train"])
    vocab_df["test"] = vocab_df["từ"].map(vte).fillna(0).astype(int)
    save_table(vocab_df, "intent_vocab.csv")
    return vtr


# ----------------------------------------------------------------------------
# 5. Top n-gram theo nhãn
# ----------------------------------------------------------------------------
def top_ngrams(tr: pd.DataFrame) -> None:
    header(f"5. TOP {TOP_N} UNIGRAM / BIGRAM THEO NHÃN (train, đã chuẩn hóa)")
    for n, name in [(1, "unigram"), (2, "bigram")]:
        counts = {lab: Counter(g for s in tr.loc[tr["intent"] == lab, "norm"] for g in ngrams(s.split(), n))
                  for lab in LABELS}
        total = Counter()
        for c in counts.values():
            total.update(c)

        freq_tab = pd.DataFrame({lab: [f"{g} ({k})" for g, k in counts[lab].most_common(TOP_N)] for lab in LABELS})
        freq_tab.index = range(1, len(freq_tab) + 1)
        print(f"\n  Top {TOP_N} {name} theo TẦN SUẤT (số lần xuất hiện):")
        show(freq_tab, index=True)
        save_table(freq_tab.rename_axis("hạng").reset_index(), f"intent_top_{name}_by_label.csv")

        # n-gram ĐẶC TRƯNG: xuất hiện nhiều VÀ tập trung ở nhãn đó (bỏ các từ chung như 'trong', 'co')
        dist = {}
        for lab in LABELS:
            n_lab = sum(counts[lab].values())
            n_rest = sum(total.values()) - n_lab
            scored = []
            for g, k in counts[lab].items():
                rest = total[g] - k
                score = k * math.log(((k + 0.5) / n_lab) / ((rest + 0.5) / n_rest))
                scored.append((score, g, k, k / total[g]))
            scored.sort(reverse=True)
            dist[lab] = [f"{g} ({k}, {100 * p:.0f}%)" for _, g, k, p in scored[:TOP_N]]
        dist_tab = pd.DataFrame({lab: pd.Series(v) for lab, v in dist.items()})
        dist_tab.index = range(1, len(dist_tab) + 1)
        print(f"\n  Top {TOP_N} {name} ĐẶC TRƯNG – (số lần, % số lần xuất hiện thuộc nhãn này):")
        show(dist_tab, index=True)
        save_table(dist_tab.rename_axis("hạng").reset_index(), f"intent_distinctive_{name}_by_label.csv")


# ----------------------------------------------------------------------------
# 6. Trùng lặp
# ----------------------------------------------------------------------------
def duplicates(tr: pd.DataFrame, te: pd.DataFrame, obj_re: re.Pattern) -> None:
    header("6. CÂU TRÙNG LẶP, CÂU GIỐNG NHAU MÀ KHÁC NHÃN")
    print(f"  Train – trùng nguyên văn            : {int(tr['question'].duplicated().sum())} câu thừa")
    print(f"  Train – trùng sau chuẩn hóa          : {int(tr['norm'].duplicated().sum())} câu thừa "
          f"({tr['norm'].nunique()} câu khác nhau / {len(tr)})")
    conflict = tr[tr.groupby("norm")["intent"].transform("nunique") > 1].sort_values("norm")
    print(f"  Train – cùng câu (chuẩn hóa) khác nhãn: {conflict['norm'].nunique()} câu")
    if len(conflict):
        show(conflict[["question_id", "question", "intent"]].head(40))
        save_table(conflict[["question_id", "question", "intent"]], "intent_label_conflicts.csv")
    print(f"  Test  – trùng sau chuẩn hóa          : {int(te['norm'].duplicated().sum())} câu thừa")
    overlap = te["norm"].isin(set(tr["norm"]))
    print(f"  Test trùng với train (sau chuẩn hóa) : {int(overlap.sum())} câu ({pct(overlap.mean())})")

    # --- mức mẫu câu: thay tên vật bằng OBJ -> dữ liệu sinh từ bao nhiêu khuôn? ---
    tr["template"] = tr["norm"].map(lambda s: obj_re.sub("OBJ", s))
    te_tpl = te["norm"].map(lambda s: obj_re.sub("OBJ", s))
    rows = []
    for lab in LABELS:
        g = tr[tr["intent"] == lab]
        vc = g["template"].value_counts()
        rows.append({"intent": lab, "số câu": len(g), "số khuôn khác nhau": len(vc),
                     "câu / khuôn (TB)": round(len(g) / len(vc), 2), "khuôn phổ biến nhất": f"{vc.index[0]} ({vc.iloc[0]})"})
    print("\n  Khuôn câu sau khi thay tên vật thể bằng OBJ (train):")
    show(pd.DataFrame(rows))
    tpl_conflict = tr[tr.groupby("template")["intent"].transform("nunique") > 1]
    n_tc = tpl_conflict["template"].nunique()
    print(f"  Khuôn câu xuất hiện ở > 1 nhãn: {n_tc}")
    if n_tc:
        show(pd.crosstab(tpl_conflict["template"], tpl_conflict["intent"]).head(30), index=True)
    seen = te_tpl.isin(set(tr["template"]))
    print(f"  Câu test có khuôn đã gặp trong train: {pct(seen.mean())} -> "
          f"{pct(1 - seen.mean())} câu test dùng khuôn MỚI (mô hình phải khái quát, không thuộc lòng được)")


# ----------------------------------------------------------------------------
# 7. Tên gọi vật thể và từ chỉ vị trí
# ----------------------------------------------------------------------------
def object_and_position(tr: pd.DataFrame, obj_re: re.Pattern) -> None:
    header("7a. CÁC CÁCH GỌI TÊN 7 LỚP VẬT THỂ (train)")
    rows = []
    for cls, pat in OBJECT_PATTERNS.items():
        rx = re.compile(r"\b(" + CLASSIFIER + ")(" + pat + r")\b")
        for norm, lab in zip(tr["norm"], tr["intent"]):
            for m in rx.finditer(norm):
                rows.append((cls, m.group(2), m.group(1).strip() or "(không)", lab))
    hits = pd.DataFrame(rows, columns=["lớp", "cách gọi", "từ loại", "intent"])

    by_name = (pd.crosstab([hits["lớp"], hits["cách gọi"]], hits["intent"])
               .reindex(columns=LABELS, fill_value=0))
    by_name.insert(0, "tổng", by_name.sum(axis=1))
    by_name = by_name.reset_index()
    by_name["lớp"] = pd.Categorical(by_name["lớp"], list(OBJECT_PATTERNS), ordered=True)
    by_name = by_name.sort_values(["lớp", "tổng"], ascending=[True, False])
    print("  Số lần xuất hiện của mỗi cách gọi (đã bỏ từ loại đứng trước), theo nhãn:")
    show(by_name)
    save_table(by_name, "intent_object_names.csv")

    print("\n  Tóm tắt:")
    for cls in OBJECT_PATTERNS:
        sub = by_name[by_name["lớp"] == cls]
        print(f"    {cls:8s}: " + ", ".join(f"{n} ({t})" for n, t in zip(sub["cách gọi"], sub["tổng"])))
    print("\n  Từ loại đứng trước tên vật (số lần), theo lớp:")
    show(pd.crosstab(hits["lớp"], hits["từ loại"]).reindex(list(OBJECT_PATTERNS)), index=True)

    # --- tự kiểm tra độ phủ của bộ mẫu ---
    has = tr["norm"].map(lambda s: bool(obj_re.search(s)))
    cov = has.groupby(tr["intent"]).mean().mul(100).round(2).reindex(LABELS)
    print("\n  % câu có nhắc ít nhất 1 tên vật thể trong 7 lớp, theo nhãn:")
    show(cov.rename("% câu").reset_index())
    miss = tr[tr["intent"].isin(IN_SCOPE_OBJ) & ~has]
    print(f"  Câu COUNT/EXIST/LOCATION KHÔNG khớp cách gọi nào (cần bổ sung mẫu nếu > 0): {len(miss)}")
    if len(miss):
        show(miss[["question_id", "question", "intent"]].head(30))
    oos_hit = tr[(tr["intent"] == "OUT_OF_SCOPE") & has]
    print(f"\n  Câu OUT_OF_SCOPE có nhắc tên vật trong 7 lớp: {len(oos_hit)} – ví dụ:")
    for q in oos_hit["question"].sample(min(8, len(oos_hit)), random_state=SEED):
        print(f"    - {q}")
    # OOS dùng đúng khuôn đếm/tồn tại nhưng hỏi vật NGOÀI 7 lớp -> phải nhận ra tên vật mới phân loại đúng
    oos = tr[(tr["intent"] == "OUT_OF_SCOPE") & ~has]
    cue = oos["norm"].str.contains(r"\b(?:bao nhieu|dem|may|co .* khong)\b")
    print(f"\n  Câu OUT_OF_SCOPE không nhắc vật trong 7 lớp nhưng có từ khóa kiểu đếm/tồn tại "
          f"(ước lượng thô): {int(cue.sum())} – ví dụ:")
    for q in oos.loc[cue, "question"].sample(min(8, int(cue.sum())), random_state=SEED):
        print(f"    - {q}")

    header("7b. TỪ / CỤM TỪ CHỈ VỊ TRÍ (train)")
    rows = []
    for ph in POSITION_PHRASES:
        rx = re.compile(r"\b" + re.escape(ph) + r"\b")
        m = tr["norm"].map(lambda s: bool(rx.search(s)))
        if m.sum() == 0:
            continue
        r = {"cụm từ": ph, "số câu": int(m.sum())}
        r.update({lab: int((m & (tr["intent"] == lab)).sum()) for lab in LABELS})
        r["% thuộc LOCATION"] = round(100 * r["LOCATION"] / r["số câu"], 1)
        rows.append(r)
    pos = pd.DataFrame(rows).sort_values("số câu", ascending=False)
    print("  Số câu chứa mỗi cụm từ, theo nhãn:")
    show(pos)
    save_table(pos, "intent_position_phrases.csv")

    # từ đơn tập trung ở LOCATION (tìm theo dữ liệu, không dựa danh sách cho sẵn)
    total = Counter(w for s in tr["norm"] for w in set(s.split()))
    loc = Counter(w for s in tr.loc[tr["intent"] == "LOCATION", "norm"] for w in set(s.split()))
    obj_words = {w for pat in OBJECT_PATTERNS.values() for w in re.findall(r"[a-z]+", pat)}
    spec = [(w, loc[w], total[w]) for w in loc if total[w] >= 10 and loc[w] / total[w] >= 0.8 and w not in obj_words]
    spec.sort(key=lambda x: -x[1])
    print("\n  Từ đơn có ≥ 80% số câu chứa nó thuộc LOCATION (≥ 10 câu):")
    print("    " + ", ".join(f"{w} ({a}/{b})" for w, a, b in spec))

    loc_tr = tr[tr["intent"] == "LOCATION"]
    three = loc_tr["norm"].str.contains(r"\btrai\b") & loc_tr["norm"].str.contains(r"\bphai\b") & loc_tr["norm"].str.contains(r"\bgiua\b")
    two = loc_tr["norm"].str.contains(r"\bhai ben\b") | (loc_tr["norm"].str.contains(r"\btrai\b|\bphai\b|\bgiua\b") & ~three)
    print(f"\n  Dạng câu LOCATION: nêu đủ trái/giữa/phải {pct(three.mean())} | nêu một phần (vd 'o giua hay o hai ben') "
          f"{pct((two & ~three).mean())} | câu hỏi mở (vd 'o phia nao') {pct((~three & ~two).mean())}")
    print("  10 khuôn câu LOCATION phổ biến nhất:")
    for t, n in loc_tr["template"].value_counts().head(10).items():
        print(f"    {n:3d}  {t}")


# ----------------------------------------------------------------------------
# 8. Đề xuất cấu hình TextCNN
# ----------------------------------------------------------------------------
def textcnn_size(vocab: int, embed: int, filters: int, kernels: tuple[int, ...], n_cls: int = 5) -> tuple[int, int]:
    """Trả về (số tham số, ước lượng kích thước file TFLite INT8 tính bằng byte).

    INT8: trọng số 1 byte/tham số, bias là int32 (4 byte), cộng ~6 KB phần cấu trúc flatbuffer.
    """
    w = vocab * embed + sum(k * embed * filters for k in kernels) + filters * len(kernels) * n_cls
    b = filters * len(kernels) + n_cls
    return w + b, w + 4 * b + 6000


def recommend(tr: pd.DataFrame, te: pd.DataFrame, vtr: Counter, lens: dict) -> None:
    header("8. ĐỀ XUẤT max_len, vocab_size, embed_dim CHO TextCNN INT8 (giới hạn 1,5 MB)")
    kernels = (2, 3, 4)
    n_words = len(vtr)
    vocab_size = n_words + 2  # + <PAD> và <UNK>
    # max_len: phủ hết câu dài nhất (train + test) rồi làm tròn lên bội của 8 – chi phí tính toán không đáng kể
    max_len = int(math.ceil(lens["max"] / 8) * 8)
    cut = lambda L: (pd.concat([tr["n_word"], te["n_word"]]) > L).mean()

    print(f"  Số từ trong train sau chuẩn hóa: {n_words} -> vocab_size = {n_words} + <PAD> + <UNK> = {vocab_size}")
    print(f"  Số từ / câu (train + test): p95 = {lens['p95']}, p99 = {lens['p99']}, max = {lens['max']}")
    lt = pd.DataFrame({"max_len": sorted({lens["p95"], lens["p99"], 16, 20, max_len, 32})})
    lt["% câu bị cắt"] = [round(100 * cut(L), 2) for L in lt["max_len"]]
    show(lt)

    rows = []
    for e in (8, 16, 32, 64):
        for f in (16, 32, 64):
            p, size = textcnn_size(vocab_size, e, f, kernels)
            rows.append({"embed_dim": e, "số filter / kernel": f, "kernel": "2,3,4", "tham số": p,
                         "INT8 ≈ KB": round(size / 1024, 1), "% của 1,5 MB": round(100 * size / SIZE_LIMIT, 2),
                         "float32 ≈ KB": round((4 * p + 6000) / 1024, 1)})
    tab = pd.DataFrame(rows)
    print(f"\n  Ước lượng kích thước với vocab_size = {vocab_size} (tham số = V·E + Σ(k·E·F + F) + 3F·5 + 5):")
    show(tab)
    save_table(tab, "intent_textcnn_size_table.csv")

    E, F = 32, 64
    p, size = textcnn_size(vocab_size, E, F, kernels)
    rest = size - vocab_size * E
    max_vocab = (SIZE_LIMIT - rest) // E
    print(f"\n  ĐỀ XUẤT KHỞI ĐIỂM:")
    print(f"    max_len    = {max_len}  (phủ 100% câu train + test; câu dài nhất {lens['max']} từ)")
    print(f"    vocab_size = {vocab_size}  (toàn bộ {n_words} từ của train + PAD + UNK; không cần cắt theo tần suất)")
    print(f"    embed_dim  = {E}, {F} filter cho mỗi kernel {kernels}")
    print(f"    -> {p:,} tham số, file INT8 ≈ {size / 1024:.0f} KB = {100 * size / SIZE_LIMIT:.1f}% giới hạn 1,5 MB")
    print(f"    Với cấu hình này, vocab có thể lớn tới ≈ {max_vocab:,} từ mới chạm 1,5 MB -> kích thước KHÔNG phải ràng buộc;")
    print(f"    chọn embed_dim / số filter theo accuracy trên tập validation (thử 16 và 32).")
    print("  Lưu ý khi huấn luyện:")
    print("    - Tiền xử lý trên ESP32 phải giống hệt hàm normalize(): lowercase, bỏ dấu, chỉ giữ [a-z0-9], tra bảng từ.")
    print("    - Test có từ OOV (mục 4): khi train nên thay ngẫu nhiên một phần từ bằng <UNK> để mô hình quen với từ lạ.")
    print("    - Dữ liệu sinh theo khuôn (mục 6): chia validation theo KHUÔN câu, không chia ngẫu nhiên theo câu,")
    print("      nếu không accuracy validation sẽ cao giả tạo.")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(ROOT / "intent_train.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    te = pd.read_csv(ROOT / "intent_test.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for d in (tr, te):
        d["norm"] = d["question"].map(normalize)
        d["n_char"] = d["question"].str.len()
        d["n_word"] = d["norm"].map(lambda s: len(s.split()))
    print(f"Thư mục gốc: {ROOT}")
    print(f"intent_train.csv: {len(tr)} câu | intent_test.csv: {len(te)} câu (test chỉ dùng cho thống kê văn bản)")

    obj_re = re.compile(r"\b" + CLASSIFIER + "(?:" + "|".join(OBJECT_PATTERNS.values()) + r")\b")

    label_distribution(tr)
    lens = length_stats(tr, te)
    surface_stats(tr, te)
    vtr = vocab_stats(tr, te)
    top_ngrams(tr)
    duplicates(tr, te, obj_re)
    object_and_position(tr, obj_re)
    recommend(tr, te, vtr, lens)

    print(f"\nXong. Bảng và hình nằm trong {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
