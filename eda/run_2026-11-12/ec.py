"""Phần dùng chung cho EDA sau train: đường dẫn, nạp pipeline (chỉ đọc), dựng lại val, vẽ hình.

Mọi tham số (input size, stride, ngưỡng, seed, val_frac) lấy từ code pipeline hiện tại, không ghi cứng.
KHÔNG đọc thư mục test/ và intent_test.csv.
"""
import json, os, re, sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

for _s in (sys.stdout, sys.stderr):              # console Windows mặc định cp1252 -> in tiếng Việt bị lỗi
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

OUT =Path(__file__).resolve().parent            # eda/run_<ngày>/
ROOT = OUT.parents[1]
PIPE = ROOT / "pipeline" if (ROOT / "pipeline" / "common.py").exists() else ROOT
sys.path.insert(0, str(PIPE))

from common import CLASSES, SRC_W, SRC_H, DET_IN, SX, SY          # noqa: E402
from det.model import STRIDES, BASE, NUM_CLASSES                    # noqa: E402
from det.data import read_image, read_label, preprocess, to_input_boxes, encode_targets, SIZE_RANGES  # noqa: E402
from det.post import decode, nms, KAGGLE, FINAL                     # noqa: E402
from det.metrics import map50, box_iou, compute_ap                  # noqa: E402

FIG, CACHE = OUT / "figs", OUT / "cache"
FIG.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
NC = NUM_CLASSES
ZONES = ["trai", "giua", "phai"]

# ---- màu (bảng categorical đã kiểm định của skill dataviz, thứ tự cố định theo lớp)
CLS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
C_BLUE, C_ORANGE, C_RED, C_GREEN, C_GRAY = "#2a78d6", "#eb6834", "#e34948", "#008300", "#898781"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 9, "axes.titlesize": 10, "figure.dpi": 110, "savefig.dpi": 130, "legend.frameon": False,
})


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    return f"figs/{name}"


def train_defaults():
    """Đọc seed và val_frac mặc định từ det/train_det.py (argparse) -> không ghi cứng."""
    src = (PIPE / "det" / "train_det.py").read_text(encoding="utf-8")
    seed = int(re.search(r'"--seed".*?default=(\d+)', src).group(1))
    vf = float(re.search(r'"--val-frac".*?default=([\d.]+)', src).group(1))
    return seed, vf


def all_ids(data):
    return sorted(p.stem for p in (Path(data) / "train" / "images").glob("*.png"))    # giống det.data.load_train


def split_val(data, run_dir):
    """Dựng lại phép chia của train_det.main (cùng seed, cùng val_frac) và đối chiếu với split.json của run."""
    seed, vf = train_defaults()
    ids = all_ids(data)
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_val = int(len(ids) * vf)
    val = [ids[k] for k in perm[:n_val]]
    tr = [ids[k] for k in perm[n_val:]]
    sp = Path(run_dir) / "split.json"
    same = None
    if sp.exists():
        same = json.load(open(sp))["val_ids"] == val
    return ids, tr, val, dict(seed=seed, val_frac=vf, n_val=n_val, matches_split_json=same)


def img_path(data, i):
    return Path(data) / "train" / "images" / f"{i}.png"


def lab_path(data, i):
    return Path(data) / "train" / "labels" / f"{i}.txt"


def zone_of(cx):
    """Vùng trái/giữa/phải theo tâm x trên ảnh gốc. GIẢ ĐỊNH: chia đều chiều ngang thành 3 phần."""
    return np.minimum((np.asarray(cx) / (SRC_W / 3)).astype(int), 2)


def short_side_in(b_xyxy):
    """Cạnh ngắn của box (toạ độ ảnh gốc) sau khi kéo giãn về input DET_IN."""
    b = np.asarray(b_xyxy, np.float32).reshape(-1, 4)
    return np.minimum((b[:, 2] - b[:, 0]) * SX, (b[:, 3] - b[:, 1]) * SY)


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, np.bool_): return bool(o)
        raise TypeError(type(o))
    json.dump(obj, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=conv)


def say(title, lines):
    print(f"\n=== {title} ===")
    for l in lines:
        print("  - " + l)
    sys.stdout.flush()
