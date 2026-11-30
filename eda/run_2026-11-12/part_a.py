"""Phần A: EDA dữ liệu detection (train + val tách từ train). Không đụng tới test/."""
from pathlib import Path

import cv2
import numpy as np

import ec
from ec import (CLASSES, NC, SRC_W, SRC_H, DET_IN, SX, SY, STRIDES, SIZE_RANGES, plt, read_image, read_label,
                to_input_boxes, encode_targets, box_iou, zone_of)

S_SMALL, S_MID = STRIDES[0], STRIDES[1]          # ngưỡng cạnh ngắn = stride của 2 head


def assign_status(bi):
    """Dùng CHÍNH encode_targets của pipeline: so target khi mã hóa cả ảnh với target khi chỉ có riêng 1 GT.
    -> (n, n_level, 2) [số ô được gán, số ô còn giữ được sau khi GT khác ghi đè]."""
    out = np.zeros((len(bi), len(STRIDES), 2), int)
    if not len(bi):
        return out
    full = encode_targets(bi)
    for k in range(len(bi)):
        single = encode_targets(bi[k:k + 1])
        for lv, (f, s1) in enumerate(zip(full, single)):
            m = s1[..., 4] > 0
            if not m.any():
                continue
            same = (np.abs(f[m][:, :4] - s1[m][:, :4]).max(1) < 1e-3) & (f[m][:, 5 + int(bi[k, 0])] > 0)
            out[k, lv] = (m.sum(), same.sum())
    return out


def gt_table(data, ids):
    """Bảng mọi GT: thuộc tính hình học, vùng, chồng lấn, trạng thái gán target."""
    rows, labs = [], []
    for n, i in enumerate(ids):
        b = read_label(ec.lab_path(data, i))
        labs.append(b)
        if not len(b):
            continue
        bi = to_input_boxes(b)
        iou = box_iou(b[:, 1:5], b[:, 1:5]); np.fill_diagonal(iou, 0)
        st = assign_status(bi)
        for k in range(len(b)):
            w, h = b[k, 3] - b[k, 1], b[k, 4] - b[k, 2]
            wi, hi = bi[k, 3] - bi[k, 1], bi[k, 4] - bi[k, 2]
            edge = b[k, 1] <= 1 or b[k, 2] <= 1 or b[k, 3] >= SRC_W - 1 or b[k, 4] >= SRC_H - 1
            rows.append([n, k, b[k, 0], w, h, wi, hi, min(wi, hi), max(wi, hi), wi * hi, w / max(h, 1e-6),
                         (b[k, 1] + b[k, 3]) / 2, (b[k, 2] + b[k, 4]) / 2, iou[k].max() if len(b) > 1 else 0,
                         len(b), edge, *st[k].ravel()])
    cols = ["img", "k", "cls", "w", "h", "wi", "hi", "short", "long", "area_in", "ar", "cx", "cy", "max_iou",
            "n_img", "edge"] + [f"{t}{s}" for s in STRIDES for t in ("n", "k")]
    T = {c: np.asarray([r[j] for r in rows]) for j, c in enumerate(cols)}
    T["cls"] = T["cls"].astype(int); T["img"] = T["img"].astype(int)
    T["zone"] = zone_of(T["cx"])
    return T, labs


def raw_label_checks(data, ids):
    """Đọc thẳng file txt để kiểm tra nhãn (read_label không kiểm tra)."""
    c = dict(missing_file=0, empty_file=0, bad_columns=0, bad_class=0, coord_out_01=0, box_out_of_image=0,
             zero_area=0, dup_exact=0, dup_near_iou90=0, tiny_lt2px=0)
    ex = []
    for i in ids:
        p = ec.lab_path(data, i)
        if not p.exists():
            c["missing_file"] += 1; continue
        lines = [l.split() for l in p.read_text().splitlines() if l.strip()]
        if not lines:
            c["empty_file"] += 1; continue
        seen, boxes = set(), []
        for l in lines:
            if len(l) != 5:
                c["bad_columns"] += 1; ex.append((i, " ".join(l))); continue
            v = [float(x) for x in l]
            if v[0] != int(v[0]) or not 0 <= int(v[0]) < NC:
                c["bad_class"] += 1; ex.append((i, " ".join(l)))
            cx, cy, w, h = v[1:]
            if min(cx, cy, w, h) < 0 or max(cx, cy, w, h) > 1:
                c["coord_out_01"] += 1
            if cx - w / 2 < -1e-3 or cy - h / 2 < -1e-3 or cx + w / 2 > 1 + 1e-3 or cy + h / 2 > 1 + 1e-3:
                c["box_out_of_image"] += 1; ex.append((i, " ".join(l)))
            if w <= 0 or h <= 0:
                c["zero_area"] += 1
            elif w * SRC_W < 2 or h * SRC_H < 2:
                c["tiny_lt2px"] += 1
            if tuple(l) in seen:
                c["dup_exact"] += 1
            seen.add(tuple(l))
            boxes.append([v[0], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        b = np.asarray(boxes)
        if len(b) > 1:
            iou = np.triu(box_iou(b[:, 1:], b[:, 1:]), 1)
            c["dup_near_iou90"] += int(((iou > 0.9) & (b[:, None, 0] == b[None, :, 0])).sum())
    c["examples"] = ex[:10]
    return c


def image_stats(data, ids, labs):
    """Độ sáng/tương phản từng ảnh, dHash 256 bit, và thống kê từng vật (trong box so với vành xung quanh)."""
    p = ec.CACHE / "img_stats.npz"
    if p.exists():
        z = np.load(p)
        if len(z["mean"]) == len(ids):
            return {k: z[k] for k in z.files}
    mean, std, hashes, shapes, obj = [], [], [], [], []
    for n, i in enumerate(ids):
        im = read_image(ec.img_path(data, i))
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        shapes.append(g.shape); mean.append(g.mean()); std.append(g.std())
        s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
        hashes.append(np.packbits((s[:, 1:] > s[:, :-1]).ravel()))
        for k, (c, x1, y1, x2, y2) in enumerate(labs[n]):
            xa, ya, xb, yb = max(int(x1), 0), max(int(y1), 0), min(int(np.ceil(x2)), g.shape[1]), min(int(np.ceil(y2)), g.shape[0])
            if xb <= xa or yb <= ya:
                obj.append([n, k, c, np.nan, np.nan, np.nan]); continue
            inner = g[ya:yb, xa:xb]
            m = 6
            xo, yo, xp, yp = max(xa - m, 0), max(ya - m, 0), min(xb + m, g.shape[1]), min(yb + m, g.shape[0])
            outer = g[yo:yp, xo:xp]
            ring_n = outer.size - inner.size
            ring = (outer.sum() - inner.sum()) / ring_n if ring_n > 0 else np.nan
            obj.append([n, k, c, inner.mean(), inner.std(), abs(inner.mean() - ring)])
    out = dict(mean=np.asarray(mean), std=np.asarray(std), hash=np.asarray(hashes), shape=np.asarray(shapes),
               obj=np.asarray(obj, np.float32))
    np.savez_compressed(p, **out)
    return out


_POP = np.asarray([bin(i).count("1") for i in range(256)], np.uint8)


def hamming(a, b):
    """a (n,32) uint8, b (m,32) uint8 -> (n,m) khoảng cách Hamming."""
    out = np.zeros((len(a), len(b)), np.int16)
    for s in range(0, len(a), 64):
        out[s:s + 64] = _POP[a[s:s + 64, None, :] ^ b[None, :, :]].sum(-1)
    return out


def q(x, ps=(5, 25, 50, 75, 95)):
    return [round(float(v), 1) for v in np.percentile(x, ps)] if len(x) else []


def run(data, S):
    ids, val_ids = S["ids"], S["val_ids"]
    is_val = np.isin(ids, val_ids)
    T, labs = gt_table(data, ids)
    n_img, n_gt = len(ids), len(T["cls"])
    M = {}

    # ---------- A1
    n_per = np.asarray([len(l) for l in labs])
    img_c = np.asarray([[int((l[:, 0] == c).any()) for c in range(NC)] for l in labs])
    inst_c = np.bincount(T["cls"], minlength=NC)
    gt_val = is_val[T["img"]]
    M["A1"] = dict(n_images=n_img, n_instances=n_gt, empty_images=int((n_per == 0).sum()),
                   empty_ratio=float((n_per == 0).mean()),
                   objects_per_image={int(k): int(v) for k, v in zip(*np.unique(n_per, return_counts=True))},
                   mean_objects=float(n_per.mean()),
                   per_class={CLASSES[c]: dict(images=int(img_c[:, c].sum()), instances=int(inst_c[c]),
                                               inst_train=int(((T["cls"] == c) & ~gt_val).sum()),
                                               inst_val=int(((T["cls"] == c) & gt_val).sum())) for c in range(NC)})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    x = np.arange(NC)
    ax[0].bar(x - 0.2, img_c.sum(0), 0.38, color=ec.C_BLUE, label="số ảnh chứa lớp")
    ax[0].bar(x + 0.2, inst_c, 0.38, color=ec.C_ORANGE, label="số instance")
    ax[0].set_xticks(x, CLASSES); ax[0].set_ylabel("số lượng"); ax[0].set_title("A1. Số ảnh và số instance mỗi lớp (train+val)"); ax[0].legend()
    u, cnt = np.unique(n_per, return_counts=True)
    ax[1].bar(u, cnt, color=ec.C_BLUE); ax[1].set_xticks(u)
    ax[1].set_xlabel("số vật trong ảnh"); ax[1].set_ylabel("số ảnh"); ax[1].set_title(f"A1. Phân bố số vật/ảnh (ảnh rỗng: {(n_per == 0).sum()})")
    ec.savefig(fig, "A1_class_counts.png")

    # ---------- A2
    per = {}
    for c in range(NC):
        m = T["cls"] == c
        per[CLASSES[c]] = dict(
            n=int(m.sum()), w_src_q=q(T["w"][m]), h_src_q=q(T["h"][m]), w_in_q=q(T["wi"][m]), h_in_q=q(T["hi"][m]),
            short_in_q=q(T["short"][m]), long_in_q=q(T["long"][m]), area_in_median=float(np.median(T["area_in"][m])),
            ar_median=float(np.median(T["ar"][m])), ar_q=[round(float(v), 2) for v in np.percentile(T["ar"][m], (5, 50, 95))],
            short_lt_s8=int((T["short"][m] < S_SMALL).sum()), short_lt_s16=int((T["short"][m] < S_MID).sum()),
            pct_short_lt_s8=float((T["short"][m] < S_SMALL).mean()), pct_short_lt_s16=float((T["short"][m] < S_MID).mean()),
            pct_long_le_s8range=float((T["long"][m] <= SIZE_RANGES[STRIDES[0]][1]).mean()),
            pct_long_ge_s16range=float((T["long"][m] >= SIZE_RANGES[STRIDES[1]][0]).mean()),
            pct_edge=float(T["edge"][m].mean()))
    M["A2"] = dict(input=DET_IN, scale=[SX, SY], thresholds_px=[S_SMALL, S_MID], per_class=per,
                   all=dict(short_lt_s8=int((T["short"] < S_SMALL).sum()), short_lt_s16=int((T["short"] < S_MID).sum()),
                            pct_short_lt_s8=float((T["short"] < S_SMALL).mean()), pct_short_lt_s16=float((T["short"] < S_MID).mean())))
    fig, ax = plt.subplots(2, NC, figsize=(15, 5), sharey="row")
    ab = np.logspace(1.2, 4.2, 30); rb = np.logspace(-0.7, 0.7, 30)
    for c in range(NC):
        m = T["cls"] == c
        ax[0, c].hist(T["area_in"][m], ab, color=ec.CLS_COLORS[c]); ax[0, c].set_xscale("log")
        for s in STRIDES:
            ax[0, c].axvline(s * s, color=ec.INK2, lw=0.8, ls="--")
        ax[0, c].set_title(CLASSES[c]); ax[0, c].set_xlabel(f"diện tích ở {DET_IN}px (px²)")
        ax[1, c].hist(T["ar"][m], rb, color=ec.CLS_COLORS[c]); ax[1, c].set_xscale("log")
        ax[1, c].axvline(1, color=ec.INK2, lw=0.8, ls="--"); ax[1, c].set_xlabel("tỉ lệ khung w/h (ảnh gốc)")
    ax[0, 0].set_ylabel("số vật"); ax[1, 0].set_ylabel("số vật")
    fig.suptitle(f"A2. Diện tích bbox sau kéo giãn về {DET_IN}x{DET_IN} (nét đứt: 8² và 16² px²) và tỉ lệ khung theo lớp")
    ec.savefig(fig, "A2_size_aspect.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    bins = np.arange(0, 82, 2)
    for c in range(NC):
        h, _ = np.histogram(T["short"][T["cls"] == c], bins)
        ax.plot(bins[:-1] + 1, np.cumsum(h) / max(h.sum(), 1), color=ec.CLS_COLORS[c], lw=2, label=CLASSES[c])
    for s in STRIDES:
        ax.axvline(s, color=ec.INK2, lw=0.8, ls="--")
    ax.set_xlabel(f"cạnh ngắn bbox ở {DET_IN}x{DET_IN} (px)"); ax.set_ylabel("tỉ lệ tích lũy số vật")
    ax.set_title("A2. Phân bố tích lũy cạnh ngắn theo lớp (nét đứt: stride 8 và 16)"); ax.legend(ncol=4)
    ec.savefig(fig, "A2_short_side_cdf.png")

    # ---------- A3
    zc = np.asarray([[((T["cls"] == c) & (T["zone"] == z)).sum() for z in range(3)] for c in range(NC)])
    bd = np.minimum(np.abs(T["cx"] - SRC_W / 3), np.abs(T["cx"] - 2 * SRC_W / 3))
    M["A3"] = dict(assumption="chia đều chiều ngang 320px thành 3 phần (ranh giới 106.7 và 213.3)",
                   zone_ratio_all=[float(v) for v in zc.sum(0) / zc.sum()],
                   zone_ratio_per_class={CLASSES[c]: [float(v) for v in zc[c] / zc[c].sum()] for c in range(NC)},
                   pct_center_within_8px_of_boundary=float((bd < 8).mean()),
                   pct_center_within_16px_of_boundary=float((bd < 16).mean()),
                   cy_q=q(T["cy"]), cx_q=q(T["cx"]))
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.2))
    for j, a in enumerate(ax.ravel()):
        m = np.ones(n_gt, bool) if j == 0 else T["cls"] == j - 1
        a.hist2d(T["cx"][m], T["cy"][m], bins=[32, 24], range=[[0, SRC_W], [0, SRC_H]], cmap="Blues")
        a.invert_yaxis(); a.grid(False)
        for v in (SRC_W / 3, 2 * SRC_W / 3):
            a.axvline(v, color=ec.C_RED, lw=1, ls="--")
        zr = np.bincount(T["zone"][m], minlength=3) / m.sum()
        a.set_title(("tất cả" if j == 0 else CLASSES[j - 1]) + f"  T/G/P = {zr[0]:.0%}/{zr[1]:.0%}/{zr[2]:.0%}")
        a.set_xlabel("x tâm (px ảnh gốc)"); a.set_ylabel("y tâm (px)")
    fig.suptitle("A3. Heatmap vị trí tâm bbox; nét đứt đỏ: ranh giới trái/giữa/phải (giả định chia đều)")
    ec.savefig(fig, "A3_center_heatmap.png")

    # ---------- A4
    co = img_c.T @ img_c
    pair_iou, pair_cls = [], []
    for l in labs:
        if len(l) > 1:
            iou = box_iou(l[:, 1:5], l[:, 1:5])
            a, b = np.triu_indices(len(l), 1)
            pair_iou += list(iou[a, b]); pair_cls += list(zip(l[a, 0].astype(int), l[b, 0].astype(int)))
    pair_iou = np.asarray(pair_iou); pair_cls = np.asarray(pair_cls)
    ov = {}
    for c in range(NC):
        m = T["cls"] == c
        ov[CLASSES[c]] = dict(pct_gt_iou_gt0=float((T["max_iou"][m] > 0).mean()), pct_gt_iou_gt01=float((T["max_iou"][m] > 0.1).mean()),
                              pct_gt_iou_gt03=float((T["max_iou"][m] > 0.3).mean()))
    M["A4"] = dict(cooccurrence_images=co.tolist(), n_pairs=int(len(pair_iou)),
                   pct_pairs_iou_gt0=float((pair_iou > 0).mean()), pct_pairs_iou_gt01=float((pair_iou > 0.1).mean()),
                   pct_pairs_iou_gt03=float((pair_iou > 0.3).mean()), pct_pairs_iou_gt05=float((pair_iou > 0.5).mean()),
                   n_pairs_iou_gt03=int((pair_iou > 0.3).sum()), max_pair_iou=float(pair_iou.max()),
                   pct_gt_maxiou_gt0=float((T["max_iou"] > 0).mean()), pct_gt_maxiou_gt03=float((T["max_iou"] > 0.3).mean()),
                   pct_images_with_pair_gt03=float(np.mean([T["max_iou"][T["img"] == n].max() > 0.3 if (T["img"] == n).any() else False
                                                           for n in range(0, n_img, 1)])),
                   per_class=ov)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cond = co / np.maximum(np.diag(co)[:, None], 1)
    im = ax[0].imshow(cond, cmap="Blues", vmin=0, vmax=1); ax[0].grid(False)
    for i in range(NC):
        for j in range(NC):
            ax[0].text(j, i, f"{cond[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cond[i, j] > 0.5 else ec.INK)
    ax[0].set_xticks(range(NC), CLASSES, rotation=30); ax[0].set_yticks(range(NC), CLASSES)
    ax[0].set_title("A4. P(có lớp cột | ảnh có lớp hàng)"); fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].hist(T["max_iou"][T["max_iou"] > 0], np.linspace(0, 1, 41), color=ec.C_BLUE)
    ax[1].axvline(0.3, color=ec.C_RED, ls="--", lw=1)
    ax[1].set_xlabel("IoU lớn nhất với GT khác cùng ảnh (chỉ GT có chồng lấn)"); ax[1].set_ylabel("số GT")
    ax[1].set_title(f"A4. Chồng lấn GT: {(T['max_iou'] > 0).mean():.1%} GT có IoU>0, {(T['max_iou'] > 0.3).mean():.2%} có IoU>0.3")
    ec.savefig(fig, "A4_cooccurrence_overlap.png")

    # ---------- A5
    a5 = {}
    for lv, s in enumerate(STRIDES):
        n_, k_ = T[f"n{s}"], T[f"k{s}"]
        d = {}
        for c in list(range(NC)) + [-1]:
            m = (n_ > 0) & ((T["cls"] == c) if c >= 0 else True)
            d[CLASSES[c] if c >= 0 else "all"] = dict(
                assigned=int(m.sum()), pct_of_class_assigned=float(m.sum() / max(((T["cls"] == c) if c >= 0 else np.ones(n_gt, bool)).sum(), 1)),
                lost_all=int((m & (k_ == 0)).sum()), pct_lost_all=float((k_[m] == 0).mean()) if m.any() else 0.0,
                partial=int((m & (k_ > 0) & (k_ < n_)).sum()), pct_partial=float(((k_[m] > 0) & (k_[m] < n_[m])).mean()) if m.any() else 0.0,
                pct_cells_lost=float(1 - k_[m].sum() / max(n_[m].sum(), 1)))
        a5[f"s{s}"] = d
    nt = sum(T[f"n{s}"] for s in STRIDES); kt = sum(T[f"k{s}"] for s in STRIDES)
    a5["overall"] = {(CLASSES[c] if c >= 0 else "all"): dict(
        no_cell_assigned=int((nt[m_] == 0).sum()), lost_everywhere=int(((nt[m_] > 0) & (kt[m_] == 0)).sum()),
        pct_lost_everywhere=float(((nt[m_] > 0) & (kt[m_] == 0)).mean()), pct_any_cell_lost=float((kt[m_] < nt[m_]).mean()),
        pct_cells_lost=float(1 - kt[m_].sum() / max(nt[m_].sum(), 1)), mean_cells=float(kt[m_].mean()))
        for c in list(range(NC)) + [-1] for m_ in [((T["cls"] == c) if c >= 0 else np.ones(n_gt, bool))]}
    a5["note"] = ("Tính trên ảnh KHÔNG augmentation bằng encode_targets hiện tại (ô chứa tâm + 2 ô kề, box nhỏ ghi đè box lớn). "
                  "Khi train có zoom 0.75-1.3 nên tỉ lệ thực tế dao động quanh số này.")
    M["A5"] = a5
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for lv, s in enumerate(STRIDES):
        d = a5[f"s{s}"]
        lost = [100 * d[c]["pct_lost_all"] for c in CLASSES]; part = [100 * d[c]["pct_partial"] for c in CLASSES]
        ax[lv].bar(x - 0.2, lost, 0.38, color=ec.C_RED, label="mất hết ô ở mức này")
        ax[lv].bar(x + 0.2, part, 0.38, color=ec.C_ORANGE, label="mất một phần ô")
        ax[lv].set_xticks(x, [f"{c}\n(n={d[c]['assigned']})" for c in CLASSES], fontsize=7)
        ax[lv].set_title(f"A5. Xung đột gán target ở stride {s}"); ax[lv].legend()
    ax[0].set_ylabel("% GT được gán ở mức này")
    ec.savefig(fig, "A5_assign_conflict.png")

    # ---------- A6
    M["A6"] = raw_label_checks(data, ids)

    # ---------- A7
    st = image_stats(data, ids, labs)
    shp, cnt = np.unique(st["shape"], axis=0, return_counts=True)
    obj = st["obj"]
    a7 = dict(image_shapes={f"{int(s[1])}x{int(s[0])}": int(c) for s, c in zip(shp, cnt)},
              brightness_q=q(st["mean"]), contrast_q=q(st["std"]),
              brightness_train_vs_val=[float(st["mean"][~is_val].mean()), float(st["mean"][is_val].mean())],
              contrast_train_vs_val=[float(st["std"][~is_val].mean()), float(st["std"][is_val].mean())],
              pct_dark_lt60=float((st["mean"] < 60).mean()), pct_bright_gt190=float((st["mean"] > 190).mean()), per_class={})
    for c in range(NC):
        mi = img_c[:, c] > 0; mo = obj[:, 2] == c
        a7["per_class"][CLASSES[c]] = dict(
            img_brightness=float(st["mean"][mi].mean()), img_contrast=float(st["std"][mi].mean()),
            obj_brightness_median=float(np.nanmedian(obj[mo, 3])), obj_std_median=float(np.nanmedian(obj[mo, 4])),
            obj_vs_ring_contrast_median=float(np.nanmedian(obj[mo, 5])),
            pct_obj_low_contrast_lt10=float(np.nanmean(obj[mo, 5] < 10)))
    hv, ht = st["hash"][is_val], st["hash"][~is_val]
    D = hamming(hv, ht)
    nn, nn_j = D.min(1), D.argmin(1)
    rng = np.random.default_rng(0)
    samp = rng.choice(len(ht), 600, replace=False)
    Dt = hamming(ht[samp], ht); Dt[np.arange(600), samp] = 999
    nn_t = Dt.min(1)
    vi, ti = np.asarray(ids)[is_val], np.asarray(ids)[~is_val]
    lab_by = dict(zip(ids, labs))
    order = np.argsort(nn)
    same_lab = [bool(len(lab_by[vi[o]]) == len(lab_by[ti[nn_j[o]]]) and len(lab_by[vi[o]]) and
                     np.allclose(np.sort(lab_by[vi[o]], 0), np.sort(lab_by[ti[nn_j[o]]], 0), atol=2)) for o in order[:50]]
    a7["leak"] = dict(method="dHash 16x16 (256 bit), khoảng cách Hamming tới ảnh train gần nhất",
                      val_exact_dup=int((nn == 0).sum()), val_nn_le10=int((nn <= 10).sum()), val_nn_le26=int((nn <= 26).sum()),
                      val_nn_dist_q=q(nn), train_nn_dist_q_sample600=q(nn_t),
                      train_exact_dup_sample600=int((nn_t == 0).sum()), train_nn_le10_sample600=int((nn_t <= 10).sum()),
                      closest_pairs=[dict(val=str(vi[o]), train=str(ti[nn_j[o]]), dist=int(nn[o])) for o in order[:12]],
                      same_labels_in_top50=int(sum(same_lab)))
    M["A7"] = a7

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for a, col, ttl in ((ax[0], 3, "độ sáng trung bình trong box"), (ax[1], 5, "|sáng trong box − vành 6px quanh box|")):
        bp = a.boxplot([obj[(obj[:, 2] == c) & ~np.isnan(obj[:, col]), col] for c in range(NC)], tick_labels=CLASSES,
                       showfliers=False, patch_artist=True, medianprops=dict(color=ec.INK))
        for pch, colr in zip(bp["boxes"], ec.CLS_COLORS):
            pch.set_facecolor(colr); pch.set_edgecolor(ec.INK2)
        a.set_ylabel("mức xám (0–255)"); a.set_title("A7. " + ttl)
    ax[2].hist(nn, np.arange(0, 130, 4), color=ec.C_BLUE, alpha=0.9, label="val → train gần nhất")
    ax[2].hist(nn_t, np.arange(0, 130, 4), histtype="step", color=ec.C_ORANGE, lw=2, label="train → train gần nhất (600 mẫu)")
    ax[2].set_xlabel("khoảng cách Hamming dHash (0–256)"); ax[2].set_ylabel("số ảnh"); ax[2].set_title("A7. Rò rỉ val: ảnh gần trùng"); ax[2].legend()
    ec.savefig(fig, "A7_brightness_leak.png")

    fig, ax = plt.subplots(2, 8, figsize=(16, 3.6))
    for j, o in enumerate(order[:8]):
        for r, (iid, tag) in enumerate(((vi[o], "val"), (ti[nn_j[o]], "train"))):
            ax[r, j].imshow(read_image(ec.img_path(data, iid))); ax[r, j].axis("off")
            ax[r, j].set_title(f"{tag} {iid}" + (f"  d={nn[o]}" if r == 0 else ""), fontsize=8)
    fig.suptitle("A7. 8 cặp val–train gần nhau nhất theo dHash")
    ec.savefig(fig, "A7_nearest_pairs.png")

    ms, tc = M["A2"]["per_class"]["mouse"], M["A2"]["per_class"]["toy_car"]
    ec.say("Phần A", [
        f"{n_img} ảnh, {n_gt} vật, {n_per.mean():.2f} vật/ảnh, ảnh rỗng {int((n_per == 0).sum())}; instance/lớp: " + ", ".join(f"{CLASSES[c]} {inst_c[c]}" for c in range(NC)),
        f"Cạnh ngắn ở {DET_IN}px <{S_SMALL}px: {M['A2']['all']['pct_short_lt_s8']:.1%}, <{S_MID}px: {M['A2']['all']['pct_short_lt_s16']:.1%}; "
        f"mouse <{S_MID}px {ms['pct_short_lt_s16']:.1%} (median {ms['short_in_q'][2]}), toy_car {tc['pct_short_lt_s16']:.1%} (median {tc['short_in_q'][2]}).",
        f"Vùng T/G/P: " + "/".join(f"{v:.1%}" for v in M["A3"]["zone_ratio_all"]) + f"; tâm cách ranh giới <8px: {M['A3']['pct_center_within_8px_of_boundary']:.1%}.",
        f"Cặp GT IoU>0.3: {M['A4']['pct_pairs_iou_gt03']:.2%} số cặp; GT mất hết ô target: {a5['overall']['all']['pct_lost_everywhere']:.2%} "
        f"(mouse {a5['overall']['mouse']['pct_lost_everywhere']:.2%}, toy_car {a5['overall']['toy_car']['pct_lost_everywhere']:.2%}), có ô bị ghi đè: {a5['overall']['all']['pct_any_cell_lost']:.1%}.",
        f"Nhãn lỗi: " + ", ".join(f"{k}={v}" for k, v in M["A6"].items() if k != "examples") + f"; val trùng train (dHash=0): {a7['leak']['val_exact_dup']}, ≤10 bit: {a7['leak']['val_nn_le10']}.",
    ])
    return M
