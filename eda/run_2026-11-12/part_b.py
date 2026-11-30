"""Phần B: phân tích lỗi detection trên val (INT8 là chính). Dự đoán lấy từ bộ ngưỡng KAGGLE của det/post.py."""
import cv2
import numpy as np

import ec
from ec import CLASSES, NC, DET_IN, STRIDES, KAGGLE, plt, box_iou, compute_ap, map50, decode, read_image, zone_of, short_side_in
import part_a

TP, CLS, LOC, BOTH, DUPE, BKG = range(6)
TYPES = ["TP", "Cls", "Loc", "Both", "Dupe", "Bkg"]
T_B, OP = 0.1, 0.25                      # ngưỡng IoU nền kiểu TIDE; điểm vận hành để đếm lỗi / ma trận nhầm lẫn


def match(preds, gts, thr=0.5):
    """Ghép dự đoán với GT giống hệt det.metrics.map50 (tham lam theo score, cùng lớp, GT IoU lớn nhất chưa dùng),
    nhưng giữ lại chi tiết từng dự đoán / từng GT. Được kiểm chứng lại với map50 ở ap_from()."""
    R = {k: [] for k in ("img", "k", "score", "cls", "tp", "mg", "is_", "gs", "io", "go", "type", "miou")}
    G = {k: [] for k in ("img", "k", "cls", "m_score", "m_iou", "best_same", "best_any")}
    for n, (p, g) in enumerate(zip(preds, gts)):
        iou = box_iou(p[:, :4], g[:, 1:5]) if len(p) and len(g) else np.zeros((len(p), len(g)))
        pc, gc = p[:, 5].astype(int), g[:, 0].astype(int)
        same = pc[:, None] == gc[None, :]
        used = np.zeros(len(g), bool)
        m_score, m_iou = np.full(len(g), -1.0), np.zeros(len(g))
        for k in np.argsort(-p[:, 4], kind="stable"):
            cand = np.where((iou[k] >= thr) & same[k] & ~used)[0] if len(g) else np.zeros(0, int)
            tp, mg = False, -1
            if cand.size:
                mg = int(cand[np.argmax(iou[k, cand])]); used[mg] = True; tp = True
                m_score[mg], m_iou[mg] = p[k, 4], iou[k, mg]
            i_s = np.where(same[k], iou[k], -1) if len(g) else np.asarray([-1.0])
            i_o = np.where(~same[k], iou[k], -1) if len(g) else np.asarray([-1.0])
            is_, gs, io, go = float(i_s.max()), int(i_s.argmax()), float(i_o.max()), int(i_o.argmax())
            if tp: t = TP
            elif is_ >= thr: t = DUPE
            elif io >= thr: t = CLS
            elif is_ >= T_B: t = LOC
            elif io >= T_B: t = BOTH
            else: t = BKG
            for key, v in zip(R, (n, k, p[k, 4], pc[k], tp, mg, is_, gs, io, go, t, iou[k, mg] if tp else 0.0)):
                R[key].append(v)
        for k in range(len(g)):
            bs = iou[same[:, k], k].max() if len(p) and same[:, k].any() else 0.0
            ba = iou[:, k].max() if len(p) else 0.0
            for key, v in zip(G, (n, k, gc[k], m_score[k], m_iou[k], bs, ba)):
                G[key].append(v)
    return {k: np.asarray(v) for k, v in R.items()}, {k: np.asarray(v) for k, v in G.items()}


def ap_from(R, G, c, gmask=None, fpmask=None):
    """AP lớp c từ bản ghi. gmask: chỉ tính GT trong nhóm (TP khớp GT ngoài nhóm bị bỏ qua); fpmask: FP nào thuộc nhóm."""
    m = R["cls"] == c
    gsel = (G["cls"] == c) & (gmask if gmask is not None else True)
    n_gt = int(gsel.sum())
    if n_gt == 0:
        return np.nan, None
    keep = np.ones(m.sum(), bool)
    tp = R["tp"][m].astype(bool)
    if gmask is not None:
        goff = G["_off"][R["img"][m]] + R["mg"][m]
        in_g = np.where(tp, gmask[np.where(tp, goff, 0)], False)
        keep = np.where(tp, in_g, fpmask[m] if fpmask is not None else True)
    sc, tp = R["score"][m][keep], tp[keep]
    o = np.argsort(-sc, kind="stable")
    tpc, fpc = np.cumsum(tp[o]), np.cumsum(~tp[o])
    rec, prec = tpc / n_gt, tpc / np.maximum(tpc + fpc, 1)
    return compute_ap(rec, prec), (rec, prec, sc[o])


def add_offsets(G, n_img):
    cnt = np.bincount(G["img"], minlength=n_img)
    G["_off"] = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return G


def tide(preds, gts, R, G, base_map, base_ap):
    """Ước lượng mAP tăng thêm nếu sửa hết từng loại lỗi (oracle), đánh giá lại bằng chính map50 của pipeline."""
    idx = {}
    for j in range(len(R["img"])):
        idx.setdefault(int(R["img"][j]), []).append(j)

    def rebuild(mode):
        newp, newg, touched = [], [g.copy() for g in gts], []
        for n, p in enumerate(preds):
            q, keep, tch = p.copy(), np.ones(len(p), bool), np.zeros(len(p), bool)
            for j in idx.get(n, []):
                k, t = int(R["k"][j]), int(R["type"][j])
                if mode == "Cls" and t == CLS:
                    q[k, 5] = gts[n][R["go"][j], 0]; tch[k] = True
                elif mode == "Loc" and t == LOC:
                    q[k, :4] = gts[n][R["gs"][j], 1:5]; tch[k] = True
                elif mode in ("Both", "Dupe", "Bkg") and TYPES[t] == mode:
                    keep[k] = False
                elif mode == "AllFP" and t != TP:
                    keep[k] = False
            newp.append(q[keep]); touched.append(tch[keep])
        if mode in ("Cls", "Loc"):                 # dự đoán đã sửa mà vẫn không thành TP (trùng) thì bỏ, như TIDE
            R2, _ = match(newp, newg)
            for n in range(len(newp)):
                sel = R2["img"] == n
                bad = np.zeros(len(newp[n]), bool)
                bad[R2["k"][sel]] = ~R2["tp"][sel].astype(bool)
                newp[n] = newp[n][~(bad & touched[n])]
        if mode in ("Miss", "AllFN"):
            unm = G["m_score"] < 0
            if mode == "Miss":
                cov = np.zeros(len(unm), bool)
                e = R["type"] == CLS; cov[G["_off"][R["img"][e]] + R["go"][e]] = True
                e = R["type"] == LOC; cov[G["_off"][R["img"][e]] + R["gs"][e]] = True
                unm &= ~cov
            for n in range(len(gts)):
                s = G["img"] == n
                newg[n] = gts[n][~unm[s]]
        return newp, newg

    out = {}
    for mode in ("Cls", "Loc", "Both", "Dupe", "Bkg", "Miss", "AllFP", "AllFN"):
        p2, g2 = rebuild(mode)
        m, aps = map50(p2, g2)
        out[mode] = dict(d_map=m - base_map, d_ap={CLASSES[c]: aps[c] - base_ap[c] for c in range(NC)})
    return out


def draw(img, gts, preds, focus_gt=None, focus_pred=None, s=3, min_score=0.15):
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for k, g in enumerate(gts):
        th = 3 if focus_gt == k else 1
        cv2.rectangle(im, (int(g[1] * s), int(g[2] * s)), (int(g[3] * s), int(g[4] * s)), (0, 200, 0), th)
        cv2.putText(im, CLASSES[int(g[0])][:3], (int(g[1] * s), int(g[4] * s) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 0), 1, cv2.LINE_AA)
    for k, p in enumerate(preds):
        if p[4] < min_score and focus_pred != k:
            continue
        th = 3 if focus_pred == k else 1
        cv2.rectangle(im, (int(p[0] * s), int(p[1] * s)), (int(p[2] * s), int(p[3] * s)), (235, 30, 30), th)
        cv2.putText(im, f"{CLASSES[int(p[5])][:3]} {p[4]:.2f}", (int(p[0] * s), max(int(p[1] * s) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 30, 30), 1, cv2.LINE_AA)
    return im


def crop_around(im, box, s=3, half=150):
    cx, cy = int((box[0] + box[2]) / 2 * s), int((box[1] + box[3]) / 2 * s)
    H, W = im.shape[:2]
    x0 = int(np.clip(cx - half, 0, W - 2 * half)); y0 = int(np.clip(cy - half, 0, H - 2 * half))
    return im[y0:y0 + 2 * half, x0:x0 + 2 * half]


def run(data, S):
    val_ids, gts = S["val_ids"], S["gts"]
    P = S["preds"]
    n_img = len(val_ids)
    M = {}
    RG = {}
    for k in ("int8", "float"):
        R, G = match(P[k], gts)
        RG[k] = (R, add_offsets(G, n_img))
    R, G = RG["int8"]
    base_map, base_ap = map50(P["int8"], gts)
    mine = [ap_from(R, G, c)[0] for c in range(NC)]
    assert np.allclose(mine, base_ap, atol=1e-6), "Bộ ghép của EDA không khớp det.metrics.map50"

    # GT thuộc tính (cùng thứ tự với G: theo ảnh rồi theo dòng nhãn)
    T, _ = part_a.gt_table(data, val_ids)
    assert np.array_equal(T["img"], G["img"]) and np.array_equal(T["cls"], G["cls"])
    n_gt_c = np.bincount(G["cls"], minlength=NC)

    # ---------- B1: AP, PR, float vs INT8
    b1 = {"per_class": {}}
    fig, ax = plt.subplots(2, 4, figsize=(14, 6))
    for c in range(NC):
        a = ax.ravel()[c]
        row = {"n_gt": int(n_gt_c[c])}
        for k, col in (("float", ec.C_BLUE), ("int8", ec.C_ORANGE)):
            apv, (rec, prec, sc) = ap_from(*RG[k], c)
            row[f"ap_{k}"] = apv
            for thr in (0.25, 0.35, 0.5):
                j = np.searchsorted(-sc, -thr)
                row[f"{k}_P@{thr}"] = float(prec[j - 1]) if j else 1.0
                row[f"{k}_R@{thr}"] = float(rec[j - 1]) if j else 0.0
            row[f"{k}_max_recall"] = float(rec[-1])
            a.plot(rec, prec, color=col, lw=2, label=f"{k} AP={apv:.3f}")
        a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_title(CLASSES[c]); a.set_xlabel("recall"); a.set_ylabel("precision"); a.legend(loc="lower left")
        b1["per_class"][CLASSES[c]] = row
    a = ax.ravel()[7]
    w = 0.38
    a.bar(np.arange(NC) - w / 2, [b1["per_class"][c]["ap_float"] for c in CLASSES], w, color=ec.C_BLUE, label="float")
    a.bar(np.arange(NC) + w / 2, [b1["per_class"][c]["ap_int8"] for c in CLASSES], w, color=ec.C_ORANGE, label="INT8")
    a.set_ylim(0.75, 1); a.set_xticks(range(NC), [c[:5] for c in CLASSES]); a.set_ylabel("AP50"); a.set_title("AP50 mỗi lớp"); a.legend()
    fig.suptitle("B1. Đường PR mỗi lớp trên val (IoU 0.5), float và INT8")
    ec.savefig(fig, "B1_pr_curves.png")

    rows = []
    for n in range(n_img):
        d = {}
        for k in ("float", "int8"):
            Rk = RG[k][0]
            s = (Rk["img"] == n) & (Rk["score"] >= OP)
            d[k] = (int(Rk["tp"][s].sum()), int((~Rk["tp"][s].astype(bool)).sum()))
        gf, gq = RG["float"][1], RG["int8"][1]
        s = gf["img"] == n
        both = (gf["m_score"][s] >= 0) & (gq["m_score"][s] >= 0)
        ds = float(np.abs(gf["m_score"][s][both] - gq["m_score"][s][both]).mean()) if both.any() else 0.0
        rows.append(dict(id=val_ids[n], n_gt=int(s.sum()), tp_float=d["float"][0], tp_int8=d["int8"][0], fp_float=d["float"][1],
                         fp_int8=d["int8"][1], mean_abs_score_diff=ds,
                         diff=abs(d["float"][0] - d["int8"][0]) + abs(d["float"][1] - d["int8"][1])))
    rows.sort(key=lambda r: (-r["diff"], -r["mean_abs_score_diff"]))
    raw = S["raw"]
    b1["float_vs_int8"] = dict(
        op_score=OP, images_with_any_diff=int(sum(r["diff"] > 0 for r in rows)),
        total_tp=[sum(r["tp_float"] for r in rows), sum(r["tp_int8"] for r in rows)],
        total_fp=[sum(r["fp_float"] for r in rows), sum(r["fp_int8"] for r in rows)],
        mean_abs_score_diff_matched=float(np.mean([r["mean_abs_score_diff"] for r in rows])),
        mean_abs_logit_diff=[float(np.abs(raw["float"][i] - raw["int8"][i]).mean()) for i in range(2)],
        top15=rows[:15])
    M["B1"] = b1

    # ---------- B2: TIDE
    td = tide(P["int8"], gts, R, G, base_map, base_ap)
    cnt = {}
    for c in range(NC):
        m = (R["cls"] == c) & (R["score"] >= OP)
        g = G["cls"] == c
        fn = g & (G["m_score"] < OP)
        cnt[CLASSES[c]] = dict(n_gt=int(g.sum()), **{TYPES[t]: int((R["type"][m] == t).sum()) for t in range(6)},
                               FN=int(fn.sum()), FN_no_box_at_all=int((g & (G["m_score"] < 0)).sum()),
                               FN_low_score=int((g & (G["m_score"] >= 0) & (G["m_score"] < OP)).sum()))
    M["B2"] = dict(note=f"Phân loại FP: Dupe (IoU cùng lớp ≥0.5, GT đã dùng) > Cls (IoU lớp khác ≥0.5) > Loc ({T_B}≤IoU cùng lớp<0.5) > "
                        f"Both ({T_B}≤IoU lớp khác<0.5) > Bkg. dAP = mAP sau khi sửa hết loại lỗi đó (oracle) − mAP gốc, tính bằng map50.",
                   base_map=base_map, oracle=td, counts_at_op=cnt, op_score=OP)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    modes = ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"]
    mcol = [ec.CLS_COLORS[6], ec.C_BLUE, ec.CLS_COLORS[2], ec.CLS_COLORS[3], ec.C_GRAY, ec.C_RED]
    ax[0].bar(modes + ["| mọi FP", "mọi FN"], [100 * td[m]["d_map"] for m in modes + ["AllFP", "AllFN"]], color=mcol + [ec.INK2, ec.INK2])
    for j, m in enumerate(modes + ["AllFP", "AllFN"]):
        ax[0].text(j, 100 * td[m]["d_map"] + 0.05, f"+{100 * td[m]['d_map']:.2f}", ha="center", fontsize=8)
    ax[0].set_ylabel("điểm mAP50 tăng thêm nếu sửa hết"); ax[0].set_title("B2. Phân rã lỗi kiểu TIDE (INT8, toàn bộ lớp)")
    bw = 0.13
    for j, m in enumerate(modes):
        ax[1].bar(np.arange(NC) + (j - 2.5) * bw, [100 * td[m]["d_ap"][c] for c in CLASSES], bw, color=mcol[j], label=m)
    ax[1].set_xticks(range(NC), CLASSES); ax[1].set_ylabel("điểm AP50 tăng thêm"); ax[1].set_title("B2. Theo từng lớp"); ax[1].legend(ncol=6, fontsize=7)
    ec.savefig(fig, "B2_tide.png")

    # ---------- B3: ma trận nhầm lẫn (hàng = GT, cột = dự đoán), ghép không phân biệt lớp
    cm = np.zeros((NC + 1, NC + 1), int)
    for n in range(n_img):
        p = P["int8"][n]; p = p[p[:, 4] >= OP]; g = gts[n]
        iou = box_iou(p[:, :4], g[:, 1:5]) if len(p) and len(g) else np.zeros((len(p), len(g)))
        # ưu tiên cặp cùng lớp (như cách chấm mAP), rồi mới tới cặp khác lớp theo IoU giảm dần
        pairs = [(-(int(p[i, 5]) == int(g[j, 0])), -iou[i, j], i, j) for i in range(len(p)) for j in range(len(g)) if iou[i, j] >= 0.5]
        up, ug = set(), set()
        for _, _, i, j in sorted(pairs):
            if i in up or j in ug:
                continue
            up.add(i); ug.add(j); cm[int(g[j, 0]), int(p[i, 5])] += 1
        for j in range(len(g)):
            if j not in ug: cm[int(g[j, 0]), NC] += 1
        for i in range(len(p)):
            if i not in up: cm[NC, int(p[i, 5])] += 1
    names = CLASSES + ["background"]
    M["B3"] = dict(op_score=OP, rows="GT", cols="dự đoán", labels=names, matrix=cm.tolist(),
                   mouse_as={names[j]: int(cm[4, j]) for j in range(NC + 1)}, toy_car_as={names[j]: int(cm[6, j]) for j in range(NC + 1)},
                   pred_mouse_from={names[j]: int(cm[j, 4]) for j in range(NC + 1)}, pred_toy_car_from={names[j]: int(cm[j, 6]) for j in range(NC + 1)})
    fig, ax = plt.subplots(figsize=(7.2, 6))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(NC + 1):
        for j in range(NC + 1):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.5 else ec.INK)
    ax.set_xticks(range(NC + 1), names, rotation=30); ax.set_yticks(range(NC + 1), names)
    ax.set_xlabel("dự đoán"); ax.set_ylabel("GT"); ax.set_title(f"B3. Ma trận nhầm lẫn INT8 (score ≥ {OP}, IoU ≥ 0.5; màu = tỉ lệ theo hàng)")
    ec.savefig(fig, "B3_confusion.png")

    # ---------- B4: theo nhóm

    pbox = np.zeros((len(R["img"]), 4), np.float32)
    for j in range(len(R["img"])):
        pbox[j] = P["int8"][R["img"][j]][R["k"][j], :4]
    p_short = short_side_in(pbox); p_zone = zone_of((pbox[:, 0] + pbox[:, 2]) / 2)
    n_per_img = np.asarray([len(g) for g in gts])
    s8, s16 = STRIDES
    groups = {
        "size_short_side": ([f"<{s8}", f"{s8}-{s16}", f"{s16}-{2 * s16}", f">={2 * s16}"],
                            np.digitize(T["short"], [s8, s16, 2 * s16]), np.digitize(p_short, [s8, s16, 2 * s16])),
        "objects_in_image": (["1-4", "5-6", "7-8", ">=9"], np.digitize(T["n_img"], [5, 7, 9]), np.digitize(n_per_img[R["img"]], [5, 7, 9])),
        "zone": (ec.ZONES, T["zone"], p_zone),
        "overlap_max_iou": (["0", "0-0.1", "0.1-0.3", ">0.3"], np.digitize(T["max_iou"], [1e-9, 0.1, 0.3]), None),
        "touch_edge": (["không", "chạm mép"], T["edge"].astype(int), None),
        "target_conflict": (["không", "có ô bị ghi đè"], (sum(T[f"k{s}"] for s in STRIDES) < sum(T[f"n{s}"] for s in STRIDES)).astype(int), None),
    }
    b4 = {}
    for gname, (labels, gbin, pbin) in groups.items():
        rows = []
        for b, lab in enumerate(labels):
            gm = gbin == b
            row = dict(group=lab, n_gt=int(gm.sum()))
            if gm.sum():
                row["recall_ceiling"] = float((G["m_score"][gm] >= 0).mean())
                row[f"recall@{OP}"] = float((G["m_score"][gm] >= OP).mean())
                row["mean_tp_iou"] = float(G["m_iou"][gm & (G["m_score"] >= OP)].mean()) if (gm & (G["m_score"] >= OP)).any() else None
                if pbin is not None:
                    aps = [ap_from(R, G, c, gm, pbin == b)[0] for c in range(NC) if (gm & (G["cls"] == c)).sum() >= 10]
                    row["mAP50_group"] = float(np.mean(aps)) if aps else None
                for c in (4, 6):
                    mc = gm & (G["cls"] == c)
                    row[f"{CLASSES[c]}_n"] = int(mc.sum())
                    row[f"{CLASSES[c]}_recall@{OP}"] = float((G["m_score"][mc] >= OP).mean()) if mc.any() else None
            rows.append(row)
        b4[gname] = rows
    # lớp × kích thước: lớp thấp là do kích thước hay do bản thân lớp?
    sb = groups["size_short_side"]
    cs = {}
    for c in range(NC):
        cs[CLASSES[c]] = []
        for b, lab in enumerate(sb[0]):
            gm = (sb[1] == b) & (G["cls"] == c)
            apv = ap_from(R, G, c, sb[1] == b, sb[2] == b)[0] if gm.sum() >= 10 else None
            cs[CLASSES[c]].append(dict(size=lab, n=int(gm.sum()), recall=float((G["m_score"][gm] >= OP).mean()) if gm.any() else None,
                                       ap=apv, mean_tp_iou=float(G["m_iou"][gm & (G["m_score"] >= OP)].mean()) if (gm & (G["m_score"] >= OP)).any() else None))
    b4["class_x_size"] = cs
    # kích thước × chồng lấn: hai yếu tố có độc lập không?
    hit = G["m_score"] >= OP
    b4["size_x_overlap"] = [dict(size=lab, **{name: dict(n=int(m.sum()), recall=float(hit[m].mean()) if m.any() else None)
                                              for name, m in (("isolated", (sb[1] == b) & (T["max_iou"] == 0)),
                                                              ("touching_iou_0_0.1", (sb[1] == b) & (T["max_iou"] > 0) & (T["max_iou"] <= 0.1)),
                                                              ("overlap_iou_gt0.1", (sb[1] == b) & (T["max_iou"] > 0.1)))})
                            for b, lab in enumerate(sb[0])]
    # ngoại suy: nếu recall chỉ phụ thuộc số pixel cạnh ngắn thì phóng input lên sẽ được bao nhiêu?
    edges = np.asarray([6, 8, 10, 12, 14, 16, 20, 24, 32, 48])
    fb = np.digitize(T["short"], edges)
    r_bin = np.asarray([hit[fb == b].mean() if (fb == b).sum() >= 15 else np.nan for b in range(len(edges) + 1)])
    r_bin = np.where(np.isnan(r_bin), np.nanmax(r_bin), r_bin)
    ext = {"note": f"recall(score≥{OP}) theo bin cạnh ngắn {edges.tolist()} px đo ở {DET_IN}px, áp cho cạnh ngắn × hệ số. "
                   "Giả định mạnh: mô hình train lại ở input lớn hơn giữ nguyên quan hệ recall–pixel. Chỉ dùng để xếp ưu tiên.",
           "recall_by_fine_bin": [dict(lo=float(([0] + edges.tolist())[b]), n=int((fb == b).sum()), recall=float(r_bin[b])) for b in range(len(edges) + 1)]}
    for imgsz in (DET_IN, 192, 224):
        k = imgsz / DET_IN
        e = r_bin[np.digitize(T["short"] * k, edges)]
        ext[str(imgsz)] = dict(all=float(e.mean()), **{CLASSES[c]: float(e[G["cls"] == c].mean()) for c in range(NC)},
                               pct_short_lt8=float((T["short"] * k < 8).mean()), pct_short_lt16=float((T["short"] * k < 16).mean()))
    b4["extrapolate_input_size"] = ext
    M["B4"] = b4
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    xs = np.arange(len(sb[0]))
    for c in range(NC):
        ax[0].plot(xs, [r["recall"] if r["n"] >= 10 else np.nan for r in cs[CLASSES[c]]], "-o", color=ec.CLS_COLORS[c], lw=2, ms=5, label=CLASSES[c])
        ax[1].plot(xs, [r["ap"] if r["ap"] is not None else np.nan for r in cs[CLASSES[c]]], "-o", color=ec.CLS_COLORS[c], lw=2, ms=5, label=CLASSES[c])
    for a, t in ((ax[0], f"recall (score ≥ {OP})"), (ax[1], "AP50 trong nhóm kích thước")):
        a.set_xticks(xs, [f"{l}px" for l in sb[0]]); a.set_xlabel(f"cạnh ngắn GT ở {DET_IN}px"); a.set_ylabel(t); a.set_title("B4. " + t + " theo lớp × kích thước"); a.legend(ncol=2, fontsize=7)
    cntm = np.asarray([[r["n"] for r in cs[c]] for c in CLASSES])
    bot = np.zeros(NC)
    shades = ["#0d366b", "#256abf", "#6da7ec", "#cde2fb"]
    for b, lab in enumerate(sb[0]):
        ax[2].bar(range(NC), cntm[:, b], bottom=bot, color=shades[b], label=f"{lab}px", edgecolor="#fcfcfb", linewidth=1); bot += cntm[:, b]
    ax[2].set_xticks(range(NC), CLASSES); ax[2].set_ylabel("số GT (val)"); ax[2].set_title("B4. Cơ cấu kích thước theo lớp"); ax[2].set_ylim(0, 780); ax[2].legend(title="cạnh ngắn", ncol=4, loc="upper center", fontsize=7)
    ec.savefig(fig, "B4_class_x_size.png")

    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
    for a, gname, ttl in zip(ax, ["objects_in_image", "overlap_max_iou", "zone", "touch_edge", "target_conflict"],
                             ["số vật trong ảnh", "IoU lớn nhất với GT khác", "vùng theo tâm", "chạm mép ảnh", "xung đột gán target"]):
        rows = b4[gname]
        xs = np.arange(len(rows))
        a.bar(xs - 0.2, [r.get("recall_ceiling", 0) for r in rows], 0.38, color=ec.C_GRAY, label="trần recall (score ≥ 0.001)")
        a.bar(xs + 0.2, [r.get(f"recall@{OP}", 0) for r in rows], 0.38, color=ec.C_BLUE, label=f"recall (score ≥ {OP})")
        a.set_xticks(xs, [f"{r['group']}\n(n={r['n_gt']})" for r in rows], fontsize=7); a.set_ylim(0.5, 1.0); a.set_title("B4. " + ttl)
    ax[0].set_ylabel("recall"); ax[0].legend(fontsize=7, loc="lower left")
    ec.savefig(fig, "B4_recall_groups.png")

    # ---------- B5: score TP/FP, IoU của TP, AP theo ngưỡng IoU
    b5 = {}
    ap_iou = {t: map50(P["int8"], gts, iou_thr=t) for t in (0.3, 0.5, 0.75)}
    fig, ax = plt.subplots(2, NC, figsize=(16, 5))
    for c in range(NC):
        m = R["cls"] == c
        tp = R["tp"][m].astype(bool); sc = R["score"][m]; mi = R["miou"][m][tp & (sc >= OP)]
        b5[CLASSES[c]] = dict(
            tp_score_median=float(np.median(sc[tp])), tp_pct_score_lt025=float((sc[tp] < OP).mean()), tp_pct_score_lt035=float((sc[tp] < 0.35).mean()),
            fp_count_ge025=int((~tp & (sc >= OP)).sum()), fp_count_ge05=int((~tp & (sc >= 0.5)).sum()),
            tp_iou_mean=float(mi.mean()), tp_iou_median=float(np.median(mi)), tp_pct_iou_lt06=float((mi < 0.6).mean()), tp_pct_iou_ge075=float((mi >= 0.75).mean()),
            ap30=ap_iou[0.3][1][c], ap50=ap_iou[0.5][1][c], ap75=ap_iou[0.75][1][c])
        bins = np.linspace(0, 1, 26)
        ax[0, c].hist(sc[tp], bins, color=ec.C_BLUE, alpha=0.9, label="TP")
        ax[0, c].hist(sc[~tp & (sc >= 0.05)], bins, histtype="step", color=ec.C_RED, lw=1.8, label="FP (score ≥ 0.05)")
        ax[0, c].set_title(CLASSES[c]); ax[0, c].set_xlabel("score"); ax[0, c].set_yscale("log")
        ax[1, c].hist(mi, np.linspace(0.5, 1, 21), color=ec.C_BLUE); ax[1, c].set_xlabel(f"IoU của TP (mean {mi.mean():.2f})")
    ax[0, 0].set_ylabel("số dự đoán (log)"); ax[1, 0].set_ylabel("số TP"); ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"B5. Phân bố score của TP/FP và IoU của TP (score ≥ {OP}) theo lớp, INT8")
    ec.savefig(fig, "B5_score_iou.png")
    b5["map_at_iou"] = {str(t): v[0] for t, v in ap_iou.items()}
    M["B5"] = b5

    # ---------- B6: trần recall
    raw8 = S["raw"]["int8"]
    best_raw = []
    for n in range(n_img):
        allb = decode([raw8[0][n], raw8[1][n]], conf=-1.0, iou=1.0, max_det=10 ** 7, pre_nms=10 ** 7, multi_label=True)
        ub = np.unique(allb[:, :4], axis=0)
        best_raw += list(box_iou(ub, gts[n][:, 1:5]).max(0)) if len(gts[n]) else []
    best_raw = np.asarray(best_raw)
    b6 = {}
    for c in list(range(NC)) + [-1]:
        m = (G["cls"] == c) if c >= 0 else np.ones(len(G["cls"]), bool)
        b6[CLASSES[c] if c >= 0 else "all"] = dict(
            n_gt=int(m.sum()), unmatched_same_class=int((G["m_score"][m] < 0).sum()), pct_unmatched_same_class=float((G["m_score"][m] < 0).mean()),
            pct_no_same_class_box_iou50=float((G["best_same"][m] < 0.5).mean()), pct_no_any_class_box_iou50=float((G["best_any"][m] < 0.5).mean()),
            pct_no_raw_cell_box_iou50=float((best_raw[m] < 0.5).mean()))
    b6["note"] = ("unmatched_same_class: GT không được ghép ở score ≥ 0.001 (đúng cách chấm mAP). no_any_class: không có box nào IoU≥0.5 dù khác lớp. "
                  "no_raw_cell: ngay cả box thô của mọi ô lưới (bỏ qua score, không NMS) cũng không đạt IoU 0.5 -> lỗi hồi quy box.")
    M["B6"] = b6

    # ---------- B8: trần của việc tinh chỉnh hậu xử lý cho mAP (chỉ báo cáo, không sửa post.py)
    b8 = []
    for ml in (True, False):
        for iou in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            m_, aps_ = map50([decode([raw8[0][n], raw8[1][n]], **{**KAGGLE, "iou": iou, "multi_label": ml}) for n in range(n_img)], gts)
            b8.append(dict(iou=iou, multi_label=ml, map50=m_, d_vs_current=m_ - base_map, ap={c: a for c, a in zip(CLASSES, aps_)}))
    M["B8"] = dict(note="các tham số khác giữ như KAGGLE; chọn trên chính val nên mức tăng là lạc quan", current=dict(KAGGLE), grid=b8,
                   best=max(b8, key=lambda r: r["map50"]))

    # ---------- B7: lưới FN / FP tệ nhất của mouse và toy_car
    figs = []
    for c in (4, 6):
        gi = np.where(G["cls"] == c)[0]
        gi = gi[np.lexsort((-T["short"][gi], G["m_score"][gi]))][:20]
        fig, ax = plt.subplots(4, 5, figsize=(17, 13.6))
        for a, j in zip(ax.ravel(), gi):
            n, k = int(G["img"][j]), int(G["k"][j])
            im = draw(read_image(ec.img_path(data, val_ids[n])), gts[n], P["int8"][n], focus_gt=k)
            a.imshow(crop_around(im, gts[n][k, 1:5])); a.axis("off")
            sc = G["m_score"][j]
            a.set_title(f"{val_ids[n]}: " + ("không có box khớp" if sc < 0 else f"score khớp {sc:.2f}") +
                        f"\ncạnh ngắn {T['short'][j]:.0f}px, IoU với GT khác {T['max_iou'][j]:.2f}", fontsize=8)
        fig.suptitle(f"B7. 20 FN tệ nhất của {CLASSES[c]} (GT xanh lá, GT đang xét nét đậm; dự đoán đỏ kèm score, chỉ vẽ score ≥ 0.15)")
        figs.append(ec.savefig(fig, f"B7_fn_{CLASSES[c]}.png"))
        pj = np.where((R["cls"] == c) & ~R["tp"].astype(bool))[0]
        pj = pj[np.argsort(-R["score"][pj])][:20]
        fig, ax = plt.subplots(4, 5, figsize=(17, 13.6))
        for a, j in zip(ax.ravel(), pj):
            n, k = int(R["img"][j]), int(R["k"][j])
            im = draw(read_image(ec.img_path(data, val_ids[n])), gts[n], P["int8"][n], focus_pred=k)
            a.imshow(crop_around(im, P["int8"][n][k, :4])); a.axis("off")
            a.set_title(f"{val_ids[n]}: score {R['score'][j]:.2f}, loại {TYPES[R['type'][j]]}\nIoU cùng lớp {max(R['is_'][j], 0):.2f} / lớp khác {max(R['io'][j], 0):.2f}", fontsize=8)
        fig.suptitle(f"B7. 20 FP score cao nhất của {CLASSES[c]} (dự đoán đang xét nét đậm màu đỏ; GT xanh lá)")
        figs.append(ec.savefig(fig, f"B7_fp_{CLASSES[c]}.png"))
    top_fp = {}
    for c in (4, 6):
        pj = np.where((R["cls"] == c) & ~R["tp"].astype(bool) & (R["score"] >= OP))[0]
        top_fp[CLASSES[c]] = {TYPES[t]: int((R["type"][pj] == t).sum()) for t in range(1, 6)}
        # FP loại Cls: nằm trên GT của lớp nào
        e = pj[R["type"][pj] == CLS]
        oc = [int(gts[R["img"][j]][R["go"][j], 0]) for j in e]
        top_fp[CLASSES[c]]["Cls_on_gt_of"] = {CLASSES[k]: int(v) for k, v in enumerate(np.bincount(oc, minlength=NC)) if v}
    M["B7"] = dict(figs=figs, fp_types_at_op=top_fp)

    o = td
    ec.say("Phần B", [
        "TIDE (điểm mAP tăng nếu sửa hết): " + ", ".join(f"{m} +{100 * o[m]['d_map']:.2f}" for m in ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"]) +
        f" | mọi FP +{100 * o['AllFP']['d_map']:.2f}, mọi FN +{100 * o['AllFN']['d_map']:.2f}.",
        "mouse: " + ", ".join(f"{m} +{100 * o[m]['d_ap']['mouse']:.2f}" for m in ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"]) +
        " | toy_car: " + ", ".join(f"{m} +{100 * o[m]['d_ap']['toy_car']:.2f}" for m in ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"]),
        f"Nhầm lẫn (score≥{OP}): mouse GT -> {M['B3']['mouse_as']}; toy_car GT -> {M['B3']['toy_car_as']}",
        "Recall theo cạnh ngắn: " + ", ".join(f"{r['group']}px {r[f'recall@{OP}']:.3f} (n={r['n_gt']})" for r in b4["size_short_side"] if r["n_gt"]) +
        f"; mAP@IoU0.3/0.5/0.75 = {b5['map_at_iou']['0.3']:.3f}/{b5['map_at_iou']['0.5']:.3f}/{b5['map_at_iou']['0.75']:.3f}.",
        f"Trần recall: {b6['all']['pct_unmatched_same_class']:.2%} GT không có box cùng lớp IoU≥0.5 ở score 0.001 (mouse {b6['mouse']['pct_unmatched_same_class']:.2%}, toy_car {b6['toy_car']['pct_unmatched_same_class']:.2%}); "
        f"float vs INT8: {b1['float_vs_int8']['images_with_any_diff']} ảnh khác nhau về TP/FP ở score {OP}.",
    ])
    return M
