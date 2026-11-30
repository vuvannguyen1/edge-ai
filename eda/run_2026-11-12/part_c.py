"""Phần C: mô phỏng chấm điểm chung kết trên val bằng dự đoán INT8 + bộ ngưỡng FINAL của det/post.py.

GIẢ ĐỊNH (thể lệ chưa nêu chi tiết):
  - Mỗi (ảnh, lớp) sinh 1 câu COUNT và 1 câu EXIST; mỗi ảnh 1 câu LIST.
  - LOCATION: vùng trái/giữa/phải = chia đều chiều ngang 320px làm 3, theo tâm bbox. Chỉ chấm các (ảnh, lớp) có đúng 1 GT
    (nhiều vật cùng lớp thì đáp án không xác định); dự đoán lấy box score cao nhất của lớp đó.
"""
import itertools

import numpy as np

import ec
from ec import CLASSES, NC, KAGGLE, FINAL, decode, nms, plt, zone_of
from common import normalize


def list_str(cnt):
    return normalize(", ".join(f"{int(n)} {CLASSES[c]}" for c, n in enumerate(cnt) if n > 0))


def counts_of(dets):
    return np.asarray([np.bincount(d[:, 5].astype(int), minlength=NC) for d in dets])


def cross_class_nms(d, thr):
    """Thêm 1 lượt NMS không phân biệt lớp (dùng lại det.post.nms) để bỏ box khác lớp chồng lên cùng một vật."""
    return d[nms(d[:, :4], d[:, 4], thr)] if len(d) > 1 else d


def evaluate(dets, gts, detail=False):
    gc = np.asarray([np.bincount(g[:, 0].astype(int), minlength=NC) for g in gts])
    pc = counts_of(dets)
    present = gc > 0
    out = dict(
        count_acc_all=float((pc == gc).mean()), count_acc_present=float((pc == gc)[present].mean()),
        count_mae_present=float(np.abs(pc - gc)[present].mean()),
        exist_acc=float(((pc > 0) == present).mean()), exist_recall_present=float((pc > 0)[present].mean()),
        exist_specificity_absent=float((pc == 0)[~present].mean()),
        list_exact=float(np.mean([list_str(a) == list_str(b) for a, b in zip(pc, gc)])),
        total_abs_count_err_per_image=float(np.abs(pc - gc).sum(1).mean()))
    # LOCATION
    ok = nodet = wrong = tot = 0
    ok_c, tot_c = np.zeros(NC), np.zeros(NC)
    for d, g in zip(dets, gts):
        for c in np.where(gc[len(ok_c) * 0 + 0] >= 0)[0] if False else range(NC):
            gcx = (g[g[:, 0] == c, 1] + g[g[:, 0] == c, 3]) / 2
            if len(gcx) != 1:
                continue
            tot += 1; tot_c[c] += 1
            dc = d[d[:, 5] == c]
            if not len(dc):
                nodet += 1; continue
            b = dc[np.argmax(dc[:, 4])]
            if zone_of((b[0] + b[2]) / 2) == zone_of(gcx[0]):
                ok += 1; ok_c[c] += 1
            else:
                wrong += 1
    out.update(location_acc=ok / max(tot, 1), location_n=tot, location_fail_no_detection=nodet / max(tot, 1),
               location_fail_wrong_zone=wrong / max(tot, 1), location_acc_given_detected=ok / max(tot - nodet, 1))
    if detail:
        diff = pc - gc
        out["per_class"] = {CLASSES[c]: dict(
            count_acc_present=float((diff[:, c] == 0)[present[:, c]].mean()), count_acc_all=float((diff[:, c] == 0).mean()),
            under=float((diff[:, c] < 0)[present[:, c]].mean()), over=float((diff[:, c] > 0)[present[:, c]].mean()),
            false_exist_when_absent=float((pc[:, c] > 0)[~present[:, c]].mean()) if (~present[:, c]).any() else None,
            exist_acc=float(((pc[:, c] > 0) == present[:, c]).mean()), location_acc=float(ok_c[c] / max(tot_c[c], 1)), location_n=int(tot_c[c]),
            diff_hist={int(k): int(v) for k, v in zip(*np.unique(np.clip(diff[:, c][present[:, c]], -3, 3), return_counts=True))})
            for c in range(NC)}
        d_all = np.clip(diff[present], -3, 3)
        out["diff_hist_present"] = {int(k): int(v) for k, v in zip(*np.unique(d_all, return_counts=True))}
        out["under_present"] = float((diff[present] < 0).mean()); out["over_present"] = float((diff[present] > 0).mean())
        # COUNT theo số vật thật của lớp trong ảnh
        out["count_acc_by_gt_count"] = {int(k): dict(n=int((gc == k).sum()), acc=float((pc == gc)[gc == k].mean())) for k in np.unique(gc)}
        out["_diff"] = diff; out["_present"] = present
    return out


def run(data, S):
    gts, raw = S["gts"], S["raw"]["int8"]
    n = len(gts)
    dec = lambda **kw: [decode([raw[0][i], raw[1][i]], **kw) for i in range(n)]
    M = dict(assumptions=__doc__.split("GIẢ ĐỊNH")[1].strip(), FINAL=FINAL, KAGGLE=KAGGLE)

    fin = evaluate(dec(**FINAL), gts, detail=True)
    diff, present = fin.pop("_diff"), fin.pop("_present")
    M["final"] = fin
    kg = evaluate(dec(**KAGGLE), gts)
    M["kaggle_thresholds"] = kg
    M["float_final"] = evaluate([decode([S["raw"]["float"][0][i], S["raw"]["float"][1][i]], **FINAL) for i in range(n)], gts)

    # --- quét ngưỡng (chỉ báo cáo, không sửa post.py)
    confs = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    ious = [0.3, 0.4, 0.45, 0.5, 0.6]
    sweep, grid = [], {}
    for ml, iou in itertools.product([True, False], ious):
        base = dec(conf=min(confs), iou=iou, max_det=FINAL["max_det"], multi_label=ml)   # lọc score sau NMS tương đương NMS sau lọc
        for conf in confs:
            d = [b[b[:, 4] > conf] for b in base]
            e = evaluate(d, gts)
            sweep.append(dict(conf=conf, iou=iou, multi_label=ml, cross_nms=None, **e))
            grid[(ml, iou, conf)] = e
            if iou == FINAL["iou"]:
                for x in (0.5, 0.6, 0.7):
                    sweep.append(dict(conf=conf, iou=iou, multi_label=ml, cross_nms=x, **evaluate([cross_class_nms(k, x) for k in d], gts)))
    key = lambda r: (r["count_acc_present"], r["list_exact"])
    M["sweep_top10_by_count"] = sorted(sweep, key=key, reverse=True)[:10]
    M["sweep_top5_by_list"] = sorted(sweep, key=lambda r: r["list_exact"], reverse=True)[:5]
    M["sweep_at_final_iou"] = [r for r in sweep if r["iou"] == FINAL["iou"] and r["multi_label"] and r["cross_nms"] is None]
    M["sweep_multi_label_false_final"] = [r for r in sweep if r["iou"] == FINAL["iou"] and not r["multi_label"] and r["cross_nms"] is None and r["conf"] == FINAL["conf"]]
    M["sweep_cross_nms_at_final"] = [r for r in sweep if r["conf"] == FINAL["conf"] and r["multi_label"] and r["cross_nms"] is not None]

    # --- ngưỡng conf riêng từng lớp (tối ưu ngay trên val -> con số lạc quan)
    fine = np.round(np.arange(0.15, 0.71, 0.05), 2)
    base = dec(conf=0.15, iou=FINAL["iou"], max_det=FINAL["max_det"])
    gc = np.asarray([np.bincount(g[:, 0].astype(int), minlength=NC) for g in gts])
    best = {}
    pc_best = np.zeros_like(gc)
    for c in range(NC):
        accs = []
        for t in fine:
            pc = np.asarray([((b[:, 5] == c) & (b[:, 4] > t)).sum() for b in base])
            accs.append(((pc == gc[:, c])[gc[:, c] > 0].mean(), (pc == gc[:, c]).mean(), pc))
        j = int(np.argmax([a[1] for a in accs]))
        best[CLASSES[c]] = dict(best_conf=float(fine[j]), count_acc_all=float(accs[j][1]), count_acc_present=float(accs[j][0]))
        pc_best[:, c] = accs[j][2]
    M["per_class_conf"] = dict(per_class=best, count_acc_all=float((pc_best == gc).mean()), count_acc_present=float((pc_best == gc)[gc > 0].mean()),
                               list_exact=float((pc_best == gc).all(1).mean()), note="chọn ngưỡng ngay trên val nên lạc quan")

    # --- hình
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
    for iou, col in zip(ious, ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]):
        ax[0].plot(confs, [grid[(True, iou, c)]["count_acc_present"] for c in confs], "-o", color=col, lw=2, ms=4, label=f"NMS IoU {iou}")
    ax[0].plot(confs, [grid[(False, FINAL["iou"], c)]["count_acc_present"] for c in confs], "--", color=ec.C_ORANGE, lw=2, label=f"multi_label=False, IoU {FINAL['iou']}")
    ax[0].axvline(FINAL["conf"], color=ec.INK2, ls=":", lw=1)
    ax[0].set_xlabel("ngưỡng conf"); ax[0].set_ylabel("COUNT đúng (lớp có mặt)"); ax[0].set_title("C. COUNT theo conf / NMS IoU (chấm: FINAL hiện tại)"); ax[0].legend(fontsize=7)
    for name, col in (("list_exact", ec.C_BLUE), ("exist_acc", ec.C_GREEN), ("location_acc", ec.C_ORANGE), ("count_acc_all", ec.CLS_COLORS[6])):
        ax[1].plot(confs, [grid[(True, FINAL["iou"], c)][name] for c in confs], "-o", color=col, lw=2, ms=4, label=name)
    ax[1].axvline(FINAL["conf"], color=ec.INK2, ls=":", lw=1)
    ax[1].set_xlabel("ngưỡng conf"); ax[1].set_ylabel("độ chính xác"); ax[1].set_title(f"C. LIST / EXIST / LOCATION theo conf (NMS IoU {FINAL['iou']})"); ax[1].legend(fontsize=7)
    x = np.arange(NC)
    under = [fin["per_class"][c]["under"] for c in CLASSES]; over = [fin["per_class"][c]["over"] for c in CLASSES]
    ax[2].bar(x - 0.2, under, 0.38, color=ec.C_BLUE, label="đếm thiếu"); ax[2].bar(x + 0.2, over, 0.38, color=ec.C_ORANGE, label="đếm thừa")
    ax[2].set_xticks(x, CLASSES); ax[2].set_ylabel("tỉ lệ câu COUNT sai (lớp có mặt)"); ax[2].set_title("C. Sai lệch đếm theo lớp với bộ FINAL"); ax[2].legend()
    ec.savefig(fig, "C_final_sim.png")

    b = M["sweep_top10_by_count"][0]
    ec.say("Phần C", [
        f"FINAL {FINAL}: COUNT đúng {fin['count_acc_present']:.3f} (lớp có mặt) / {fin['count_acc_all']:.3f} (mọi lớp); đếm thiếu {fin['under_present']:.3f}, đếm thừa {fin['over_present']:.3f}.",
        f"EXIST {fin['exist_acc']:.3f}; LIST khớp chuỗi {fin['list_exact']:.3f}; LOCATION {fin['location_acc']:.3f} (n={fin['location_n']}; không phát hiện {fin['location_fail_no_detection']:.3f}, sai vùng {fin['location_fail_wrong_zone']:.3f}).",
        f"Bộ KAGGLE dùng cho chung kết: COUNT {kg['count_acc_present']:.3f}, LIST {kg['list_exact']:.3f} (không dùng được).",
        f"Tốt nhất khi quét: conf {b['conf']}, iou {b['iou']}, multi_label {b['multi_label']}, cross_nms {b['cross_nms']} -> COUNT {b['count_acc_present']:.3f}, LIST {b['list_exact']:.3f}.",
        "COUNT thấp nhất theo lớp: " + ", ".join(f"{c} {v['count_acc_present']:.3f}" for c, v in sorted(fin["per_class"].items(), key=lambda kv: kv[1]["count_acc_present"])[:3]),
    ])
    return M
