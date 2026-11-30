"""Phần D: Intent, chỉ dùng intent_train.csv. Tìm điểm yếu tiềm ẩn dù CV accuracy = 1.0.

Huấn luyện lại 5 fold CV (nhỏ, chạy CPU) bằng đúng hàm của intent/train_intent.py; không ghi gì vào runs/.
"""
import json, random
from pathlib import Path

import numpy as np
import pandas as pd

import ec
from ec import plt
from common import INTENTS, INTENT_MAX_LEN, UNK, OBJECT_SYNONYMS, normalize, template_of, find_objects


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


STRESS = ["drop1", "unk1", "unk2", "unk30pct", "swap_adjacent", "object_to_unk", "first2_to_unk"]


def perturb(t, kind, rs):
    """Biến đổi 1 câu (list token). "\\0" không có trong vocab nên encode_tokens đổi thành <UNK>."""
    t = list(t)
    if kind == "drop1" and len(t) > 2:
        del t[rs.integers(len(t))]
    elif kind in ("unk1", "unk2"):
        for _ in range(int(kind[-1])):
            t[rs.integers(len(t))] = "\0"
    elif kind == "unk30pct":
        t = ["\0" if rs.random() < 0.3 else w for w in t]
    elif kind == "swap_adjacent" and len(t) > 1:
        i = rs.integers(len(t) - 1); t[i], t[i + 1] = t[i + 1], t[i]
    elif kind == "object_to_unk":
        for s, e, _ in find_objects(t):
            t[s:e] = ["\0"] * (e - s)
    elif kind == "first2_to_unk":
        t[:2] = ["\0"] * min(2, len(t))
    return t


def run(data, S):
    import keras
    from sklearn.model_selection import GroupKFold
    from intent import train_intent as ti

    df = pd.read_csv(Path(data) / "intent_train.csv")
    df["norm"] = df["question"].map(normalize)
    df["tpl"] = df["norm"].map(template_of)
    df["len"] = df["norm"].str.split().map(len)
    y = df["intent"].map(INTENTS.index).values
    M = {}

    # ---- phân bố nhãn, độ dài, trùng lặp
    g = df.groupby("norm")["intent"].nunique()
    obj_words = {w for names in OBJECT_SYNONYMS.values() for n in names for w in n.split()}
    df["has_obj"] = df["norm"].map(lambda s: len(find_objects(s.split())) > 0)
    M["labels"] = {k: int(v) for k, v in df["intent"].value_counts().items()}
    M["length"] = dict(max_len=INTENT_MAX_LEN, q=[float(v) for v in np.percentile(df["len"], (5, 50, 95, 99))], max=int(df["len"].max()),
                       pct_truncated=float((df["len"] > INTENT_MAX_LEN).mean()), n_truncated=int((df["len"] > INTENT_MAX_LEN).sum()),
                       pct_ge_20=float((df["len"] >= 20).mean()), pct_shorter_than_max_kernel4=float((df["len"] < 4).mean()),
                       per_label_median={k: float(v) for k, v in df.groupby("intent")["len"].median().items()},
                       per_label_max={k: int(v) for k, v in df.groupby("intent")["len"].max().items()})
    M["dups"] = dict(n=len(df), unique_norm=int(df["norm"].nunique()), unique_templates=int(df["tpl"].nunique()),
                     norm_with_conflicting_labels=int((g > 1).sum()),
                     templates_per_label={k: int(v) for k, v in df.groupby("intent")["tpl"].nunique().items()},
                     templates_with_conflicting_labels=int((df.groupby("tpl")["intent"].nunique() > 1).sum()),
                     pct_with_object_name={k: float(v) for k, v in df.groupby("intent")["has_obj"].mean().items()})

    # ---- CV theo khuôn câu (cùng GroupKFold như pipeline)
    summ = json.load(open(ec.ROOT / "runs" / "intent" / "summary.json"))
    epochs = int(summ["best_epoch"])
    vocab = ti.build_vocab(df["norm"])              # GIỐNG pipeline: vocab xây từ TOÀN BỘ train, kể cả fold val
    seed = 42
    random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)
    folds, rec, stress = [], [], []
    for f, (tr, va) in enumerate(GroupKFold(5).split(df, y, groups=df["tpl"])):
        tr_words = {w for s in df["norm"].values[tr] for w in s.split()} | obj_words
        va_toks = [s.split() for s in df["norm"].values[va]]
        n_tok = sum(len(t) for t in va_toks)
        oov_tok = sum(w not in tr_words for t in va_toks for w in t)
        va_types = {w for t in va_toks for w in t}
        sent_oov = np.asarray([any(w not in tr_words for w in t) for t in va_toks])
        m = ti.build_textcnn(len(vocab)); ti.compile_model(m, 3e-3)
        m.fit(ti.IntentSeq(df["norm"].values[tr], y[tr], vocab, augment=True), epochs=epochs, verbose=0)
        x_pipe = np.asarray([ti.encode_tokens(t, vocab) for t in va_toks], np.int32)
        x_unk = np.asarray([ti.encode_tokens([w if w in tr_words else "\0" for w in t], vocab) for t in va_toks], np.int32)
        p1, p2 = softmax(m.predict(x_pipe, verbose=0)), softmax(m.predict(x_unk, verbose=0))
        folds.append(dict(fold=f, n_val=len(va), val_templates=int(df["tpl"].values[va].size and len(set(df["tpl"].values[va]))),
                          oov_token_rate=oov_tok / n_tok, oov_type_rate=float(np.mean([w not in tr_words for w in va_types])),
                          pct_sent_with_oov=float(sent_oov.mean()),
                          acc_pipeline_encoding=float((p1.argmax(1) == y[va]).mean()), acc_oov_as_unk=float((p2.argmax(1) == y[va]).mean()),
                          acc_oov_as_unk_on_oov_sents=float((p2.argmax(1) == y[va])[sent_oov].mean()) if sent_oov.any() else None))
        # phép thử nhiễu: câu test thật có từ lạ / gõ thiếu -> mô hình có bám vào 1-2 từ khóa không?
        rs = np.random.default_rng(seed + f)
        for kind in STRESS:
            xp = np.asarray([ti.encode_tokens(perturb(t, kind, rs), vocab) for t in va_toks], np.int32)
            pp = m.predict(xp, verbose=0).argmax(1)
            for j, i in enumerate(va):
                stress.append((kind, df["intent"].values[i], bool(pp[j] == y[i]), INTENTS[pp[j]]))
        for j, i in enumerate(va):
            for enc, p in (("pipe", p1), ("unk", p2)):
                s = np.sort(p[j])
                rec.append(dict(i=int(i), fold=f, enc=enc, pred=int(p[j].argmax()), p_true=float(p[j, y[i]]), margin=float(s[-1] - s[-2]),
                                correct=bool(p[j].argmax() == y[i]), has_oov=bool(sent_oov[j])))
        print(f"    fold {f}: acc {folds[-1]['acc_pipeline_encoding']:.4f} | OOV->UNK {folds[-1]['acc_oov_as_unk']:.4f} | câu có OOV {sent_oov.mean():.1%}", flush=True)
    r = pd.DataFrame(rec).merge(df[["question", "norm", "intent", "len", "has_obj"]], left_on="i", right_index=True)
    M["cv"] = dict(epochs=epochs, note="vocab của pipeline xây từ toàn bộ train nên trong CV không có token nào thành <UNK>; "
                   "cột oov_as_unk mô phỏng test thật: từ không có trong fold-train bị thay bằng <UNK>.", folds=folds)

    def low(enc, k=12):
        d = r[r.enc == enc].sort_values("margin").head(k)
        return [dict(question=q, intent=t, pred=INTENTS[p], margin=round(mg, 3), p_true=round(pt, 3), len=int(l), has_oov=bool(o))
                for q, t, p, mg, pt, l, o in zip(d.question, d.intent, d.pred, d.margin, d.p_true, d.len, d.has_oov)]

    for enc in ("pipe", "unk"):
        d = r[r.enc == enc]
        M[f"margin_{enc}"] = dict(acc=float(d.correct.mean()), n_wrong=int((~d.correct).sum()),
                                  margin_q=[float(v) for v in np.percentile(d.margin, (1, 5, 50))],
                                  n_margin_lt_0_5=int((d.margin < 0.5).sum()), n_margin_lt_0_2=int((d.margin < 0.2).sum()),
                                  low_margin_by_intent={k: int(v) for k, v in d[d.margin < 0.5].intent.value_counts().items()},
                                  mean_margin_by_intent={k: float(v) for k, v in d.groupby("intent").margin.mean().items()},
                                  errors_confusion={f"{a}->{INTENTS[b]}": int(v) for (a, b), v in d[~d.correct].groupby(["intent", "pred"]).size().items()},
                                  lowest=low(enc))
    d = r[r.enc == "pipe"]
    M["margin_pipe"]["oos_with_object_mean_margin"] = float(d[(d.intent == "OUT_OF_SCOPE") & d.has_obj].margin.mean())
    M["margin_pipe"]["oos_without_object_mean_margin"] = float(d[(d.intent == "OUT_OF_SCOPE") & ~d.has_obj].margin.mean())

    sd = pd.DataFrame(stress, columns=["kind", "intent", "ok", "pred"])
    M["stress"] = dict(note="độ chính xác trên fold val của CV sau khi làm nhiễu câu (từ bị thay bằng <UNK>, bỏ từ, đảo từ)",
                       acc={k: float(v) for k, v in sd.groupby("kind").ok.mean().items()},
                       acc_by_intent={k: {i: float(v) for i, v in d_.groupby("intent").ok.mean().items()} for k, d_ in sd.groupby("kind")},
                       errors={k: {f"{a}->{b}": int(v) for (a, b), v in d_[~d_.ok].groupby(["intent", "pred"]).size().sort_values(ascending=False).head(4).items()}
                               for k, d_ in sd.groupby("kind")})
    tok_freq = pd.Series([w for s in df["norm"] for w in s.split()]).value_counts()
    M["vocab"] = dict(size=len(vocab), n_word_types=int(len(tok_freq)), n_hapax=int((tok_freq == 1).sum()), n_freq_le5=int((tok_freq <= 5).sum()),
                      words_only_in_one_intent=int(sum(df[df["norm"].str.split().map(lambda t: w in t)]["intent"].nunique() == 1 for w in tok_freq.index)))

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    b = np.arange(0, max(df["len"].max(), INTENT_MAX_LEN) + 2)
    for k, lab in enumerate(INTENTS):
        h, _ = np.histogram(df["len"][df["intent"] == lab], b)
        ax[0].plot(b[:-1], h, color=ec.CLS_COLORS[k], lw=2, label=lab)
    ax[0].axvline(INTENT_MAX_LEN, color=ec.C_RED, ls="--", lw=1)
    ax[0].set_xlabel("số token sau normalize"); ax[0].set_ylabel("số câu"); ax[0].set_title(f"D. Độ dài câu theo nhãn (nét đứt: max_len = {INTENT_MAX_LEN})"); ax[0].legend(fontsize=7)
    xs = np.arange(len(folds))
    ax[1].bar(xs - 0.2, [100 * f["oov_token_rate"] for f in folds], 0.38, color=ec.C_BLUE, label="% token OOV")
    ax[1].bar(xs + 0.2, [100 * f["pct_sent_with_oov"] for f in folds], 0.38, color=ec.C_ORANGE, label="% câu có ≥1 OOV")
    ax[1].set_xticks(xs, [f"fold {f['fold']}" for f in folds]); ax[1].set_ylabel("%"); ax[1].set_title("D. OOV của fold val so với fold train (chia theo khuôn câu)"); ax[1].legend()
    mb = np.linspace(0, 1, 41)
    ax[2].hist(r[r.enc == "pipe"].margin, mb, color=ec.C_BLUE, alpha=0.9, label="mã hóa như pipeline")
    ax[2].hist(r[r.enc == "unk"].margin, mb, histtype="step", color=ec.C_ORANGE, lw=2, label="OOV → <UNK> (giống test)")
    ax[2].set_yscale("log"); ax[2].set_xlabel("margin = p(top1) − p(top2)"); ax[2].set_ylabel("số câu (log)"); ax[2].set_title("D. Margin dự đoán trên CV"); ax[2].legend()
    ec.savefig(fig, "D_intent.png")

    mp, mu = M["margin_pipe"], M["margin_unk"]
    ec.say("Phần D", [
        "Nhãn: " + ", ".join(f"{k} {v}" for k, v in M["labels"].items()) + f"; {M['dups']['unique_norm']} câu khác nhau, {M['dups']['unique_templates']} khuôn.",
        f"Độ dài: median {M['length']['q'][1]:.0f}, p99 {M['length']['q'][3]:.0f}, max {M['length']['max']}; bị cắt ở {INTENT_MAX_LEN}: {M['length']['pct_truncated']:.2%}.",
        f"OOV giữa các fold: {np.mean([f['oov_token_rate'] for f in folds]):.2%} token, {np.mean([f['pct_sent_with_oov'] for f in folds]):.1%} câu có OOV.",
        f"CV acc (mã hóa pipeline) {mp['acc']:.4f}, sai {mp['n_wrong']}; khi OOV → <UNK>: {mu['acc']:.4f}, sai {mu['n_wrong']}.",
        f"Margin < 0.5: {mp['n_margin_lt_0_5']} câu (pipeline) / {mu['n_margin_lt_0_5']} câu (OOV→UNK); margin thấp nhất {mp['lowest'][0]['margin']}.",
        "Phép thử nhiễu (acc): " + ", ".join(f"{k} {v:.3f}" for k, v in M["stress"]["acc"].items()),
    ])
    return M
