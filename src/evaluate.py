from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.hmm.train_hmm import load_model
from src.preprocessing import load_tsv_sentences
from src.viterbi_decoder import ViterbiDecoder


# --------------------------------------------------------------------------- metrics
def per_tag_metrics(
    gold: list[str], pred: list[str], labels: list[str] | None = None
) -> tuple[list[dict], float, float]:
    if len(gold) != len(pred):
        raise ValueError("Gold and predicted sequences must have equal lengths.")
    labels = sorted(set(gold) | set(pred)) if labels is None else list(labels)
    if not labels:
        return [], 0.0, 0.0
    unexpected = (set(gold) | set(pred)) - set(labels)
    if unexpected:
        raise ValueError(f"Labels missing from supplied tag inventory: {sorted(unexpected)}")
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    rows = []
    for t in labels:
        prec = tp[t] / (tp[t] + fp[t]) if tp[t] + fp[t] else 0.0
        rec = tp[t] / (tp[t] + fn[t]) if tp[t] + fn[t] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"tag": t, "precision": prec, "recall": rec, "f1": f1, "support": tp[t] + fn[t]})
    macro = sum(r["f1"] for r in rows) / len(rows)
    total = sum(r["support"] for r in rows)
    weighted = sum(r["f1"] * r["support"] for r in rows) / total
    return rows, macro, weighted


def accuracy(gold, pred) -> float:
    if len(gold) != len(pred):
        raise ValueError("Gold and predicted sequences must have equal lengths.")
    return sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0


# --------------------------------------------------------------------------- baseline
class MostFrequentTagBaseline:
    """Known word -> its most frequent TRAIN tag; unknown word -> most frequent tag overall."""

    def __init__(self, train_sentences, retained_vocabulary=None):
        by_word = defaultdict(Counter)
        overall = Counter()
        retained = set(retained_vocabulary) if retained_vocabulary is not None else None
        for words, tags in train_sentences:
            for w, t in zip(words, tags):
                overall[t] += 1
                # Match the HMM retained vocabulary. Words mapped to <UNK>
                # by the HMM use the baseline's global most-frequent tag too.
                if retained is None or w in retained:
                    by_word[w][t] += 1
        # deterministic tie-break: highest count, then alphabetical tag
        self.best = {w: min(c, key=lambda t: (-c[t], t)) for w, c in by_word.items()}
        self.default = min(overall, key=lambda t: (-overall[t], t))

    def tag(self, words):
        return [self.best.get(w, self.default) for w in words], [w not in self.best for w in words]


# --------------------------------------------------------------------------- confusion
def confusion_matrix(gold, pred, labels):
    idx = {t: i for i, t in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for g, p in zip(gold, pred):
        m[idx[g], idx[p]] += 1
    return m


def save_confusion(gold, pred, out: Path, labels: list[str] | None = None):
    if len(gold) != len(pred):
        raise ValueError("Gold and predicted sequences must have equal lengths.")
    labels = sorted(set(gold) | set(pred)) if labels is None else list(labels)
    if not labels:
        raise ValueError("Cannot create a confusion matrix without labels.")
    counts = confusion_matrix(gold, pred, labels)
    row_sums = counts.sum(axis=1, keepdims=True)
    norm = np.divide(counts, row_sums, out=np.zeros(counts.shape), where=row_sums > 0)

    with (out / "confusion_matrix_counts.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gold\\predicted", *labels])
        for lab, row in zip(labels, counts):
            w.writerow([lab, *row.tolist()])
    with (out / "confusion_matrix_row_normalised.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gold\\predicted", *labels])
        for lab, row in zip(labels, norm):
            w.writerow([lab, *[f"{v:.4f}" for v in row]])

    pairs = Counter({(labels[i], labels[j]): int(counts[i, j])
                     for i in range(len(labels)) for j in range(len(labels))
                     if i != j and counts[i, j]})
    top5 = [{"rank": r, "gold_tag": g, "predicted_tag": p, "count": c,
             "share_of_gold_tag": c / int(counts[labels.index(g)].sum())}
            for r, ((g, p), c) in enumerate(pairs.most_common(5), 1)]
    with (out / "top5_confusions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        fields = ["rank", "gold_tag", "predicted_tag", "count", "share_of_gold_tag"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(top5)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(norm, xticklabels=labels, yticklabels=labels, cmap="viridis",
                    vmin=0, vmax=1, ax=ax, cbar_kws={"label": "P(predicted | gold) (row-normalised)"})
        ax.set_xlabel("Predicted tag")
        ax.set_ylabel("Gold tag")
        ax.set_title("WIC test set: row-normalised confusion matrix (HMM + Viterbi)")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix.png", dpi=200)
        plt.close(fig)
    except ImportError:
        print("matplotlib/seaborn missing: confusion-matrix heatmap skipped")
    return top5


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/hmm_model.json")
    ap.add_argument("--train", default="data/processed/train.tsv")
    ap.add_argument("--test", default="data/processed/test.tsv")
    ap.add_argument("--output", default="reports/evaluation")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model)
    decoder = ViterbiDecoder(model)
    baseline = MostFrequentTagBaseline(load_tsv_sentences(args.train), retained_vocabulary=model.vocabulary)
    test = load_tsv_sentences(args.test)

    g_all, p_all, u_all = [], [], []
    b_all, bu_all = [], []
    pred_rows = []
    for sid, (words, gold) in enumerate(test, 1):
        pred = decoder.decode(words)
        _, unk = decoder.map_words(words)
        bpred, bunk = baseline.tag(words)
        text = " ".join(words)
        for i, (w, g, p, u) in enumerate(zip(words, gold, pred, unk), 1):
            pred_rows.append({"sentence_id": sid, "sentence": text, "token_index": i, "word": w,
                              "gold_tag": g, "predicted_tag": p, "is_unknown": u})
        g_all += gold; p_all += pred; u_all += unk
        b_all += bpred; bu_all += bunk

    with (out / "wic_test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0]))
        w.writeheader()
        w.writerows(pred_rows)
    with (out / "wic_test_errors.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0]))
        w.writeheader()
        w.writerows([r for r in pred_rows if r["gold_tag"] != r["predicted_tag"]])

    def split_acc(gold, pred, unk):
        k = [(g, p) for g, p, u in zip(gold, pred, unk) if not u]
        n = [(g, p) for g, p, u in zip(gold, pred, unk) if u]
        return (accuracy(*zip(*k)) if k else 0.0, len(k), accuracy(*zip(*n)) if n else 0.0, len(n))

    rows, macro, weighted = per_tag_metrics(g_all, p_all, model.tags)
    brows, bmacro, bweighted = per_tag_metrics(g_all, b_all, model.tags)
    h_known, h_nk, h_unk, h_nu = split_acc(g_all, p_all, u_all)
    b_known, b_nk, b_unk, b_nu = split_acc(g_all, b_all, bu_all)

    with (out / "per_tag_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tag", "precision", "recall", "f1", "support",
                                           "baseline_precision", "baseline_recall", "baseline_f1"])
        w.writeheader()
        bmap = {r["tag"]: r for r in brows}
        for r in rows:
            b = bmap[r["tag"]]
            w.writerow({**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                        "baseline_precision": round(b["precision"], 4),
                        "baseline_recall": round(b["recall"], 4),
                        "baseline_f1": round(b["f1"], 4)})

    comparison = [
        {"system": "Most-frequent-tag baseline", "accuracy": accuracy(g_all, b_all),
         "known_accuracy": b_known, "unknown_accuracy": b_unk,
         "macro_f1": bmacro, "weighted_f1": bweighted},
        {"system": "HMM + Viterbi", "accuracy": accuracy(g_all, p_all),
         "known_accuracy": h_known, "unknown_accuracy": h_unk,
         "macro_f1": macro, "weighted_f1": weighted},
    ]
    with (out / "baseline_comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comparison[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in comparison])

    top5 = save_confusion(g_all, p_all, out, labels=model.tags)

    summary = {
        "model": {"alpha": model.alpha, "k": model.rare_word_threshold, "unk_mode": getattr(model, "unk_mode", "plain")},
        "test_sentences": len(test),
        "test_tokens": len(g_all),
        "hmm": {"accuracy": comparison[1]["accuracy"],
                "known_tokens": h_nk, "known_accuracy": h_known,
                "unknown_tokens": h_nu, "unknown_accuracy": h_unk,
                "macro_f1": macro, "weighted_f1": weighted},
        "baseline": {"accuracy": comparison[0]["accuracy"],
                     "known_tokens": b_nk, "known_accuracy": b_known,
                     "unknown_tokens": b_nu, "unknown_accuracy": b_unk,
                     "macro_f1": bmacro, "weighted_f1": bweighted},
        "top5_confusions": top5,
        "note": "Known/unknown for both systems = membership in the HMM retained vocabulary; "
                "training words with frequency <= k and all OOV words are treated as unknown.",
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Test: {len(test):,} sentences, {len(g_all):,} tokens (alpha={model.alpha}, k={model.rare_word_threshold})")
    print(f"{'system':30s} {'acc':>7s} {'known':>7s} {'unk':>7s} {'macroF1':>8s} {'wF1':>7s}")
    for r in comparison:
        print(f"{r['system']:30s} {r['accuracy']:7.4f} {r['known_accuracy']:7.4f} "
              f"{r['unknown_accuracy']:7.4f} {r['macro_f1']:8.4f} {r['weighted_f1']:7.4f}")
    print(f"HMM known/unknown tokens: {h_nk:,} / {h_nu:,}")
    print("Top-5 confusions (gold -> predicted):")
    for r in top5:
        print(f"  {r['gold_tag']:>6s} -> {r['predicted_tag']:<6s} {r['count']:5d}")
    print(f"Reports written to {out}")


if __name__ == "__main__":
    main()
