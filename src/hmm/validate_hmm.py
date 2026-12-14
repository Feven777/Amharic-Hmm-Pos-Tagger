from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.hmm.train_hmm import build_model
from src.preprocessing import load_tsv_sentences
from src.viterbi_decoder import ViterbiDecoder

ALPHAS = (1.0, 0.1, 0.01)
KS = (1, 2)
UNK_MODES = ("plain", "classes")  # single <UNK> vs surface-feature classes (optional extension)


def decode_accuracy(decoder: ViterbiDecoder, sentences) -> dict:
    total = correct = known = known_ok = unk = unk_ok = 0
    for words, gold in sentences:
        _, flags = decoder.map_words(words)
        pred = decoder.decode(words)
        for g, p, is_unk in zip(gold, pred, flags):
            total += 1
            correct += g == p
            if is_unk:
                unk += 1
                unk_ok += g == p
            else:
                known += 1
                known_ok += g == p
    return {
        "tokens": total,
        "accuracy": correct / total if total else 0.0,
        "known_tokens": known,
        "known_accuracy": known_ok / known if known else 0.0,
        "unknown_tokens": unk,
        "unknown_accuracy": unk_ok / unk if unk else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/processed/train.tsv")
    parser.add_argument("--val", default="data/processed/val.tsv")
    parser.add_argument("--output", default="reports/hmm/validation_grid.csv")
    parser.add_argument("--best-config", default="reports/hmm/best_config.json")
    args = parser.parse_args()

    train = load_tsv_sentences(args.train)
    val = load_tsv_sentences(args.val)

    rows = []
    for unk_mode in UNK_MODES:
      for k in KS:
        for alpha in ALPHAS:
            model = build_model(train, alpha=alpha, k=k, unk_mode=unk_mode)
            result = decode_accuracy(ViterbiDecoder(model), val)
            row = {
                "unk_mode": unk_mode,
                "alpha": alpha,
                "k": k,
                "train_sentences": model.sentence_count,
                "tags": len(model.tags),
                "retained_vocab": len(model.vocabulary),
                "unk_symbols": len(model.unk_symbols),
                "validation_tokens": result["tokens"],
                "validation_unk_tokens": result["unknown_tokens"],
                "validation_unk_rate": result["unknown_tokens"] / result["tokens"],
                "validation_accuracy": round(result["accuracy"], 6),
                "validation_known_accuracy": round(result["known_accuracy"], 6),
                "validation_unknown_accuracy": round(result["unknown_accuracy"], 6),
            }
            rows.append(row)
            print(
                f"{unk_mode:7s} alpha={alpha:<5} k={k}  val acc={row['validation_accuracy']:.4f}  "
                f"(known {row['validation_known_accuracy']:.4f}, "
                f"unknown {row['validation_unknown_accuracy']:.4f}, "
                f"UNK rate {row['validation_unk_rate']:.3%})"
            )

    # Deterministic tie-break: higher accuracy, then simpler (plain) model, larger alpha, smaller k.
    best = max(rows, key=lambda r: (r["validation_accuracy"], r["unk_mode"] == "plain", r["alpha"], -r["k"]))
    for r in rows:
        r["selected"] = r is best

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    Path(args.best_config).write_text(
        json.dumps(
            {
                "alpha": best["alpha"],
                "k": best["k"],
                "unk_mode": best["unk_mode"],
                "selected_on": "validation",
                "validation_accuracy": best["validation_accuracy"],
                "grid": [{"unk_mode": r["unk_mode"], "alpha": r["alpha"], "k": r["k"], "validation_accuracy": r["validation_accuracy"]} for r in rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSelected on validation: unk_mode={best['unk_mode']}, alpha={best['alpha']}, k={best['k']} "
          f"(accuracy {best['validation_accuracy']:.4f})")
    print(f"Grid saved to {out}; best config saved to {args.best_config}")


if __name__ == "__main__":
    main()
