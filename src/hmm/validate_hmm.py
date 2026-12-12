from __future__ import annotations


import argparse
import csv
from pathlib import Path

from src.preprocessing import load_tsv_sentences
from src.hmm.train_hmm import (
    build_model,
    map_to_training_vocabulary,
    transform_training_sentences,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/train.tsv")
    parser.add_argument("--val", default="data/processed/val.tsv")
    parser.add_argument("--output", default="reports/hmm/validation_grid.csv")
    args = parser.parse_args()

    train = load_tsv_sentences(args.train)
    val = load_tsv_sentences(args.val)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for k in (1, 2):
        _, _, vocab = transform_training_sentences(train, k)
        mapped_val = map_to_training_vocabulary(val, vocab)
        val_tokens = sum(len(words) for words, _ in val)
        val_unk = sum(word == "<UNK>" for words, _ in mapped_val for word in words)
        for alpha in (1.0, 0.1, 0.01):
            model = build_model(train, alpha=alpha, k=k)
            rows.append({
                "alpha": alpha,
                "k": k,
                "train_sentences": model.sentence_count,
                "train_tokens_after_unk_mapping": model.token_count,
                "tags": len(model.tags),
                "retained_vocab": len(model.vocabulary),
                "validation_tokens": val_tokens,
                "validation_unk_tokens": val_unk,
                "validation_unk_rate": val_unk / val_tokens if val_tokens else 0.0,
                "validation_accuracy": "PENDING_VITERBI_MEMBER3",
            })

    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved six alpha/k configurations to {output}")
    print("Validation accuracy remains pending until Viterbi decoding is integrated.")


if __name__ == "__main__":
    main()
