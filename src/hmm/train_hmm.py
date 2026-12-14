from __future__ import annotations

"""Train a first-order supervised HMM for Amharic POS tagging.

Counts are estimated from the WIC TRAIN split only. The existing project loader
(src.preprocessing.load_tsv_sentences) is used to preserve sentence boundaries
and correctly read TSV rows containing quotation-mark tokens.

Model design:
- WIC's original POS labels are kept unchanged.
- Rare training words with frequency <= k are mapped to <UNK>.
- Validation/inference words absent from the retained training vocabulary map to <UNK>.
- Add-alpha smoothing is applied to initial, transition and emission probabilities.
- Emissions are represented as sparse counts and smoothed on demand; this is
  mathematically equivalent to a dense B table but more storage-efficient.
- V is the retained lexical vocabulary excluding the reserved <UNK> symbol.
  Emission support has |V| + 1 outcomes, as required by the assignment.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.preprocessing import load_tsv_sentences

UNK = "<UNK>"
Sentence = tuple[list[str], list[str]]


def validate_sentences(sentences: Sequence[Sentence]) -> None:
    for i, (words, tags) in enumerate(sentences):
        if not words or not tags:
            raise ValueError(f"Empty sentence at index {i}.")
        if len(words) != len(tags):
            raise ValueError(
                f"Sentence {i} has {len(words)} words but {len(tags)} tags."
            )
        if any(not word for word in words):
            raise ValueError(f"Empty word in sentence {i}.")
        if any(not tag for tag in tags):
            raise ValueError(f"Empty tag in sentence {i}.")


def training_word_frequencies(sentences: Sequence[Sentence]) -> Counter[str]:
    """Count word frequencies from training split only."""
    validate_sentences(sentences)
    return Counter(word for words, _ in sentences for word in words)


def transform_training_sentences(
    sentences: Sequence[Sentence], k: int
) -> tuple[list[Sentence], Counter[str], set[str]]:
    """Map training tokens with frequency <= k to UNK, retaining their gold tags.

    Returns transformed sentence sequences, original train frequencies, and
    retained lexical vocabulary. UNK is reserved and is not part of lexical V.
    """
    if k not in (1, 2):
        raise ValueError("The assignment specifies k in {1, 2}.")
    frequencies = training_word_frequencies(sentences)
    retained_vocab = {word for word, count in frequencies.items() if count > k}
    transformed: list[Sentence] = []

    for words, tags in sentences:
        mapped = [word if word in retained_vocab else UNK for word in words]
        transformed.append((mapped, list(tags)))

    return transformed, frequencies, retained_vocab


def map_to_training_vocabulary(
    sentences: Sequence[Sentence], vocabulary: set[str]
) -> list[Sentence]:
    """Map validation/test/inference OOV words to the training UNK symbol."""
    validate_sentences(sentences)
    return [
        ([word if word in vocabulary else UNK for word in words], list(tags))
        for words, tags in sentences
    ]


@dataclass
class HMMCounts:
    tags: list[str]
    vocabulary: list[str]  # lexical vocabulary, excludes reserved UNK
    sentence_count: int
    token_count: int
    start: Counter[str]
    transition: dict[str, Counter[str]]
    outgoing: Counter[str]
    emission: dict[str, Counter[str]]
    tag_count: Counter[str]


def count_hmm_parameters(sentences: Sequence[Sentence]) -> HMMCounts:
    """Count π/A/B sufficient statistics from transformed TRAIN sentences."""
    validate_sentences(sentences)
    start: Counter[str] = Counter()
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    outgoing: Counter[str] = Counter()
    emissions: dict[str, Counter[str]] = defaultdict(Counter)
    tag_count: Counter[str] = Counter()
    tags: set[str] = set()
    vocab: set[str] = set()
    n_sentences = 0
    n_tokens = 0

    for words, labels in sentences:
        n_sentences += 1
        start[labels[0]] += 1
        for word, tag in zip(words, labels):
            tags.add(tag)
            vocab.add(word)
            tag_count[tag] += 1
            emissions[tag][word] += 1
            n_tokens += 1

        # No transition is counted from one sentence into the next.
        for previous, current in zip(labels[:-1], labels[1:]):
            transitions[previous][current] += 1
            outgoing[previous] += 1

    if n_sentences == 0:
        raise ValueError("No training sentences were provided.")

    # UNK is a reserved output category. It is not a lexical word type.
    vocab.discard(UNK)
    return HMMCounts(
        tags=sorted(tags),
        vocabulary=sorted(vocab),
        sentence_count=n_sentences,
        token_count=n_tokens,
        start=start,
        transition={tag: transitions[tag] for tag in sorted(tags)},
        outgoing=outgoing,
        emission={tag: emissions[tag] for tag in sorted(tags)},
        tag_count=tag_count,
    )


@dataclass
class HMMModel:
    alpha: float
    rare_word_threshold: int
    tags: list[str]
    vocabulary: list[str]
    sentence_count: int
    token_count: int
    start_counts: dict[str, int]
    transition_counts: dict[str, dict[str, int]]
    outgoing_counts: dict[str, int]
    tag_counts: dict[str, int]
    emission_counts: dict[str, dict[str, int]]
    pi: dict[str, float]
    transition: dict[str, dict[str, float]]

    @property
    def emission_support_size(self) -> int:
        """|V| + 1, where the additional symbol is the reserved UNK."""
        return len(self.vocabulary) + 1

    def emission_probability(self, tag: str, word: str) -> float:
        """Return add-alpha P(word|tag); handles any unseen word/tag event."""
        if tag not in self.tag_counts:
            raise KeyError(f"Tag not found in training model: {tag}")
        if word not in self.vocabulary and word != UNK:
            word = UNK
        denominator = self.tag_counts[tag] + self.alpha * self.emission_support_size
        numerator = self.emission_counts[tag].get(word, 0) + self.alpha
        return numerator / denominator

    def emission_log_probability(self, tag: str, word: str) -> float:
        return math.log(self.emission_probability(tag, word))

    def to_dict(self) -> dict:
        return {
            "format_version": 1,
            "model_type": "supervised_first_order_hmm",
            "unk_token": UNK,
            "alpha": self.alpha,
            "rare_word_threshold": self.rare_word_threshold,
            "tags": self.tags,
            "vocabulary": self.vocabulary,
            "vocabulary_size": len(self.vocabulary),
            "emission_support_size": self.emission_support_size,
            "sentence_count": self.sentence_count,
            "token_count_after_unk_mapping": self.token_count,
            "start_counts": self.start_counts,
            "transition_counts": self.transition_counts,
            "outgoing_counts": self.outgoing_counts,
            "tag_counts": self.tag_counts,
            "emission_counts": self.emission_counts,
            "pi": self.pi,
            "transition": self.transition,
            "emission_denominators": {
                tag: self.tag_counts[tag] + self.alpha * self.emission_support_size
                for tag in self.tags
            },
        }


def build_model(train_sentences: Sequence[Sentence], alpha: float, k: int) -> HMMModel:
    """Fit model counts from train sentences and apply add-alpha smoothing."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a finite positive number.")

    transformed, _word_frequencies, retained_vocab = transform_training_sentences(
        train_sentences, k
    )
    counts = count_hmm_parameters(transformed)
    tags = counts.tags

    # Initial distribution: add-alpha across every training tag.
    pi_denominator = counts.sentence_count + alpha * len(tags)
    pi = {
        tag: (counts.start[tag] + alpha) / pi_denominator
        for tag in tags
    }

    # Transition rows: denominator is number of outgoing transitions from
    # previous tag (not all occurrences, since sentence-final tags have no successor).
    transition: dict[str, dict[str, float]] = {}
    for previous in tags:
        denominator = counts.outgoing[previous] + alpha * len(tags)
        transition[previous] = {
            current: (counts.transition[previous].get(current, 0) + alpha)
            / denominator
            for current in tags
        }

    return HMMModel(
        alpha=alpha,
        rare_word_threshold=k,
        tags=tags,
        vocabulary=sorted(retained_vocab),
        sentence_count=counts.sentence_count,
        token_count=counts.token_count,
        start_counts=dict(counts.start),
        transition_counts={
            previous: dict(counts.transition[previous]) for previous in tags
        },
        outgoing_counts=dict(counts.outgoing),
        tag_counts=dict(counts.tag_count),
        emission_counts={
            tag: dict(counts.emission[tag]) for tag in tags
        },
        pi=pi,
        transition=transition,
    )


def save_model(model: HMMModel, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(model.to_dict(), handle, ensure_ascii=False, indent=2)


def load_model(path: str | Path) -> HMMModel:
    """Load JSON parameters without retraining; useful to Member 3/4."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("model_type") != "supervised_first_order_hmm":
        raise ValueError("Unsupported or malformed HMM model file.")
    return HMMModel(
        alpha=float(data["alpha"]),
        rare_word_threshold=int(data["rare_word_threshold"]),
        tags=list(data["tags"]),
        vocabulary=list(data["vocabulary"]),
        sentence_count=int(data["sentence_count"]),
        token_count=int(data["token_count_after_unk_mapping"]),
        start_counts=dict(data["start_counts"]),
        transition_counts={k: dict(v) for k, v in data["transition_counts"].items()},
        outgoing_counts=dict(data["outgoing_counts"]),
        tag_counts=dict(data["tag_counts"]),
        emission_counts={k: dict(v) for k, v in data["emission_counts"].items()},
        pi={k: float(v) for k, v in data["pi"].items()},
        transition={k: {kk: float(vv) for kk, vv in v.items()}
                    for k, v in data["transition"].items()},
    )


def train_from_tsv(
    train_path: str | Path,
    model_path: str | Path,
    alpha: float = 0.1,
    k: int = 1,
) -> HMMModel:
    train = load_tsv_sentences(train_path)
    model = build_model(train, alpha=alpha, k=k)
    save_model(model, model_path)
    return model


def export_probability_tables(model: HMMModel, report_dir: str | Path) -> None:
    """Export required π, A, top emissions, full B matrix, and count summary."""
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "initial_probabilities.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "start_count", "pi"])
        for tag in model.tags:
            writer.writerow([tag, model.start_counts.get(tag, 0), model.pi[tag]])

    with (out / "transition_probabilities.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["previous_tag", *model.tags])
        for previous in model.tags:
            writer.writerow([previous, *[model.transition[previous][current] for current in model.tags]])

    # Full B is a tag-by-outcome matrix. Each row contains every retained word
    # plus the UNK column. Stream values so the dense table is not held in RAM.
    emission_columns = [*model.vocabulary, UNK]
    with (out / "emission_probabilities_full.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", *emission_columns])
        for tag in model.tags:
            writer.writerow([tag, *(
                model.emission_probability(tag, word) for word in emission_columns
            )])

    with (out / "emission_top_words.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "word", "count", "probability", "rank"])
        for tag in model.tags:
            ranked = sorted(
                model.emission_counts[tag].items(),
                key=lambda item: (-item[1], item[0])
            )[:20]
            for rank, (word, count) in enumerate(ranked, start=1):
                writer.writerow([tag, word, count, model.emission_probability(tag, word), rank])

    # Required transition heatmap. Matplotlib is imported only here so parameter
    # estimation remains usable in environments that do not need plotting.
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        matrix = np.array([
            [model.transition[previous][current] for current in model.tags]
            for previous in model.tags
        ])
        fig, ax = plt.subplots(figsize=(13, 11))
        image = ax.imshow(matrix, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(model.tags)), labels=model.tags, rotation=90)
        ax.set_yticks(range(len(model.tags)), labels=model.tags)
        ax.set_xlabel("Next POS tag")
        ax.set_ylabel("Previous POS tag")
        ax.set_title(f"WIC HMM Transition Probabilities (alpha={model.alpha}, k={model.rare_word_threshold})")
        fig.colorbar(image, ax=ax, label="P(next tag | previous tag)")
        fig.tight_layout()
        fig.savefig(out / "transition_heatmap.png", dpi=200)
        plt.close(fig)
    except ImportError:
        print("Matplotlib not installed; transition CSV exported, heatmap skipped.")

    summary = {
        "model_type": "supervised_first_order_hmm",
        "training_sentences": model.sentence_count,
        "training_tokens_after_rare_word_mapping": model.token_count,
        "number_of_tags": len(model.tags),
        "retained_vocabulary_size": len(model.vocabulary),
        "emission_support_size_including_UNK": model.emission_support_size,
        "alpha": model.alpha,
        "rare_word_threshold_k": model.rare_word_threshold,
        "training_split_only": True,
        "test_split_used": False,
        "validation_split_used_for_counts": False,
    }
    (out / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Amharic WIC supervised HMM.")
    parser.add_argument("--train", default="data/processed/train.tsv")
    parser.add_argument("--model", default="models/hmm_model.json")
    parser.add_argument("--reports", default="reports/hmm")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional best_config.json produced by validate_hmm; overrides --alpha/--k.",
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--k", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()

    alpha, k = args.alpha, args.k
    if args.config:
        config_path = Path(args.config)
        if not config_path.is_file():
            parser.error(f"Configuration file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            selected = json.load(handle)
        try:
            alpha = float(selected["alpha"])
            k = int(selected["k"])
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid validation configuration in {config_path}: {exc}")
        if k not in (1, 2) or not math.isfinite(alpha) or alpha <= 0:
            parser.error(f"Invalid alpha/k values in {config_path}")

    model = train_from_tsv(args.train, args.model, alpha=alpha, k=k)
    export_probability_tables(model, args.reports)
    print("HMM parameter estimation complete.")
    print(f"Training sentences: {model.sentence_count:,}")
    print(f"Training tokens after UNK mapping: {model.token_count:,}")
    print(f"Tags: {len(model.tags)}")
    print(f"Retained vocabulary: {len(model.vocabulary):,}")
    print(f"Emission outcomes including UNK: {model.emission_support_size:,}")
    print(f"alpha={model.alpha}; k={model.rare_word_threshold}")
    print(f"Model saved to: {args.model}")
    print(f"Probability tables saved to: {args.reports}")


if __name__ == "__main__":
    main()
