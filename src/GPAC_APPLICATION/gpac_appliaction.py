
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from src.evaluate import accuracy, per_tag_metrics, save_confusion
from src.preprocessing.tokenizer import split_sentences, tokenize
from src.tagger import AmharicTagger


APP_DIR = "reports/gpac/application"
EVAL_DIR = "reports/gpac/evaluation"

MIN_TOKENS = 3
MAX_TOKENS = 80
MIN_AMHARIC_SHARE = 0.5

TAG_RE = re.compile(r"<[^>]+>")
ETHIOPIC_RE = re.compile(r"[\u1200-\u135F]")


# ============================================================
# 1. READ AND EXTRACT GPAC SENTENCES
# ============================================================

def iter_gpac_lines(path: str | Path) -> Iterator[str]:

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"GPAC file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as file:

        for line in file:
            line = TAG_RE.sub(" ", line)
            line = re.sub(r"\s+", " ", line).strip()

            if line:
                yield line


def is_usable(sentence: str) -> bool:

    tokens = tokenize(sentence)

    if not MIN_TOKENS <= len(tokens) <= MAX_TOKENS:
        return False

    words = [
        token for token in tokens
        if any(char.isalnum() for char in token)
    ]

    if not words:
        return False

    amharic_count = sum(
        1 for word in words
        if ETHIOPIC_RE.search(word)
    )

    return amharic_count / len(words) >= MIN_AMHARIC_SHARE


def extract_sentences(
    path: str | Path,
    n: int = 100,
) -> tuple[list[str], dict]:

    sentences = []

    for line in iter_gpac_lines(path):

        for sentence in split_sentences(line):

            sentence = sentence.strip()

            if is_usable(sentence):
                sentences.append(sentence)

            if len(sentences) >= n:
                break

        if len(sentences) >= n:
            break

    if not sentences:
        raise ValueError(
            "No usable sentences found in the prepared GPAC file."
        )

    log = {
        "gpac_path": str(path),
        "sentences_processed": len(sentences),
        "maximum_sentences": n,
        "minimum_tokens_per_sentence": MIN_TOKENS,
        "maximum_tokens_per_sentence": MAX_TOKENS,
        "minimum_amharic_share": MIN_AMHARIC_SHARE,
        "tokenizer": "src.preprocessing.tokenizer.tokenize",
        "sentence_splitter": "src.preprocessing.tokenizer.split_sentences",
    }

    return sentences, log


# ============================================================
# 2. CSV AND TSV WRITER
# ============================================================

def write_delimited(
    path: Path,
    fieldnames: list[str],
    rows: list[dict],
    delimiter: str,
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    encoding = "utf-8-sig" if delimiter == "," else "utf-8"

    with path.open(
        "w",
        encoding=encoding,
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            delimiter=delimiter,
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 3. AUTOMATIC GPAC TAGGING
# ============================================================

def tag_gpac(
    sentences: list[str],
    tagger: AmharicTagger,
    output_dir: Path,
) -> list[dict]:

    output_dir.mkdir(parents=True, exist_ok=True)

    required_rows = []
    detailed_rows = []

    unknown_words = Counter()

    total_tokens = 0
    unknown_tokens = 0

    print("\nApplying the integrated HMM tagger to GPAC...")

    for sentence_id, sentence in enumerate(sentences, start=1):

        predictions = tagger.tag_sentence(sentence)

        for token_index, prediction in enumerate(
            predictions,
            start=1,
        ):

            # Expected prediction format:
            # word, tag, observation_symbol, is_unknown

            word, tag, symbol, is_unknown = prediction

            required_rows.append({
                "Sentence ID": sentence_id,
                "Word": word,
                "Predicted tag": tag,
            })

            detailed_rows.append({
                "Sentence ID": sentence_id,
                "Token index": token_index,
                "Word": word,
                "Predicted tag": tag,
                "Unknown word": bool(is_unknown),
                "Observation symbol": symbol,
                "Sentence": sentence,
            })

            total_tokens += 1

            if is_unknown:
                unknown_tokens += 1
                unknown_words[word] += 1

    if total_tokens == 0:
        raise ValueError(
            "The tagger did not return any tokens."
        )

    # Required CSV output.
    required_columns = [
        "Sentence ID",
        "Word",
        "Predicted tag",
    ]

    write_delimited(
        output_dir / "gpac_tagged.csv",
        required_columns,
        required_rows,
        ",",
    )

    # Required TSV output.
    write_delimited(
        output_dir / "gpac_tagged.tsv",
        required_columns,
        required_rows,
        "\t",
    )

    # Detailed token-level output.
    detailed_columns = [
        "Sentence ID",
        "Token index",
        "Word",
        "Predicted tag",
        "Unknown word",
        "Observation symbol",
        "Sentence",
    ]

    write_delimited(
        output_dir / "gpac_tagged_detailed.tsv",
        detailed_columns,
        detailed_rows,
        "\t",
    )

    # Unknown-word frequency output.
    with (
        output_dir / "gpac_unknown_words.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["Word", "Frequency"])
        writer.writerows(unknown_words.most_common())

    unknown_percentage = (
        unknown_tokens / total_tokens * 100
    )

    model = tagger.model

    tag_distribution = Counter(
        row["Predicted tag"]
        for row in required_rows
    )

    # FIX: Safely access model attributes.
    # Some attributes may not exist in HMMModel.
    summary = {
        "sentences": len(sentences),
        "total_tokens": total_tokens,
        "unknown_tokens": unknown_tokens,
        "unknown_word_percentage": round(
            unknown_percentage,
            2,
        ),
        "unique_unknown_words": len(unknown_words),
        "most_frequent_unknown_words": (
            unknown_words.most_common(25)
        ),
        "predicted_tag_distribution": (
            tag_distribution.most_common()
        ),
        "model": {
            "alpha": getattr(model, "alpha", None),
            "k": getattr(model, "rare_word_threshold", None),
            "unk_mode": getattr(
                model,
                "unk_mode",
                "not defined",
            ),
            "vocabulary_size": len(
                getattr(model, "vocabulary", [])
            ),
        },
    }

    (
        output_dir / "gpac_summary.json"
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== GPAC APPLICATION RESULTS ==========")
    print(f"Sentences processed: {len(sentences)}")
    print(f"Total tokens: {total_tokens}")
    print(f"Unknown tokens: {unknown_tokens}")
    print(f"Unique unknown words: {len(unknown_words)}")

    print(
        f"Unknown-word percentage: {unknown_percentage:.2f}%"
    )

    print("\nPredicted POS tag distribution:")

    for tag, count in tag_distribution.most_common():
        print(f"{tag}: {count}")

    print("\nOutput saved to:")
    print(output_dir)

    return detailed_rows


# ============================================================
# 4. CREATE MANUAL ANNOTATION SAMPLE
# ============================================================

def prepare_eval(
    app_dir: Path,
    eval_dir: Path,
    n: int = 20,
    seed: int = 42,
) -> None:

    detailed_file = app_dir / "gpac_tagged_detailed.tsv"

    if not detailed_file.exists():
        raise FileNotFoundError(
            f"{detailed_file} not found. Run the application first."
        )

    with detailed_file.open(
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(
            csv.DictReader(file, delimiter="\t")
        )

    sentence_ids = sorted({
        int(row["Sentence ID"])
        for row in rows
    })

    if len(sentence_ids) < n:
        raise ValueError(
            f"Only {len(sentence_ids)} sentences available. "
            f"Cannot select {n}."
        )

    selected_ids = set(
        random.Random(seed).sample(
            sentence_ids,
            n,
        )
    )

    selected_rows = [
        row for row in rows
        if int(row["Sentence ID"]) in selected_ids
    ]

    eval_dir.mkdir(parents=True, exist_ok=True)

    # Human annotator does not see model predictions.
    annotation_columns = [
        "Sentence ID",
        "Token index",
        "Word",
        "Gold tag",
    ]

    annotation_rows = [
        {
            "Sentence ID": row["Sentence ID"],
            "Token index": row["Token index"],
            "Word": row["Word"],
            "Gold tag": "",
        }
        for row in selected_rows
    ]

    write_delimited(
        eval_dir / "manual_annotation.csv",
        annotation_columns,
        annotation_rows,
        ",",
    )

    # Keep predictions in a separate file.
    prediction_columns = [
        "Sentence ID",
        "Token index",
        "Word",
        "Predicted tag",
        "Unknown word",
        "Sentence",
    ]

    prediction_rows = [
        {
            key: row[key]
            for key in prediction_columns
        }
        for row in selected_rows
    ]

    write_delimited(
        eval_dir / "model_predictions_for_sample.csv",
        prediction_columns,
        prediction_rows,
        ",",
    )

    print("\n========== MANUAL ANNOTATION ==========")
    print(f"Selected sentences: {n}")
    print(f"Tokens to annotate: {len(selected_rows)}")

    print(
        f"Annotation file: {eval_dir / 'manual_annotation.csv'}"
    )

    print(
        "Fill in every Gold tag using the WIC tagset."
    )


# ============================================================
# 5. READ AND VALIDATE MANUAL GOLD TAGS
# ============================================================

def read_gold(
    path: Path,
    tagset: set[str],
) -> dict[tuple[str, str], tuple[str, str]]:

    gold = {}

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for line_number, row in enumerate(reader, start=2):

            tag = (row.get("Gold tag") or "").strip()

            if not tag:
                raise ValueError(
                    f"{path}:{line_number}: Gold tag is empty."
                )

            if tag not in tagset:
                raise ValueError(
                    f"{path}:{line_number}: '{tag}' is not in "
                    f"the model tagset: {sorted(tagset)}"
                )

            key = (
                row["Sentence ID"],
                row["Token index"],
            )

            gold[key] = (
                row["Word"],
                tag,
            )

    return gold


# ============================================================
# 6. MANUAL EVALUATION
# ============================================================

def cohens_kappa(
    first: list[str],
    second: list[str],
) -> float:

    n = len(first)

    if n == 0:
        return 0.0

    observed = sum(
        a == b
        for a, b in zip(first, second)
    ) / n

    count_first = Counter(first)
    count_second = Counter(second)

    expected = sum(
        count_first[tag] * count_second[tag]
        for tag in set(first) | set(second)
    ) / (n * n)

    return (
        (observed - expected) / (1 - expected)
        if expected < 1 else 1.0
    )


def evaluate_manual(
    eval_dir: Path,
    tagger: AmharicTagger,
    annotator: str,
    second: str | None = None,
) -> dict:

    tagset = set(tagger.model.tags)

    gold = read_gold(
        eval_dir / "manual_annotation.csv",
        tagset,
    )

    prediction_file = (
        eval_dir / "model_predictions_for_sample.csv"
    )

    with prediction_file.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        predictions = list(
            csv.DictReader(file)
        )

    gold_tags = []
    predicted_tags = []
    unknown_flags = []
    error_rows = []

    for row in predictions:

        key = (
            row["Sentence ID"],
            row["Token index"],
        )

        if key not in gold:
            raise ValueError(
                f"Token {key} is missing from manual annotations."
            )

        gold_word, gold_tag = gold[key]

        if gold_word != row["Word"]:
            raise ValueError(
                f"Word mismatch at {key}: "
                f"'{gold_word}' vs '{row['Word']}'."
            )

        predicted_tag = row["Predicted tag"]

        gold_tags.append(gold_tag)
        predicted_tags.append(predicted_tag)

        unknown_flags.append(
            row["Unknown word"].strip().lower()
            in ("true", "1", "yes")
        )

        if gold_tag != predicted_tag:

            error_rows.append({
                "Sentence ID": row["Sentence ID"],
                "Token index": row["Token index"],
                "Word": row["Word"],
                "Gold tag": gold_tag,
                "Predicted tag": predicted_tag,
                "Unknown word": row["Unknown word"],
                "Possible cause": (
                    "Unknown word / vocabulary coverage"
                    if unknown_flags[-1]
                    else "Needs manual investigation"
                ),
                "Explanation": "",
                "Suggested improvement": "",
            })

    if not gold_tags:
        raise ValueError("No annotated tokens found.")

    # Overall accuracy and per-tag metrics.
    overall_accuracy = accuracy(
        gold_tags,
        predicted_tags,
    )

    metrics, macro_f1, weighted_f1 = per_tag_metrics(
        gold_tags,
        predicted_tags,
        labels=sorted(tagset),
    )

    # Known/unknown accuracy.
    known_pairs = [
        (g, p)
        for g, p, unknown in zip(
            gold_tags,
            predicted_tags,
            unknown_flags,
        )
        if not unknown
    ]

    unknown_pairs = [
        (g, p)
        for g, p, unknown in zip(
            gold_tags,
            predicted_tags,
            unknown_flags,
        )
        if unknown
    ]

    known_accuracy = (
        accuracy(
            [x[0] for x in known_pairs],
            [x[1] for x in known_pairs],
        )
        if known_pairs else None
    )

    unknown_accuracy = (
        accuracy(
            [x[0] for x in unknown_pairs],
            [x[1] for x in unknown_pairs],
        )
        if unknown_pairs else None
    )

    result = {
        "annotator": annotator,
        "sentences": len({
            row["Sentence ID"]
            for row in predictions
        }),
        "tokens": len(gold_tags),
        "accuracy": overall_accuracy,
        "known_tokens": len(known_pairs),
        "known_accuracy": known_accuracy,
        "unknown_tokens": len(unknown_pairs),
        "unknown_accuracy": unknown_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    if second:

        second_gold = read_gold(
            Path(second),
            tagset,
        )

        common_keys = [
            key for key in gold
            if key in second_gold
        ]

        first_tags = [
            gold[key][1]
            for key in common_keys
        ]

        second_tags = [
            second_gold[key][1]
            for key in common_keys
        ]

        result["second_annotator"] = {
            "file": second,
            "tokens_compared": len(common_keys),
            "raw_agreement": accuracy(
                first_tags,
                second_tags,
            ) if common_keys else None,
            "cohens_kappa": cohens_kappa(
                first_tags,
                second_tags,
            ),
        }

    else:

        result["second_annotator"] = (
            "No second annotator supplied."
        )

    eval_dir.mkdir(parents=True, exist_ok=True)

    # Per-tag metrics.
    if metrics:

        write_delimited(
            eval_dir / "gpac_per_tag_metrics.csv",
            list(metrics[0].keys()),
            metrics,
            ",",
        )

    # Incorrect predictions.
    error_columns = [
        "Sentence ID",
        "Token index",
        "Word",
        "Gold tag",
        "Predicted tag",
        "Unknown word",
        "Possible cause",
        "Explanation",
        "Suggested improvement",
    ]

    write_delimited(
        eval_dir / "gpac_manual_errors.csv",
        error_columns,
        error_rows,
        ",",
    )

    # Confusion matrix.
    save_confusion(
        gold_tags,
        predicted_tags,
        eval_dir,
        labels=sorted(tagset),
    )

    (
        eval_dir / "gpac_evaluation_summary.json"
    ).write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== GPAC MANUAL EVALUATION ==========")
    print(f"Annotator: {annotator}")
    print(f"Sentences: {result['sentences']}")
    print(f"Tokens evaluated: {result['tokens']}")
    print(f"Accuracy: {overall_accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print(f"Known-token accuracy: {known_accuracy}")
    print(f"Unknown-token accuracy: {unknown_accuracy}")

    print(f"Incorrect tokens: {len(error_rows)}")
    print(f"\nResults saved to: {eval_dir}")

    return result


# ============================================================
# 7. ERROR ANALYSIS GUIDE
# ============================================================

def create_error_analysis_guide(eval_dir: Path) -> None:

    eval_dir.mkdir(parents=True, exist_ok=True)

    guide = """
WIC AND GPAC POS TAGGING ERROR ANALYSIS
=======================================

For at least five incorrect predictions, inspect the sentence,
the word, the gold POS tag, and the predicted POS tag.

1. LEXICAL AMBIGUITY
A word may have different grammatical roles depending on context.
Improvement: add more contextually varied labelled examples.

2. UNKNOWN WORDS
A GPAC word may not exist in the WIC training vocabulary.
Improvement: increase vocabulary coverage and add representative
Amharic training examples.

3. DOMAIN SHIFT
GPAC may contain different topics, vocabulary, and writing styles
from WIC.
Improvement: add labelled GPAC examples to training data and
evaluate on a representative development set.

4. RARE POS TAGS
Some grammatical tags may have very few training examples.
Improvement: collect more examples and inspect per-tag metrics.

5. FIRST-ORDER HMM LIMITATIONS
A first-order HMM uses the previous tag and cannot directly model
long-distance grammatical relationships.
Improvement: compare with a higher-order HMM or contextual model.

6. PREPROCESSING AND TOKENIZATION
Different token boundaries, punctuation handling, or normalization
can cause incorrect predictions.
Improvement: use the same tokenizer and normalization for WIC
and GPAC.

7. SMOOTHING
The alpha parameter changes probabilities for unseen events.
Improvement: compare alpha values using validation data and select
the best configuration based on measured performance.

For every selected error, document:
- Dataset
- Sentence
- Word
- Gold tag
- Predicted tag
- Cause
- Explanation
- Practical improvement
"""

    (
        eval_dir / "error_analysis_guide.txt"
    ).write_text(
        guide.strip(),
        encoding="utf-8",
    )


# ============================================================
# 8. COMMAND LINE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Member 5: GPAC application and evaluation."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # RUN: automatic tagging.
    run_parser = subparsers.add_parser(
        "run",
        help="Automatically tag prepared GPAC sentences.",
    )

    run_parser.add_argument(
        "--gpac",
        default="data/processed/gpac_500.txt",
    )

    run_parser.add_argument(
        "--model",
        default="models/hmm_model.json",
    )

    run_parser.add_argument(
        "--output",
        default=APP_DIR,
    )

    run_parser.add_argument(
        "--n-sentences",
        type=int,
        default=500,
    )

    # PREPARE EVALUATION.
    eval_parser = subparsers.add_parser(
        "prepare-eval",
        help="Create the manual annotation sample.",
    )

    eval_parser.add_argument(
        "--app-dir",
        default=APP_DIR,
    )

    eval_parser.add_argument(
        "--output",
        default=EVAL_DIR,
    )

    eval_parser.add_argument(
        "--sample-size",
        type=int,
        default=20,
    )

    eval_parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    # EVALUATE.
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate model predictions against manual tags.",
    )

    evaluate_parser.add_argument(
        "--model",
        default="models/hmm_model.json",
    )

    evaluate_parser.add_argument(
        "--eval-dir",
        default=EVAL_DIR,
    )

    evaluate_parser.add_argument(
        "--annotator",
        required=True,
    )

    evaluate_parser.add_argument(
        "--second",
        default=None,
        help="Optional second annotator CSV file.",
    )

    args = parser.parse_args()

    if args.command == "run":

        if args.n_sentences < 1:
            parser.error("--n-sentences must be at least 1.")

        sentences, selection_log = extract_sentences(
            args.gpac,
            args.n_sentences,
        )

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        (
            output_dir / "gpac_selection_log.json"
        ).write_text(
            json.dumps(
                selection_log,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        tagger = AmharicTagger(args.model)

        tag_gpac(
            sentences,
            tagger,
            output_dir,
        )

        create_error_analysis_guide(
            Path(EVAL_DIR)
        )

        print("\nGPAC automatic tagging completed.")

    elif args.command == "prepare-eval":

        if args.sample_size < 20:
            parser.error(
                "--sample-size must be at least 20."
            )

        prepare_eval(
            Path(args.app_dir),
            Path(args.output),
            args.sample_size,
            args.seed,
        )

    elif args.command == "evaluate":

        tagger = AmharicTagger(args.model)

        evaluate_manual(
            Path(args.eval_dir),
            tagger,
            args.annotator,
            args.second,
        )


if __name__ == "__main__":
    main()
