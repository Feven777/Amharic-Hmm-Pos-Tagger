
from __future__ import annotations

import argparse
import csv
import gzip
import math
import random
import re
from collections import Counter
from pathlib import Path

from src.preprocessing import load_tsv_sentences
from src.hmm.train_hmm import (
    build_model,
    load_model,
    save_model,
)

UNK = "<UNK>"

# ============================================================
# 1. CORPUS READING AND SENTENCE EXTRACTION
# ============================================================

def read_gpac_file(file_path: str) -> str:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"GPAC corpus not found: {path}")

    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as file:
            text = file.read()
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    # Remove XML/HTML tags if present.
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalize whitespace without removing sentence boundaries.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)

    return text


def tokenize(sentence: str) -> list[str]:
    """
    Tokenize Amharic words, numbers, English words and punctuation.

    Keep this tokenization consistent with the tokenizer used
    when preparing the WIC training data.
    """
    pattern = (
        r"[\u1200-\u137F]+"
        r"|[A-Za-z]+(?:['’-][A-Za-z]+)*"
        r"|\d+(?:[.,]\d+)*"
        r"|[።፣፤፥፦፧፨!?.,;:()\[\]{}\"'“”‘’\-]"
    )

    return re.findall(pattern, sentence)


def extract_gpac_sentences(text: str) -> list[str]:
    """
    Extract sentences from GPAC.

    Supports:
    - One sentence per line.
    - Paragraphs containing multiple sentences.
    - Amharic sentence punctuation.
    """
    sentences = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        parts = re.split(r"(?<=[።፧!?])\s*", line)

        for part in parts:
            sentence = part.strip()

            if sentence and tokenize(sentence):
                sentences.append(sentence)

    return sentences


def prepare_gpac(gpac_path: str, minimum: int = 500) -> list[str]:
    text = read_gpac_file(gpac_path)
    sentences = extract_gpac_sentences(text)

    if len(sentences) < minimum:
        raise ValueError(
            f"Only {len(sentences)} sentences were extracted. "
            f"The assignment requires at least {minimum}. "
            "Check the GPAC file format and sentence extraction."
        )

    print(f"GPAC sentences extracted: {len(sentences)}")

    return sentences


# ============================================================
# 2. LOAD OR TRAIN THE TEAM'S HMM MODEL
# ============================================================

def get_hmm_model(
    train_path: str,
    model_path: str,
    alpha: float = 0.1,
    k: int = 1,
):
    model_file = Path(model_path)

    if model_file.exists():
        print(f"Loading trained HMM model: {model_file}")
        return load_model(model_file)

    print("No saved HMM model found. Training from WIC training data...")

    train_sentences = load_tsv_sentences(train_path)

    model = build_model(
        train_sentences,
        alpha=alpha,
        k=k,
    )

    save_model(model, model_file)

    print(f"Trained HMM model saved to: {model_file}")

    return model


# ============================================================
# 3. UNKNOWN-WORD MAPPING
# ============================================================

def map_gpac_tokens(
    tokens: list[str],
    vocabulary: set[str],
) -> tuple[list[str], list[bool]]:
    """
    Map GPAC words absent from the retained training vocabulary
    to the HMM's reserved <UNK> symbol.

    Returns:
        mapped tokens
        unknown-word indicators
    """
    mapped_tokens = []
    unknown_flags = []

    for word in tokens:
        is_unknown = word not in vocabulary

        mapped_tokens.append(UNK if is_unknown else word)
        unknown_flags.append(is_unknown)

    return mapped_tokens, unknown_flags


# ============================================================
# 4. VITERBI DECODING
# ============================================================

def viterbi_decode(tokens: list[str], model) -> list[str]:
    """
    First-order HMM Viterbi decoding.

    Uses the actual model parameters from src.hmm.train_hmm:
        model.pi
        model.transition
        model.emission_log_probability()
    """
    if not tokens:
        return []

    tags = model.tags

    if not tags:
        raise ValueError("The trained HMM contains no POS tags.")

    # Initial probabilities.
    scores = {}
    backpointers = []

    for tag in tags:
        initial_probability = model.pi[tag]

        scores[tag] = (
            math.log(initial_probability)
            + model.emission_log_probability(tag, tokens[0])
        )

    # Process remaining words.
    for position in range(1, len(tokens)):
        current_scores = {}
        current_backpointers = {}

        word = tokens[position]

        for current_tag in tags:
            emission_score = model.emission_log_probability(
                current_tag,
                word,
            )

            best_score = float("-inf")
            best_previous_tag = None

            for previous_tag in tags:
                transition_probability = model.transition[
                    previous_tag
                ][current_tag]

                score = (
                    scores[previous_tag]
                    + math.log(transition_probability)
                    + emission_score
                )

                if score > best_score:
                    best_score = score
                    best_previous_tag = previous_tag

            current_scores[current_tag] = best_score
            current_backpointers[current_tag] = best_previous_tag

        scores = current_scores
        backpointers.append(current_backpointers)

    # Select the best final tag.
    best_final_tag = max(scores, key=scores.get)

    # Backtrack to recover the best tag sequence.
    predicted_tags = [best_final_tag]
    current_tag = best_final_tag

    for pointer in reversed(backpointers):
        current_tag = pointer[current_tag]
        predicted_tags.append(current_tag)

    predicted_tags.reverse()

    return predicted_tags


# ============================================================
# 5. AUTOMATICALLY TAG GPAC
# ============================================================

def tag_gpac(
    sentences: list[str],
    model,
    output_dir: str,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    vocabulary = set(model.vocabulary)

    tagged_rows = []
    unknown_counts = Counter()

    total_tokens = 0
    unknown_tokens = 0

    print("\nApplying integrated HMM tagger to GPAC...")

    for sentence_id, sentence in enumerate(sentences, start=1):
        original_tokens = tokenize(sentence)

        if not original_tokens:
            continue

        mapped_tokens, unknown_flags = map_gpac_tokens(
            original_tokens,
            vocabulary,
        )

        predicted_tags = viterbi_decode(
            mapped_tokens,
            model,
        )

        if len(predicted_tags) != len(original_tokens):
            raise ValueError(
                f"Prediction length mismatch in sentence {sentence_id}."
            )

        for token_index, (word, tag, is_unknown) in enumerate(
            zip(original_tokens, predicted_tags, unknown_flags),
            start=1,
        ):
            total_tokens += 1

            if is_unknown:
                unknown_tokens += 1
                unknown_counts[word] += 1

            tagged_rows.append({
                "sentence_id": sentence_id,
                "sentence": sentence,
                "token_index": token_index,
                "word": word,
                "predicted_tag": tag,
                "is_unknown": is_unknown,
            })

    # Save tagged output as CSV.
    csv_path = output / "gpac_tagged_output.csv"

    fields = [
        "sentence_id",
        "sentence",
        "token_index",
        "word",
        "predicted_tag",
        "is_unknown",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(tagged_rows)

    # Save tagged output as TSV too.
    tsv_path = output / "gpac_tagged_output.tsv"

    with tsv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(tagged_rows)

    # Save unknown-word examples and frequencies.
    unknown_path = output / "gpac_unknown_words.csv"

    with unknown_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["word", "frequency"])

        for word, frequency in unknown_counts.most_common():
            writer.writerow([word, frequency])

    unknown_percentage = (
        (unknown_tokens / total_tokens) * 100
        if total_tokens else 0.0
    )

    # Save summary.
    summary_path = output / "gpac_summary.txt"

    with summary_path.open("w", encoding="utf-8") as file:
        file.write("GPAC APPLICATION SUMMARY\n")
        file.write("========================\n")
        file.write(f"Sentences processed: {len(sentences)}\n")
        file.write(f"Total tokens: {total_tokens}\n")
        file.write(f"Known tokens: {total_tokens - unknown_tokens}\n")
        file.write(f"Unknown tokens: {unknown_tokens}\n")
        file.write(f"Unique unknown words: {len(unknown_counts)}\n")
        file.write(
            f"Unknown-word percentage: {unknown_percentage:.2f}%\n"
        )
        file.write(f"HMM alpha: {model.alpha}\n")
        file.write(f"Rare-word threshold k: {model.rare_word_threshold}\n")
        file.write(f"Training vocabulary size: {len(vocabulary)}\n")

    print("\n========== GPAC TAGGING RESULTS ==========")
    print(f"Sentences: {len(sentences)}")
    print(f"Tokens: {total_tokens}")
    print(f"Unknown tokens: {unknown_tokens}")
    print(f"Unique unknown words: {len(unknown_counts)}")
    print(f"Unknown-word percentage: {unknown_percentage:.2f}%")

    print("\nSaved:")
    print(csv_path)
    print(tsv_path)
    print(unknown_path)
    print(summary_path)

    return tagged_rows


# ============================================================
# 6. CREATE MANUAL ANNOTATION TEMPLATE
# ============================================================

def create_manual_annotation(
    sentences: list[str],
    tagged_rows: list[dict],
    output_dir: str,
    sample_size: int = 20,
):
    """
    Randomly selects at least 20 GPAC sentences.

    The gold_tag column is left empty for manual annotation.
    Every token in each selected sentence gets its own row.
    """
    if len(sentences) < sample_size:
        raise ValueError(
            f"At least {sample_size} sentences are required for annotation."
        )

    random.seed(42)

    selected_ids = set(
        random.sample(
            range(1, len(sentences) + 1),
            sample_size,
        )
    )

    manual_rows = [
        row for row in tagged_rows
        if row["sentence_id"] in selected_ids
    ]

    output_path = Path(output_dir) / "gpac_manual_annotation.csv"

    fields = [
        "sentence_id",
        "sentence",
        "token_index",
        "word",
        "predicted_tag",
        "is_unknown",
        "gold_tag",
    ]

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in manual_rows:
            writer.writerow({
                **row,
                "gold_tag": "",
            })

    print("\n========== MANUAL ANNOTATION ==========")
    print(f"Selected sentences: {sample_size}")
    print(f"Token rows to annotate: {len(manual_rows)}")
    print(f"Annotation file: {output_path}")
    print("Fill in the gold_tag column with the correct POS labels.")


# ============================================================
# 7. MANUAL EVALUATION
# ============================================================

def evaluate_manual(
    manual_file: str,
    output_dir: str,
):
    """
    Compares model predictions against manually supplied gold tags.
    Calculates accuracy, precision, recall, F1 and confusion matrix.
    """
    rows = []

    with open(
        manual_file,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            gold = row.get("gold_tag", "").strip()
            predicted = row.get("predicted_tag", "").strip()

            if gold and predicted:
                rows.append(row)

    if not rows:
        raise ValueError(
            "No completed annotations found. "
            "Fill in the gold_tag column first."
        )

    gold_tags = [row["gold_tag"].strip() for row in rows]
    predicted_tags = [row["predicted_tag"].strip() for row in rows]

    total = len(rows)

    correct = sum(
        gold == predicted
        for gold, predicted in zip(gold_tags, predicted_tags)
    )

    accuracy = correct / total

    all_tags = sorted(set(gold_tags) | set(predicted_tags))

    metrics = []

    for tag in all_tags:
        true_positive = sum(
            gold == tag and predicted == tag
            for gold, predicted in zip(gold_tags, predicted_tags)
        )

        false_positive = sum(
            gold != tag and predicted == tag
            for gold, predicted in zip(gold_tags, predicted_tags)
        )

        false_negative = sum(
            gold == tag and predicted != tag
            for gold, predicted in zip(gold_tags, predicted_tags)
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        support = gold_tags.count(tag)

        metrics.append({
            "tag": tag,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })

    macro_f1 = (
        sum(item["f1"] for item in metrics) / len(metrics)
        if metrics else 0.0
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Save per-tag metrics.
    metrics_path = output / "gpac_evaluation_metrics.csv"

    with metrics_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "tag",
                "precision",
                "recall",
                "f1",
                "support",
            ],
        )
        writer.writeheader()
        writer.writerows(metrics)

    # Save confusion matrix.
    confusion = Counter(
        zip(gold_tags, predicted_tags)
    )

    confusion_path = output / "gpac_confusion_matrix.csv"

    with confusion_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["gold/predicted", *all_tags])

        for gold in all_tags:
            writer.writerow([
                gold,
                *[
                    confusion[(gold, predicted)]
                    for predicted in all_tags
                ],
            ])

    # Save individual incorrect predictions.
    errors_path = output / "gpac_manual_errors.csv"

    with errors_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        fields = [
            "sentence_id",
            "sentence",
            "word",
            "is_unknown",
            "gold_tag",
            "predicted_tag",
            "possible_cause",
            "explanation",
            "suggested_improvement",
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            if row["gold_tag"].strip() != row["predicted_tag"].strip():
                is_unknown = row.get("is_unknown", "").strip().lower()

                possible_cause = (
                    "Unknown word / vocabulary coverage"
                    if is_unknown in ("true", "1", "yes")
                    else "Needs manual investigation"
                )

                writer.writerow({
                    "sentence_id": row["sentence_id"],
                    "sentence": row["sentence"],
                    "word": row["word"],
                    "is_unknown": row.get("is_unknown", ""),
                    "gold_tag": row["gold_tag"],
                    "predicted_tag": row["predicted_tag"],
                    "possible_cause": possible_cause,
                    "explanation": "",
                    "suggested_improvement": "",
                })

    print("\n========== GPAC MANUAL EVALUATION ==========")
    print(f"Evaluated tokens: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nPer-tag metrics:")

    for item in metrics:
        print(
            f"{item['tag']}: "
            f"Precision={item['precision']:.3f}, "
            f"Recall={item['recall']:.3f}, "
            f"F1={item['f1']:.3f}, "
            f"Support={item['support']}"
        )

    print("\nSaved:")
    print(metrics_path)
    print(confusion_path)
    print(errors_path)


# ============================================================
# 8. WIC AND GPAC ERROR ANALYSIS
# ============================================================

def read_error_file(file_path: str, source: str) -> list[dict]:
    """
    Reads an evaluated WIC or GPAC CSV/TSV file.

    Required columns:
        sentence_id
        sentence
        word
        gold_tag
        predicted_tag

    Only incorrect predictions are returned.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Error file not found: {path}")

    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

    errors = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file, delimiter=delimiter)

        required = {
            "sentence_id",
            "sentence",
            "word",
            "gold_tag",
            "predicted_tag",
        }

        available = set(reader.fieldnames or [])

        if not required.issubset(available):
            raise ValueError(
                f"{path} must contain these columns: "
                + ", ".join(sorted(required))
            )

        for row in reader:
            gold = row["gold_tag"].strip()
            predicted = row["predicted_tag"].strip()

            if gold and predicted and gold != predicted:
                errors.append({
                    "source": source,
                    "sentence_id": row["sentence_id"],
                    "sentence": row["sentence"],
                    "word": row["word"],
                    "gold_tag": gold,
                    "predicted_tag": predicted,
                    "possible_cause": "",
                    "explanation": "",
                    "suggested_improvement": "",
                })

    return errors


def create_error_analysis(
    gpac_error_file: str,
    wic_error_file: str,
    output_dir: str,
):
    """
    Selects up to five incorrect examples from each dataset.
    The explanation and improvement columns are completed manually.
    """
    gpac_errors = read_error_file(
        gpac_error_file,
        "GPAC",
    )

    wic_errors = read_error_file(
        wic_error_file,
        "WIC",
    )

    selected_errors = (
        wic_errors[:5]
        + gpac_errors[:5]
    )

    if len(selected_errors) < 5:
        print(
            "WARNING: Fewer than five errors were found. "
            "Check that both input files contain completed gold tags."
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    error_path = output / "wic_gpac_error_analysis.csv"

    fields = [
        "source",
        "sentence_id",
        "sentence",
        "word",
        "gold_tag",
        "predicted_tag",
        "possible_cause",
        "explanation",
        "suggested_improvement",
    ]

    with error_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected_errors)

    print("\n========== WIC AND GPAC ERROR ANALYSIS ==========")
    print(f"WIC errors available: {len(wic_errors)}")
    print(f"GPAC errors available: {len(gpac_errors)}")
    print(f"Examples selected: {len(selected_errors)}")
    print(f"Saved to: {error_path}")

    print("\nComplete the cause, explanation, and improvement columns.")


# ============================================================
# 9. ERROR ANALYSIS GUIDE AND IMPROVEMENTS
# ============================================================

def create_error_analysis_guide(output_dir: str):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    guide_path = output / "error_analysis_guide.txt"

    content = """
WIC AND GPAC POS TAGGING ERROR ANALYSIS
=======================================

For each incorrect prediction, inspect the sentence and compare
the gold POS tag with the predicted POS tag.

1. LEXICAL AMBIGUITY
Cause:
A word can have different grammatical roles depending on its context.

Improvement:
Use more context during prediction and add representative
examples of ambiguous words to the training data.

2. UNKNOWN WORDS
Cause:
A GPAC word may not appear in the retained WIC training vocabulary.
It is therefore mapped to <UNK>.

Improvement:
Increase training vocabulary coverage, add more Amharic training
data, and investigate whether morphological normalization helps.

3. DOMAIN SHIFT
Cause:
WIC and GPAC may contain different topics, vocabulary, writing
styles, or sentence structures.

Improvement:
Add manually labelled GPAC examples to the training data and
evaluate on a representative GPAC development set.

4. RARE POS TAGS
Cause:
Some POS tags may have few examples in the WIC training data.

Improvement:
Collect more examples for underrepresented tags and examine
per-tag precision, recall, and F1.

5. FIRST-ORDER HMM LIMITATIONS
Cause:
A first-order HMM considers the previous POS tag, not the full
sentence context. Long-distance grammatical relationships
may therefore be missed.

Improvement:
Compare with a higher-order HMM or a contextual sequence model.

6. PREPROCESSING AND TOKENIZATION
Cause:
Different tokenization, punctuation handling, spelling variants,
or normalization between WIC and GPAC can cause mismatches.

Improvement:
Use the same preprocessing and tokenization rules for both
datasets. Inspect incorrect token boundaries.

7. SMOOTHING
Cause:
Add-alpha smoothing assigns probability to unseen events.
The selected alpha value can affect transition and emission
probabilities.

Improvement:
Compare alpha values such as 1.0, 0.1, and 0.01 using validation
data, and select the setting based on measured performance.

REPORTING:
For at least five errors, include:
- Dataset (WIC or GPAC)
- Sentence
- Word
- Gold POS tag
- Predicted POS tag
- Cause of the error
- Explanation
- Practical improvement
"""

    guide_path.write_text(content.strip(), encoding="utf-8")

    print(f"Error analysis guide saved to: {guide_path}")


# ============================================================
# 10. COMMAND-LINE INTERFACE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Member 5: GPAC Application and Error Analysis"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------------
    # RUN: extract GPAC, tag it, calculate unknown words,
    # and create the 20-sentence annotation template.
    # --------------------------------------------------------

    run_parser = subparsers.add_parser(
        "run",
        help="Extract and automatically tag GPAC sentences",
    )

    run_parser.add_argument(
        "--gpac",
        required=True,
        help="Path to the raw GPAC corpus",
    )

    run_parser.add_argument(
    "--train",
    default="data/processed/train.tsv",
)

    run_parser.add_argument(
    "--model",
    default="models/hmm_model.json",
   )

    run_parser.add_argument(
    "--output",
    default="reports/gpac",
)

    run_parser.add_argument(
        "--minimum",
        type=int,
        default=500,
    )

    run_parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
    )

    run_parser.add_argument(
        "--k",
        type=int,
        choices=[1, 2],
        default=1,
    )

    run_parser.add_argument(
        "--sample-size",
        type=int,
        default=20,
    )

    # --------------------------------------------------------
    # EVALUATE: compare manual gold tags with predictions.
    # --------------------------------------------------------

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate manually annotated GPAC sentences",
    )

    eval_parser.add_argument(
        "--manual",
        default="reports/gpac/gpac_manual_annotation.csv",
    )

    eval_parser.add_argument(
        "--output",
        default="reports/gpac",
    )

    # --------------------------------------------------------
    # ERRORS: combine WIC and GPAC incorrect predictions.
    # --------------------------------------------------------

    error_parser = subparsers.add_parser(
        "errors",
        help="Create WIC and GPAC error analysis",
    )

    error_parser.add_argument(
        "--gpac-errors",
        default="reports/gpac/gpac_manual_errors.csv",
    )

    error_parser.add_argument(
        "--wic-errors",
        required=True,
        help="WIC evaluation CSV or TSV with gold and predicted tags",
    )

    error_parser.add_argument(
        "--output",
        default="reports/gpac",
    )

    args = parser.parse_args()

    if args.command == "run":

        sentences = prepare_gpac(
            args.gpac,
            minimum=args.minimum,
        )

        model = get_hmm_model(
            train_path=args.train,
            model_path=args.model,
            alpha=args.alpha,
            k=args.k,
        )

        tagged_rows = tag_gpac(
            sentences=sentences,
            model=model,
            output_dir=args.output,
        )

        create_manual_annotation(
            sentences=sentences,
            tagged_rows=tagged_rows,
            output_dir=args.output,
            sample_size=args.sample_size,
        )

        create_error_analysis_guide(args.output)

        print("\nGPAC application completed successfully.")

    elif args.command == "evaluate":

        evaluate_manual(
            manual_file=args.manual,
            output_dir=args.output,
        )

    elif args.command == "errors":

        create_error_analysis(
            gpac_error_file=args.gpac_errors,
            wic_error_file=args.wic_errors,
            output_dir=args.output,
        )


if __name__ == "__main__":
    main()
