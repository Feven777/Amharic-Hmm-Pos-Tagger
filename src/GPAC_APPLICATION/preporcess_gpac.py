
from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.preprocessing.tokenizer import split_sentences, tokenize


TAG_RE = re.compile(r"<[^>]+>")
ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
WHITESPACE_RE = re.compile(r"\s+")

MIN_TOKENS = 3
MAX_TOKENS = 80
MIN_AMHARIC_SHARE = 0.5

CHUNK_SIZE = 64 * 1024


def is_usable(sentence: str) -> bool:
    tokens = tokenize(sentence)

    if not MIN_TOKENS <= len(tokens) <= MAX_TOKENS:
        return False

    word_tokens = [
        token for token in tokens
        if any(char.isalnum() for char in token)
    ]

    if not word_tokens:
        return False

    amharic_words = sum(
        1 for token in word_tokens
        if ETHIOPIC_RE.search(token)
    )

    return amharic_words / len(word_tokens) >= MIN_AMHARIC_SHARE


def preprocess_gpac(
    input_file: str,
    output_file: str,
    max_lines: int = 10000,
    max_sentences: int = 500,
) -> None:

    input_path = Path(input_file)
    output_path = Path(output_file)

    if not input_path.exists():
        raise FileNotFoundError(
            f"GPAC text file not found: {input_path}"
        )

    sentences = []
    lines_read = 0
    buffer = ""

    def process_text(text: str) -> None:
        nonlocal lines_read

        text = TAG_RE.sub(" ", text)
        text = WHITESPACE_RE.sub(" ", text).strip()

        if not text:
            return

        lines_read += 1

        for sentence in split_sentences(text):
            sentence = sentence.strip()

            if is_usable(sentence):
                sentences.append(sentence)

            if len(sentences) >= max_sentences:
                break

    # Read the large GPAC file incrementally.
    with input_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
        newline="",
    ) as file:

        while len(sentences) < max_sentences:
            chunk = file.read(CHUNK_SIZE)

            if not chunk:
                break

            buffer += chunk

            # Process complete lines whenever possible.
            while "\n" in buffer and len(sentences) < max_sentences:
                line, buffer = buffer.split("\n", 1)

                if line.strip():
                    process_text(line)

                    if lines_read >= max_lines:
                        break

            if lines_read >= max_lines:
                break

            # Handle a file containing one extremely long line.
            # Keep the buffer bounded and split at sentence boundaries.
            if len(buffer) >= CHUNK_SIZE * 4:
                process_text(buffer)
                buffer = ""

    # Process any remaining text.
    if buffer.strip() and len(sentences) < max_sentences:
        process_text(buffer)

    sentences = sentences[:max_sentences]

    if not sentences:
        raise ValueError(
            "No usable Amharic sentences were extracted. "
            "Check the GPAC file format and tokenizer."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for sentence in sentences:
            file.write(sentence + "\n")

    print("\n========== GPAC PREPROCESSING ==========")
    print(f"Input file: {input_path}")
    print(f"Non-empty chunks/lines processed: {lines_read}")
    print(f"Sentences extracted: {len(sentences)}")
    print(f"Output file: {output_path}")

    print("\nFirst five extracted sentences:")
    for index, sentence in enumerate(sentences[:5], start=1):
        print(f"{index}. {sentence}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Memory-efficient GPAC preprocessing."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="data/GPAC (1).txt",
    )

    parser.add_argument(
        "--output",
        default="data/processed/gpac_500.txt",
    )

    parser.add_argument(
        "--max-lines",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--max-sentences",
        type=int,
        default=500,
    )

    args = parser.parse_args()

    preprocess_gpac(
        input_file=args.input,
        output_file=args.output,
        max_lines=args.max_lines,
        max_sentences=args.max_sentences,
    )


if __name__ == "__main__":
    main()
