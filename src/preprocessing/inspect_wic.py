from __future__ import annotations

import argparse
import gzip
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import TextIO

# Matches XML-like structural tags on their own line (e.g., <doc id="1">, <s>, </s>, <g/>)
STRUCTURAL_TAG_RE = re.compile(r"^\s*<(/?)([A-Za-z][A-Za-z0-9_:-]*)(?:\s+[^>]*)?(/?)>\s*$")

# Ethiopic punctuation block (U+1360..U+1368) + standard ASCII/Unicode punctuation
PUNCT_RE = re.compile(r"^[\u1360-\u1368\.,;:!?\"'()\[\]{}«»“”‘’\-—–/\\@#$%^&*_+=<>|~`]+$")


def open_corpus(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def inspect_wic(path: Path, sample_lines: int = 35, max_examples: int = 5) -> None:
    total_lines = 0
    empty_lines = 0
    replacement_char_lines = 0

    structural_counts: Counter[str] = Counter()
    structural_samples: dict[str, list[str]] = defaultdict(list)

    col_count_dist: Counter[int] = Counter()
    col_count_samples: dict[int, list[tuple[int, str]]] = defaultdict(list)

    punct_tag_counts: Counter[tuple[str, str]] = Counter()
    malformed_samples: list[tuple[int, str, str]] = []
    first_lines: list[tuple[int, str]] = []

    with open_corpus(path) as fh:
        for line_no, raw in enumerate(fh, start=1):
            total_lines += 1
            if "\ufffd" in raw:
                replacement_char_lines += 1

            line = raw.rstrip("\r\n")
            if len(first_lines) < sample_lines:
                first_lines.append((line_no, line))

            if not line.strip():
                empty_lines += 1
                continue

            if "\t" not in line:
                m = STRUCTURAL_TAG_RE.match(line)
                if m:
                    closing, tag_name, self_closing = m.groups()
                    key = f"<{closing}{tag_name}{self_closing}>"
                    structural_counts[key] += 1
                    if len(structural_samples[key]) < 2:
                        structural_samples[key].append(line.strip())
                    continue

            parts = line.split("\t")
            col_count_dist[len(parts)] += 1
            if len(col_count_samples[len(parts)]) < max_examples:
                col_count_samples[len(parts)].append((line_no, line))

            if len(parts) < 2:
                if len(malformed_samples) < 15:
                    malformed_samples.append((line_no, "missing_tab_or_tag", line))
                continue

            word, tag = parts[0].strip(), parts[1].strip()
            if not word or not tag:
                if len(malformed_samples) < 15:
                    reason = "empty_word" if not word else "empty_tag"
                    malformed_samples.append((line_no, reason, line))
                continue

            if PUNCT_RE.match(word):
                punct_tag_counts[(word, tag)] += 1

    print("=" * 72)
    print(f"WIC RAW FILE INSPECTION: {path}")
    print("=" * 72)
    print(f"Total lines                : {total_lines:,}")
    print(f"Empty / whitespace lines   : {empty_lines:,}")
    print(f"Lines with UTF-8 errors    : {replacement_char_lines:,}")

    print("\n--- First lines of file ---")
    for ln, text in first_lines:
        print(f"{ln:>4}: {text}")

    print("\n--- Structural / XML tags detected ---")
    for tag, count in structural_counts.most_common():
        example = structural_samples[tag][0]
        print(f"  {tag:<15} {count:>10,}   e.g. {example}")

    print("\n--- Tab-separated column count distribution (token lines) ---")
    for ncols, count in sorted(col_count_dist.items()):
        print(f"  {ncols} column(s): {count:>10,}")
        for ln, sample in col_count_samples[ncols][:3]:
            print(f"      line {ln}: {sample!r}")

    print("\n--- Top 25 punctuation (word, tag) pairs (assuming col 0=word, col 1=tag) ---")
    for (word, tag), count in punct_tag_counts.most_common(25):
        print(f"  {word!r:<10} -> {tag:<12} ({count:,})")

    print("\n--- Sample potential malformed lines ---")
    if not malformed_samples:
        print("  None found with basic check (check extra column counts above too).")
    else:
        for ln, reason, text in malformed_samples:
            print(f"  line {ln} [{reason}]: {text!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw WIC vertical corpus.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/wic.vert.gz"),
        help="Path to raw wic.vert.gz (or uncompressed .vert file).",
    )
    parser.add_argument("--sample-lines", type=int, default=35)
    args = parser.parse_args()
    inspect_wic(args.input, sample_lines=args.sample_lines)


if __name__ == "__main__":
    main()