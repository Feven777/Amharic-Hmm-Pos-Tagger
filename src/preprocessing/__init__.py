from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from .tokenizer import split_sentences, tokenize

Sentence = Tuple[List[str], List[str]]  # (words, tags)


def load_tsv_sentences(path: str | Path) -> List[Sentence]:
    """Load a processed TSV split into a list of (words, tags) sentence pairs."""
    sentences: List[Sentence] = []
    current_id: str | None = None
    words: List[str] = []
    tags: List[str] = []

    with Path(path).open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return sentences

        for line_no, raw_line in enumerate(fh, start=2):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(
                    f"Malformed TSV line {line_no} in {path}: expected 3 columns, got {len(parts)}"
                )
            sent_id, word, tag = parts
            if current_id is None:
                current_id = sent_id
            elif sent_id != current_id:
                sentences.append((words, tags))
                words, tags = [], []
                current_id = sent_id
            words.append(word)
            tags.append(tag)

    if words:
        sentences.append((words, tags))
    return sentences


__all__ = ["Sentence", "load_tsv_sentences", "tokenize", "split_sentences"]