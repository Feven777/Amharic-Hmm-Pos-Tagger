from __future__ import annotations

import re
from typing import List

# Common Amharic abbreviations (e.g., ዓ.ም., ወ/ሮ, ዶ/ር)
_AMHARIC_ABBREV = r"(?:[\u1200-\u135F]{1,4}(?:[./][\u1200-\u135F]{1,4})+\.?)"

# Words and alphanumeric/decimal compounds matching WIC style (e.g., 50ሺ, በ6.8ሚሊየን, 12.5, 10,000)
_WORD_OR_NUM = (
    r"(?:[\u1200-\u135F\u1369-\u137CA-Za-z0-9]+"
    r"(?:[.,/:-]\d+[\u1200-\u135F\u1369-\u137CA-Za-z0-9]*|[-'][\u1200-\u135F\u1369-\u137CA-Za-z0-9]+)*)"
)

# Individual Ethiopic punctuation marks (U+1360..U+1368) or ASCII/Unicode punctuation
_PUNCT = r"(?:[\u1360-\u1368]|[^\s\u1200-\u135F\u1369-\u137CA-Za-z0-9])"

TOKEN_PATTERN_WITH_ABBREV = re.compile(f"{_AMHARIC_ABBREV}|{_WORD_OR_NUM}|{_PUNCT}")
TOKEN_PATTERN_SIMPLE = re.compile(f"{_WORD_OR_NUM}|{_PUNCT}")

SENTENCE_END_RE = re.compile(r"(?<=[።፧?!])\s+|\n+")


def tokenize(text: str, keep_abbreviations: bool = True) -> List[str]:
    """Tokenize raw Amharic text matching WIC conventions."""
    if not text or not text.strip():
        return []
    pattern = TOKEN_PATTERN_WITH_ABBREV if keep_abbreviations else TOKEN_PATTERN_SIMPLE
    return pattern.findall(text.strip())


def split_sentences(text: str) -> List[str]:
    """Split raw Amharic text into non-empty sentence strings."""
    if not text or not text.strip():
        return []
    return [s.strip() for s in SENTENCE_END_RE.split(text.strip()) if s.strip()]