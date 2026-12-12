from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, TextIO, Tuple

import pandas as pd

STRUCTURAL_TAG_RE = re.compile(
    r"^\s*<(/?)([A-Za-z][A-Za-z0-9_:-]*)(\s+[^>]*?)?(/?)>\s*$"
)
ATTR_ID_RE = re.compile(r'\bid\s*=\s*["\']([^"\']+)["\']')
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\ufffd]")

TokenPair = Tuple[str, str]  # (word, pos_tag)


@dataclass
class Article:
    article_id: str
    sentences: List[List[TokenPair]] = field(default_factory=list)


@dataclass
class PreprocessingConfig:
    input_path: Path
    output_dir: Path
    report_dir: Path
    seed: int = 42
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    doc_tags: Tuple[str, ...] = ("doc", "document", "article", "text")
    sent_tags: Tuple[str, ...] = ("s", "sent", "sentence", "title")
    sentence_end_tokens: Tuple[str, ...] = ("።", "፧", "?", "!")
    word_col: int = 0
    tag_col: int = 1
    expected_cols: int = 3
    extra_col_policy: str = "drop"
    drop_utf8_corrupted_tokens: bool = True
    keep_punctuation: bool = True


def open_corpus(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def parse_wic_vertical(config: PreprocessingConfig) -> Tuple[List[Article], Dict[str, object]]:
    """Parse WIC vertical file into Article -> Sentence -> (word, tag) sequences."""
    doc_tags_lower = {t.lower() for t in config.doc_tags}
    sent_tags_lower = {t.lower() for t in config.sent_tags}
    sentence_end_set = set(config.sentence_end_tokens)

    log_counts: Counter[str] = Counter()
    structural_tag_counts: Counter[str] = Counter()

    articles: List[Article] = []
    current_article: Article | None = None
    current_sentence: List[TokenPair] = []
    auto_doc_counter = 0

    def start_implicit_article() -> None:
        nonlocal current_article, auto_doc_counter
        auto_doc_counter += 1
        current_article = Article(article_id=f"implicit_doc_{auto_doc_counter:04d}")
        log_counts["implicit_articles_created"] += 1

    def flush_sentence(reason: str) -> None:
        nonlocal current_sentence
        if current_sentence:
            if current_article is None:
                start_implicit_article()
            assert current_article is not None
            current_article.sentences.append(current_sentence)
            current_sentence = []
            log_counts[f"sentences_closed_by_{reason}"] += 1

    def flush_article() -> None:
        nonlocal current_article
        flush_sentence("article_boundary")
        if current_article is not None:
            if current_article.sentences:
                articles.append(current_article)
            else:
                log_counts["empty_articles_dropped"] += 1
            current_article = None

    with open_corpus(config.input_path) as fh:
        for raw_line in fh:
            log_counts["raw_lines_read"] += 1
            if "\ufffd" in raw_line:
                log_counts["utf8_replacement_lines_raw"] += 1

            line = raw_line.rstrip("\r\n")
            if not line.strip():
                log_counts["blank_lines_skipped"] += 1
                continue

            if "\t" not in line:
                match = STRUCTURAL_TAG_RE.match(line)
                if match:
                    closing, raw_name, attrs, self_closing = match.groups()
                    name = raw_name.lower()
                    tag_key = f"<{closing}{name}{self_closing}>"
                    structural_tag_counts[tag_key] += 1

                    if name in doc_tags_lower and not self_closing:
                        if not closing:
                            flush_article()
                            auto_doc_counter += 1
                            id_match = ATTR_ID_RE.search(attrs or "")
                            doc_id = (
                                id_match.group(1).strip()
                                if id_match
                                else f"doc_{auto_doc_counter:04d}"
                            )
                            current_article = Article(article_id=doc_id)
                        else:
                            flush_article()
                    elif name in sent_tags_lower and not self_closing:
                        flush_sentence(f"tag_{name}")
                    else:
                        log_counts["other_structural_tags_skipped"] += 1
                    continue

            parts = line.split("\t")
            if len(parts) < config.expected_cols:
                log_counts["malformed_too_few_columns_dropped"] += 1
                if parts[0].strip() in sentence_end_set:
                    flush_sentence("dropped_punct_boundary")
                continue

            if len(parts) > config.expected_cols:
                if config.extra_col_policy == "drop":
                    log_counts["malformed_extra_columns_dropped"] += 1
                    continue
                log_counts["malformed_extra_columns_truncated"] += 1

            raw_word = parts[config.word_col]
            raw_tag = parts[config.tag_col]
            word = raw_word.strip()
            tag = raw_tag.strip()

            if word != raw_word or tag != raw_tag:
                log_counts["token_or_tag_whitespace_stripped"] += 1

            if not word:
                log_counts["malformed_empty_word_dropped"] += 1
                continue
            if not tag:
                log_counts["malformed_empty_tag_dropped"] += 1
                continue

            if CONTROL_CHAR_RE.search(word) or CONTROL_CHAR_RE.search(tag):
                if config.drop_utf8_corrupted_tokens:
                    log_counts["malformed_control_or_utf8_token_dropped"] += 1
                    continue
                log_counts["control_or_utf8_token_kept"] += 1

            if current_article is None:
                start_implicit_article()

            current_sentence.append((word, tag))
            log_counts["valid_tokens_kept"] += 1

            if word in sentence_end_set:
                flush_sentence("punctuation")

    flush_article()

    seen_ids: Counter[str] = Counter()
    for art in articles:
        seen_ids[art.article_id] += 1
        if seen_ids[art.article_id] > 1:
            art.article_id = f"{art.article_id}__dup{seen_ids[art.article_id]}"
            log_counts["duplicate_article_ids_disambiguated"] += 1

    log_payload: Dict[str, object] = {
        "input_path": str(config.input_path),
        "random_seed": config.seed,
        "split_ratios": {
            "train": config.train_ratio,
            "val": config.val_ratio,
            "test": config.test_ratio,
        },
        "column_mapping": {
            "word_col": config.word_col,
            "tag_col": config.tag_col,
            "expected_cols": config.expected_cols,
            "ignored_cols": ["col_2_transliteration"],
            "extra_col_policy": config.extra_col_policy,
        },
        "decisions": {
            "article_boundaries": "Marked by <doc id=\"...\"> tags (1,065 articles; no closing </doc>).",
            "sentence_boundaries": (
                "WIC contains no <s>/</s> tags; sentences are segmented on </title>, "
                "article boundaries, and sentence-final punctuation tokens "
                f"{list(config.sentence_end_tokens)}."
            ),
            "metadata_tags": "Skipped <dateline ... /> metadata lines (contain no POS-tagged tokens).",
            "punctuation_policy": (
                "Kept all punctuation tokens with their original WIC POS tags."
                if config.keep_punctuation
                else "Dropped punctuation tokens."
            ),
            "tagset_policy": "Preserved original WIC POS tagset without merging or renaming.",
            "malformed_policy": (
                "Dropped lines with != 3 tab-separated columns (missing POS tag), "
                "empty word/tag fields, or control-character/UTF-8 corruption in word/tag."
            ),
            "split_granularity": "Article-level 80/10/10 split (no article shared across splits).",
        },
        "structural_tag_counts": dict(structural_tag_counts.most_common()),
        "counts": dict(sorted(log_counts.items())),
    }
    return articles, log_payload


def split_articles(
    articles: Sequence[Article],
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> Dict[str, List[Article]]:
    """Deterministically split articles into train/val/test without leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
    n = len(articles)
    if n < 3:
        raise ValueError(f"Need at least 3 articles to create train/val/test splits, got {n}.")

    shuffled = list(articles)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_val = max(1, round(n * val_ratio))
    n_test = max(1, round(n * test_ratio))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Not enough articles ({n}) for requested split ratios.")

    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    train_ids = {a.article_id for a in splits["train"]}
    val_ids = {a.article_id for a in splits["val"]}
    test_ids = {a.article_id for a in splits["test"]}
    assert train_ids.isdisjoint(val_ids), "Article leakage between train and val!"
    assert train_ids.isdisjoint(test_ids), "Article leakage between train and test!"
    assert val_ids.isdisjoint(test_ids), "Article leakage between val and test!"

    return splits


def write_split_tsv(articles: Sequence[Article], output_path: Path) -> None:
    """Write sentence-level TSV with columns: Sentence ID, Word, POS tag."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sent_id = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("Sentence ID\tWord\tPOS tag\n")
        for article in articles:
            for sentence in article.sentences:
                sent_id += 1
                for word, tag in sentence:
                    safe_word = word.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                    safe_tag = tag.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                    fh.write(f"{sent_id}\t{safe_word}\t{safe_tag}\n")


def compute_subset_stats(name: str, articles: Sequence[Article]) -> Dict[str, object]:
    sentences = [s for art in articles for s in art.sentences]
    words = [w for s in sentences for w, _ in s]
    tags = [t for s in sentences for _, t in s]
    n_sentences = len(sentences)
    n_tokens = len(words)
    return {
        "subset": name,
        "articles": len(articles),
        "sentences": n_sentences,
        "tokens": n_tokens,
        "word_types": len(set(words)),
        "unique_tags": len(set(tags)),
        "avg_sentence_length": round(n_tokens / n_sentences, 2) if n_sentences else 0.0,
    }


def build_tag_inventory(splits: Dict[str, List[Article]]) -> pd.DataFrame:
    per_split_counts: Dict[str, Counter[str]] = {}
    total_counts: Counter[str] = Counter()

    for split_name, arts in splits.items():
        c = Counter(t for art in arts for sent in art.sentences for _, t in sent)
        per_split_counts[split_name] = c
        total_counts.update(c)

    grand_total = sum(total_counts.values())
    rows = []
    for tag, count in total_counts.most_common():
        rows.append(
            {
                "pos_tag": tag,
                "total_count": count,
                "share_pct": round((count / grand_total) * 100.0, 4) if grand_total else 0.0,
                "train_count": per_split_counts["train"][tag],
                "val_count": per_split_counts["val"][tag],
                "test_count": per_split_counts["test"][tag],
            }
        )
    return pd.DataFrame(rows)


def run_pipeline(config: PreprocessingConfig) -> Dict[str, object]:
    articles, log_payload = parse_wic_vertical(config)
    splits = split_articles(
        articles,
        seed=config.seed,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.report_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_arts in splits.items():
        write_split_tsv(split_arts, config.output_dir / f"{split_name}.tsv")

    summary_rows = [
        compute_subset_stats("train", splits["train"]),
        compute_subset_stats("val", splits["val"]),
        compute_subset_stats("test", splits["test"]),
        compute_subset_stats("overall", articles),
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(config.report_dir / "corpus_summary.csv", index=False)

    tag_df = build_tag_inventory(splits)
    tag_df.to_csv(config.report_dir / "tag_inventory.csv", index=False)

    log_payload["summary"] = summary_rows
    log_payload["split_article_counts"] = {k: len(v) for k, v in splits.items()}
    with (config.report_dir / "preprocessing_log.json").open("w", encoding="utf-8") as fh:
        json.dump(log_payload, fh, ensure_ascii=False, indent=2)

    return log_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess raw WIC vertical corpus into article-split train/val/test TSVs."
    )
    parser.add_argument("--input", type=Path, default=Path("data/raw/wic.vert.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/preprocessing"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--word-col", type=int, default=0)
    parser.add_argument("--tag-col", type=int, default=1)
    parser.add_argument("--expected-cols", type=int, default=3)
    parser.add_argument(
        "--extra-col-policy",
        choices=("drop", "truncate"),
        default="drop",
    )
    args = parser.parse_args()

    config = PreprocessingConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
        seed=args.seed,
        word_col=args.word_col,
        tag_col=args.tag_col,
        expected_cols=args.expected_cols,
        extra_col_policy=args.extra_col_policy,
    )
    result = run_pipeline(config)

    print("Preprocessing complete.")
    print(pd.DataFrame(result["summary"]).to_string(index=False))
    print(f"\nSaved splits to  : {config.output_dir}")
    print(f"Saved reports to : {config.report_dir}")


if __name__ == "__main__":
    main()