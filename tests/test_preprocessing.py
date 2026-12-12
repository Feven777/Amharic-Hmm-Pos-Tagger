from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

from src.preprocessing import load_tsv_sentences, split_sentences, tokenize
from src.preprocessing.preprocess_wic import (
    PreprocessingConfig,
    parse_wic_vertical,
    run_pipeline,
    split_articles,
)


def _create_sample_wic_gz(path: Path, n_articles: int = 10) -> Path:
    lines: list[str] = []
    for i in range(1, n_articles + 1):
        lines.append(f'<doc id="mes01a{i}.htm">')
        lines.append("<title>")
        lines.append(f"ልዩ\tADJ\tlyu")
        lines.append(f"ፕሮጀክት{i}\tN\tprojekt{i}")
        lines.append("።\tPUNC\t::")
        lines.append("</title>")
        lines.append('<dateline place="አዳማ" month="መስከረም" date="1/1994/(WIC)/" />')
        lines.append("በ6.8ሚሊየን\tNUMP\tbe6.8miliyen")
        lines.append('"\tPUNC\t"')
        lines.append("ተገለጸ\tV\ttegeleSe")
        lines.append("።\tPUNC\t::")
        if i == 1:
            # Malformed lines matching real WIC anomalies
            lines.append("።\t::")              # 2 columns (missing POS tag)
            lines.append("\tPUNC\t")           # empty word
            lines.append("ቃል\t\tqal")          # empty tag
            lines.append("EXTRA\tN\tx\ty")     # 4 columns
            lines.append("አዲስ\tADJ\tadis")
            lines.append("።\tPUNC\t::")

    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def test_parse_wic_real_format_and_malformed_logging(tmp_path: Path) -> None:
    raw_file = _create_sample_wic_gz(tmp_path / "wic.vert.gz", n_articles=10)
    cfg = PreprocessingConfig(
        input_path=raw_file,
        output_dir=tmp_path / "out",
        report_dir=tmp_path / "rep",
        expected_cols=3,
    )
    articles, log = parse_wic_vertical(cfg)

    assert len(articles) == 10
    # Article 1 has title + body sent 1 + body sent 2 = 3 sentences
    assert len(articles[0].sentences) == 3
    assert articles[0].sentences[0] == [("ልዩ", "ADJ"), ("ፕሮጀክት1", "N"), ("።", "PUNC")]
    assert articles[0].sentences[1] == [("በ6.8ሚሊየን", "NUMP"), ('"', "PUNC"), ("ተገለጸ", "V"), ("።", "PUNC")]
    assert articles[0].sentences[2] == [("አዲስ", "ADJ"), ("።", "PUNC")]

    counts = log["counts"]
    assert counts["malformed_too_few_columns_dropped"] == 1
    assert counts["malformed_empty_word_dropped"] == 1
    assert counts["malformed_empty_tag_dropped"] == 1
    assert counts["malformed_extra_columns_dropped"] == 1
    assert log["structural_tag_counts"]["<dateline/>"] == 10


def test_article_split_no_leakage(tmp_path: Path) -> None:
    raw_file = _create_sample_wic_gz(tmp_path / "wic.vert.gz", n_articles=10)
    cfg = PreprocessingConfig(raw_file, tmp_path / "out", tmp_path / "rep", expected_cols=3)
    articles, _ = parse_wic_vertical(cfg)
    splits = split_articles(articles, seed=42)

    assert len(splits["train"]) == 8
    assert len(splits["val"]) == 1
    assert len(splits["test"]) == 1

    ids = [{a.article_id for a in splits[k]} for k in ("train", "val", "test")]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])


def test_pipeline_reproducibility_and_outputs(tmp_path: Path) -> None:
    raw_file = _create_sample_wic_gz(tmp_path / "wic.vert.gz", n_articles=10)
    out1, rep1 = tmp_path / "out1", tmp_path / "rep1"
    out2, rep2 = tmp_path / "out2", tmp_path / "rep2"

    run_pipeline(PreprocessingConfig(raw_file, out1, rep1, seed=42))
    run_pipeline(PreprocessingConfig(raw_file, out2, rep2, seed=42))

    for split in ("train.tsv", "val.tsv", "test.tsv"):
        assert (out1 / split).read_bytes() == (out2 / split).read_bytes()

    train_sents = load_tsv_sentences(out1 / "train.tsv")
    assert len(train_sents) >= 16
    for words, tags in train_sents:
        assert len(words) == len(tags) and len(words) > 0

    summary_df = pd.read_csv(rep1 / "corpus_summary.csv")
    assert list(summary_df["subset"]) == ["train", "val", "test", "overall"]
    tag_df = pd.read_csv(rep1 / "tag_inventory.csv")
    assert abs(tag_df["share_pct"].sum() - 100.0) < 0.01

    log_data = json.loads((rep1 / "preprocessing_log.json").read_text(encoding="utf-8"))
    assert log_data["random_seed"] == 42


def test_tokenizer_wic_compounds() -> None:
    text = "በ6.8ሚሊየን ብር 50ሺ ነዋሪዎች በ2018 ዓ.ም. ተጠቃሚ ሆኑ።"
    assert tokenize(text) == ["በ6.8ሚሊየን", "ብር", "50ሺ", "ነዋሪዎች", "በ2018", "ዓ.ም.", "ተጠቃሚ", "ሆኑ", "።"]
    assert split_sentences("ሰላም ነው። እንዴት ነህ?") == ["ሰላም ነው።", "እንዴት ነህ?"]