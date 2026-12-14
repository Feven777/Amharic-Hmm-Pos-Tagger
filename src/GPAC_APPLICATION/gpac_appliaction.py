from __future__ import annotations

import argparse
import csv
import gzip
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
MIN_TOKENS, MAX_TOKENS = 3, 80
MIN_AMHARIC_SHARE = 0.5  # share of word tokens written in Ethiopic script
TAG_RE = re.compile(r"<[^>]+>")
ETHIOPIC_RE = re.compile(r"[\u1200-\u135f]")


# ============================================================ 1. extraction
def iter_gpac_lines(path: str | Path) -> Iterator[str]:
    """Stream the raw GPAC file line by line (plain text or .gz), tags stripped."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GPAC corpus not found: {path}")
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = TAG_RE.sub(" ", line)  # drop any XML/HTML markup
            line = re.sub(r"\s+", " ", line).strip()
            if line:
                yield line


def is_usable(sentence: str) -> bool:
    toks = tokenize(sentence)
    if not MIN_TOKENS <= len(toks) <= MAX_TOKENS:
        return False
    words = [t for t in toks if any(c.isalnum() for c in t)]
    if not words:
        return False
    amharic = sum(1 for t in words if ETHIOPIC_RE.search(t))
    return amharic / len(words) >= MIN_AMHARIC_SHARE


def extract_sentences(path: str | Path, n: int, seed: int) -> tuple[list[str], dict]:
    """Segment GPAC with the Task 1 sentence splitter and sample `n` usable sentences.

    Reservoir sampling with a fixed seed -> uniform random sample over the WHOLE
    file in one streaming pass, reproducible, independent of file order/size.
    """
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen = 0
    lines = 0
    for line in iter_gpac_lines(path):
        lines += 1
        for sent in split_sentences(line):
            if not is_usable(sent):
                continue
            seen += 1
            if len(reservoir) < n:
                reservoir.append(sent)
            else:
                j = rng.randrange(seen)
                if j < n:
                    reservoir[j] = sent
    if len(reservoir) < 500:
        raise ValueError(f"Only {len(reservoir)} usable sentences found; the assignment needs >= 500.")
    log = {
        "gpac_path": str(path), "random_seed": seed, "lines_read": lines,
        "usable_sentences_in_corpus": seen, "sentences_sampled": len(reservoir),
        "segmentation": "src.preprocessing.tokenizer.split_sentences (after '።', '፧', '?', '!' or newline)",
        "tokenisation": "src.preprocessing.tokenizer.tokenize (identical to Task 1 / Task 4)",
        "selection_rules": f"{MIN_TOKENS}-{MAX_TOKENS} tokens; >= {MIN_AMHARIC_SHARE:.0%} of word tokens "
                           "contain Ethiopic script; markup tags removed; uniform reservoir sample.",
    }
    return reservoir, log


# ============================================================ 2. application
def write_delimited(path: Path, fieldnames, rows, delimiter: str) -> None:
    # BOM only for CSV (so Excel detects UTF-8); TSV stays plain UTF-8.
    with path.open("w", encoding="utf-8-sig" if delimiter == "," else "utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)


def tag_gpac(sentences: list[str], tagger: AmharicTagger, out: Path) -> list[dict]:
    """Tag with the shared tagger and save the APPLICATION outputs."""
    out.mkdir(parents=True, exist_ok=True)
    required, detailed = [], []
    unknown = Counter()
    total = unk_total = 0
    for sid, sentence in enumerate(sentences, 1):
        for i, (word, tag, symbol, is_unk) in enumerate(tagger.tag_sentence(sentence), 1):
            required.append({"Sentence ID": sid, "Word": word, "Predicted tag": tag})
            detailed.append({"Sentence ID": sid, "Token index": i, "Word": word,
                             "Predicted tag": tag, "Unknown word": is_unk,
                             "Observation symbol": symbol, "Sentence": sentence})
            total += 1
            if is_unk:
                unk_total += 1
                unknown[word] += 1

    cols = ["Sentence ID", "Word", "Predicted tag"]  # exactly the columns the spec asks for
    write_delimited(out / "gpac_tagged.csv", cols, required, ",")
    write_delimited(out / "gpac_tagged.tsv", cols, required, "\t")
    write_delimited(out / "gpac_tagged_detailed.tsv", list(detailed[0]), detailed, "\t")
    with (out / "gpac_unknown_words.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["word", "frequency"])
        w.writerows(unknown.most_common())

    m = tagger.model
    tag_dist = Counter(r["Predicted tag"] for r in required)
    summary = {
        "sentences": len(sentences), "tokens": total,
        "unknown_tokens": unk_total, "unknown_token_share": unk_total / total,
        "unknown_types": len(unknown), "distinct_types": len({r["Word"] for r in required}),
        "most_frequent_unknown_words": unknown.most_common(25),
        "predicted_tag_distribution": tag_dist.most_common(),
        "model": {"alpha": m.alpha, "k": m.rare_word_threshold, "unk_mode": m.unk_mode, "vocab": len(m.vocabulary)},
    }
    (out / "gpac_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GPAC application: {len(sentences)} sentences, {total:,} tokens, "
          f"{unk_total:,} unknown ({unk_total / total:.2%}), {len(unknown):,} unknown types")
    print(f"Saved to {out}")
    return detailed


# ============================================================ 3. manual-evaluation sample
def prepare_eval(app_dir: Path, eval_dir: Path, n: int, seed: int) -> None:
    """Draw n sentences from the application output for a human to tag.

    The annotation sheet deliberately has NO predicted tags, so the annotator is
    not anchored on the model; predictions are stored in a separate file.
    """
    detailed = app_dir / "gpac_tagged_detailed.tsv"
    if not detailed.exists():
        raise FileNotFoundError(f"{detailed} not found - run the `run` command first.")
    with detailed.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    ids = sorted({int(r["Sentence ID"]) for r in rows})
    if len(ids) < n:
        raise ValueError(f"Need at least {n} sentences, have {len(ids)}")
    chosen = set(random.Random(seed).sample(ids, n))
    sample = [r for r in rows if int(r["Sentence ID"]) in chosen]

    eval_dir.mkdir(parents=True, exist_ok=True)
    cols = ["Sentence ID", "Token index", "Word", "Gold tag"]
    write_delimited(eval_dir / "manual_annotation.csv", cols,
                    [{"Sentence ID": r["Sentence ID"], "Token index": r["Token index"],
                      "Word": r["Word"], "Gold tag": ""} for r in sample], ",")
    write_delimited(eval_dir / "model_predictions_for_sample.csv",
                    ["Sentence ID", "Token index", "Word", "Predicted tag", "Unknown word", "Sentence"],
                    [{k: r[k] for k in ("Sentence ID", "Token index", "Word", "Predicted tag", "Unknown word", "Sentence")}
                     for r in sample], ",")
    print(f"Selected {n} sentences ({len(sample)} tokens).")
    print(f"Annotate the `Gold tag` column of {eval_dir / 'manual_annotation.csv'} using the WIC tagset "
          "(see reports/preprocessing/tag_inventory.csv), then run the `evaluate` command.")


def _read_gold(path: Path, tagset: set[str]) -> dict[tuple[str, str], tuple[str, str]]:
    gold = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        for line_no, r in enumerate(csv.DictReader(fh), start=2):
            tag = (r.get("Gold tag") or "").strip()
            if not tag:
                raise ValueError(f"{path}:{line_no}: empty `Gold tag` - annotate every token first.")
            if tag not in tagset:
                raise ValueError(f"{path}:{line_no}: '{tag}' is not a WIC tag ({sorted(tagset)}).")
            gold[(r["Sentence ID"], r["Token index"])] = (r["Word"], tag)
    return gold


def cohens_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[t] * cb[t] for t in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def evaluate_manual(eval_dir: Path, tagger: AmharicTagger, annotator: str, second: str | None) -> dict:
    tagset = set(tagger.model.tags)
    gold = _read_gold(eval_dir / "manual_annotation.csv", tagset)
    with (eval_dir / "model_predictions_for_sample.csv").open(encoding="utf-8-sig", newline="") as fh:
        preds = list(csv.DictReader(fh))

    g, p, unk, rows = [], [], [], []
    for r in preds:
        key = (r["Sentence ID"], r["Token index"])
        if key not in gold:
            raise ValueError(f"Token {key} missing from the annotation file.")
        word, tag = gold[key]
        if word != r["Word"]:
            raise ValueError(f"Word mismatch at {key}: annotated '{word}' vs predicted '{r['Word']}'.")
        g.append(tag); p.append(r["Predicted tag"]); unk.append(r["Unknown word"] == "True")
        rows.append({**r, "Gold tag": tag})

    metrics, macro, weighted = per_tag_metrics(g, p)
    known = [(a, b) for a, b, u in zip(g, p, unk) if not u]
    unkn = [(a, b) for a, b, u in zip(g, p, unk) if u]
    result = {
        "annotator": annotator,
        "sentences": len({r["Sentence ID"] for r in preds}), "tokens": len(g),
        "accuracy": accuracy(g, p),
        "known_accuracy": accuracy(*zip(*known)) if known else None, "known_tokens": len(known),
        "unknown_accuracy": accuracy(*zip(*unkn)) if unkn else None, "unknown_tokens": len(unkn),
        "macro_f1": macro, "weighted_f1": weighted,
        "macro_f1_note": "macro over tags occurring in gold or predictions of this small sample",
    }
    if second:
        gold2 = _read_gold(Path(second), tagset)
        keys = [k for k in gold if k in gold2]
        a1, a2 = [gold[k][1] for k in keys], [gold2[k][1] for k in keys]
        result["agreement"] = {"second_annotation_file": second, "tokens_compared": len(keys),
                               "raw_agreement": accuracy(a1, a2), "cohens_kappa": cohens_kappa(a1, a2)}
    else:
        result["agreement"] = "No second annotator supplied - state this limitation in the report."

    eval_dir.mkdir(parents=True, exist_ok=True)
    with (eval_dir / "gpac_per_tag_metrics.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    write_delimited(eval_dir / "gpac_manual_errors.csv",
                    ["Sentence ID", "Token index", "Word", "Gold tag", "Predicted tag", "Unknown word", "Sentence"],
                    [{k: r[k] for k in ("Sentence ID", "Token index", "Word", "Gold tag", "Predicted tag", "Unknown word", "Sentence")}
                     for r in rows if r["Gold tag"] != r["Predicted tag"]], ",")
    save_confusion(g, p, eval_dir)
    (eval_dir / "gpac_evaluation_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GPAC manual sample ({result['sentences']} sentences, {result['tokens']} tokens, annotator: {annotator})")
    print(f"  accuracy {result['accuracy']:.4f}   macro F1 {macro:.4f}   weighted F1 {weighted:.4f}")
    return result


# ============================================================ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="APPLICATION: extract and automatically tag GPAC sentences")
    r.add_argument("--gpac", required=True, help="raw GPAC text file (.txt or .gz)")
    r.add_argument("--model", default="models/hmm_model.json")
    r.add_argument("--output", default=APP_DIR)
    r.add_argument("--n-sentences", type=int, default=1000, help="sample size (>= 500)")
    r.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("prepare-eval", help="EVALUATION: draw the sentences a human must tag")
    e.add_argument("--app-dir", default=APP_DIR)
    e.add_argument("--output", default=EVAL_DIR)
    e.add_argument("--sample-size", type=int, default=20, help="at least 20")
    e.add_argument("--seed", type=int, default=42)

    v = sub.add_parser("evaluate", help="EVALUATION: compare predictions with the manual tags")
    v.add_argument("--model", default="models/hmm_model.json")
    v.add_argument("--eval-dir", default=EVAL_DIR)
    v.add_argument("--annotator", required=True, help="who annotated (reported in the summary)")
    v.add_argument("--second", help="second annotator's file (same format) for an agreement check")

    a = ap.parse_args()
    if a.command == "run":
        if a.n_sentences < 500:
            ap.error("--n-sentences must be >= 500 (spec Task 6)")
        sentences, log = extract_sentences(a.gpac, a.n_sentences, a.seed)
        Path(a.output).mkdir(parents=True, exist_ok=True)
        (Path(a.output) / "gpac_selection_log.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        tag_gpac(sentences, AmharicTagger(a.model), Path(a.output))
    elif a.command == "prepare-eval":
        if a.sample_size < 20:
            ap.error("--sample-size must be >= 20 (spec Task 6)")
        prepare_eval(Path(a.app_dir), Path(a.output), a.sample_size, a.seed)
    else:
        evaluate_manual(Path(a.eval_dir), AmharicTagger(a.model), a.annotator, a.second)


if __name__ == "__main__":
    main()
