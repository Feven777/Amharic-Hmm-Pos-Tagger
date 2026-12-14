"""Task 7: error analysis for the WIC test set (and GPAC, when its manual sample exists).

Every wrongly tagged token in reports/evaluation/wic_test_errors.csv is assigned ONE
primary cause from training-set statistics (heuristic, documented below), then the
script writes counts, concrete examples (sentence, gold tag, predicted tag, cause)
and the smoothing evidence to reports/evaluation/error_analysis.md.

Cause rules, applied in this order:
  1 unknown word         word is outside the retained vocabulary V (mapped to an UNK symbol)
  2 tokenisation/artefact  single non-alphanumeric symbol whose gold tag is not PUNC (WIC annotation slip),
                         or a mixed-script token (tokenisation/normalisation effect)
  3 ambiguous word       word seen in training with >= 2 different tags (context must decide)
  4 gold tag never seen  word seen in training, but never with the gold tag (lexical gap/annotation variation)
  5 first-order limit    word seen in training ONLY with the gold tag, yet the predicted tag won:
                         the previous-tag transition outweighed the lexical evidence
Rare-tag overlay: independent flag when the gold tag has < RARE_TAG_TRAIN training tokens.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.hmm.train_hmm import load_model
from src.preprocessing import load_tsv_sentences

RARE_TAG_TRAIN = 200
CAUSES = ["unknown word", "tokenisation / annotation artefact", "ambiguous word",
          "gold tag never seen with this word", "first-order limit (transition overrides lexical evidence)"]


def classify(row, word_tags, model) -> str:
    w, gold = row["word"], row["gold_tag"]
    if row["is_unknown"] in ("True", True):
        return CAUSES[0]
    if (len(w) == 1 and not w.isalnum() and gold != "PUNC") or (
            any("\u1200" <= c <= "\u137c" for c in w) and any(c.isascii() and c.isalpha() for c in w)):
        return CAUSES[1]
    seen = word_tags.get(w, Counter())
    if len(seen) >= 2 and gold in seen:
        return CAUSES[2]
    if gold not in seen:
        return CAUSES[3]
    return CAUSES[4]


def explain(cause, row, word_tags, tag_count) -> str:
    seen = word_tags.get(row["word"], Counter())
    dist = ", ".join(f"{t}:{c}" for t, c in seen.most_common(4)) or "never seen in training"
    g, p = row["gold_tag"], row["predicted_tag"]
    if cause == CAUSES[0]:
        return (f"'{row['word']}' is not in the retained vocabulary, so only its surface class is emitted; "
                f"the choice between {g} and {p} rests on affix class and neighbouring tags.")
    if cause == CAUSES[1]:
        return ("the token is a symbol or mixed-script form whose WIC gold tag looks inconsistent with the usual "
                "labelling of such tokens (annotation slip / preprocessing artefact), so no model could be expected to match it.")
    if cause == CAUSES[2]:
        return f"training tags for this word: {dist}. Both {g} and {p} are plausible; context (one previous tag) was not decisive."
    if cause == CAUSES[3]:
        return f"training tags for this word: {dist}. The gold tag {g} was never observed with it, so B(t,w) only has smoothing mass."
    return (f"training tags for this word: {dist} (gold {g} is its only/dominant tag) but the previous-tag "
            f"transition pushed Viterbi to {p}; a first-order model cannot see beyond that one tag.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--errors", default="reports/evaluation/wic_test_errors.csv")
    ap.add_argument("--train", default="data/processed/train.tsv")
    ap.add_argument("--model", default="models/hmm_model.json")
    ap.add_argument("--grid", default="reports/hmm/validation_grid.csv")
    ap.add_argument("--gpac-errors", default="reports/gpac/evaluation/gpac_manual_errors.csv")
    ap.add_argument("--gpac-summary", default="reports/gpac/application/gpac_summary.json")
    ap.add_argument("--output", default="reports/evaluation/error_analysis.md")
    ap.add_argument("--per-cause", type=int, default=3)
    args = ap.parse_args()

    model = load_model(args.model)
    train = load_tsv_sentences(args.train)
    word_tags: dict[str, Counter] = defaultdict(Counter)
    tag_count: Counter = Counter()
    for ws, ts in train:
        for w, t in zip(ws, ts):
            word_tags[w][t] += 1
            tag_count[t] += 1

    with open(args.errors, encoding="utf-8-sig", newline="") as fh:
        errors = list(csv.DictReader(fh))
    for r in errors:
        r["cause"] = classify(r, word_tags, model)
        r["rare_gold_tag"] = tag_count[r["gold_tag"]] < RARE_TAG_TRAIN

    n_err = len(errors)
    by_cause = Counter(r["cause"] for r in errors)
    rare = [r for r in errors if r["rare_gold_tag"]]
    pairs = Counter((r["gold_tag"], r["predicted_tag"]) for r in errors)

    md = ["# Error analysis (Task 7)\n",
          f"Source: `{args.errors}` - {n_err:,} wrongly tagged tokens on the WIC test set. "
          "Causes are assigned by the documented heuristic rules in `src/error_analysis.py` "
          "(training-set statistics), one primary cause per token.\n",
          "## 1. Errors by primary cause\n", "| Cause | Errors | Share |", "|---|---|---|"]
    for c in CAUSES:
        md.append(f"| {c} | {by_cause[c]:,} | {by_cause[c] / n_err:.1%} |")
    md.append(f"\nRare-tag overlay: {len(rare):,} errors ({len(rare) / n_err:.1%}) have a gold tag with fewer than "
              f"{RARE_TAG_TRAIN} training tokens.\n")

    md.append("## 2. Analysed examples\n")
    k = 0
    for cause in CAUSES:
        pool = [r for r in errors if r["cause"] == cause]
        # deterministic spread: most frequent (gold,pred) pairs first, distinct sentences
        seen_sent, picked = set(), []
        for r in sorted(pool, key=lambda r: (-pairs[(r["gold_tag"], r["predicted_tag"])], int(r["sentence_id"]), int(r["token_index"]))):
            if r["sentence_id"] in seen_sent:
                continue
            seen_sent.add(r["sentence_id"]); picked.append(r)
            if len(picked) == args.per_cause:
                break
        md.append(f"### {cause}\n")
        for r in picked:
            k += 1
            md.append(f"**Example {k}** (WIC test, sentence {r['sentence_id']}, token {r['token_index']})  ")
            md.append(f"Sentence: {r['sentence']}  ")
            md.append(f"Word: `{r['word']}` - gold **{r['gold_tag']}**, predicted **{r['predicted_tag']}**"
                      f"{' - rare gold tag' if r['rare_gold_tag'] else ''}  ")
            md.append(f"Cause: {cause}. {explain(cause, r, word_tags, tag_count)}\n")

    rare_pick = sorted(rare, key=lambda r: (tag_count[r["gold_tag"]], int(r["sentence_id"])))[:2]
    if rare_pick:
        md.append("### rare tags with few training examples\n")
        for r in rare_pick:
            k += 1
            md.append(f"**Example {k}** (WIC test, sentence {r['sentence_id']}): `{r['word']}` gold **{r['gold_tag']}** "
                      f"({tag_count[r['gold_tag']]} training tokens), predicted **{r['predicted_tag']}**. "
                      f"With so few examples, pi/A/B for {r['gold_tag']} are dominated by add-alpha mass.\n")

    md.append("## 3. Most frequent confusions\n\n| Gold | Predicted | Count |\n|---|---|---|")
    for (g, p), c in pairs.most_common(8):
        md.append(f"| {g} | {p} | {c} |")

    md.append("\n## 4. Effect of smoothing (alpha) and the unknown-word model\n")
    if Path(args.grid).exists():
        with open(args.grid, encoding="utf-8-sig", newline="") as fh:
            grid = list(csv.DictReader(fh))
        md.append("Validation accuracy from Task 2 (`" + args.grid + "`):\n")
        md.append("| unknown-word mode | k | alpha=1 | alpha=0.1 | alpha=0.01 |\n|---|---|---|---|---|")
        for mode in ("plain", "classes"):
            for kk in ("1", "2"):
                cells = {r["alpha"]: r["validation_accuracy"] for r in grid if r.get("unk_mode") == mode and r["k"] == kk}
                md.append(f"| {mode} | {kk} | {cells.get('1.0', '-')} | {cells.get('0.1', '-')} | {cells.get('0.01', '-')} |")
        md.append("\nLarge alpha flattens B: rare-but-informative events get too much mass relative to counts, "
                  "which hurts known words most; small alpha trusts the counts. The best alpha is the smallest one tried, "
                  "so an even smaller value (or a better back-off such as interpolation) might help slightly. "
                  "Surface-based unknown-word classes gave the largest single gain.\n")

    md.append("## 5. Domain shift (WIC news -> GPAC)\n")
    gs = Path(args.gpac_summary)
    if gs.exists():
        s = json.loads(gs.read_text(encoding="utf-8"))
        md.append(f"On the GPAC application sample {s['unknown_token_share']:.1%} of tokens are unknown to the model "
                  f"(WIC test: see evaluation summary), i.e. a vocabulary/domain mismatch drives GPAC errors.\n")
    else:
        md.append("GPAC output was not available when this report was generated; re-run `python run_all.py --gpac <file>` "
                  "and then `python -m src.error_analysis` to fill this section from the GPAC unknown-word share and manual errors.\n")
    gp = Path(args.gpac_errors)
    if gp.exists():
        with open(gp, encoding="utf-8-sig", newline="") as fh:
            gerr = list(csv.DictReader(fh))
        md.append(f"GPAC manual sample: {len(gerr)} wrong tokens. First examples:\n")
        for r in gerr[:5]:
            md.append(f"* `{r['Word']}` gold **{r['Gold tag']}** predicted **{r['Predicted tag']}** "
                      f"(unknown word: {r['Unknown word']}) - {r['Sentence']}")
        md.append("")

    md.append("## 6. Improvement suggestions\n")
    md += ["* **Second-order HMM** (tag trigrams, with deleted interpolation) to give transitions more context.",
           "* **Suffix/prefix-based emission for unknown words** (P(tag | suffix) back-off, as in TnT) instead of hard classes; "
           "the class model already shows the size of the gain.",
           "* **Morphological segmentation** of Amharic words (clitic prefixes such as the preposition/relative prefixes, "
           "pronominal suffixes) before tagging, because many WIC tags (NP, VP, ADJP, VREL, ...) encode attached affixes.",
           "* **Discriminative taggers** (CRF / BiLSTM-CRF / fine-tuned multilingual transformer) that use word shape and wider context.",
           "* **More and in-domain data** (annotate part of GPAC) to reduce domain shift and rare-tag sparsity."]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    with out.with_name("error_analysis_by_cause.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cause", "errors", "share"])
        for c in CAUSES:
            w.writerow([c, by_cause[c], f"{by_cause[c] / n_err:.4f}"])
    print(f"Error analysis written to {out}  ({n_err:,} errors)")
    for c in CAUSES:
        print(f"  {c:70s} {by_cause[c]:5d} {by_cause[c] / n_err:6.1%}")


if __name__ == "__main__":
    main()
