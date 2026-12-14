"""Export completed workbook annotations into the GPAC evaluation CSV schema.

The supplied workbook stores predicted tags in a separate comparison sheet.
When that sheet has complete token identifiers, this script verifies the join
by (Sentence ID, Token index, Word). If identifiers are blank, it uses the
workbook's row order only after checking the row counts and records that
assumption in an alignment metadata file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


MANUAL_SHEET = "Manual_Annotation"
COMPARISON_SHEET = "GPAC_Eval_Comparison"
PREDICTION_COLUMN = "Predicted tag (HMM)"
KEY_COLUMNS = ["Sentence ID", "Token index", "Word"]


def _normalise_key_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    missing = set(KEY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing key columns: {sorted(missing)}")
    result = frame[KEY_COLUMNS].copy()
    for column in KEY_COLUMNS:
        result[column] = result[column].astype("string").str.strip()
    return result


def export_annotations(workbook: Path, output_dir: Path, model_path: Path) -> None:
    if not workbook.is_file():
        raise FileNotFoundError(f"Workbook not found: {workbook}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    manual = pd.read_excel(workbook, sheet_name=MANUAL_SHEET)
    comparison = pd.read_excel(workbook, sheet_name=COMPARISON_SHEET)

    required_manual = set(KEY_COLUMNS + ["Sentence", "Gold tag"])
    missing = required_manual - set(manual.columns)
    if missing:
        raise ValueError(f"{MANUAL_SHEET} is missing columns: {sorted(missing)}")
    if PREDICTION_COLUMN not in comparison.columns:
        raise ValueError(f"{COMPARISON_SHEET} needs '{PREDICTION_COLUMN}'.")
    if len(manual) != len(comparison):
        raise ValueError(
            f"Row count mismatch: {len(manual)} manual rows vs "
            f"{len(comparison)} comparison rows. Refusing unsafe alignment."
        )

    if manual.empty:
        raise ValueError("The manual annotation sheet contains no token rows.")

    for column in KEY_COLUMNS + ["Gold tag"]:
        if manual[column].isna().any() or (manual[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Some values in '{column}' are empty in {MANUAL_SHEET}.")

    predictions = comparison[PREDICTION_COLUMN]
    if predictions.isna().any() or (predictions.astype(str).str.strip() == "").any():
        raise ValueError(f"Some '{PREDICTION_COLUMN}' cells are empty.")

    # Prefer a verifiable key alignment. The workbook currently may have blank
    # comparison-sheet identifiers; in that case retain its explicit row order.
    comparison_has_keys = all(column in comparison.columns for column in KEY_COLUMNS)
    keys_verified = False
    if comparison_has_keys:
        comparison_keys = _normalise_key_frame(comparison, COMPARISON_SHEET)
        manual_keys = _normalise_key_frame(manual, MANUAL_SHEET)
        comparison_keys_complete = not comparison_keys.isna().any().any() and not (
            comparison_keys.eq("").any().any()
        )
        if comparison_keys_complete:
            if not manual_keys.reset_index(drop=True).equals(
                comparison_keys.reset_index(drop=True)
            ):
                raise ValueError(
                    "Comparison-sheet token identifiers do not match the manual "
                    "annotation rows. Refusing to attach predictions to the wrong tokens."
                )
            keys_verified = True

    output_dir.mkdir(parents=True, exist_ok=True)

    gold = manual[KEY_COLUMNS + ["Gold tag"]].copy()
    gold.to_csv(output_dir / "manual_annotation.csv", index=False, encoding="utf-8-sig")

    model_data = json.loads(model_path.read_text(encoding="utf-8"))
    vocabulary = set(model_data.get("vocabulary", []))
    model_tags = set(model_data.get("tags", []))
    if not vocabulary or not model_tags:
        raise ValueError("The saved model must contain both a vocabulary and tag inventory.")

    annotated_tags = set(manual["Gold tag"].astype(str).str.strip())
    unsupported_tags = annotated_tags - model_tags
    if unsupported_tags:
        raise ValueError(
            "Manual annotations contain tags absent from the trained WIC model: "
            f"{sorted(unsupported_tags)}. Do not rename or merge tags automatically. "
            "Re-annotate using the exact tag inventory measured from the WIC corpus, "
            "or provide an explicitly justified and documented mapping."
        )

    exported_predictions = manual[KEY_COLUMNS + ["Sentence"]].copy()
    exported_predictions["Predicted tag"] = predictions.astype(str).str.strip().to_numpy()
    exported_predictions["Unknown word"] = ~exported_predictions["Word"].astype(str).isin(vocabulary)
    exported_predictions.to_csv(
        output_dir / "model_predictions_for_sample.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata = {
        "workbook": str(workbook),
        "manual_sheet": MANUAL_SHEET,
        "comparison_sheet": COMPARISON_SHEET,
        "tokens_exported": int(len(manual)),
        "sentences_exported": int(manual["Sentence ID"].nunique()),
        "prediction_alignment": "verified_by_sentence_token_word_keys" if keys_verified else "workbook_row_order_assumption",
        "warning": None if keys_verified else (
            "The comparison sheet has no complete token identifiers. Predictions were "
            "paired with manual rows by workbook row order; verify this ordering against "
            "the original annotation workflow before reporting metrics."
        ),
    }
    (output_dir / "workbook_export_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Exported {metadata['sentences_exported']} sentences / {len(manual)} tokens.")
    print(f"Gold tags: {output_dir / 'manual_annotation.csv'}")
    print(f"Predictions: {output_dir / 'model_predictions_for_sample.csv'}")
    if metadata["warning"]:
        print(f"WARNING: {metadata['warning']}")
    else:
        print("Prediction alignment verified using sentence/token/word identifiers.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", required=True)
    parser.add_argument("--output", default="reports/gpac/evaluation")
    parser.add_argument("--model", default="models/hmm_model.json")
    args = parser.parse_args()
    export_annotations(Path(args.workbook), Path(args.output), Path(args.model))


if __name__ == "__main__":
    main()
