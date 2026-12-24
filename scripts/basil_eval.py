"""Shared BASIL evaluation helpers for the anonymous reviewer package.

Model Hub usernames are not hardcoded. Metrics are computed from committed
prediction caches under caches/basil_predictions/.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "basil_sentences.csv"
OUT_DIR = ROOT / "caches" / "basil_metrics"
PRED_DIR = ROOT / "caches" / "basil_predictions"

MODELS = [
    ("biasdetector", "bias-detector (prediction cache)"),
    ("daroberta", "DA-RoBERTa-BABE-FT (prediction cache)"),
    ("deberta", "DeBERTa BABE-FT (prediction cache)"),
]

EXPECTED_ROWS = 7984


def load_joined():
    df = pd.read_csv(CSV_PATH)
    for suffix, _ in MODELS:
        pred_path = PRED_DIR / f"predictions_{suffix}.csv"
        if not pred_path.exists():
            raise SystemExit(f"Missing {pred_path}")
        pred = pd.read_csv(pred_path).rename(
            columns={"prob_biased": f"prob_{suffix}", "pred": f"pred_{suffix}"}
        )
        df = df.merge(
            pred,
            on=["triplet_uuid", "outlet_idx", "sentence_idx"],
            how="left",
            validate="one_to_one",
        )
        if df[f"pred_{suffix}"].isna().any():
            raise SystemExit(f"predictions for {suffix} don't cover every sentence")
    if len(df) != EXPECTED_ROWS:
        raise SystemExit(f"Joined frame has {len(df)} rows; expected {EXPECTED_ROWS}.")
    return df


def view_filters(df):
    return [
        ("full", pd.Series(True, index=df.index)),
        ("lex-only", (df.biased == 0) | ((df.has_lex == 1) & (df.has_inf == 0))),
        ("inf-only", (df.biased == 0) | ((df.has_inf == 1) & (df.has_lex == 0))),
        ("both-types", (df.biased == 0) | (df.has_both_types == 1)),
        ("quote-excluded", (df.biased == 0) | (df.quote_status.isin(["no_quote", "mixed"]))),
        ("quote-only", (df.biased == 0) | (df.quote_status == "all_in_quote")),
    ]
