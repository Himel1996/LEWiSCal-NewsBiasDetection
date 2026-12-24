"""Recompute BASIL classification metrics from prediction caches."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from basil_eval import MODELS, OUT_DIR, load_joined, view_filters

ROOT = Path(__file__).resolve().parents[1]


def metrics_for(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "acc": acc,
        "P": p,
        "R": r,
        "F1": f1,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def main():
    df = load_joined()
    rows = []
    for view_name, mask in view_filters(df):
        sub = df[mask]
        n = len(sub)
        pos = int(sub.biased.sum())
        for suffix, _ in MODELS:
            m = metrics_for(
                sub.biased.values,
                sub[f"pred_{suffix}"].astype(int).values,
            )
            rows.append(
                {
                    "view": view_name,
                    "model": suffix,
                    "n": n,
                    "pos": pos,
                    "pos_rate": pos / n,
                    **m,
                }
            )

    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "basil_metrics_table.recomputed.csv"
    table.to_csv(out_path, index=False)
    print(table[table.view == "full"][["model", "F1", "P", "R", "TP", "FP", "TN", "FN"]].to_string(index=False))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
