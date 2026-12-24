#!/usr/bin/env python3
"""
Regenerate Appendix I perturbation curve figures (Figs. I.1 and I.2) with clean,
revision-history-free suptitles from the frozen curve_and_fixed_points.csv data.
Writes to overleaf_latex/{attribution_controls,true_negative_controls}_jan2027.pdf
without modifying any historical _alt artifacts.
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/arr_m9_compare/curve_and_fixed_points.csv"
OVERLEAF = ROOT / "overleaf_latex"

MODELS = ["biasdetector", "daroberta", "deberta"]
LABELS = ["BD", "DR", "Deb"]
SPECS = [
    ("original200", "attribution_controls_jan2027.pdf", "Biased-class target; 200-input BASIL cohort"),
    ("new_shared_TN100", "true_negative_controls_jan2027.pdf", "Predicted non-biased-class target; second true-negative cohort (100 shared TNs)"),
]


def main():
    points = list(csv.DictReader(DATA.open()))
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})
    styles = [
        ("shap", "#246f9c", "SHAP"),
        ("lime", "#8657a0", "LIME"),
        ("occlusion", "#36805e", "Occlusion"),
        ("random", "#c46b25", "Random"),
        ("low_abs_shap", "#888888", "Low |SHAP|"),
    ]
    for cohort, out_name, title in SPECS:
        fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.7), sharex=True, sharey=True)
        for i, intervention in enumerate(["mask_token", "word_deletion"]):
            for j, (model, label) in enumerate(zip(MODELS, LABELS)):
                ax = axes[i, j]
                for strategy, color, name in styles:
                    rows = sorted(
                        [
                            r for r in points
                            if r["model"] == model
                            and r["cohort"] == cohort
                            and r["intervention"] == intervention
                            and r["strategy"] == strategy
                            and r["budget_kind"] == "fraction"
                        ],
                        key=lambda r: float(r["budget"]),
                    )
                    assert len(rows) == 3
                    xs = [0] + [100 * float(r["budget"]) for r in rows]
                    ys = [0] + [100 * float(r["mean"]) for r in rows]
                    lo = [0] + [100 * float(r["ci95_lo"]) for r in rows]
                    hi = [0] + [100 * float(r["ci95_hi"]) for r in rows]
                    ax.plot(xs, ys, color=color, label=name, marker="o", ms=2.5, lw=1.2)
                    if strategy in ["shap", "lime", "occlusion"]:
                        ax.fill_between(xs, lo, hi, color=color, alpha=0.09, lw=0)
                ax.axhline(0, color=".65", lw=0.6)
                ax.set_title(label + (" — mask" if i == 0 else " — deletion"), fontsize=9)
                ax.set_xticks([0, 10, 20, 30])
                ax.spines[["top", "right"]].set_visible(False)
                if i == 1:
                    ax.set_xlabel("Words selected (%)")
        fig.supylabel("Mean target-probability drop (pp)", fontsize=9, x=0.005)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, ncol=5, loc="lower center", frameon=False, fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(pad=0.5, rect=(0.03, 0.06, 1, 0.95))
        out_path = OVERLEAF / out_name
        fig.savefig(out_path, dpi=240)
        plt.close(fig)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
