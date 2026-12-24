#!/usr/bin/env python3
"""
Analyses #2 and #3 (zero-inference, cached BASIL probabilities):
  - Analysis #2: Paired 10,000-draw event-clustered bootstraps on subtype AUROC:
      (a) Within-model: lexical(+both) minus informational-only AUROC (BD, DR, Deb)
      (b) Between-model within each subtype: BD vs DR, BD vs Deb, DR vs Deb
  - Analysis #3: Threshold-independent / matched-FPR shared false-positive agreement
      across all 6,361 BASIL negatives:
      - Fixed t=0.5 (reproduction check)
      - Matched FPR = DR's t=0.5 rate (461 / 6,361 = 7.25%), plus 5% and 10% checks
      - Pairwise Cohen's kappa, Dice, independence ratio, 3-way Fleiss' kappa,
        and threshold-free Spearman rho on all 6,361 negative probabilities.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/arr_jan2027"
MODELS = ["biasdetector", "daroberta", "deberta"]
SHORT = {"biasdetector": "BD", "daroberta": "DR", "deberta": "Deb"}
SEED = 20261218
N_BOOT = 10000


def cid(r):
    return f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"


def fleiss_kappa_binary(mat):
    """Exact Fleiss' kappa for N items x k raters with binary ratings {0, 1}."""
    N, k = mat.shape
    p1 = mat.sum() / (N * k)
    p0 = 1.0 - p1
    Pe = p1 * p1 + p0 * p0
    n1 = mat.sum(axis=1)
    n0 = k - n1
    Pi = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (k * (k - 1))
    Pbar = float(Pi.mean())
    return float((Pbar - Pe) / (1.0 - Pe)) if Pe < 1.0 else float("nan")


def boot_summary(point, draws):
    arr = np.asarray(draws, float)
    lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    # Two-sided bootstrap p-value
    p_lo = float(np.mean(arr <= 0.0))
    p_hi = float(np.mean(arr >= 0.0))
    p_two = min(1.0, 2.0 * min(p_lo, p_hi))
    return {"diff": float(point), "ci95": [lo, hi], "p_boot": p_two}


def main():
    basil_rows = list(csv.DictReader(open(ROOT / "basil_sentences.csv")))
    cids = [cid(r) for r in basil_rows]
    ev_ids = np.array([r["triplet_uuid"] for r in basil_rows])
    y_full = np.array([int(r["biased"]) for r in basil_rows])
    has_lex = np.array([str(r["has_lex"]) in ("1", "True", "true") for r in basil_rows])
    has_inf = np.array([str(r["has_inf"]) in ("1", "True", "true") for r in basil_rows])

    is_neg = y_full == 0
    is_lex_both = has_lex  # 405 lex-only + 44 both = 449
    is_lex_only = has_lex & (~has_inf)  # 405
    is_inf_only = has_inf & (~has_lex)  # 1,174

    print(
        f"BASIL counts: total={len(y_full)}, neg={int(is_neg.sum())}, "
        f"lex(+both)={int(is_lex_both.sum())} (lex-only={int(is_lex_only.sum())}), "
        f"inf-only={int(is_inf_only.sum())}, events={len(set(ev_ids))}"
    )

    preds = {}
    for m in MODELS:
        pm = {
            cid(r): float(r["prob_biased"])
            for r in csv.DictReader(open(ROOT / f"outputs/basil/predictions_{m}.csv"))
        }
        preds[SHORT[m]] = np.array([pm[c] for c in cids])

    # =========================================================================
    # ANALYSIS 2: Paired 10,000-draw event-clustered bootstraps on subtype AUROC
    # =========================================================================
    print("\n=== ANALYSIS 2: PAIRED EVENT BOOTSTRAPS ON SUBTYPE AUROC (10,000 draws) ===")
    uniq_ev = np.array(sorted(set(ev_ids)))
    # Pre-split indices per event for fast vectorized lookup
    ev_neg = [np.where((ev_ids == e) & is_neg)[0] for e in uniq_ev]
    ev_lex = [np.where((ev_ids == e) & is_lex_both)[0] for e in uniq_ev]
    ev_lex_only = [np.where((ev_ids == e) & is_lex_only)[0] for e in uniq_ev]
    ev_inf = [np.where((ev_ids == e) & is_inf_only)[0] for e in uniq_ev]

    def fast_auroc(pos_scores, neg_scores):
        n_pos = len(pos_scores)
        n_neg = len(neg_scores)
        ranks = rankdata(np.concatenate([pos_scores, neg_scores]))
        return (float(ranks[:n_pos].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Verify fast_auroc matches sklearn roc_auc_score to 1e-12
    sub_point = {}
    for s_name, mask in [("lex_both", is_lex_both), ("lex_only", is_lex_only), ("inf_only", is_inf_only)]:
        sub_point[s_name] = {}
        for m in ["BD", "DR", "Deb"]:
            y_sub = np.concatenate([np.ones(int(mask.sum())), np.zeros(int(is_neg.sum()))])
            p_sub = np.concatenate([preds[m][mask], preds[m][is_neg]])
            sk = float(roc_auc_score(y_sub, p_sub))
            fa = fast_auroc(preds[m][mask], preds[m][is_neg])
            assert abs(sk - fa) < 1e-12, f"Mismatch {sk} vs {fa}"
            sub_point[s_name][m] = sk
    print("Point AUROCs verified:", json.dumps(sub_point, indent=2))

    rng = np.random.default_rng(SEED)
    # Collect bootstrap AUROCs per model & subtype
    boot_vals = {
        s: {m: np.empty(N_BOOT, float) for m in ["BD", "DR", "Deb"]}
        for s in ["lex_both", "lex_only", "inf_only"]
    }
    G = len(uniq_ev)
    for b in range(N_BOOT):
        draw = rng.integers(0, G, size=G)
        idx_n = np.concatenate([ev_neg[i] for i in draw])
        idx_l = np.concatenate([ev_lex[i] for i in draw])
        idx_lo = np.concatenate([ev_lex_only[i] for i in draw])
        idx_i = np.concatenate([ev_inf[i] for i in draw])
        for m in ["BD", "DR", "Deb"]:
            pn = preds[m][idx_n]
            boot_vals["lex_both"][m][b] = fast_auroc(preds[m][idx_l], pn)
            boot_vals["lex_only"][m][b] = fast_auroc(preds[m][idx_lo], pn)
            boot_vals["inf_only"][m][b] = fast_auroc(preds[m][idx_i], pn)

    a2_out = {
        "n_boot": N_BOOT,
        "seed": SEED,
        "point_auroc": sub_point,
        "marginal_ci95": {
            s: {
                m: [float(np.quantile(boot_vals[s][m], 0.025)), float(np.quantile(boot_vals[s][m], 0.975))]
                for m in ["BD", "DR", "Deb"]
            }
            for s in ["lex_both", "lex_only", "inf_only"]
        },
        "within_model_lex_minus_inf": {},
        "within_model_lex_only_minus_inf": {},
        "between_model_by_subtype": {"lex_both": {}, "inf_only": {}},
    }

    print("\n(2a) Within-model: Lexical(+both) minus Informational-only AUROC:")
    for m in ["BD", "DR", "Deb"]:
        pt = sub_point["lex_both"][m] - sub_point["inf_only"][m]
        dr = boot_vals["lex_both"][m] - boot_vals["inf_only"][m]
        s = boot_summary(pt, dr)
        a2_out["within_model_lex_minus_inf"][m] = s
        print(f"  {m:3s}: {pt:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] (p_boot={s['p_boot']:.4g})")

    print("\n(2a-check) Within-model: Lexical-only minus Informational-only AUROC:")
    for m in ["BD", "DR", "Deb"]:
        pt = sub_point["lex_only"][m] - sub_point["inf_only"][m]
        dr = boot_vals["lex_only"][m] - boot_vals["inf_only"][m]
        s = boot_summary(pt, dr)
        a2_out["within_model_lex_only_minus_inf"][m] = s
        print(f"  {m:3s}: {pt:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] (p_boot={s['p_boot']:.4g})")

    print("\n(2b) Between-model paired AUROC contrasts within each subtype:")
    for s_name in ["lex_both", "inf_only"]:
        print(f"  Subtype = {s_name}:")
        for a, b_m in [("BD", "DR"), ("DR", "BD"), ("BD", "Deb"), ("DR", "Deb")]:
            pt = sub_point[s_name][a] - sub_point[s_name][b_m]
            dr = boot_vals[s_name][a] - boot_vals[s_name][b_m]
            s = boot_summary(pt, dr)
            a2_out["between_model_by_subtype"][s_name][f"{a}-{b_m}"] = s
            if (a, b_m) != ("DR", "BD"):
                print(f"    {a}-{b_m:3s}: {pt:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] (p_boot={s['p_boot']:.4g})")

    # =========================================================================
    # ANALYSIS 3: Threshold-independent & matched-FPR shared FPs on 6,361 negs
    # =========================================================================
    print("\n=== ANALYSIS 3: MATCHED-FPR SHARED FALSE POSITIVES (all 6,361 negatives) ===")
    N_neg = int(is_neg.sum())
    neg_p = {m: preds[m][is_neg] for m in ["BD", "DR", "Deb"]}
    neg_ev = ev_ids[is_neg]

    # Threshold-free negative-class Spearman rank correlation across all 6,361 negatives
    neg_spearman = {}
    print("Threshold-free negative-class Spearman rho (n=6,361):")
    for a, b_m in [("BD", "DR"), ("BD", "Deb"), ("DR", "Deb")]:
        rho, pval = spearmanr(neg_p[a], neg_p[b_m])
        neg_spearman[f"{a}-{b_m}"] = {"rho": float(rho), "p": float(pval)}
        print(f"  {a}-{b_m:3s}: rho={rho:.3f} (p={pval:.2e})")

    def eval_fp_flags(flags_dict, label):
        out = {"label": label, "n_neg": N_neg, "fp_counts": {}, "fprs": {}, "pairs": {}}
        for m in ["BD", "DR", "Deb"]:
            c = int(flags_dict[m].sum())
            out["fp_counts"][m] = c
            out["fprs"][m] = c / N_neg
        print(f"\n--- {label} ---")
        print("  FP counts (FPR):", {m: f"{out['fp_counts'][m]} ({out['fprs'][m]:.4f})" for m in ["BD", "DR", "Deb"]})
        for a, b_m in [("BD", "DR"), ("BD", "Deb"), ("DR", "Deb")]:
            fa, fb = flags_dict[a], flags_dict[b_m]
            shared = int((fa & fb).sum())
            na, nb = int(fa.sum()), int(fb.sum())
            exp = na * nb / N_neg
            ratio = shared / exp if exp > 0 else float("nan")
            dice = 2 * shared / (na + nb) if (na + nb) > 0 else 0.0
            kap = float(cohen_kappa_score(fa, fb))
            out["pairs"][f"{a}-{b_m}"] = {
                "shared": shared,
                "expected_indep": float(exp),
                "ratio": float(ratio),
                "dice": float(dice),
                "kappa": kap,
            }
            print(f"  {a}-{b_m:3s}: shared={shared:4d} (exp={exp:5.1f}, {ratio:4.1f}x) | Dice={dice:.3f} | kappa={kap:.3f}")
        mat = np.column_stack([flags_dict["BD"], flags_dict["DR"], flags_dict["Deb"]])
        shared3 = int((flags_dict["BD"] & flags_dict["DR"] & flags_dict["Deb"]).sum())
        exp3 = (flags_dict["BD"].sum() * flags_dict["DR"].sum() * flags_dict["Deb"].sum()) / (N_neg ** 2)
        fk = fleiss_kappa_binary(mat)
        out["three_way"] = {
            "shared": shared3,
            "expected_indep": float(exp3),
            "ratio": float(shared3 / exp3) if exp3 > 0 else float("nan"),
            "fleiss_kappa": fk,
        }
        print(f"  3-way : shared={shared3:4d} (exp={exp3:5.2f}, {shared3/exp3:5.1f}x indep) | Fleiss kappa={fk:.3f}")
        return out

    # 1. Fixed t=0.5
    flags_05 = {m: (neg_p[m] >= 0.5).astype(int) for m in ["BD", "DR", "Deb"]}
    res_05 = eval_fp_flags(flags_05, "Fixed t=0.5")

    # 2. Matched-FPR at DR's t=0.5 rate (exact k = DR's FP count at 0.5)
    k_dr = int(flags_05["DR"].sum())
    fpr_dr = k_dr / N_neg
    matched_results = {}
    for tag, target_k in [
        (f"matched_dr_fpr_{fpr_dr:.4f}", k_dr),
        ("matched_fpr_0.05", int(round(0.05 * N_neg))),
        ("matched_fpr_0.10", int(round(0.10 * N_neg))),
    ]:
        flags = {}
        thresh = {}
        for m in ["BD", "DR", "Deb"]:
            # Top target_k negative scores (deterministic tie-break via mergesort)
            order = np.argsort(-neg_p[m], kind="mergesort")
            sel = np.zeros(N_neg, dtype=int)
            sel[order[:target_k]] = 1
            flags[m] = sel
            thresh[m] = float(neg_p[m][order[target_k - 1]])
        r = eval_fp_flags(flags, f"{tag} (k={target_k}/{N_neg} = {target_k/N_neg:.4f}; thresholds={ {m: round(thresh[m],3) for m in thresh} })")
        r["thresholds"] = thresh
        matched_results[tag] = r

    # Event-clustered bootstrap 95% CIs on matched-DR-FPR Cohen's kappa and Fleiss' kappa
    print("\nEvent-clustered 95% CIs for matched-DR-FPR (k=DR@0.5) shared FP kappas (2,000 draws):")
    uniq_neg_ev = np.array(sorted(set(neg_ev)))
    neg_ev_idx = [np.where(neg_ev == e)[0] for e in uniq_neg_ev]
    k_key = f"matched_dr_fpr_{fpr_dr:.4f}"
    # Reconstruct fixed matched-FPR binary flags for event bootstrap
    flags_dr_matched = {}
    for m in ["BD", "DR", "Deb"]:
        order = np.argsort(-neg_p[m], kind="mergesort")
        sel = np.zeros(N_neg, dtype=int)
        sel[order[:k_dr]] = 1
        flags_dr_matched[m] = sel
    rng2 = np.random.default_rng(SEED + 1)
    boot_kap = {p: [] for p in ["BD-DR", "BD-Deb", "DR-Deb", "Fleiss"]}
    for _ in range(2000):
        draw = rng2.integers(0, len(uniq_neg_ev), size=len(uniq_neg_ev))
        idx = np.concatenate([neg_ev_idx[i] for i in draw])
        for a, b_m in [("BD", "DR"), ("BD", "Deb"), ("DR", "Deb")]:
            boot_kap[f"{a}-{b_m}"].append(cohen_kappa_score(flags_dr_matched[a][idx], flags_dr_matched[b_m][idx]))
        mat = np.column_stack([flags_dr_matched["BD"][idx], flags_dr_matched["DR"][idx], flags_dr_matched["Deb"][idx]])
        boot_kap["Fleiss"].append(fleiss_kappa_binary(mat))
    matched_ci = {}
    for k_name, vals in boot_kap.items():
        lo, hi = float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
        matched_ci[k_name] = [lo, hi]
        print(f"  {k_name:7s}: 95% CI [{lo:.3f}, {hi:.3f}]")
    matched_results[k_key]["kappa_ci95"] = matched_ci

    out_all = {
        "analysis2_paired_auroc": a2_out,
        "analysis3_matched_fpr_fp": {
            "neg_spearman": neg_spearman,
            "fixed_t05": res_05,
            "matched_fpr": matched_results,
        },
    }
    out_path = OUT / "analyses_2_and_3_results.json"
    out_path.write_text(json.dumps(out_all, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
