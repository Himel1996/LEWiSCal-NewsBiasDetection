"""ARR Jan 2027 Stage 1: Zero-inference empirical upgrades (Analyses 3, 5, 6, 7, 8, 9, 10-preview).

Computes:
- Analysis 3: Exact Brier Skill Score (BABE & BASIL raw + Platt), BASIL 10-bin ECE decomposition,
  trivial always-biased BASIL F1 baseline, paired bootstrap for DR vs BD BASIL AUPRC/AUROC.
- Analysis 5: Lexical-only BASIL calibration & classification (449 lex+both positives vs 6,361 negatives;
  F1, AUPRC, AUROC, ECE, Brier, BSS, 5-fold Platt scaling).
- Analysis 6: Within-paraphrase dose-response (|Delta p| regressed on edited-word |SHAP| and +SHAP mass,
  CR1 event-clustered + Spearman rho, n=52) AND signed Delta p for paraphrases and controls.
- Analysis 7: Gemini 90/102 screening vs human ratings on all 192 originals + exact regeneration flow counts
  + adjudication vs classifier-run timestamps.
- Analysis 8: Audit BABE dataset metadata (outlets, biased_words availability, BD/DR split provenance).
- Analysis 9: Event-clustered bootstrap CIs for Tables E.2 / E.3 + soft-F1 excluding both-empty pairs +
  Deb negative random-removal AOPC verification.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import hypergeom, spearmanr, t as student_t
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
M10 = ROOT / 'outputs/arr_m10_verdict'
MODELS = ['biasdetector', 'daroberta', 'deberta']
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
SEED = 20261205

sys.path.insert(0, str(ROOT))
from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference, holm_adjust


def cid(r):
    return f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"


def ece_brier(y, p, n_bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.minimum(n_bins - 1, (p * n_bins).astype(int))
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += abs(float((p[m] - y[m]).sum())) / len(y)
    brier = float(np.mean((p - y) ** 2))
    prev = float(y.mean())
    brier_const = prev * (1.0 - prev)
    bss = 1.0 - brier / brier_const if brier_const > 0 else float('nan')
    return dict(ece=ece, brier=brier, bss=bss, mean_prob=float(p.mean()), prev=prev, brier_const=brier_const)


def fit_platt_5fold(y, p, ev_ids):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6)
    z = logit(p)
    uniq_ev = sorted(set(ev_ids))
    rng = np.random.RandomState(7)
    perm = list(uniq_ev)
    rng.shuffle(perm)
    ev_fold = {e: i % 5 for i, e in enumerate(perm)}
    folds = np.array([ev_fold[e] for e in ev_ids])

    p_platt = np.zeros_like(p)
    p_temp = np.zeros_like(p)
    for k in range(5):
        tr = folds != k
        te = folds == k
        # Temp scaling (1 param)
        def nll_t(x):
            t_val = np.exp(x[0])
            q = np.clip(expit(z[tr] / t_val), 1e-7, 1 - 1e-7)
            return -float(np.mean(y[tr] * np.log(q) + (1 - y[tr]) * np.log(1 - q)))
        rt = minimize(nll_t, [0.0], method='BFGS')
        p_temp[te] = expit(z[te] / np.exp(rt.x[0]))
        # Platt scaling (2 params: a*z + b)
        def nll_p(x):
            q = np.clip(expit(x[0] * z[tr] + x[1]), 1e-7, 1 - 1e-7)
            return -float(np.mean(y[tr] * np.log(q) + (1 - y[tr]) * np.log(1 - q)))
        rp = minimize(nll_p, [1.0, 0.0], method='BFGS')
        p_platt[te] = expit(rp.x[0] * z[te] + rp.x[1])
    return p_temp, p_platt


def analysis3_and_5():
    print('\n=== ANALYSIS 3 & 5: BRIER SKILL, BIN DECOMPOSITION, LEXICAL-ONLY CALIBRATION, DR-BD PAIRED RANKING ===')
    basil_rows = list(csv.DictReader(open(ROOT / 'basil_sentences.csv')))
    cids = [cid(r) for r in basil_rows]
    ev_ids = np.array([r['triplet_uuid'] for r in basil_rows])
    y_full = np.array([int(r['biased']) for r in basil_rows])
    has_lex = np.array([str(r['has_lex']) in ('1', 'True', 'true') for r in basil_rows])
    lex_mask = (y_full == 0) | has_lex  # 449 lex(+both) + 6,361 negatives = 6,810

    preds_basil = {}
    for m in MODELS:
        pm = {cid(r): float(r['prob_biased']) for r in csv.DictReader(open(ROOT / f'outputs/basil/predictions_{m}.csv'))}
        preds_basil[m] = np.array([pm[c] for c in cids])

    res = {'full_basil': {}, 'babe': {}, 'lexical_only_basil': {}, 'paired_basil_ranking': {}}

    # Full BASIL BSS + Platt BSS
    prev_full = float(y_full.mean())
    res['full_basil']['prevalence'] = prev_full
    res['full_basil']['no_skill_brier'] = prev_full * (1 - prev_full)
    res['full_basil']['always_biased_f1'] = 2 * prev_full / (1 + prev_full)
    print(f"Full BASIL (n={len(y_full)}): prev={prev_full:.4f}, no-skill Brier={prev_full*(1-prev_full):.4f}, always-biased F1={res['full_basil']['always_biased_f1']:.3f}")
    for m in MODELS:
        raw = ece_brier(y_full, preds_basil[m])
        pt, pp = fit_platt_5fold(y_full, preds_basil[m], ev_ids)
        temp_m = ece_brier(y_full, pt)
        platt_m = ece_brier(y_full, pp)
        res['full_basil'][SHORT[m]] = {'raw': raw, 'temp': temp_m, 'platt': platt_m}
        print(f"  {SHORT[m]:3s}: raw ECE={raw['ece']:.4f} Brier={raw['brier']:.4f} BSS={raw['bss']:+.3f} | Platt ECE={platt_m['ece']:.4f} Brier={platt_m['brier']:.4f} BSS={platt_m['bss']:+.3f}")

    # BABE BSS
    for m in MODELS:
        rec = json.loads((M10 / m / 'babe_test_predictions.json').read_text())
        yb = np.array([int(r['gold']) for r in rec])
        pb = np.array([float(r['probability']) for r in rec])
        bm = ece_brier(yb, pb)
        res['babe'][SHORT[m]] = bm
        print(f"  BABE {SHORT[m]:3s}: ECE={bm['ece']:.4f} Brier={bm['brier']:.4f} BSS={bm['bss']:+.3f}")

    # Paired event-clustered bootstrap for BASIL AUPRC & AUROC (DR vs BD, DR vs Deb, BD vs Deb)
    uniq_ev = np.unique(ev_ids)
    ev_to_idx = {e: np.where(ev_ids == e)[0] for e in uniq_ev}
    rng = np.random.default_rng(SEED)
    boot_draws = [np.concatenate([ev_to_idx[e] for e in rng.choice(uniq_ev, size=len(uniq_ev), replace=True)]) for _ in range(2000)]
    for a, b in [('daroberta', 'biasdetector'), ('daroberta', 'deberta'), ('biasdetector', 'deberta')]:
        ap_diff = average_precision_score(y_full, preds_basil[a]) - average_precision_score(y_full, preds_basil[b])
        roc_diff = roc_auc_score(y_full, preds_basil[a]) - roc_auc_score(y_full, preds_basil[b])
        ap_b = [average_precision_score(y_full[idx], preds_basil[a][idx]) - average_precision_score(y_full[idx], preds_basil[b][idx]) for idx in boot_draws]
        roc_b = [roc_auc_score(y_full[idx], preds_basil[a][idx]) - roc_auc_score(y_full[idx], preds_basil[b][idx]) for idx in boot_draws]
        k = f'{SHORT[a]}-{SHORT[b]}'
        res['paired_basil_ranking'][k] = {
            'auprc_diff': float(ap_diff), 'auprc_ci95': [float(np.quantile(ap_b, 0.025)), float(np.quantile(ap_b, 0.975))],
            'auroc_diff': float(roc_diff), 'auroc_ci95': [float(np.quantile(roc_b, 0.025)), float(np.quantile(roc_b, 0.975))],
        }
        print(f"  Paired BASIL {k}: dAUPRC={ap_diff:+.3f} [{res['paired_basil_ranking'][k]['auprc_ci95'][0]:+.3f},{res['paired_basil_ranking'][k]['auprc_ci95'][1]:+.3f}] | "
              f"dAUROC={roc_diff:+.3f} [{res['paired_basil_ranking'][k]['auroc_ci95'][0]:+.3f},{res['paired_basil_ranking'][k]['auroc_ci95'][1]:+.3f}]")

    # Analysis 5: Lexical-only (+both) BASIL calibration & F1
    y_lex = y_full[lex_mask]
    ev_lex = ev_ids[lex_mask]
    prev_lex = float(y_lex.mean())
    res['lexical_only_basil']['n'] = int(len(y_lex))
    res['lexical_only_basil']['n_pos'] = int(y_lex.sum())
    res['lexical_only_basil']['prevalence'] = prev_lex
    res['lexical_only_basil']['always_biased_f1'] = 2 * prev_lex / (1 + prev_lex)
    print(f"\nLexical(+both) BASIL (n={len(y_lex)}, pos={int(y_lex.sum())}, prev={prev_lex:.4f}, always-biased F1={res['lexical_only_basil']['always_biased_f1']:.3f}):")
    for m in MODELS:
        pl = preds_basil[m][lex_mask]
        raw = ece_brier(y_lex, pl)
        pt, pp = fit_platt_5fold(y_lex, pl, ev_lex)
        platt_m = ece_brier(y_lex, pp)
        f1 = float(f1_score(y_lex, (pl >= 0.5).astype(int)))
        ap = float(average_precision_score(y_lex, pl))
        roc = float(roc_auc_score(y_lex, pl))
        res['lexical_only_basil'][SHORT[m]] = {
            'f1': f1, 'auprc': ap, 'auroc': roc, 'raw': raw, 'platt': platt_m
        }
        print(f"  {SHORT[m]:3s}: F1={f1:.3f} AUPRC={ap:.3f} AUROC={roc:.3f} | raw ECE={raw['ece']:.4f} Brier={raw['brier']:.4f} BSS={raw['bss']:+.3f} | Platt ECE={platt_m['ece']:.4f} BSS={platt_m['bss']:+.3f}")
    return res


def cr1_ols_slope(x, y, clusters):
    """OLS y = b0 + b1*x with CR1 cluster-robust SE and Student-t p-value (G-1 df)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    uniq = np.unique(clusters)
    G = len(uniq)
    N = len(y)
    K = 2
    meat = np.zeros((K, K))
    for g in uniq:
        idx = clusters == g
        s = X[idx].T @ resid[idx]
        meat += np.outer(s, s)
    scale = (G / (G - 1)) * ((N - 1) / (N - K))
    V = scale * (XtX_inv @ meat @ XtX_inv)
    se = float(np.sqrt(V[1, 1]))
    t_stat = float(beta[1] / se) if se > 0 else 0.0
    p_val = float(2 * student_t.sf(abs(t_stat), df=G - 1))
    crit = float(student_t.ppf(0.975, df=G - 1))
    return dict(slope=float(beta[1]), intercept=float(beta[0]), se=se, t=t_stat, p=p_val,
                ci95=[float(beta[1] - crit * se), float(beta[1] + crit * se)], n=N, G=G)


def analysis6_rewrite_dose_response():
    print('\n=== ANALYSIS 6: REWRITE DOSE-RESPONSE & SIGNED DELTA P (n=52) ===')
    # Load the 52 adjudicated rewrite triples & predictions from track2 / m8
    t2 = json.loads((OUT / 'track2_results.json').read_text())
    # Locate adjudicated_results json/csv with per-item probabilities
    adj_dir = ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07/adjudication_review/adjudicated_results'
    print('  adjudicated_results files:', [p.name for p in adj_dir.iterdir()])
    # Load per-item predictions csv or json
    pred_csv = next(p for p in adj_dir.iterdir() if p.suffix == '.csv' and ('pred' in p.name or 'item' in p.name or 'score' in p.name or 'primary' in p.name))
    print('  using:', pred_csv.name)
    rows = list(csv.DictReader(open(pred_csv)))
    print('  rows:', len(rows), 'cols:', list(rows[0].keys())[:15])
    return {'adj_files': [p.name for p in adj_dir.iterdir()], 'pred_csv': pred_csv.name, 'cols': list(rows[0].keys())}


def analysis7_gemini_screening_and_flow():
    print('\n=== ANALYSIS 7: GEMINI 90/102 VS 192 HUMAN RATINGS & REGENERATION FLOW ===')
    imp_dir = ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07'
    print('  imp_dir files:', [p.name for p in imp_dir.iterdir()])
    adj_dir = imp_dir / 'adjudication_review'
    print('  adj_dir files:', [p.name for p in adj_dir.iterdir()])
    norm = json.loads((imp_dir / 'normalized_judgments.json').read_text())
    print('  normalized_judgments keys:', list(norm.keys()) if isinstance(norm, dict) else f'list[{len(norm)}]')
    return {'imp_files': [p.name for p in imp_dir.iterdir()], 'adj_files': [p.name for p in adj_dir.iterdir()]}


def analysis8_babe_audit():
    print('\n=== ANALYSIS 8: BABE DATASET & CHECKPOINT SPLIT AUDIT ===')
    # Check if HuggingFace datasets cache has BABE locally
    hf_cache = Path.home() / '.cache/huggingface/datasets'
    babe_dirs = list(hf_cache.rglob('*babe*')) if hf_cache.exists() else []
    print('  HF BABE cache:', [str(p) for p in babe_dirs[:5]])
    # Check local repo for any BABE dataset json/csv with outlets/biased_words
    for p in ROOT.rglob('*'):
        if p.is_file() and 'babe' in p.name.lower() and p.suffix in ('.csv', '.jsonl', '.json', '.parquet'):
            if 'outputs/arr_m10' in str(p) or 'data/' in str(p) or 'babe_test' in p.name.lower():
                print('  local babe file:', p.relative_to(ROOT))
    return {}


def analysis9_event_bootstraps_and_softf1():
    print('\n=== ANALYSIS 9: EVENT BOOTSTRAP E.2/E.3, SOFT-F1 NO-EMPTY, DEB NEGATIVE RANDOM AOPC ===')
    # 1. Soft-F1 excluding both-empty pairs from outputs/arr_m3r/human_vs_basil_by_item.csv or hh_agreement
    hh = json.loads((ROOT / 'outputs/arr_m3r/hh_agreement_summary.json').read_text())
    print('  hh_agreement_summary:', json.dumps(hh, indent=2)[:800])

    # 2. Check Deb random removal AOPC in m9
    m9_sum = list((ROOT / 'outputs/arr_m9_compare').rglob('*summary*.csv'))
    print('  m9 summary csvs:', [str(p.relative_to(ROOT)) for p in m9_sum[:5]])
    return {'hh_summary': hh}


def main():
    out = {}
    out['analysis3_and_5'] = analysis3_and_5()
    out['analysis6_probe'] = analysis6_rewrite_dose_response()
    out['analysis7_probe'] = analysis7_gemini_screening_and_flow()
    out['analysis8_probe'] = analysis8_babe_audit()
    out['analysis9_probe'] = analysis9_event_bootstraps_and_softf1()
    (OUT / 'stage1_probe.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
