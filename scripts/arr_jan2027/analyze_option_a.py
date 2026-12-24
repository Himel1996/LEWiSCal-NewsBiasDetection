"""ARR Jan 2027 Option A zero-inference statistics:
1. Per-sentence cue overlap (cos |SHAP| and Exc@5) vs. pairwise probability disagreement |p_a - p_b|
   on the fresh 3-model BASIL cohorts (200 biased-target, 100 shared TNs, and 300 pooled).
2. Full-corpus BASIL negative-class (n=6,361) chance-corrected FP agreement (Cohen's kappa, Dice,
   and Fleiss' kappa) alongside the independence-null lift.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
M9 = ROOT / 'outputs/arr_m9_compare/full'
MODELS = ['biasdetector', 'daroberta', 'deberta']
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
PUNCT = '.,!?;:"()[]{}'


def norm_word(s):
    return s.lower().strip(PUNCT)


def exc_at_k(words_a, scores_a, words_b, scores_b, k=5):
    def top_set(words, scores):
        order = np.argsort(-np.abs(scores), kind='mergesort')[:k]
        return {norm_word(words[i]['surface']) for i in order if norm_word(words[i]['surface'])}

    sa = top_set(words_a, scores_a)
    sb = top_set(words_b, scores_b)
    vocab = {norm_word(w['surface']) for w in words_a if norm_word(w['surface'])}
    n = len(vocab)
    ka, kb = len(sa), len(sb)
    if ka == 0 or kb == 0 or n == 0:
        return np.nan
    obs = len(sa & sb) / len(sa | sb)
    lo = max(0, ka + kb - n)
    hi = min(ka, kb)
    exp = 0.0
    for inter in range(lo, hi + 1):
        u = ka + kb - inter
        if u > 0:
            exp += float(hypergeom.pmf(inter, n, ka, kb)) * (inter / u)
    return obs - exp


def run_overlap_vs_pdiff():
    recs = {}
    for m in MODELS:
        recs[m] = {
            r['canonical_id']: r
            for r in (
                json.loads(x)
                for x in (M9 / m / 'explanations.jsonl').read_text().splitlines()
                if x.strip()
            )
        }
    common = sorted(set(recs['biasdetector']) & set(recs['daroberta']) & set(recs['deberta']))
    cohorts = {
        'original200': [c for c in common if recs['biasdetector'][c]['cohort'] != 'tn100'],
        'tn100': [c for c in common if recs['biasdetector'][c]['cohort'] == 'tn100'],
        'all300': common,
    }
    # Check actual cohort names
    cohort_names = set(recs['biasdetector'][c]['cohort'] for c in common)
    print('Cohort names in m9:', cohort_names)
    cohorts = {
        'biased200': [c for c in common if 'tn' not in recs['biasdetector'][c]['cohort'].lower()],
        'tn100': [c for c in common if 'tn' in recs['biasdetector'][c]['cohort'].lower()],
        'all300': common,
    }

    out = {}
    rng = np.random.default_rng(20261205)
    for cname, cids in cohorts.items():
        out[cname] = {'n': len(cids), 'pairs': {}}
        ev_ids = np.array([recs['biasdetector'][c]['event_id'] for c in cids])
        uniq_ev = np.unique(ev_ids)
        ev_to_idx = {e: np.where(ev_ids == e)[0] for e in uniq_ev}
        print(f'\n=== CUE OVERLAP VS |p_a - p_b| ({cname}, n={len(cids)}, events={len(uniq_ev)}) ===')
        for a, b in [('biasdetector', 'daroberta'), ('biasdetector', 'deberta'), ('daroberta', 'deberta')]:
            cos_arr, exc_arr, pdiff_arr = [], [], []
            for c in cids:
                ra, rb = recs[a][c], recs[b][c]
                sa = np.abs(ra['explanations'][0]['shap_scores'])
                sb = np.abs(rb['explanations'][0]['shap_scores'])
                sa = sa / (sa.sum() + 1e-12)
                sb = sb / (sb.sum() + 1e-12)
                cos = float(np.dot(sa, sb) / (np.linalg.norm(sa) * np.linalg.norm(sb) + 1e-12))
                exc = exc_at_k(ra['words'], ra['explanations'][0]['shap_scores'],
                               rb['words'], rb['explanations'][0]['shap_scores'], k=5)
                pd = abs(float(ra['original_probability']) - float(rb['original_probability']))
                cos_arr.append(cos)
                exc_arr.append(exc)
                pdiff_arr.append(pd)
            cos_arr = np.array(cos_arr)
            exc_arr = np.array(exc_arr)
            pdiff_arr = np.array(pdiff_arr)

            rho_cos, p_cos = spearmanr(cos_arr, pdiff_arr)
            valid = ~np.isnan(exc_arr)
            rho_exc, p_exc = spearmanr(exc_arr[valid], pdiff_arr[valid])

            # Event-clustered 95% bootstrap CI for Spearman rho
            boot_cos, boot_exc = [], []
            for _ in range(2000):
                sampled_ev = rng.choice(uniq_ev, size=len(uniq_ev), replace=True)
                idx = np.concatenate([ev_to_idx[e] for e in sampled_ev])
                r_c = spearmanr(cos_arr[idx], pdiff_arr[idx]).statistic
                if np.isfinite(r_c):
                    boot_cos.append(r_c)
                v = ~np.isnan(exc_arr[idx])
                r_e = spearmanr(exc_arr[idx][v], pdiff_arr[idx][v]).statistic
                if np.isfinite(r_e):
                    boot_exc.append(r_e)

            pair_key = f'{SHORT[a]}-{SHORT[b]}'
            res = {
                'cos_spearman_rho': float(rho_cos),
                'cos_p': float(p_cos),
                'cos_ci95': [float(np.quantile(boot_cos, 0.025)), float(np.quantile(boot_cos, 0.975))],
                'exc5_spearman_rho': float(rho_exc),
                'exc5_p': float(p_exc),
                'exc5_ci95': [float(np.quantile(boot_exc, 0.025)), float(np.quantile(boot_exc, 0.975))],
                'median_abs_pdiff': float(np.median(pdiff_arr)),
                'mean_abs_pdiff': float(np.mean(pdiff_arr)),
            }
            out[cname]['pairs'][pair_key] = res
            print(
                f"  {pair_key:6s}: cos rho={rho_cos:+.3f} [{res['cos_ci95'][0]:+.3f},{res['cos_ci95'][1]:+.3f}] (p={p_cos:.3f}) | "
                f"exc5 rho={rho_exc:+.3f} [{res['exc5_ci95'][0]:+.3f},{res['exc5_ci95'][1]:+.3f}] (p={p_exc:.3f}) | "
                f"mean|dp|={res['mean_abs_pdiff']:.3f}"
            )
    return out


def run_fp_agreement():
    def cid(r): return f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
    gold = {cid(r): int(r['biased']) for r in csv.DictReader(open(ROOT / 'basil_sentences.csv'))}
    neg_cids = sorted(c for c, y in gold.items() if y == 0)
    preds = {}
    for m in MODELS:
        p = {cid(r): float(r['prob_biased']) for r in csv.DictReader(open(ROOT / f'outputs/basil/predictions_{m}.csv'))}
        preds[m] = np.array([int(p[c] >= 0.5) for c in neg_cids])

    print(f'\n=== FULL-CORPUS BASIL NEGATIVE-CLASS FP AGREEMENT (n={len(neg_cids)}) ===')
    out = {'n_negatives': len(neg_cids), 'per_model_fps': {}, 'pairs': {}}
    for m in MODELS:
        out['per_model_fps'][SHORT[m]] = int(preds[m].sum())
    for a, b in [('biasdetector', 'daroberta'), ('biasdetector', 'deberta'), ('daroberta', 'deberta')]:
        ya, yb = preds[a], preds[b]
        both = int(((ya == 1) & (yb == 1)).sum())
        na, nb = int(ya.sum()), int(yb.sum())
        exp = na * nb / len(neg_cids)
        lift = both / exp
        dice = 2 * both / (na + nb)
        kappa = float(cohen_kappa_score(ya, yb))
        pk = f'{SHORT[a]}-{SHORT[b]}'
        out['pairs'][pk] = {
            'shared_fps': both,
            'expected_indep': float(exp),
            'lift': float(lift),
            'dice': float(dice),
            'cohen_kappa': kappa,
        }
        print(f'  {pk:6s}: shared={both} (exp={exp:.1f}, lift={lift:.2f}x) | Dice={dice:.3f} | Cohen kappa={kappa:.3f}')

    # Three-way Fleiss' kappa on the 6,361 negatives
    mat = np.column_stack([preds[m] for m in MODELS])  # n x 3
    n_items, k_raters = mat.shape
    n1 = mat.sum(axis=1)
    n0 = k_raters - n1
    p_bar = float(np.mean((n1 * (n1 - 1) + n0 * (n0 - 1)) / (k_raters * (k_raters - 1))))
    p1 = float(mat.mean())
    p0 = 1.0 - p1
    p_e = p1 ** 2 + p0 ** 2
    fleiss = (p_bar - p_e) / (1.0 - p_e)
    all3 = int((n1 == 3).sum())
    exp3 = (preds['biasdetector'].mean() * preds['daroberta'].mean() * preds['deberta'].mean()) * len(neg_cids)
    out['three_way'] = {
        'shared_all3': all3,
        'expected_indep': float(exp3),
        'lift': float(all3 / exp3),
        'fleiss_kappa': float(fleiss),
    }
    print(f'  All-3 : shared={all3} (exp={exp3:.1f}, lift={all3/exp3:.2f}x) | Fleiss kappa={fleiss:.3f}')
    return out


def main():
    res = {
        'overlap_vs_pdiff': run_overlap_vs_pdiff(),
        'fp_agreement': run_fp_agreement(),
    }
    (OUT / 'option_a_results.json').write_text(json.dumps(res, indent=2))
    print('\nSaved outputs/arr_jan2027/option_a_results.json')


if __name__ == '__main__':
    main()
