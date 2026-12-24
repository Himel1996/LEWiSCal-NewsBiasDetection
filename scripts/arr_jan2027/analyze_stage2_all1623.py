"""ARR Jan 2027 Stage 2B: Full-population (all 1,623 BASIL gold positives) fresh SHAP analyses.

Computes with 100% fresh source-preserving Partition SHAP (all 1,623 positives, 3 models)
and event-clustered 95% bootstrap CIs:
- Analysis 2: Full gold-span alignment (405 lex-only, 1,174 inf-only, 44 both, 449 lex+both),
  paired model contrasts (DR-BD, DR-Deb, BD-Deb), coverage-matched lex-vs-inf (+/-5 pp) for ALL 3 models,
  and stopword/punctuation share of |SHAP|.
- Analysis 1: Threshold-free RQ2 (excess |SHAP| vs logit(p): Spearman rho with event-bootstrap CI,
  CR1 event-clustered OLS slope, 5-quantile binned curve) + regrouped TP-FN at t=0.5 AND
  validation-tuned thresholds (BD 0.05, DR 0.19, Deb 0.04) with exact n per cell!
- Analysis 10: Signed-SHAP FN decomposition ("cue recognized but outweighed": gold signed SHAP > 0
  vs "cue not used": <= 0) across all missed lexical(+both) positives.
- Also regenerates updated Figure 3 (threshold-free localization curve + score-matched masking).
"""
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logit
from scipy.stats import spearmanr, t as student_t

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
TEX = ROOT / 'overleaf_latex'
M9 = ROOT / 'outputs/arr_m9_compare/full'
FRESH_PRIOR = OUT / 'fresh_shap'
FRESH_ALL = OUT / 'fresh_gold_all1623'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))
from scripts.arr_m2.offset_alignment import SourceWord
from scripts.arr_m2c.gold_span_metrics import GoldSpan, compute_sentence_metrics, random_length_matched_spans

MODELS = [('biasdetector', 'BD', '#296b9c', 'o'), ('daroberta', 'DR', '#a54726', 's'), ('deberta', 'Deb', '#3f8a5c', '^')]
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
VAL_THRESH = {'biasdetector': 0.05, 'daroberta': 0.19, 'deberta': 0.04}
SEED = 20261205

STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'if', 'while', 'of', 'at', 'by', 'for', 'with', 'about',
    'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
    'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then',
    'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few',
    'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'that',
    'this', 'these', 'those', 'it', 'its', 'he', 'his', 'him', 'she', 'her', 'they', 'them',
    'their', 'we', 'us', 'our', 'you', 'your', 'i', 'me', 'my', 'who', 'whom', 'which', 'what',
    'as', 'would', 'could', 'said', 'also',
}


def load_all_fresh_shap(model):
    recs = {}
    for src in [M9 / model / 'explanations.jsonl', FRESH_PRIOR / model / 'explanations.jsonl', FRESH_ALL / model / 'explanations.jsonl']:
        if src.exists():
            for line in src.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                c = r['canonical_id']
                if c in recs:
                    continue
                scores = r['explanations'][0]['shap_scores'] if 'explanations' in r else r['shap_scores']
                recs[c] = dict(
                    canonical_id=c,
                    event_id=r['event_id'],
                    text=r['text'],
                    prob=float(r['original_probability']),
                    words=r['words'],
                    shap_scores=[float(x) for x in scores],
                )
    return recs


def ev_boot_mean(vals, evs, rng, n_boot=2000):
    vals, evs = np.asarray(vals, float), np.asarray(evs)
    uev = np.unique(evs)
    e2i = {e: np.where(evs == e)[0] for e in uev}
    bs = [float(np.mean(vals[np.concatenate([e2i[e] for e in rng.choice(uev, len(uev), True)])])) for _ in range(n_boot)]
    return dict(n=int(len(vals)), G=int(len(uev)), mean=float(np.mean(vals)),
                ci95_lo=float(np.quantile(bs, 0.025)), ci95_hi=float(np.quantile(bs, 0.975)))


def ev_boot_diff_groups(vals_a, evs_a, vals_b, evs_b, rng, n_boot=2000):
    vals_a, evs_a = np.asarray(vals_a, float), np.asarray(evs_a)
    vals_b, evs_b = np.asarray(vals_b, float), np.asarray(evs_b)
    uev = np.unique(np.concatenate([evs_a, evs_b]))
    a2i = {e: np.where(evs_a == e)[0] for e in uev}
    b2i = {e: np.where(evs_b == e)[0] for e in uev}
    diffs = []
    for _ in range(n_boot):
        draw = rng.choice(uev, len(uev), True)
        ia = [a2i[e] for e in draw if len(a2i[e])]
        ib = [b2i[e] for e in draw if len(b2i[e])]
        if ia and ib:
            diffs.append(float(np.mean(vals_a[np.concatenate(ia)]) - np.mean(vals_b[np.concatenate(ib)])))
    return dict(n_a=int(len(vals_a)), n_b=int(len(vals_b)),
                diff=float(np.mean(vals_a) - np.mean(vals_b)),
                ci95_lo=float(np.quantile(diffs, 0.025)), ci95_hi=float(np.quantile(diffs, 0.975)))


def cr1_ols(x, y, clusters):
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    uniq = np.unique(clusters)
    G, N, K = len(uniq), len(y), 2
    meat = np.zeros((K, K))
    for g in uniq:
        idx = clusters == g
        s = X[idx].T @ resid[idx]
        meat += np.outer(s, s)
    V = (G / (G - 1)) * ((N - 1) / (N - K)) * (XtX_inv @ meat @ XtX_inv)
    se = float(np.sqrt(V[1, 1]))
    t_stat = float(beta[1] / se) if se > 0 else 0.0
    p_val = float(2 * student_t.sf(abs(t_stat), df=G - 1))
    crit = float(student_t.ppf(0.975, df=G - 1))
    return dict(slope=float(beta[1]), se=se, t=t_stat, p=p_val,
                ci95_lo=float(beta[1] - crit * se), ci95_hi=float(beta[1] + crit * se), n=N, G=G)


def main():
    spans_by_cid = defaultdict(list)
    with open(ROOT / 'outputs/arr_m1/basil_spans/gold_spans.csv') as f:
        for r in csv.DictReader(f):
            c = r.get('canonical_id') or f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            spans_by_cid[c].append(r)

    pos_meta = {}
    with open(ROOT / 'basil_sentences.csv') as f:
        for r in csv.DictReader(f):
            if int(r['biased']) != 1:
                continue
            c = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            hl = str(r['has_lex']) in ('1', 'True', 'true')
            hi = str(r['has_inf']) in ('1', 'True', 'true')
            cat = 'both' if (hl and hi) else ('lex_only' if hl else 'inf_only')
            pos_meta[c] = dict(canonical_id=c, event_id=r['triplet_uuid'], cat=cat, has_lex=hl, has_inf=hi, text=r['text'])
    print(f'Total BASIL gold positives: {len(pos_meta)}')

    # Pre-generate deterministic 20 length-matched random spans per sentence once (shared across models!)
    rand_spans_by_cid = {}
    gold_objs_by_cid = {}
    py_rng = random.Random(42)
    for c in sorted(pos_meta):
        txt = pos_meta[c]['text']
        gs = [GoldSpan(start=int(g['start']), end=int(g['end']),
                       bias=g.get('bias_type') or g.get('bias') or 'unknown',
                       txt=g.get('txt') or txt[int(g['start']):int(g['end'])]) for g in spans_by_cid[c]]
        gold_objs_by_cid[c] = gs
        rand_spans_by_cid[c] = [random_length_matched_spans(txt, gs, py_rng) for _ in range(20)]

    per_model_rows = {}
    rng = np.random.default_rng(SEED)
    results = {'n_total_positives': len(pos_meta), 'models': {}, 'paired_contrasts': {}, 'coverage_matched': {}}

    for m, label, col, mk in MODELS:
        fresh = load_all_fresh_shap(m)
        missing = [c for c in pos_meta if c not in fresh]
        assert len(missing) == 0, f'{m} missing {len(missing)} gold positives!'
        rows = []
        stop_shares = []
        for c in sorted(pos_meta):
            rec = fresh[c]
            txt = rec['text']
            src_words = [
                SourceWord(index=int(w['index']), start=int(w['start']), end=int(w['end']),
                           surface=w['surface'], shap=float(sv))
                for w, sv in zip(rec['words'], rec['shap_scores'])
            ]
            gs = gold_objs_by_cid[c]
            met = compute_sentence_metrics(txt, src_words, gs)
            rm_abs = [compute_sentence_metrics(txt, src_words, rsp)['abs_mass_in_gold'] for rsp in rand_spans_by_cid[c]]
            rm_pos = [compute_sentence_metrics(txt, src_words, rsp)['pos_mass_in_gold'] for rsp in rand_spans_by_cid[c]]

            # Signed SHAP sum inside gold spans (for Analysis 10 FN decomposition)
            gold_mask = np.zeros(len(txt), dtype=bool)
            for g in gs:
                gold_mask[max(0, g.start):min(len(txt), g.end)] = True
            gold_signed = 0.0
            abs_tot = sum(abs(w.shap) for w in src_words) or 1e-12
            stop_abs = 0.0
            for w in src_words:
                seg = gold_mask[w.start:w.end]
                if len(seg) and seg.mean() >= 0.5:
                    gold_signed += w.shap
                cleaned = re.sub(r'^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$', '', w.surface.lower())
                if (not cleaned) or (cleaned in STOPWORDS):
                    stop_abs += abs(w.shap)
            stop_shares.append(stop_abs / abs_tot)

            p_clip = float(np.clip(rec['prob'], 1e-6, 1.0 - 1e-6))
            rows.append(dict(
                canonical_id=c,
                event_id=pos_meta[c]['event_id'],
                cat=pos_meta[c]['cat'],
                has_lex=pos_meta[c]['has_lex'],
                prob=rec['prob'],
                logit_p=float(logit(p_clip)),
                cov=float(met['gold_char_coverage']),
                abs_mass=float(met['abs_mass_in_gold']),
                abs_excess=float(met['abs_mass_in_gold'] - np.mean(rm_abs)),
                pos_excess=float(met['pos_mass_in_gold'] - np.mean(rm_pos)),
                gold_signed_shap=float(gold_signed),
            ))
        per_model_rows[m] = {r['canonical_id']: r for r in rows}

        # Category summaries (Analysis 2)
        mres = {'stopword_punct_abs_share': float(np.mean(stop_shares)), 'categories': {}, 'threshold_free': {}, 'regrouped_tp_fn': {}, 'fn_signed_split': {}}
        for cat_name, pred_fn in [
            ('lex_only', lambda r: r['cat'] == 'lex_only'),
            ('inf_only', lambda r: r['cat'] == 'inf_only'),
            ('both', lambda r: r['cat'] == 'both'),
            ('lex_plus_both', lambda r: r['has_lex']),
        ]:
            sub = [r for r in rows if pred_fn(r)]
            mres['categories'][cat_name] = {
                'abs_excess': ev_boot_mean([r['abs_excess'] for r in sub], [r['event_id'] for r in sub], rng),
                'pos_excess': ev_boot_mean([r['pos_excess'] for r in sub], [r['event_id'] for r in sub], rng),
                'mean_cov': float(np.mean([r['cov'] for r in sub])),
            }

        # Analysis 1: Threshold-free excess |SHAP| vs logit(p) on lex_plus_both (n=449), lex_only (n=405), inf_only (n=1174)
        for grp_name, pred_fn in [
            ('lex_plus_both', lambda r: r['has_lex']),
            ('lex_only', lambda r: r['cat'] == 'lex_only'),
            ('inf_only', lambda r: r['cat'] == 'inf_only'),
        ]:
            sub = [r for r in rows if pred_fn(r)]
            x = np.array([r['logit_p'] for r in sub])
            y = np.array([r['abs_excess'] for r in sub])
            ev = np.array([r['event_id'] for r in sub])
            rho, p_rho = spearmanr(x, y)
            # Event bootstrap for Spearman rho
            uev = np.unique(ev)
            e2i = {e: np.where(ev == e)[0] for e in uev}
            b_rho = []
            for _ in range(2000):
                idx = np.concatenate([e2i[e] for e in rng.choice(uev, len(uev), True)])
                b_rho.append(float(spearmanr(x[idx], y[idx]).statistic))
            ols = cr1_ols(x, y, ev)

            # 5 quantile bins for plotting
            qs = np.quantile(x, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            bins_out = []
            for bi in range(5):
                mask = (x >= qs[bi]) & (x <= qs[bi + 1] if bi == 4 else x < qs[bi + 1])
                bm = ev_boot_mean(y[mask], ev[mask], rng, n_boot=1000)
                bins_out.append(dict(
                    bin=bi, mean_logit=float(x[mask].mean()), mean_prob=float(np.mean([sub[i]['prob'] for i in np.where(mask)[0]])),
                    **bm,
                ))
            mres['threshold_free'][grp_name] = dict(
                spearman_rho=float(rho), spearman_p=float(p_rho),
                spearman_ci95=[float(np.quantile(b_rho, 0.025)), float(np.quantile(b_rho, 0.975))],
                cr1_ols=ols,
                quantile_bins=bins_out,
            )

        # Regrouped TP-FN at t=0.5 AND validation threshold (0.05 / 0.19 / 0.04)
        for t_lbl, t_val in [('t0.5', 0.5), ('t_val', VAL_THRESH[m])]:
            mres['regrouped_tp_fn'][t_lbl] = {'threshold': t_val}
            for grp_name, pred_fn in [
                ('lex_only', lambda r: r['cat'] == 'lex_only'),
                ('lex_plus_both', lambda r: r['has_lex']),
                ('inf_only', lambda r: r['cat'] == 'inf_only'),
            ]:
                sub = [r for r in rows if pred_fn(r)]
                tp = [r for r in sub if r['prob'] >= t_val]
                fn = [r for r in sub if r['prob'] < t_val]
                mres['regrouped_tp_fn'][t_lbl][grp_name] = ev_boot_diff_groups(
                    [r['abs_excess'] for r in tp], [r['event_id'] for r in tp],
                    [r['abs_excess'] for r in fn], [r['event_id'] for r in fn],
                    rng,
                )

        # Analysis 10: Split lexical(+both) FNs by signed gold-span SHAP
        for t_lbl, t_val in [('t0.5', 0.5), ('t_val', VAL_THRESH[m])]:
            fns = [r for r in rows if r['has_lex'] and r['prob'] < t_val]
            recog = [r for r in fns if r['gold_signed_shap'] > 0.0]
            recog_05 = [r for r in fns if r['gold_signed_shap'] >= 0.05]
            unused = [r for r in fns if r['gold_signed_shap'] <= 0.0]
            mres['fn_signed_split'][t_lbl] = dict(
                n_fn=len(fns),
                n_gold_pos_gt0=len(recog),
                pct_gold_pos_gt0=100.0 * len(recog) / max(1, len(fns)),
                n_gold_pos_ge005=len(recog_05),
                pct_gold_pos_ge005=100.0 * len(recog_05) / max(1, len(fns)),
                n_gold_le0=len(unused),
                mean_gold_signed_recog=float(np.mean([r['gold_signed_shap'] for r in recog])) if recog else 0.0,
                mean_gold_signed_unused=float(np.mean([r['gold_signed_shap'] for r in unused])) if unused else 0.0,
            )

        # Coverage-matched lex_only vs inf_only (+/-5 pp greedy 1-to-1) on full fresh pool
        lex_list = sorted([r for r in rows if r['cat'] == 'lex_only'], key=lambda r: r['cov'])
        inf_list = sorted([r for r in rows if r['cat'] == 'inf_only'], key=lambda r: r['cov'])
        used_inf = set()
        diffs_cov, evs_cov = [], []
        for lr in lex_list:
            best_j, best_gap = None, 0.0500001
            for j, ir in enumerate(inf_list):
                if j in used_inf:
                    continue
                gap = abs(lr['cov'] - ir['cov'])
                if gap < best_gap:
                    best_gap, best_j = gap, j
            if best_j is not None:
                used_inf.add(best_j)
                diffs_cov.append(lr['abs_excess'] - inf_list[best_j]['abs_excess'])
                evs_cov.append(lr['event_id'])
        results['coverage_matched'][label] = ev_boot_mean(diffs_cov, evs_cov, rng)
        results['models'][label] = mres

    # Paired model contrasts on all 405 lex-only and 449 lex+both positives
    for a, b in [('daroberta', 'biasdetector'), ('daroberta', 'deberta'), ('biasdetector', 'deberta')]:
        pk = f'{SHORT[a]}-{SHORT[b]}'
        results['paired_contrasts'][pk] = {}
        for grp_name, pred_fn in [('lex_only', lambda r: r['cat'] == 'lex_only'), ('lex_plus_both', lambda r: r['has_lex'])]:
            cids = [c for c, r in per_model_rows[a].items() if pred_fn(r)]
            diffs = [per_model_rows[a][c]['abs_excess'] - per_model_rows[b][c]['abs_excess'] for c in cids]
            evs = [per_model_rows[a][c]['event_id'] for c in cids]
            results['paired_contrasts'][pk][grp_name] = ev_boot_mean(diffs, evs, rng)

    (OUT / 'stage2_all1623_results.json').write_text(json.dumps(results, indent=2))
    print('\n=== STAGE 2 ALL-1623 SUMMARY ===')
    for _, label, _, _ in MODELS:
        mr = results['models'][label]
        lo = mr['categories']['lex_only']['abs_excess']
        io = mr['categories']['inf_only']['abs_excess']
        lb = mr['categories']['lex_plus_both']['abs_excess']
        tf = mr['threshold_free']['lex_plus_both']
        r5 = mr['regrouped_tp_fn']['t0.5']['lex_only']
        rv = mr['regrouped_tp_fn']['t_val']['lex_only']
        fn5 = mr['fn_signed_split']['t0.5']
        cm = results['coverage_matched'][label]
        print(f"{label:3s} | lex-only(405): {lo['mean']:+.3f} [{lo['ci95_lo']:+.3f},{lo['ci95_hi']:+.3f}] | inf-only(1174): {io['mean']:+.3f} [{io['ci95_lo']:+.3f},{io['ci95_hi']:+.3f}] | stop_share={100*mr['stopword_punct_abs_share']:.1f}%")
        print(f"    | TF lex+both(449): rho={tf['spearman_rho']:+.3f} [{tf['spearman_ci95'][0]:+.3f},{tf['spearman_ci95'][1]:+.3f}], slope={tf['cr1_ols']['slope']:+.4f} (p={tf['cr1_ols']['p']:.2e})")
        print(f"    | TP-FN lex t=0.5 ({r5['n_a']}/{r5['n_b']}): {r5['diff']:+.3f} [{r5['ci95_lo']:+.3f},{r5['ci95_hi']:+.3f}] | t_val={mr['regrouped_tp_fn']['t_val']['threshold']} ({rv['n_a']}/{rv['n_b']}): {rv['diff']:+.3f} [{rv['ci95_lo']:+.3f},{rv['ci95_hi']:+.3f}]")
        print(f"    | FN signed split t=0.5 (n={fn5['n_fn']}): gold>0 {fn5['n_gold_pos_gt0']} ({fn5['pct_gold_pos_gt0']:.1f}%), >=0.05 {fn5['n_gold_pos_ge005']} ({fn5['pct_gold_pos_ge005']:.1f}%) | cov-matched (n={cm['n']}): {cm['mean']:+.3f} [{cm['ci95_lo']:+.3f},{cm['ci95_hi']:+.3f}]")

    # Regenerate Figure 3: Panel (a) Threshold-free localization vs logit(p) on all 449 lex+both; Panel (b) Score-matched FP-TP masking!
    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 8.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42,
    })
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.25))
    for m, label, col, mk in MODELS:
        qbins = results['models'][label]['threshold_free']['lex_plus_both']['quantile_bins']
        xs = [b['mean_logit'] for b in qbins]
        ys = [b['mean'] for b in qbins]
        lo = [b['mean'] - b['ci95_lo'] for b in qbins]
        hi = [b['ci95_hi'] - b['mean'] for b in qbins]
        rho = results['models'][label]['threshold_free']['lex_plus_both']['spearman_rho']
        ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, color=col, capsize=2.5, lw=1.3, ms=4.2,
                    label=f'{label} ($\\rho$={rho:.2f})')
    ax.axvline(0.0, color='.5', lw=0.8, ls='--')
    ax.axhline(0.0, color='.7', lw=0.7, ls=':')
    ax.set(xlabel='Predicted $\\mathrm{logit}\\,P(\\mathrm{biased})$ (quintile means)',
           ylabel='Excess $|$SHAP$|$ in gold span',
           title='(a) Threshold-free localization (449 lex.+both)')
    ax.legend(frameon=False, fontsize=7.6, loc='upper left')
    ax.grid(alpha=0.18)

    conf = json.loads((ROOT / 'outputs/arr_m10_verdict/matched_error_results.json').read_text())['models']
    for i, (m, label, col, _) in enumerate(MODELS):
        c = conf[m]['calipers']['0.05']
        mu, lo, hi = 100 * c['mean_diff'], 100 * c['ci95_lo'], 100 * c['ci95_hi']
        bx.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt='o', capsize=3, color=col, ms=4.8, lw=1.3)
    bx.set(yticks=range(3),
           yticklabels=[f"{label} (n={conf[m]['calipers']['0.05']['n_pairs']})" for m, label, _, _ in MODELS],
           xlabel='FP − TP two-word masking drop (pp)',
           title='(b) Score-matched FP vs. TP masking')
    bx.invert_yaxis()
    bx.axvline(0, color='.4', lw=0.8, ls='--')
    bx.grid(axis='x', alpha=0.18)

    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.87, wspace=0.45)
    fig.savefig(TEX / 'evidence_and_errors_jan2027.pdf', metadata={'CreationDate': None})
    fig.savefig(OUT / 'evidence_and_errors_jan2027.png', dpi=200)
    plt.close(fig)
    print('Saved stage2_all1623_results.json and updated Figure 3!')


if __name__ == '__main__':
    main()
