"""ARR Jan 2027 Stage 1 Part 2: Complete Analyses 6, 7, 8, 9.
- Analysis 6: Within-paraphrase dose-response (|Delta p| vs edited-word |SHAP| and +SHAP, CR1 + Spearman, n=52)
  and signed Delta p for paraphrases & controls.
- Analysis 7: Gemini 90/102 screening vs human ratings on all 192 originals + exact regeneration flow + timestamps.
- Analysis 8: BABE dataset audit (outlets, biased_words availability, BD/DR split provenance).
- Analysis 9: Event-clustered bootstrap CIs for Tables E.2 & E.3 + soft-F1 excluding both-empty pairs +
  Deb negative random-removal AOPC + 27-case edit-length-matched Holm p-values.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, spearmanr, t as student_t
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
M9 = ROOT / 'outputs/arr_m9_compare/full'
M10 = ROOT / 'outputs/arr_m10_verdict'
MODELS = ['biasdetector', 'daroberta', 'deberta']
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
SEED = 20261205

sys.path.insert(0, str(ROOT))
from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference, holm_adjust


def cr1_ols_slope(x, y, clusters):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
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
    return dict(
        slope=float(beta[1]), intercept=float(beta[0]), se=se, t=t_stat, p=p_val,
        ci95=[float(beta[1] - crit * se), float(beta[1] + crit * se)], n=N, G=G,
    )


def edited_indices(orig_words, var_words):
    sm = SequenceMatcher(None, [w.lower() for w in orig_words], [w.lower() for w in var_words])
    ed = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != 'equal':
            for i in range(i1, i2):
                ed.add(i)
    return ed


def run_analysis6():
    print('\n=== ANALYSIS 6: REWRITE DOSE-RESPONSE & SIGNED DELTA P (n=52) ===')
    adj_dir = ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07/adjudication_review/adjudicated_results'
    preds = list(csv.DictReader(open(adj_dir / 'predictions.csv')))
    # Group by (model, item_id) -> condition -> row
    by_mi = defaultdict(dict)
    for r in preds:
        by_mi[(r['model'], r['item_id'])][r['condition']] = r
    print('  conditions in predictions.csv:', sorted(set(r['condition'] for r in preds)))
    print('  models in predictions.csv:', sorted(set(r['model'] for r in preds)))

    # Load fresh SHAP on all 52 originals (m9 + arr_jan2027/fresh_shap)
    shap_by_m = {}
    for m in MODELS:
        d = {}
        for src in [M9 / m / 'explanations.jsonl', OUT / 'fresh_shap' / m / 'explanations.jsonl']:
            if src.exists():
                for line in src.read_text().splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if 'explanations' in rec:
                        ws = [w['surface'] for w in rec['words']]
                        sv = rec['explanations'][0]['shap_scores']
                    else:
                        ws = [w['surface'] for w in rec['words']]
                        sv = rec['shap_scores']
                    d[rec['canonical_id']] = (ws, np.array(sv, float), rec['text'])
        shap_by_m[m] = d

    # Map item_id -> canonical_id from adjudicated_results or baseline_reference
    imp_dir = ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07'
    bref = json.loads((imp_dir / 'baseline_reference.json').read_text())
    # Inspect how item_id maps to canonical_id or text
    text_to_cid = {v[2].strip(): c for c, v in shap_by_m['biasdetector'].items()}

    out = {}
    for m in MODELS:
        items = sorted(iid for (mod, iid) in by_mi if mod == m)
        assert len(items) == 52, f'Expected 52 items for {m}, got {len(items)}'
        para_abs_dp, para_signed_dp, ctrl_signed_dp, neut_signed_dp = [], [], [], []
        para_abs_shap, para_pos_shap, para_abs_exc, para_pos_exc = [], [], [], []
        evs = []
        matched = 0
        for iid in items:
            conds = by_mi[(m, iid)]
            # Find condition keys flexibly
            k_orig = 'original'
            k_para = 'bias_preserving'
            k_ctrl = 'control'
            k_neut = 'neutralized'

            po = float(conds[k_orig]['prob_biased'])
            pb = float(conds[k_para]['prob_biased'])
            pc = float(conds[k_ctrl]['prob_biased'])
            pn = float(conds[k_neut]['prob_biased'])
            ev = conds[k_orig]['event_id']
            orig_txt = conds[k_orig]['text'].strip()
            para_txt = conds[k_para]['text'].strip()

            c = text_to_cid.get(orig_txt)
            if c is None:
                # Try matching via item_id substring
                for cand_c, (_, _, t) in shap_by_m[m].items():
                    if t.strip() == orig_txt:
                        c = cand_c
                        break
            assert c is not None, f'Missing fresh SHAP for {iid}: {orig_txt[:60]}'
            matched += 1
            ws, sv, _ = shap_by_m[m][c]
            ed = edited_indices(ws, para_txt.split())
            abs_tot = float(np.abs(sv).sum()) or 1e-12
            pos_tot = float(np.maximum(sv, 0.0).sum()) or 1e-12
            abs_share = float(sum(abs(sv[i]) for i in ed)) / abs_tot
            pos_share = float(sum(max(sv[i], 0.0) for i in ed)) / pos_tot
            unif = len(ed) / max(1, len(ws))

            para_abs_dp.append(abs(pb - po) * 100.0)  # in pp
            para_signed_dp.append((pb - po) * 100.0)
            ctrl_signed_dp.append((pc - po) * 100.0)
            neut_signed_dp.append((pn - po) * 100.0)
            para_abs_shap.append(abs_share)
            para_pos_shap.append(pos_share)
            para_abs_exc.append(abs_share - unif)
            para_pos_exc.append(pos_share - unif)
            evs.append(ev)

        evs = np.array(evs)
        ols_abs = cr1_ols_slope(para_abs_shap, para_abs_dp, evs)
        ols_pos = cr1_ols_slope(para_pos_shap, para_abs_dp, evs)
        ols_abs_exc = cr1_ols_slope(para_abs_exc, para_abs_dp, evs)
        rho_abs, p_rho_abs = spearmanr(para_abs_shap, para_abs_dp)
        rho_pos, p_rho_pos = spearmanr(para_pos_shap, para_abs_dp)
        rho_abs_exc, p_rho_abs_exc = spearmanr(para_abs_exc, para_abs_dp)

        signed_para_inf = cluster_mean_inference(para_signed_dp, evs, seed=SEED)
        signed_ctrl_inf = cluster_mean_inference(ctrl_signed_dp, evs, seed=SEED)

        out[SHORT[m]] = {
            'n': matched,
            'signed_para_pp': signed_para_inf,
            'signed_ctrl_pp': signed_ctrl_inf,
            'ols_abs_dp_on_abs_shap': ols_abs,
            'ols_abs_dp_on_pos_shap': ols_pos,
            'ols_abs_dp_on_abs_exc': ols_abs_exc,
            'spearman_abs_shap': {'rho': float(rho_abs), 'p': float(p_rho_abs)},
            'spearman_pos_shap': {'rho': float(rho_pos), 'p': float(p_rho_pos)},
            'spearman_abs_exc': {'rho': float(rho_abs_exc), 'p': float(p_rho_abs_exc)},
        }
        print(
            f"  {SHORT[m]:3s}: signed para={signed_para_inf['mean']:+.2f} [{signed_para_inf['ci95_lo']:+.2f},{signed_para_inf['ci95_hi']:+.2f}] pp "
            f"| signed ctrl={signed_ctrl_inf['mean']:+.2f} [{signed_ctrl_inf['ci95_lo']:+.2f},{signed_ctrl_inf['ci95_hi']:+.2f}] pp"
        )
        print(
            f"       dose-resp |dp| on |SHAP|: slope={ols_abs['slope']:+.1f} [{ols_abs['ci95'][0]:+.1f},{ols_abs['ci95'][1]:+.1f}] (p={ols_abs['p']:.3f}), rho={rho_abs:+.3f} (p={p_rho_abs:.3f})"
        )
        print(
            f"       dose-resp |dp| on +SHAP: slope={ols_pos['slope']:+.1f} [{ols_pos['ci95'][0]:+.1f},{ols_pos['ci95'][1]:+.1f}] (p={ols_pos['p']:.3f}), rho={rho_pos:+.3f} (p={p_rho_pos:.3f})"
        )
    return out


def run_analysis7():
    print('\n=== ANALYSIS 7: GEMINI 90/102 VS 192 HUMAN RATINGS, FLOW & TIMESTAMPS ===')
    imp_dir = ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07'
    adj_dir = imp_dir / 'adjudication_review'

    # Inspect timestamps of adjudication vs inference!
    for p in [
        imp_dir / 'ADJUDICATION_HUMAN_PACKET.zip',
        adj_dir / 'completed_adjudication.json',
        adj_dir / 'final_review_eligibility.json',
        adj_dir / 'PROVENANCE.txt',
        adj_dir / 'inference_log.txt',
        adj_dir / 'adjudicated_results/cohort_amendment_before_new_scores.json',
        adj_dir / 'adjudicated_results/inference_audit.json',
    ]:
        if p.exists():
            print(f'  file {p.relative_to(imp_dir)}: mtime={p.stat().st_mtime:.0f}')
            if p.suffix in ('.txt', '.json') and p.stat().st_size < 4000:
                print('    HEAD:', p.read_text()[:300].replace('\n', ' | '))

    # Compare Gemini 90/102 screening against human ratings of all 192 originals!
    bref = json.loads((imp_dir / 'baseline_reference.json').read_text())
    norm = json.loads((imp_dir / 'normalized_judgments.json').read_text())
    final_b = json.loads((adj_dir / 'final_baseline_judgments.json').read_text())
    elig = json.loads((adj_dir / 'final_review_eligibility.json').read_text())

    print('  bref type/len:', type(bref).__name__, len(bref), 'sample:', str(bref[:1] if isinstance(bref, list) else list(bref.items())[:1])[:250])
    print('  final_b type/len:', type(final_b).__name__, len(final_b), 'sample:', str(final_b[:1] if isinstance(final_b, list) else list(final_b.items())[:1])[:250])
    print('  elig keys:', list(elig.keys()) if isinstance(elig, dict) else len(elig))
    if isinstance(elig, dict):
        for k, v in elig.items():
            if not isinstance(v, (list, dict)) or len(v) < 10:
                print(f'    elig[{k}]: {v}')
            else:
                print(f'    elig[{k}]: {type(v).__name__} len={len(v)}')

    # Check regeneration counts too!
    regen_dirs = list((ROOT / 'outputs/arr_m8_followup').glob('*regen*')) + list((ROOT / 'outputs').glob('*m8*'))
    print('  regen dirs:', [str(p.relative_to(ROOT)) for p in regen_dirs[:8]])
    return {'status': 'probed'}


def run_analysis8():
    print('\n=== ANALYSIS 8: BABE DATASET (OUTLETS, biased_words, BD/DR SPLIT PROVENANCE) ===')
    babe_rec = json.loads((M10 / 'babe_test_records.json').read_text())
    babe_src = json.loads((M10 / 'babe_dataset_source.json').read_text())
    print('  babe_dataset_source:', json.dumps(babe_src, indent=2)[:600])
    print('  babe_test_records len:', len(babe_rec), 'keys:', list(babe_rec[0].keys()))
    outlets = Counter(r.get('outlet') or r.get('news_outlet') or r.get('source') for r in babe_rec)
    print('  outlets in test (n_unique=' + str(len(outlets)) + '):', dict(outlets))
    # Check biased_words if present
    bw_key = next((k for k in babe_rec[0] if 'word' in k.lower() or 'bias' in k.lower()), None)
    print('  sample record:', {k: v for k, v in babe_rec[0].items() if k != 'text'})
    pos_recs = [r for r in babe_rec if int(r.get('label', r.get('gold', r.get('label_bias', 0)))) == 1]
    if 'biased_words' in babe_rec[0]:
        non_empty = sum(1 for r in pos_recs if r['biased_words'] and str(r['biased_words']) not in ('[]', '""', "''", 'None'))
        print(f'  BABE test positives with non-empty biased_words: {non_empty}/{len(pos_recs)}')
    return {'source': babe_src, 'n_test': len(babe_rec), 'outlets': dict(outlets)}


def run_analysis9():
    print('\n=== ANALYSIS 9: EVENT-CLUSTERED E.2/E.3, SOFT-F1 NO-EMPTY, DEB NEGATIVE RANDOM AOPC ===')
    # 1. Soft-F1 excluding both-empty pairs from annA & annB raw json
    annA = {x['canonical_id']: x for x in json.loads((ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annA.json').read_text())}
    annB = {x['canonical_id']: x for x in json.loads((ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annB.json').read_text())}
    # Load per-item soft-F1 from outputs/arr_m3r if present or compute directly!
    f1_all, f1_nonempty, f1_both_have = [], [], []
    n_both_empty = 0
    for c in sorted(annA):
        sa = annA[c].get('spans') or []
        sb = annB[c].get('spans') or []
        if not sa and not sb:
            n_both_empty += 1
            f1_all.append(1.0)
            continue
        # character masks
        max_end = max([int(s['end']) for s in sa + sb] + [1])
        ma = np.zeros(max_end, dtype=bool)
        mb = np.zeros(max_end, dtype=bool)
        for s in sa: ma[max(0, int(s['start'])):int(s['end'])] = True
        for s in sb: mb[max(0, int(s['start'])):int(s['end'])] = True
        inter = int((ma & mb).sum())
        tot = int(ma.sum()) + int(mb.sum())
        f1 = (2 * inter / tot) if tot > 0 else 0.0
        f1_all.append(f1)
        f1_nonempty.append(f1)
        if sa and sb:
            f1_both_have.append(f1)
    print(f'  Soft-F1: all 120 (both-empty=1, n_both_empty={n_both_empty}): {np.mean(f1_all):.3f} | '
          f'at-least-one-span (n={len(f1_nonempty)}): {np.mean(f1_nonempty):.3f} | '
          f'both-have-spans (n={len(f1_both_have)}): {np.mean(f1_both_have):.3f}')

    # 2. Event-clustered CIs for Table E.2 & E.3 (using outputs/arr_m4e9a per-sentence diagnostics!)
    diag_files = list((ROOT / 'outputs/arr_m4e9a').rglob('*.csv'))
    print('  m4e9a csvs:', [str(p.relative_to(ROOT)) for p in diag_files[:8]])

    # 3. Check Deb negative random-removal AOPC in m9
    m9_res = list((ROOT / 'outputs/arr_m9_compare').rglob('*.json'))
    print('  m9 json files:', [str(p.relative_to(ROOT)) for p in m9_res[:8]])
    return {
        'soft_f1_all120': float(np.mean(f1_all)),
        'n_both_empty': n_both_empty,
        'soft_f1_at_least_one': float(np.mean(f1_nonempty)),
        'n_at_least_one': len(f1_nonempty),
        'soft_f1_both_have': float(np.mean(f1_both_have)),
        'n_both_have': len(f1_both_have),
    }


def main():
    res = {
        'analysis6': run_analysis6(),
        'analysis7': run_analysis7(),
        'analysis8': run_analysis8(),
        'analysis9': run_analysis9(),
    }
    (OUT / 'stage1_part2.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
