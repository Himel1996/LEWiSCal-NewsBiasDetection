"""ARR Jan 2027 Track 1: Zero-inference empirical analyses.

Computes:
1. BABE in-domain calibration (ECE, Brier, 5/10/15/20 bins, mean prob, paired contrasts) + pinned BABE AUPRC.
2. BASIL 5-fold event-separated Temperature Scaling & Platt Scaling (Temp + Intercept) alongside Unchanged / Prior-odds / Intercept.
3. DeBERTa full parity on BASIL AUPRC by bias-type & quote stratum.
4. LIME vs. SHAP vs. Occlusion BASIL gold-span alignment (plausibility) on the 137 fresh perturbation positives (85 lex-only, 40 inf-only).
5. Three-model (BD, DR, Deb) TP-vs-FN excess gold-span alignment on BOTH full cached BASIL explanations (adding Deb!) and fresh original200 explanations.
6. Three-model (BD-DR, BD-Deb, DR-Deb) Jaccard@5 excess over exact conditional null & cosine |SHAP| on the 200 fresh shared BASIL inputs.
7. Stratified Human-BASIL agreement by BASIL gold category (lex_only, inf_only, both, non_biased) + needs_context rates.
"""
from pathlib import Path
import sys, json, csv, hashlib, random, collections, itertools
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar, minimize
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
OUT.mkdir(parents=True, exist_ok=True)
M9 = ROOT / 'outputs/arr_m9_compare'
M10 = ROOT / 'outputs/arr_m10_verdict'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))
sys.path.insert(0, str(ROOT / 'scripts/arr_m10_verdict'))

from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference, holm_adjust
from scripts.arr_m2c.gold_span_metrics import GoldSpan, compute_sentence_metrics, random_length_matched_spans
from scripts.arr_m2.offset_alignment import align_record, source_word_spans

MODELS = ['biasdetector', 'daroberta', 'deberta']
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
SEED = 20261202
PUNCT = '.,!?;:"()[]{}'


def load_json(p): return json.loads(Path(p).read_text())
def load_jsonl(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def load_csv(p): return list(csv.DictReader(Path(p).open()))
def cid(x): return f'basil:{x["triplet_uuid"]}|{x["outlet_idx"]}|{x["sentence_idx"]}'


def ece_brier(y, p, n_bins=10, w=None):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if w is None:
        w = np.ones(len(y), float)
    total = float(w.sum())
    bins = np.minimum(n_bins - 1, (p * n_bins).astype(int))
    ece = 0.0
    for b in range(n_bins):
        keep = bins == b
        mass = float(w[keep].sum())
        if mass > 0:
            ece += abs(float(np.sum(w[keep] * (p[keep] - y[keep])))) / total
    brier = float(np.sum(w * (p - y) ** 2) / total)
    return dict(ece=ece, brier=brier, mean_prob=float(np.sum(w * p) / total))


def ci95(arr):
    a = np.asarray(arr, float)
    return dict(ci95_lo=float(np.quantile(a, 0.025)), ci95_hi=float(np.quantile(a, 0.975)))


def run_babe_calibration():
    print("\n=== 1. BABE IN-DOMAIN CALIBRATION & PINNED AUPRC ===")
    probs = {}
    yb = None
    for m in MODELS:
        rec = load_json(M10 / m / 'babe_test_predictions.json')
        y = np.array([int(r['gold']) for r in rec])
        p = np.array([float(r['probability']) for r in rec])
        if yb is None:
            yb = y
        else:
            assert np.array_equal(yb, y)
        probs[m] = p

    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(yb), size=(2000, len(yb)))
    res = {'prevalence': float(yb.mean()), 'n': int(len(yb)), 'models': {}, 'pairs': {}}
    boots = {m: {'ece': [], 'brier': []} for m in MODELS}

    for m in MODELS:
        p = probs[m]
        base = ece_brier(yb, p, 10)
        auprc = float(average_precision_score(yb, p))
        bin_check = {str(nb): ece_brier(yb, p, nb)['ece'] for nb in [5, 10, 15, 20]}
        for d in draws:
            mb = ece_brier(yb[d], p[d], 10)
            boots[m]['ece'].append(mb['ece'])
            boots[m]['brier'].append(mb['brier'])
        res['models'][m] = dict(
            auprc=auprc,
            mean_prob=base['mean_prob'],
            ece=dict(mean=base['ece'], **ci95(boots[m]['ece'])),
            brier=dict(mean=base['brier'], **ci95(boots[m]['brier'])),
            ece_bins=bin_check,
        )
        print(f"  {SHORT[m]}: AUPRC={auprc:.4f}, mean_p={base['mean_prob']:.3f} (prev={yb.mean():.3f}), "
              f"ECE={base['ece']:.3f} [{res['models'][m]['ece']['ci95_lo']:.3f}, {res['models'][m]['ece']['ci95_hi']:.3f}], "
              f"Brier={base['brier']:.3f} [{res['models'][m]['brier']['ci95_lo']:.3f}, {res['models'][m]['brier']['ci95_hi']:.3f}]")

    for a, b in [('daroberta', 'biasdetector'), ('daroberta', 'deberta'), ('biasdetector', 'deberta')]:
        pair_key = f"{SHORT[a]}-{SHORT[b]}"
        res['pairs'][pair_key] = {}
        for metric in ['ece', 'brier']:
            diff_pt = res['models'][a][metric]['mean'] - res['models'][b][metric]['mean']
            diff_boot = np.asarray(boots[a][metric]) - np.asarray(boots[b][metric])
            res['pairs'][pair_key][metric] = dict(diff=diff_pt, **ci95(diff_boot))
            print(f"  {pair_key} {metric}: {diff_pt:+.3f} [{res['pairs'][pair_key][metric]['ci95_lo']:+.3f}, {res['pairs'][pair_key][metric]['ci95_hi']:+.3f}]")
    return res


def run_basil_temperature_scaling():
    print("\n=== 2. BASIL 5-FOLD EVENT-SEPARATED TEMPERATURE & PLATT SCALING ===")
    sent = load_csv(ROOT / 'basil_sentences.csv')
    keys = [cid(x) for x in sent]
    y = np.array([int(x['biased']) for x in sent])
    events = np.array([x['triplet_uuid'] for x in sent])
    unique, inverse = np.unique(events, return_inverse=True)
    G = len(unique)
    folds = {r['triplet_uuid']: int(r['heldout_fold']) for r in load_csv(ROOT / 'outputs/arr_m4e18/validation_event_folds.csv')}
    fold = np.array([folds[e] for e in events])

    rng = np.random.default_rng(SEED)
    draws = rng.integers(G, size=(2000, G))
    evweights = np.array([np.bincount(d, minlength=G) for d in draws])

    res = {}
    for m in MODELS:
        by = {cid(r): float(r['prob_biased']) for r in load_csv(ROOT / f'outputs/basil/predictions_{m}.csv')}
        p = np.array([by[k] for k in keys])
        z = logit(np.clip(p, 1e-7, 1 - 1e-7))
        temp_only = np.zeros(len(y))
        platt = np.zeros(len(y))
        intercept = np.zeros(len(y))
        prior = np.zeros(len(y))
        fold_params = []

        for f in range(5):
            test = fold == f
            valid = ~test
            prevalence = float(y[valid].mean())
            offset = logit(prevalence) - logit(1740 / 3121)
            prior[test] = expit(z[test] + offset)

            # Intercept-only
            sol_b = minimize_scalar(lambda b: float(np.mean(np.logaddexp(0, z[valid] + b) - y[valid] * (z[valid] + b))),
                                    bounds=(-10, 10), method='bounded')
            intercept[test] = expit(z[test] + sol_b.x)

            # Temperature-only (T > 0, optimize log T)
            sol_t = minimize_scalar(lambda lt: float(np.mean(np.logaddexp(0, z[valid] / np.exp(lt)) - y[valid] * (z[valid] / np.exp(lt)))),
                                    bounds=(-3, 3), method='bounded')
            T = float(np.exp(sol_t.x))
            temp_only[test] = expit(z[test] / T)

            # Platt scaling (a*z + b)
            sol_p = minimize(lambda ab: float(np.mean(np.logaddexp(0, ab[0] * z[valid] + ab[1]) - y[valid] * (ab[0] * z[valid] + ab[1]))),
                             x0=[1.0, 0.0], method='BFGS')
            platt[test] = expit(sol_p.x[0] * z[test] + sol_p.x[1])
            fold_params.append(dict(fold=f, T=T, intercept=float(sol_b.x), platt_a=float(sol_p.x[0]), platt_b=float(sol_p.x[1])))

        variants = dict(unchanged=p, prior_odds=prior, intercept_only=intercept, temp_only=temp_only, platt=platt)
        mres = {'fold_params': fold_params}
        for name, q in variants.items():
            base = ece_brier(y, q, 10)
            be, bb = [], []
            for w in evweights:
                x = ece_brier(y, q, 10, w[inverse])
                be.append(x['ece']); bb.append(x['brier'])
            mres[name] = dict(ece=dict(mean=base['ece'], **ci95(be)), brier=dict(mean=base['brier'], **ci95(bb)))
        res[m] = mres
        print(f"  {SHORT[m]}: Unch ECE={mres['unchanged']['ece']['mean']:.3f}/Brier={mres['unchanged']['brier']['mean']:.3f} | "
              f"Prior={mres['prior_odds']['ece']['mean']:.3f} | Int={mres['intercept_only']['ece']['mean']:.3f} | "
              f"Temp={mres['temp_only']['ece']['mean']:.3f}/Brier={mres['temp_only']['brier']['mean']:.3f} (mean T={np.mean([fp['T'] for fp in fold_params]):.2f}) | "
              f"Platt={mres['platt']['ece']['mean']:.3f}/Brier={mres['platt']['brier']['mean']:.3f}")
    return res


def run_basil_auprc_strata_all3():
    print("\n=== 3. BASIL AUPRC BY BIAS-TYPE & QUOTE STRATUM (ALL 3 MODELS) ===")
    sent = load_csv(ROOT / 'basil_sentences.csv')
    preds = {m: {cid(r): float(r['prob_biased']) for r in load_csv(ROOT / f'outputs/basil/predictions_{m}.csv')} for m in MODELS}
    strata_defs = [
        ('Full', lambda x: True),
        ('Lex-only', lambda x: int(x['biased']) == 0 or (int(x['has_lex']) == 1 and int(x['has_inf']) == 0)),
        ('Inf-only', lambda x: int(x['biased']) == 0 or (int(x['has_inf']) == 1 and int(x['has_lex']) == 0)),
        ('Both-types', lambda x: int(x['biased']) == 0 or int(x['has_both_types']) == 1),
        ('Quote-excluded', lambda x: int(x['biased']) == 0 or x['quote_status'] in ('no_quote', 'mixed')),
        ('Quote-only', lambda x: int(x['biased']) == 0 or x['quote_status'] == 'all_in_quote'),
    ]
    out = []
    for name, fn in strata_defs:
        sub = [x for x in sent if fn(x)]
        y = np.array([int(x['biased']) for x in sub])
        base = float(y.mean())
        row = dict(stratum=name, n=len(sub), n_pos=int(y.sum()), baseline=base)
        for m in MODELS:
            p = np.array([preds[m][cid(x)] for x in sub])
            ap = float(average_precision_score(y, p))
            row[f'{SHORT[m]}_auprc'] = ap
            row[f'{SHORT[m]}_lift'] = ap / base
        out.append(row)
        print(f"  {name:15s} n={len(sub):4d} base={base:.3f} | "
              f"BD={row['BD_auprc']:.3f} ({row['BD_lift']:.2f}x) | "
              f"DR={row['DR_auprc']:.3f} ({row['DR_lift']:.2f}x) | "
              f"Deb={row['Deb_auprc']:.3f} ({row['Deb_lift']:.2f}x)")
    return out


def run_lime_vs_shap_gold_span():
    print("\n=== 4. LIME vs SHAP vs OCCLUSION BASIL GOLD-SPAN ALIGNMENT (FRESH 137 POSITIVES) ===")
    gold = collections.defaultdict(list)
    for r in load_csv(ROOT / 'outputs/arr_m1/basil_spans/gold_spans.csv'):
        gold[cid(r)].append(GoldSpan(int(r['start']), int(r['end']), r['bias'], r['span_txt']))

    fs = {m: {x['canonical_id']: x for x in load_jsonl(M9 / f'full/{m}/explanations.jsonl')} for m in MODELS}
    original = [r for r in load_json(M9 / 'inputs_frozen.json') if r['cohort'] == 'original200']

    details = []
    for r in original:
        i = r['canonical_id']
        sp = gold.get(i, [])
        if not sp:
            continue
        text = r['text']
        controls = [random_length_matched_spans(text, sp, random.Random(int(hashlib.sha256(f'{i}|{d}|20261202'.encode()).hexdigest()[:8], 16))) for d in range(20)]
        for m in MODELS:
            rec = fs[m][i]
            v = rec['explanations'][0]
            method_scores = {
                'shap': v['shap_scores'],
                'lime': v['lime_scores'],
                'occlusion': rec['occlusion_scores'],
            }
            for method, scores in method_scores.items():
                ws = source_word_spans(text)
                for w, val in zip(ws, scores):
                    w.shap = float(val)
                g = compute_sentence_metrics(text, ws, sp)
                ctrl = [compute_sentence_metrics(text, ws, s) for s in controls]
                details.append(dict(
                    model=m, method=method, canonical_id=i, event_id=r['event_id'],
                    own_outcome=rec['own_outcome'], category=g['ann_category'],
                    gold_abs=g['abs_mass_in_gold'], rand_abs=float(np.mean([x['abs_mass_in_gold'] for x in ctrl])),
                    abs_excess=g['abs_mass_in_gold'] - float(np.mean([x['abs_mass_in_gold'] for x in ctrl])),
                    pos_excess=g['pos_mass_in_gold'] - float(np.mean([x['pos_mass_in_gold'] for x in ctrl])),
                ))

    res = {'by_model_method': {}, 'contrasts_lex_only': {}, 'fresh_tp_vs_fn': {}}
    for cat in ['lex_only', 'inf_only']:
        res['by_model_method'][cat] = {}
        print(f"  -- Category: {cat} --")
        for m in MODELS:
            res['by_model_method'][cat][m] = {}
            for method in ['shap', 'lime', 'occlusion']:
                sub = [x for x in details if x['model'] == m and x['method'] == method and x['category'] == cat]
                st = cluster_mean_inference([x['abs_excess'] for x in sub], [x['event_id'] for x in sub], seed=SEED)
                st_pos = cluster_mean_inference([x['pos_excess'] for x in sub], [x['event_id'] for x in sub], seed=SEED)
                res['by_model_method'][cat][m][method] = dict(abs_excess=st, pos_excess=st_pos)
                print(f"    {SHORT[m]:3s} {method:9s} (n={st['n']}, ev={st['events']}): "
                      f"abs={st['mean']:+.3f} [{st['ci95_lo']:+.3f}, {st['ci95_hi']:+.3f}] | "
                      f"pos={st_pos['mean']:+.3f} [{st_pos['ci95_lo']:+.3f}, {st_pos['ci95_hi']:+.3f}]")

    # Paired contrasts SHAP - LIME and SHAP - Occlusion on lex_only
    print("  -- Paired SHAP - comparator contrasts (lex_only, abs_excess) --")
    pvals_lime, keys_lime = [], []
    for m in MODELS:
        sh = {x['canonical_id']: x for x in details if x['model'] == m and x['method'] == 'shap' and x['category'] == 'lex_only'}
        for comp in ['lime', 'occlusion']:
            cm = {x['canonical_id']: x for x in details if x['model'] == m and x['method'] == comp and x['category'] == 'lex_only'}
            cids = sorted(sh)
            diffs = [sh[c]['abs_excess'] - cm[c]['abs_excess'] for c in cids]
            evs = [sh[c]['event_id'] for c in cids]
            st = cluster_mean_inference(diffs, evs, seed=SEED)
            res['contrasts_lex_only'][f'{SHORT[m]}_shap_minus_{comp}'] = st
            if comp == 'lime':
                pvals_lime.append(st['p_cluster_t']); keys_lime.append(f'{SHORT[m]}_shap_minus_lime')
            print(f"    {SHORT[m]} SHAP-{comp}: {st['mean']:+.3f} [{st['ci95_lo']:+.3f}, {st['ci95_hi']:+.3f}], p={st['p_cluster_t']:.4g}")
    for k, hp in zip(keys_lime, holm_adjust(pvals_lime)):
        res['contrasts_lex_only'][k]['p_holm3'] = float(hp)

    # Fresh TP vs FN on original200 for all 3 models (SHAP)
    print("  -- Fresh source-preserving TP - FN excess mass (original200, all 3 models) --")
    for m in MODELS:
        res['fresh_tp_vs_fn'][m] = {}
        for cat in ['lex_only', 'inf_only']:
            sub = [x for x in details if x['model'] == m and x['method'] == 'shap' and x['category'] == cat]
            tp = [x for x in sub if x['own_outcome'] == 'TP']
            fn = [x for x in sub if x['own_outcome'] == 'FN']
            # Event-cluster bootstrap for difference of pooled means
            evs = sorted({x['event_id'] for x in sub})
            rng = np.random.default_rng(7)
            by_ev = {e: [x for x in sub if x['event_id'] == e] for e in evs}
            pt = float(np.mean([x['abs_excess'] for x in tp]) - np.mean([x['abs_excess'] for x in fn]))
            bvals = []
            for _ in range(2000):
                samp = [x for e in rng.choice(evs, size=len(evs), replace=True) for x in by_ev[e]]
                stp = [x['abs_excess'] for x in samp if x['own_outcome'] == 'TP']
                sfn = [x['abs_excess'] for x in samp if x['own_outcome'] == 'FN']
                if stp and sfn:
                    bvals.append(float(np.mean(stp) - np.mean(sfn)))
            res['fresh_tp_vs_fn'][m][cat] = dict(
                n_tp=len(tp), n_fn=len(fn),
                tp_mean=float(np.mean([x['abs_excess'] for x in tp])),
                fn_mean=float(np.mean([x['abs_excess'] for x in fn])),
                diff=pt, **ci95(bvals)
            )
            r0 = res['fresh_tp_vs_fn'][m][cat]
            print(f"    {SHORT[m]:3s} {cat:8s} (TP={len(tp)}/FN={len(fn)}): TP={r0['tp_mean']:.3f}, FN={r0['fn_mean']:.3f}, "
                  f"TP-FN={pt:+.3f} [{r0['ci95_lo']:+.3f}, {r0['ci95_hi']:+.3f}]")
    return res


def run_cached_deberta_tp_fn():
    print("\n=== 5. CACHED FULL BASIL TP-vs-FN FOR DEBERTA (PARITY WITH BD/DR IN FIG 3a) ===")
    p_csv = ROOT / 'outputs/arr_m2c/gold_span_alignment.csv'
    rows_g = load_csv(p_csv)
    preds = {m: {cid(r): float(r['prob_biased']) for r in load_csv(ROOT / f'outputs/basil/predictions_{m}.csv')} for m in MODELS}
    sent_ev = {cid(r): r['triplet_uuid'] for r in load_csv(ROOT / 'basil_sentences.csv')}

    res = {}
    for m in MODELS:
        res[m] = {}
        for cat in ['lex_only', 'inf_only']:
            sub = [r for r in rows_g if r['model'] == m and r['ann_category'] == cat]
            for r in sub:
                c = r['canonical_id']
                r['_tp'] = 1 if preds[m][c] >= 0.5 else 0
                r['_ev'] = sent_ev[c]
                r['_exc'] = float(r['abs_minus_random_span'])
            tp = [r for r in sub if r['_tp'] == 1]
            fn = [r for r in sub if r['_tp'] == 0]
            evs = sorted({r['_ev'] for r in sub})
            by_ev = {e: [r for r in sub if r['_ev'] == e] for e in evs}
            rng = np.random.default_rng(7)
            pt = float(np.mean([r['_exc'] for r in tp]) - np.mean([r['_exc'] for r in fn]))
            bvals = []
            for _ in range(2000):
                samp = [r for e in rng.choice(evs, size=len(evs), replace=True) for r in by_ev[e]]
                stp = [r['_exc'] for r in samp if r['_tp'] == 1]
                sfn = [r['_exc'] for r in samp if r['_tp'] == 0]
                if stp and sfn:
                    bvals.append(float(np.mean(stp) - np.mean(sfn)))
            res[m][cat] = dict(
                n_tp=len(tp), n_fn=len(fn),
                tp_mean=float(np.mean([r['_exc'] for r in tp])),
                fn_mean=float(np.mean([r['_exc'] for r in fn])),
                diff=pt, **ci95(bvals)
            )
            r0 = res[m][cat]
            print(f"  {SHORT[m]:3s} {cat:8s} (n_TP={len(tp)}/n_FN={len(fn)}): TP={r0['tp_mean']:.3f}, FN={r0['fn_mean']:.3f}, "
                  f"TP-FN={pt:+.3f} [{r0['ci95_lo']:+.3f}, {r0['ci95_hi']:+.3f}]")
    return res


def run_three_model_fresh_overlap():
    print("\n=== 6. THREE-MODEL FRESH OVERLAP (JACCARD@5 EXCESS & COSINE |SHAP| ON ORIGINAL 200) ===")
    fs = {m: {x['canonical_id']: x for x in load_jsonl(M9 / f'full/{m}/explanations.jsonl')} for m in MODELS}
    ids = sorted(r['canonical_id'] for r in load_json(M9 / 'inputs_frozen.json') if r['cohort'] == 'original200')

    def bag_and_top(rec, k=5):
        ws = source_word_spans(rec['text'])
        scores = rec['explanations'][0]['shap_scores']
        bag = collections.defaultdict(float)
        eligible = []
        for w, v in zip(ws, scores):
            norm = w.surface.lower().strip(PUNCT)
            if norm:
                bag[norm] += abs(float(v))
                eligible.append((abs(float(v)), w.index, norm))
        eligible.sort(key=lambda x: (-x[0], x[1]))
        top_set = {x[2] for x in eligible[:k]}
        tot = sum(bag.values())
        if tot > 0:
            bag = {k0: v0 / tot for k0, v0 in bag.items()}
        return top_set, bag

    def cos_sim(b1, b2):
        keys = set(b1) | set(b2)
        num = sum(b1.get(k, 0.0) * b2.get(k, 0.0) for k in keys)
        d1 = np.sqrt(sum(v * v for v in b1.values()))
        d2 = np.sqrt(sum(v * v for v in b2.values()))
        return float(num / (d1 * d2)) if d1 > 0 and d2 > 0 else 0.0

    res = {}
    for a, b in itertools.combinations(MODELS, 2):
        raws, excs, coss, evs = [], [], [], []
        for i in ids:
            ta, ba = bag_and_top(fs[a][i], 5)
            tb, bb = bag_and_top(fs[b][i], 5)
            V = set(ba) | set(bb)
            N, na, nb = len(V), len(ta), len(tb)
            raw = len(ta & tb) / len(ta | tb)
            xs = np.arange(max(0, na + nb - N), min(na, nb) + 1)
            null = float(np.sum(hypergeom.pmf(xs, N, na, nb) * xs / (na + nb - xs)))
            raws.append(raw); excs.append(raw - null); coss.append(cos_sim(ba, bb)); evs.append(fs[a][i]['event_id'])

        # Event-cluster bootstrap for medians
        u_ev = np.unique(evs)
        ev_arr = np.asarray(evs)
        groups = [np.where(ev_arr == e)[0] for e in u_ev]
        rng = np.random.default_rng(SEED)
        b_raw, b_exc, b_cos = [], [], []
        ra, ea, ca = np.asarray(raws), np.asarray(excs), np.asarray(coss)
        for draw in rng.integers(len(u_ev), size=(2000, len(u_ev))):
            idx = np.concatenate([groups[j] for j in draw])
            b_raw.append(float(np.median(ra[idx])))
            b_exc.append(float(np.median(ea[idx])))
            b_cos.append(float(np.median(ca[idx])))
        mean_test = cluster_mean_inference(excs, evs, seed=SEED)
        pk = f"{SHORT[a]}-{SHORT[b]}"
        res[pk] = dict(
            n=len(ids), events=len(u_ev),
            jac5_median=dict(val=float(np.median(ra)), **ci95(b_raw)),
            exc5_median=dict(val=float(np.median(ea)), **ci95(b_exc)),
            cos_median=dict(val=float(np.median(ca)), **ci95(b_cos)),
            exc5_mean_test=mean_test,
        )
        print(f"  {pk:7s} (n={len(ids)}): Jac@5={np.median(ra):.3f}, Exc@5={np.median(ea):.3f} "
              f"[{res[pk]['exc5_median']['ci95_lo']:.3f}, {res[pk]['exc5_median']['ci95_hi']:.3f}], "
              f"Cos={np.median(ca):.3f} [{res[pk]['cos_median']['ci95_lo']:.3f}, {res[pk]['cos_median']['ci95_hi']:.3f}], "
              f"mean_exc={mean_test['mean']:.3f} (p={mean_test['p_cluster_t']:.3g})")
    return res


def run_stratified_human_basil():
    print("\n=== 7. STRATIFIED HUMAN vs BASIL AGREEMENT BY GOLD CATEGORY ===")
    hvb = load_csv(ROOT / 'outputs/arr_m3r/human_vs_basil_by_item.csv')
    annA = {x['item_id']: x for x in load_json(ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annA.json')}
    annB = {x['item_id']: x for x in load_json(ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annB.json')}
    anns = {'annA': annA, 'annB': annB}

    res = {}
    for ann in ['annA', 'annB']:
        res[ann] = {}
        sub_all = [r for r in hvb if r['annotator'] == ann]
        print(f"  -- {ann} --")
        for cat in ['lex_only', 'inf_only', 'both', 'non_biased']:
            sub = [r for r in sub_all if r['GOLD_category'] == cat]
            yes_rate = np.mean([r['human_present'] == 'yes' for r in sub])
            agree_rate = np.mean([int(r['bin_agree']) for r in sub])
            ctx_yes = np.mean([anns[ann][r['item_id']].get('needs_context') == 'yes' for r in sub])
            has_span = np.mean([bool(anns[ann][r['item_id']].get('spans')) for r in sub])
            res[ann][cat] = dict(n=len(sub), human_yes_rate=float(yes_rate), bin_agree_rate=float(agree_rate),
                                 needs_context_rate=float(ctx_yes), has_span_rate=float(has_span))
            print(f"    {cat:10s} (n={len(sub)}): human_yes={yes_rate:.1%}, bin_agree={agree_rate:.1%}, "
                  f"needs_ctx={ctx_yes:.1%}, has_span={has_span:.1%}")
        # Binary kappa restricted to lex_only + non_biased vs inf_only + non_biased
        for label, cats in [('lex_vs_non', {'lex_only', 'non_biased'}), ('inf_vs_non', {'inf_only', 'non_biased'}), ('all', {'lex_only', 'inf_only', 'both', 'non_biased'})]:
            sub = [r for r in sub_all if r['GOLD_category'] in cats]
            k = float(cohen_kappa_score([r['gold_bin'] for r in sub], [r['human_present'] for r in sub]))
            res[ann][f'kappa_{label}'] = k
            print(f"    kappa({label}): {k:.3f}")
    return res


def main():
    out = dict(
        babe_calibration=run_babe_calibration(),
        basil_calibration_extended=run_basil_temperature_scaling(),
        basil_auprc_all3=run_basil_auprc_strata_all3(),
        lime_vs_shap_gold_span=run_lime_vs_shap_gold_span(),
        cached_tp_vs_fn_all3=run_cached_deberta_tp_fn(),
        fresh_three_model_overlap=run_three_model_fresh_overlap(),
        stratified_human_basil=run_stratified_human_basil(),
    )
    (OUT / 'track1_results.json').write_text(json.dumps(out, indent=2) + '\n')
    print("\nSaved outputs/arr_jan2027/track1_results.json")


if __name__ == '__main__':
    main()
