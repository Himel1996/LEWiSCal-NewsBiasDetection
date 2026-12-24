"""ARR Jan 2027 Stage 4: Final zero-inference verification analyses (A, B, C + helper audits).

Uses existing 100% fresh source-preserving SHAP across all 1,623 BASIL gold positives x 3 models:
- Analysis A: Random-span baseline (20 length-matched spans) for signed-SHAP FN/TP split (>0 and >=+0.05).
- Analysis B: Unstratified 3-model Exc@5, Cosine |SHAP|, and Spearman rho vs |p_a - p_b| on ALL 1,623 gold positives.
- Analysis C: Informational-only coverage ceiling (<90%, <80%, ==100%), sub-ceiling excess & rho,
              informational-only AUROC (+CIs), content-word token share, and Table D.1 exact hypergeometric null.
"""
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import hypergeom, spearmanr, t as student_t
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
M9 = ROOT / 'outputs/arr_m9_compare/full'
FRESH_PRIOR = OUT / 'fresh_shap'
FRESH_ALL = OUT / 'fresh_gold_all1623'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))
from scripts.arr_m2.offset_alignment import SourceWord
from scripts.arr_m2c.gold_span_metrics import GoldSpan, compute_sentence_metrics, random_length_matched_spans

MODELS = ['biasdetector', 'daroberta', 'deberta']
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
PAIRS = [('biasdetector', 'daroberta', 'BD-DR'), ('biasdetector', 'deberta', 'BD-Deb'), ('daroberta', 'deberta', 'DR-Deb')]
VAL_THRESH = {'biasdetector': 0.05, 'daroberta': 0.19, 'deberta': 0.04}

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


def norm_word(w):
    return re.sub(r"^[\W_]+|[\W_]+$", "", w.lower())


def exact_hyp_expected_jaccard(N, a, b):
    if N == 0 or (a == 0 and b == 0):
        return 0.0
    lo = max(0, a + b - N)
    hi = min(a, b)
    xs = np.arange(lo, hi + 1)
    pmf = hypergeom.pmf(xs, N, a, b)
    return float(np.sum(pmf * (xs / (a + b - xs))))


def cr1_mean_test(diffs, clusters):
    diffs = np.asarray(diffs, float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    G = len(uniq)
    mu = float(np.mean(diffs))
    c_sums = np.array([float(np.sum(diffs[clusters == g] - mu)) for g in uniq])
    se = math.sqrt((G / max(G - 1, 1)) * float(np.sum(c_sums ** 2))) / len(diffs)
    t_val = mu / se if se > 0 else 0.0
    p_val = float(2.0 * student_t.sf(abs(t_val), df=max(G - 1, 1)))
    return dict(mean=mu, se=se, t=t_val, p=p_val, G=int(G))


def ev_boot_stat(vals, evs, fn, rng, n_boot=2000):
    vals, evs = np.asarray(vals, float), np.asarray(evs)
    uev = np.unique(evs)
    e2i = {e: np.where(evs == e)[0] for e in uev}
    bs = [float(fn(vals[np.concatenate([e2i[e] for e in rng.choice(uev, len(uev), True)])])) for _ in range(n_boot)]
    return dict(n=int(len(vals)), G=int(len(uev)), est=float(fn(vals)),
                ci95_lo=float(np.quantile(bs, 0.025)), ci95_hi=float(np.quantile(bs, 0.975)))


def ev_boot_spearman(x, y, evs, rng, n_boot=2000):
    x, y, evs = np.asarray(x, float), np.asarray(y, float), np.asarray(evs)
    rho, p_raw = spearmanr(x, y)
    uev = np.unique(evs)
    e2i = {e: np.where(evs == e)[0] for e in uev}
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([e2i[e] for e in rng.choice(uev, len(uev), True)])
        r = spearmanr(x[idx], y[idx])[0]
        if not np.isnan(r):
            bs.append(float(r))
    return dict(n=int(len(x)), G=int(len(uev)), rho=float(rho), p_raw=float(p_raw),
                ci95_lo=float(np.quantile(bs, 0.025)), ci95_hi=float(np.quantile(bs, 0.975)))


def main():
    rng = np.random.default_rng(20261207)

    # Load BASIL sentences & gold spans
    basil_rows = {}
    all_basil = []
    for r in csv.DictReader(open(ROOT / 'basil_sentences.csv')):
        cid = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
        basil_rows[cid] = r
        all_basil.append((cid, r))

    spans_by_cid = defaultdict(list)
    with open(ROOT / 'outputs/arr_m1/basil_spans/gold_spans.csv') as f:
        for r in csv.DictReader(f):
            cid = r.get('canonical_id') or f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            spans_by_cid[cid].append(r)

    pos_cids = sorted(cid for cid, r in basil_rows.items() if int(r['biased']) == 1)
    assert len(pos_cids) == 1623

    cat_by_cid = {}
    gold_spans_by_cid = {}
    rand_spans_by_cid = {}
    py_rng = random.Random(42)
    for c in pos_cids:
        r = basil_rows[c]
        hl = str(r['has_lex']) in ('1', 'True', 'true')
        hi = str(r['has_inf']) in ('1', 'True', 'true')
        cat_by_cid[c] = 'both' if (hl and hi) else ('lex_only' if hl else 'inf_only')
        txt = r['text']
        gs = [GoldSpan(start=int(g['start']), end=int(g['end']),
                       bias=g.get('bias_type') or g.get('bias') or 'unknown',
                       txt=g.get('txt') or txt[int(g['start']):int(g['end'])]) for g in spans_by_cid[c]]
        gold_spans_by_cid[c] = gs
        rand_spans_by_cid[c] = [random_length_matched_spans(txt, gs, py_rng) for _ in range(20)]

    fresh = {m: load_all_fresh_shap(m) for m in MODELS}
    for m in MODELS:
        missing = [c for c in pos_cids if c not in fresh[m]]
        assert not missing, f"Missing {len(missing)} for {m}"

    out = {}

    def span_signed_sum(txt, words, spans):
        mask = np.zeros(len(txt), dtype=bool)
        for sp in spans:
            mask[max(0, sp.start):min(len(txt), sp.end)] = True
        tot = 0.0
        for w in words:
            seg = mask[w.start:w.end]
            if len(seg) and seg.mean() >= 0.5:
                tot += w.shap
        return float(tot)

    # ---------------------------------------------------------
    # ANALYSIS A: Random-span baseline for signed-SHAP FN/TP split
    # ---------------------------------------------------------
    ana_a = {}
    lex_both_cids = [c for c in pos_cids if cat_by_cid[c] in ('lex_only', 'both')]
    assert len(lex_both_cids) == 449
    for m in MODELS:
        sh = SHORT[m]
        ana_a[sh] = {}
        per_sent = []
        for c in lex_both_cids:
            rec = fresh[m][c]
            words = [SourceWord(index=i, surface=w['surface'], start=w['start'], end=w['end'], shap=s)
                     for i, (w, s) in enumerate(zip(rec['words'], rec['shap_scores']))]
            gold_signed = span_signed_sum(rec['text'], words, gold_spans_by_cid[c])
            rand_signeds = [span_signed_sum(rec['text'], words, rsp) for rsp in rand_spans_by_cid[c]]
            per_sent.append(dict(
                cid=c, ev=rec['event_id'], prob=rec['prob'],
                gold_signed=gold_signed,
                rand_signed_mean=float(np.mean(rand_signeds)),
                gold_gt0=1.0 if gold_signed > 0 else 0.0,
                rand_gt0=float(np.mean([1.0 if x > 0 else 0.0 for x in rand_signeds])),
                gold_ge005=1.0 if gold_signed >= 0.05 else 0.0,
                rand_ge005=float(np.mean([1.0 if x >= 0.05 else 0.0 for x in rand_signeds])),
            ))

        for t_label, thresh in [('t05', 0.5), ('tval', VAL_THRESH[m])]:
            ana_a[sh][t_label] = {}
            for cell, pred in [('FN', lambda r: r['prob'] < thresh), ('TP', lambda r: r['prob'] >= thresh)]:
                sub = [r for r in per_sent if pred(r)]
                evs = [r['ev'] for r in sub]
                cell_res = dict(n=len(sub), G=len(set(evs)))
                for metric, gk, rk in [('gt0', 'gold_gt0', 'rand_gt0'), ('ge005', 'gold_ge005', 'rand_ge005'), ('mean_signed', 'gold_signed', 'rand_signed_mean')]:
                    g = np.array([r[gk] for r in sub])
                    rb = np.array([r[rk] for r in sub])
                    d = g - rb
                    b_diff = ev_boot_stat(d, evs, np.mean, rng)
                    cr = cr1_mean_test(d, evs)
                    cell_res[metric] = dict(
                        gold=float(np.mean(g)),
                        random=float(np.mean(rb)),
                        diff=float(np.mean(d)),
                        ci95=[b_diff['ci95_lo'], b_diff['ci95_hi']],
                        cr1_p=cr['p'],
                    )
                ana_a[sh][t_label][cell] = cell_res
    out['analysis_A'] = ana_a

    # ---------------------------------------------------------
    # ANALYSIS B: All 1,623 gold positives — 3-model Exc@5, Cos, & rho vs |p_a - p_b|
    # ---------------------------------------------------------
    ana_b = {}
    for subset_name, cids in [('all_1623', pos_cids), ('lex_both_449', lex_both_cids), ('inf_only_1174', [c for c in pos_cids if cat_by_cid[c] == 'inf_only'])]:
        ana_b[subset_name] = {}
        for m1, m2, plab in PAIRS:
            exc5_list, jac5_list, cos_list, dp_list, evs = [], [], [], [], []
            for c in cids:
                r1, r2 = fresh[m1][c], fresh[m2][c]
                w1 = [norm_word(w['surface']) for w in r1['words']]
                w2 = [norm_word(w['surface']) for w in r2['words']]
                s1 = np.abs(np.array(r1['shap_scores'], float))
                s2 = np.abs(np.array(r2['shap_scores'], float))

                # Top-5 word occurrences by |SHAP|, normalized to non-empty word types
                idx1 = np.argsort(-s1)[:5]
                idx2 = np.argsort(-s2)[:5]
                set1 = {w1[i] for i in idx1 if w1[i]}
                set2 = {w2[i] for i in idx2 if w2[i]}
                union_vocab = {w for w in w1 if w} | {w for w in w2 if w}
                N = len(union_vocab)
                jac = len(set1 & set2) / len(set1 | set2) if (set1 | set2) else 0.0
                exp_j = exact_hyp_expected_jaccard(N, len(set1), len(set2))
                exc5_list.append(jac - exp_j)
                jac5_list.append(jac)

                # L1-normalized |SHAP| cosine over word types
                b1, b2 = defaultdict(float), defaultdict(float)
                for w, v in zip(w1, s1):
                    if w:
                        b1[w] += v
                for w, v in zip(w2, s2):
                    if w:
                        b2[w] += v
                keys = sorted(set(b1) | set(b2))
                v1 = np.array([b1[k] for k in keys], float)
                v2 = np.array([b2[k] for k in keys], float)
                if v1.sum() > 0:
                    v1 /= v1.sum()
                if v2.sum() > 0:
                    v2 /= v2.sum()
                denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                cos = float(np.dot(v1, v2) / denom) if denom > 0 else 0.0
                cos_list.append(cos)
                dp_list.append(abs(r1['prob'] - r2['prob']))
                evs.append(r1['event_id'])

            exc_b = ev_boot_stat(exc5_list, evs, np.median, rng)
            cos_b = ev_boot_stat(cos_list, evs, np.median, rng)
            cr_exc = cr1_mean_test(exc5_list, evs)
            rho_cos = ev_boot_spearman(cos_list, dp_list, evs, rng)
            rho_exc = ev_boot_spearman(exc5_list, dp_list, evs, rng)
            ana_b[subset_name][plab] = dict(
                n=len(cids), G=len(set(evs)),
                jac5_med=float(np.median(jac5_list)),
                exc5_med=exc_b['est'], exc5_ci95=[exc_b['ci95_lo'], exc_b['ci95_hi']], exc5_cr1_p=cr_exc['p'],
                cos_med=cos_b['est'], cos_ci95=[cos_b['ci95_lo'], cos_b['ci95_hi']],
                rho_cos_dp=rho_cos,
                rho_exc_dp=rho_exc,
                mean_dp=float(np.mean(dp_list)),
                median_dp=float(np.median(dp_list)),
            )
    out['analysis_B'] = ana_b

    # ---------------------------------------------------------
    # ANALYSIS C: Informational coverage ceiling + Inf-only AUROC + Content-word share
    # ---------------------------------------------------------
    inf_cids = [c for c in pos_cids if cat_by_cid[c] == 'inf_only']
    assert len(inf_cids) == 1174
    covs = {}
    for c in inf_cids:
        txt = basil_rows[c]['text']
        L = max(1, len(txt))
        mask = np.zeros(L, dtype=bool)
        for sp in gold_spans_by_cid[c]:
            mask[max(0, sp.start):min(L, sp.end)] = True
        covs[c] = float(mask.mean())

    cov_arr = np.array([covs[c] for c in inf_cids])
    c_lt90 = [c for c in inf_cids if covs[c] < 0.90]
    c_lt80 = [c for c in inf_cids if covs[c] < 0.80]
    c_ge90 = [c for c in inf_cids if covs[c] >= 0.90]
    c_eq100 = [c for c in inf_cids if covs[c] >= 0.999]

    inf_sub = dict(
        total=len(inf_cids),
        mean_cov=float(cov_arr.mean()),
        median_cov=float(np.median(cov_arr)),
        n_ge90=len(c_ge90), pct_ge90=float(len(c_ge90) / len(inf_cids)),
        n_eq100=len(c_eq100), pct_eq100=float(len(c_eq100) / len(inf_cids)),
        n_lt90=len(c_lt90), n_lt80=len(c_lt80),
        by_model={},
    )
    for m in MODELS:
        sh = SHORT[m]
        inf_sub['by_model'][sh] = {}
        for sname, scids in [('all_1174', inf_cids), ('lt90', c_lt90), ('lt80', c_lt80)]:
            excs, logits_l, evs = [], [], []
            for c in scids:
                rec = fresh[m][c]
                words = [SourceWord(index=i, surface=w['surface'], start=w['start'], end=w['end'], shap=s)
                         for i, (w, s) in enumerate(zip(rec['words'], rec['shap_scores']))]
                met = compute_sentence_metrics(rec['text'], words, gold_spans_by_cid[c])
                rm_abs = [compute_sentence_metrics(rec['text'], words, rsp)['abs_mass_in_gold'] for rsp in rand_spans_by_cid[c]]
                excs.append(float(met['abs_mass_in_gold'] - np.mean(rm_abs)))
                p = np.clip(rec['prob'], 1e-6, 1 - 1e-6)
                logits_l.append(float(logit(p)))
                evs.append(rec['event_id'])
            b_exc = ev_boot_stat(excs, evs, np.mean, rng)
            b_rho = ev_boot_spearman(logits_l, excs, evs, rng)
            inf_sub['by_model'][sh][sname] = dict(
                n=len(scids),
                mean_excess=b_exc['est'], ci95=[b_exc['ci95_lo'], b_exc['ci95_hi']],
                rho_logit=b_rho,
            )

    # Exact informational-only, lexical-only, and lexical+both AUROCs against all 6,361 negatives
    pred_files = {
        'BD': ROOT / 'arr-review-artifacts/caches/basil_predictions/predictions_biasdetector.csv',
        'DR': ROOT / 'arr-review-artifacts/caches/basil_predictions/predictions_daroberta.csv',
        'Deb': ROOT / 'arr-review-artifacts/caches/basil_predictions/predictions_deberta.csv',
    }
    neg_cids = sorted(cid for cid, r in basil_rows.items() if int(r['biased']) == 0)
    lex_only_cids = [c for c in pos_cids if cat_by_cid[c] == 'lex_only']
    auroc_res = {}
    for sh, pf in pred_files.items():
        pmap = {}
        for r in csv.DictReader(open(pf)):
            cid = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            pmap[cid] = float(r['prob_biased'])
        auroc_res[sh] = {}
        for sname, pcids in [('inf_only', inf_cids), ('lex_only', lex_only_cids), ('lex_both', lex_both_cids)]:
            scids = pcids + neg_cids
            y = np.array([1] * len(pcids) + [0] * len(neg_cids))
            p = np.array([pmap[c] for c in scids])
            evs = np.array([basil_rows[c]['triplet_uuid'] for c in scids])
            uev = np.unique(evs)
            e2i = {e: np.where(evs == e)[0] for e in uev}
            bs = []
            for _ in range(2000):
                idx = np.concatenate([e2i[e] for e in rng.choice(uev, len(uev), True)])
                if len(np.unique(y[idx])) == 2:
                    bs.append(float(roc_auc_score(y[idx], p[idx])))
            auroc_res[sh][sname] = dict(
                n_pos=len(pcids), n_total=len(scids),
                auroc=float(roc_auc_score(y, p)),
                ci95=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            )

    # Content-word token share vs |SHAP| share across all 1,623 gold positives
    content_stats = {}
    tot_tokens, content_tokens = 0, 0
    for c in pos_cids:
        for w in fresh['biasdetector'][c]['words']:
            tot_tokens += 1
            nw = norm_word(w['surface'])
            if nw and nw not in STOPWORDS:
                content_tokens += 1
    content_stats['token_share_content'] = content_tokens / tot_tokens
    content_stats['token_share_stop_punct'] = 1.0 - content_tokens / tot_tokens
    for m in MODELS:
        sh = SHORT[m]
        c_shap, tot_shap = 0.0, 0.0
        for c in pos_cids:
            rec = fresh[m][c]
            for w, s in zip(rec['words'], rec['shap_scores']):
                a = abs(s)
                tot_shap += a
                nw = norm_word(w['surface'])
                if nw and nw not in STOPWORDS:
                    c_shap += a
        content_stats[f'{sh}_shap_content_share'] = c_shap / tot_shap

    out['analysis_C'] = dict(informational_ceiling=inf_sub, stratum_auroc=auroc_res, content_word_share=content_stats)

    # ---------------------------------------------------------
    # TABLE D.1 EXACT HYPERGEOMETRIC NULL on 371 cached BD-DR shared sentences
    # ---------------------------------------------------------
    # Load cached BD and DR BASIL SHAP
    def load_cached(path):
        d = {}
        for line in open(path):
            r = json.loads(line)
            cid = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            d[cid] = r
        return d

    c_bd = load_cached(ROOT / 'outputs/basil_shap/samples_biasdetector.jsonl')
    c_dr = load_cached(ROOT / 'outputs/basil_shap/samples_daroberta.jsonl')
    shared_371 = sorted(set(c_bd) & set(c_dr))
    # Load predictions for t=0.5 cell membership
    p_bd = {f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}": float(r['prob_biased'])
            for r in csv.DictReader(open(pred_files['BD']))}
    p_dr = {f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}": float(r['prob_biased'])
            for r in csv.DictReader(open(pred_files['DR']))}

    def cached_word_scores(rec):
        # Cached records store words & shap_values (word-level) or tokens
        if 'words' in rec and 'shap_values' in rec:
            ws = [norm_word(w) for w in rec['words']]
            sv = [abs(float(x)) for x in rec['shap_values']]
            return ws, sv
        return [], []

    d1_rows = {}
    if shared_371 and 'words' in c_bd[shared_371[0]]:
        for cell_name, pred_fn in [
            ('shared_FP', lambda c: int(basil_rows[c]['biased']) == 0 and p_bd[c] >= 0.5 and p_dr[c] >= 0.5),
            ('shared_FN', lambda c: int(basil_rows[c]['biased']) == 1 and p_bd[c] < 0.5 and p_dr[c] < 0.5),
            ('all_shared', lambda c: True),
        ]:
            sub = [c for c in shared_371 if pred_fn(c)]
            jacs, excs, coss = [], [], []
            for c in sub:
                w1, s1 = cached_word_scores(c_bd[c])
                w2, s2 = cached_word_scores(c_dr[c])
                idx1 = np.argsort(-np.array(s1))[:5]
                idx2 = np.argsort(-np.array(s2))[:5]
                set1 = {w1[i] for i in idx1 if w1[i]}
                set2 = {w2[i] for i in idx2 if w2[i]}
                N = len({w for w in w1 if w} | {w for w in w2 if w})
                jac = len(set1 & set2) / len(set1 | set2) if (set1 | set2) else 0.0
                excs.append(jac - exact_hyp_expected_jaccard(N, len(set1), len(set2)))
                jacs.append(jac)
                b1, b2 = defaultdict(float), defaultdict(float)
                for w, v in zip(w1, s1):
                    if w: b1[w] += v
                for w, v in zip(w2, s2):
                    if w: b2[w] += v
                keys = sorted(set(b1) | set(b2))
                v1 = np.array([b1[k] for k in keys]); v1 /= max(v1.sum(), 1e-12)
                v2 = np.array([b2[k] for k in keys]); v2 /= max(v2.sum(), 1e-12)
                coss.append(float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12)))
            d1_rows[cell_name] = dict(n=len(sub), jac5=float(np.median(jacs)), exc5_exact=float(np.median(excs)), cos=float(np.median(coss)))
    else:
        d1_rows['note'] = f'shared_371={len(shared_371)}, keys={list(c_bd[shared_371[0]].keys()) if shared_371 else []}'
    out['table_D1_exact'] = d1_rows

    (OUT / 'stage4_final_results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
