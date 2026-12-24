"""Zero-inference content-word-matched random-span baseline (Open Item B).

Uses existing source-preserving SHAP across all 1,623 BASIL gold positives x 3 models
to test whether gold-span excess |SHAP| and positive SHAP mass survive when the 20
random spans per sentence are matched on content-word composition rather than character
length alone.

Computes two complementary controls:
1. Contiguous word spans matched on word length AND content-word count (closest count if exact unavailable).
2. Stratified random word subsets matching exact (n_content, n_noncontent) counts of gold words.
"""
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
M9 = ROOT / 'outputs/arr_m9_compare/full'
FRESH_PRIOR = OUT / 'fresh_shap'
FRESH_ALL = OUT / 'fresh_gold_all1623'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))
from scripts.arr_m2.offset_alignment import SourceWord
from scripts.arr_m2c.gold_span_metrics import GoldSpan, char_mask, word_in_gold, word_overlap_frac

MODELS = [('biasdetector', 'BD'), ('daroberta', 'DR'), ('deberta', 'Deb')]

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


def is_content_word(tok: str) -> bool:
    clean = re.sub(r"^[\W_]+|[\W_]+$", "", tok.lower())
    if not clean or not any(ch.isalpha() for ch in clean):
        return False
    return clean not in STOPWORDS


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


def ev_boot_mean(vals, evs, rng, n_boot=2000):
    vals, evs = np.asarray(vals, float), np.asarray(evs)
    uev = np.unique(evs)
    e2i = {e: np.where(evs == e)[0] for e in uev}
    bs = [float(np.mean(vals[np.concatenate([e2i[e] for e in rng.choice(uev, len(uev), True)])])) for _ in range(n_boot)]
    cr1 = cr1_mean_test(vals, evs)
    return dict(
        n=int(len(vals)), G=int(len(uev)), mean=float(np.mean(vals)),
        ci95_lo=float(np.quantile(bs, 0.025)), ci95_hi=float(np.quantile(bs, 0.975)),
        cr1_p=cr1['p'],
    )


def main():
    rng = np.random.default_rng(20261210)
    py_rng = random.Random(20261210)

    basil_rows = {}
    for r in csv.DictReader(open(ROOT / 'basil_sentences.csv')):
        cid = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
        basil_rows[cid] = r

    spans_by_cid = defaultdict(list)
    with open(ROOT / 'outputs/arr_m1/basil_spans/gold_spans.csv') as f:
        for r in csv.DictReader(f):
            cid = r.get('canonical_id') or f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            spans_by_cid[cid].append(r)

    pos_cids = sorted(cid for cid, r in basil_rows.items() if int(r['biased']) == 1)
    assert len(pos_cids) == 1623

    cat_by_cid = {}
    gold_spans_by_cid = {}
    for c in pos_cids:
        r = basil_rows[c]
        hl = str(r['has_lex']) in ('1', 'True', 'true')
        hi = str(r['has_inf']) in ('1', 'True', 'true')
        cat_by_cid[c] = 'both' if (hl and hi) else ('lex_only' if hl else 'inf_only')
        txt = r['text']
        gold_spans_by_cid[c] = [
            GoldSpan(start=int(g['start']), end=int(g['end']),
                     bias=g.get('bias_type') or g.get('bias') or 'unknown',
                     txt=g.get('txt') or txt[int(g['start']):int(g['end'])])
            for g in spans_by_cid[c]
        ]

    # Precompute word-level gold indicators and 20 content-matched draws per sentence (shared across models)
    sample_recs = load_all_fresh_shap('biasdetector')
    draws_contig = {}
    draws_strat = {}
    gold_word_masks = {}
    gold_content_stats = defaultdict(list)
    exact_contig_hits = defaultdict(list)

    N_DRAWS = 20
    for c in pos_cids:
        rec = sample_recs[c]
        txt = rec['text']
        words = [SourceWord(index=i, surface=w.get('surface') or w.get('text') or txt[int(w['start']):int(w['end'])], start=int(w['start']), end=int(w['end']), shap=0.0)
                 for i, w in enumerate(rec['words'])]
        n_w = len(words)
        gmask = char_mask(len(txt), gold_spans_by_cid[c])
        w_in_gold = np.array([word_in_gold(w, gmask, 0.5) for w in words], dtype=bool)
        w_content = np.array([is_content_word(w.surface) for w in words], dtype=bool)
        gold_word_masks[c] = w_in_gold

        k_gold = int(w_in_gold.sum())
        c_gold = int((w_in_gold & w_content).sum())
        s_gold = k_gold - c_gold
        if k_gold > 0:
            gold_content_stats[cat_by_cid[c]].append(c_gold / k_gold)

        # Control 1: Contiguous word span of length k_gold matched on content-word count
        if k_gold == 0 or k_gold >= n_w:
            contig_list = [w_in_gold.copy() for _ in range(N_DRAWS)]
            exact_contig_hits[cat_by_cid[c]].append(1.0)
        else:
            # Candidate start indices 0..n_w-k_gold
            cands = []
            for st in range(n_w - k_gold + 1):
                cc = int(w_content[st:st + k_gold].sum())
                cands.append((abs(cc - c_gold), st))
            min_diff = min(d for d, _ in cands)
            best_starts = [st for d, st in cands if d == min_diff]
            exact_contig_hits[cat_by_cid[c]].append(1.0 if min_diff == 0 else 0.0)
            contig_list = []
            for _ in range(N_DRAWS):
                st = py_rng.choice(best_starts)
                m = np.zeros(n_w, dtype=bool)
                m[st:st + k_gold] = True
                contig_list.append(m)
        draws_contig[c] = contig_list

        # Control 2: Exact (c_gold, s_gold) stratified random word subsets
        c_idx = np.where(w_content)[0].tolist()
        s_idx = np.where(~w_content)[0].tolist()
        strat_list = []
        for _ in range(N_DRAWS):
            chosen_c = py_rng.sample(c_idx, min(c_gold, len(c_idx))) if c_gold > 0 else []
            chosen_s = py_rng.sample(s_idx, min(s_gold, len(s_idx))) if s_gold > 0 else []
            m = np.zeros(n_w, dtype=bool)
            if chosen_c:
                m[chosen_c] = True
            if chosen_s:
                m[chosen_s] = True
            strat_list.append(m)
        draws_strat[c] = strat_list

    out = {
        'n_draws': N_DRAWS,
        'gold_content_word_share': {k: float(np.mean(v)) for k, v in gold_content_stats.items()},
        'contig_exact_content_match_rate': {k: float(np.mean(v)) for k, v in exact_contig_hits.items()},
        'models': {},
    }

    for model_key, short in MODELS:
        recs = load_all_fresh_shap(model_key)
        out['models'][short] = {}
        for grp_name, pred in [
            ('lex_only', lambda cat: cat == 'lex_only'),
            ('lex_plus_both', lambda cat: cat in ('lex_only', 'both')),
            ('inf_only', lambda cat: cat == 'inf_only'),
        ]:
            cids = [c for c in pos_cids if pred(cat_by_cid[c])]
            evs = [recs[c]['event_id'] for c in cids]
            abs_exc_contig, pos_exc_contig = [], []
            abs_exc_strat, pos_exc_strat = [], []
            abs_exc_unmatched_word, pos_exc_unmatched_word = [], []

            for c in cids:
                scores = np.asarray(recs[c]['shap_scores'], float)
                abs_s = np.abs(scores)
                pos_s = np.maximum(scores, 0.0)
                abs_tot = float(abs_s.sum()) or 1e-12
                pos_tot = float(pos_s.sum()) or 1e-12

                gm = gold_word_masks[c]
                g_abs = float(abs_s[gm].sum()) / abs_tot
                g_pos = float(pos_s[gm].sum()) / pos_tot

                # Contiguous content-matched baseline
                r_abs_c = float(np.mean([float(abs_s[m].sum()) / abs_tot for m in draws_contig[c]]))
                r_pos_c = float(np.mean([float(pos_s[m].sum()) / pos_tot for m in draws_contig[c]]))
                abs_exc_contig.append(g_abs - r_abs_c)
                pos_exc_contig.append(g_pos - r_pos_c)

                # Stratified exact (c_gold, s_gold) baseline
                r_abs_s = float(np.mean([float(abs_s[m].sum()) / abs_tot for m in draws_strat[c]]))
                r_pos_s = float(np.mean([float(pos_s[m].sum()) / pos_tot for m in draws_strat[c]]))
                abs_exc_strat.append(g_abs - r_abs_s)
                pos_exc_strat.append(g_pos - r_pos_s)

                # Unmatched word-count baseline (exact expectation = k_gold / n_w)
                exp_frac = float(gm.sum()) / max(len(gm), 1)
                abs_exc_unmatched_word.append(g_abs - exp_frac)
                pos_exc_unmatched_word.append(g_pos - exp_frac)

            out['models'][short][grp_name] = {
                'contig_content_matched_abs': ev_boot_mean(abs_exc_contig, evs, rng),
                'contig_content_matched_pos': ev_boot_mean(pos_exc_contig, evs, rng),
                'stratified_exact_content_abs': ev_boot_mean(abs_exc_strat, evs, rng),
                'stratified_exact_content_pos': ev_boot_mean(pos_exc_strat, evs, rng),
                'unmatched_word_frac_abs': ev_boot_mean(abs_exc_unmatched_word, evs, rng),
            }

    out_path = OUT / 'content_word_random_span_control.json'
    out_path.write_text(json.dumps(out, indent=2))
    print('=== CONTENT-WORD-MATCHED RANDOM-SPAN CONTROL ===')
    print('Gold content-word share:', {k: round(100 * v, 1) for k, v in out['gold_content_word_share'].items()})
    print('Contiguous exact match rate:', {k: round(100 * v, 1) for k, v in out['contig_exact_content_match_rate'].items()})
    for _, short in MODELS:
        for grp in ['lex_only', 'lex_plus_both', 'inf_only']:
            d = out['models'][short][grp]
            ca = d['contig_content_matched_abs']
            sa = d['stratified_exact_content_abs']
            sp = d['stratified_exact_content_pos']
            print(f"{short:3s} {grp:13s} | contig-CM abs: {ca['mean']:+.3f} [{ca['ci95_lo']:+.3f},{ca['ci95_hi']:+.3f}] (p={ca['cr1_p']:.2e}) | exact-CM abs: {sa['mean']:+.3f} [{sa['ci95_lo']:+.3f},{sa['ci95_hi']:+.3f}] (p={sa['cr1_p']:.2e}) | exact-CM pos: {sp['mean']:+.3f} [{sp['ci95_lo']:+.3f},{sp['ci95_hi']:+.3f}]")


if __name__ == '__main__':
    main()
