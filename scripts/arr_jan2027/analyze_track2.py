"""ARR Jan 2027 Track 2: Analyze 100% Human-Span SHAP coverage (82/82 sentences,
AnnA n=67, AnnB n=59, ALL 3 models, event-clustered CIs) and Direct SHAP-to-Rewrite
alignment (52/52 adjudicated rewrite triples, ALL 3 models).

Combines fresh source-preserving SHAP explanations from:
- outputs/arr_m9_compare/full/{model}/explanations.jsonl
- outputs/arr_jan2027/fresh_shap/{model}/explanations.jsonl
"""
from pathlib import Path
import sys, json, csv, hashlib, random, difflib
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
FRESH = OUT / 'fresh_shap'
M9 = ROOT / 'outputs/arr_m9_compare'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))

from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference, holm_adjust
from scripts.arr_m2c.gold_span_metrics import GoldSpan, compute_sentence_metrics, random_length_matched_spans
from scripts.arr_m2.offset_alignment import source_word_spans

MODELS = ['biasdetector', 'daroberta', 'deberta']
SHORT = {'biasdetector': 'BD', 'daroberta': 'DR', 'deberta': 'Deb'}
SEED = 20261202


def load_json(p): return json.loads(Path(p).read_text())
def load_jsonl(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def load_csv(p): return list(csv.DictReader(Path(p).open()))


def load_unified_fresh():
    """Return {model: {canonical_id: {'text', 'event_id', 'shap_scores', 'words', 'prob'}}}."""
    out = {}
    for m in MODELS:
        d = {}
        for r in load_jsonl(M9 / f'full/{m}/explanations.jsonl'):
            d[r['canonical_id']] = dict(
                canonical_id=r['canonical_id'],
                event_id=r['event_id'],
                text=r['text'],
                shap_scores=r['explanations'][0]['shap_scores'],
                prob=float(r['original_probability']),
                source='arr_m9_compare',
            )
        for r in load_jsonl(FRESH / f'{m}/explanations.jsonl'):
            d[r['canonical_id']] = dict(
                canonical_id=r['canonical_id'],
                event_id=r['event_id'],
                text=r['text'],
                shap_scores=r['shap_scores'],
                prob=float(r['original_probability']),
                source='arr_jan2027_fresh',
            )
        out[m] = d
    return out


def run_full_human_alignment(fresh_map):
    print("\n=== 1. 100% HUMAN-SPAN SHAP ALIGNMENT (FRESH SOURCE-PRESERVING, ALL 3 MODELS) ===")
    annA = load_json(ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annA.json')
    annB = load_json(ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annB.json')
    anns = {'A': annA, 'B': annB}

    basil_text = {}
    with (ROOT / 'basil_sentences.csv').open() as f:
        for r in csv.DictReader(f):
            basil_text[f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"] = (r['text'], r['triplet_uuid'])

    res = {}
    for ann_label, records in anns.items():
        res[ann_label] = {}
        eligible = [x for x in records if x.get('bias_present') == 'yes' and x.get('spans')]
        print(f"  -- Annotator {ann_label}: {len(eligible)} yes-with-local-span items --")
        for m in MODELS:
            abs_exc, pos_exc, evs = [], [], []
            for x in eligible:
                c = x['canonical_id']
                assert c in fresh_map[m], f"Missing {c} for {m}"
                rec = fresh_map[m][c]
                text = rec['text']
                spans = [GoldSpan(int(s['start']), int(s['end']), x.get('bias_type', 'human'), s['text']) for s in x['spans']]
                for sp in spans:
                    assert text[sp.start:sp.end] == sp.txt, (c, sp, text[sp.start:sp.end])
                ws = source_word_spans(text)
                for w, val in zip(ws, rec['shap_scores']):
                    w.shap = float(val)
                g = compute_sentence_metrics(text, ws, spans)
                controls = [
                    random_length_matched_spans(text, spans, random.Random(int(hashlib.sha256(f'{c}|{ann_label}|{d}|{SEED}'.encode()).hexdigest()[:8], 16)))
                    for d in range(20)
                ]
                ctrl = [compute_sentence_metrics(text, ws, s) for s in controls]
                abs_exc.append(g['abs_mass_in_gold'] - float(np.mean([u['abs_mass_in_gold'] for u in ctrl])))
                pos_exc.append(g['pos_mass_in_gold'] - float(np.mean([u['pos_mass_in_gold'] for u in ctrl])))
                evs.append(rec['event_id'])

            st_abs = cluster_mean_inference(abs_exc, evs, seed=SEED)
            st_pos = cluster_mean_inference(pos_exc, evs, seed=SEED)
            res[ann_label][m] = dict(abs_excess=st_abs, pos_excess=st_pos)
            print(f"    {SHORT[m]:3s} (n={st_abs['n']}, ev={st_abs['events']}): "
                  f"abs={st_abs['mean']:+.3f} [{st_abs['ci95_lo']:+.3f}, {st_abs['ci95_hi']:+.3f}] (p={st_abs['p_cluster_t']:.3g}) | "
                  f"pos={st_pos['mean']:+.3f} [{st_pos['ci95_lo']:+.3f}, {st_pos['ci95_hi']:+.3f}]")
    return res


def edited_orig_word_indices(orig_text, var_text):
    """Return set of 0-based whitespace word indices in orig_text modified/deleted in var_text."""
    ow = [w.surface for w in source_word_spans(orig_text)]
    vw = [w.surface for w in source_word_spans(var_text)]
    sm = difflib.SequenceMatcher(a=ow, b=vw, autojunk=False)
    edited = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ('replace', 'delete'):
            edited.update(range(i1, i2))
        elif tag == 'insert':
            # Insertion between words: attribute to nearest boundary if inside sentence
            if i1 > 0:
                edited.add(i1 - 1)
            if i1 < len(ow):
                edited.add(i1)
    return edited, len(ow)


def run_shap_rewrite_link(fresh_map):
    print("\n=== 2. DIRECT SHAP-TO-REWRITE LINK (52 ADJUDICATED TRIPLES, ALL 3 MODELS) ===")
    elig = load_json(ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07/adjudication_review/final_review_eligibility.json')
    pass_ids = sorted(r['item_id'] for r in elig['rows'] if r['passes'])
    src_idx = {x['item_id']: x for x in load_json(ROOT / 'outputs/arr_m6_reporting_voice_full/private_source_index.json')}
    cands = {x['item_id']: x for x in load_json(ROOT / 'outputs/arr_m6_reporting_voice_full/stage2_rewrites/candidates_frozen.json')}

    # Load saved 52-case predictions
    preds = {}
    p_csv = ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07/adjudication_review/adjudicated_results/predictions.csv'
    for r in load_csv(p_csv):
        preds[(r['item_id'], r['model'], r['condition'])] = float(r['prob_biased'])

    # Map condition names between predictions.csv and candidates_frozen.json
    cond_keys = sorted({k[2] for k in preds})
    print("  predictions.csv conditions:", cond_keys)
    # Match conditions
    pred_map = {
        'neutralized': next(k for k in cond_keys if 'neut' in k),
        'bias_preserving': next(k for k in cond_keys if 'para' in k or 'preserv' in k or 'bias' in k),
        'control': next(k for k in cond_keys if 'contr' in k or 'ctrl' in k),
    }

    res = {}
    pvals_share, pvals_mean, keys_m = [], [], []
    for m in MODELS:
        rows_m = []
        for iid in pass_ids:
            srow = src_idx[iid]
            cid_s = f"basil:{srow['event_id']}|{srow['outlet_idx']}|{srow['sentence_idx']}"
            assert cid_s in fresh_map[m], f"Missing {cid_s} for {m}"
            rec = fresh_map[m][cid_s]
            orig_text = cands[iid]['original']
            assert orig_text == rec['text'], (iid, "text mismatch")
            scores = np.asarray(rec['shap_scores'], float)
            abs_s = np.abs(scores)
            pos_s = np.maximum(scores, 0.0)
            tot_abs = float(abs_s.sum())
            tot_pos = float(pos_s.sum())

            p_orig = preds[(iid, m, 'original')]
            assert abs(p_orig - rec['prob']) < 1e-3, (iid, m, p_orig, rec['prob'])

            item_stats = dict(item_id=iid, canonical_id=cid_s, event_id=srow['event_id'], p_orig=p_orig, n_words=len(scores))
            for cond in ['neutralized', 'bias_preserving', 'control']:
                vtext = cands[iid]['variants'][cond]['text']
                ed_idx, nw = edited_orig_word_indices(orig_text, vtext)
                assert nw == len(scores)
                ed_list = sorted(ed_idx)
                abs_mass = float(abs_s[ed_list].sum() / tot_abs) if (ed_list and tot_abs > 0) else 0.0
                pos_mass = float(pos_s[ed_list].sum() / tot_pos) if (ed_list and tot_pos > 0) else 0.0
                mean_abs_per_word = float(abs_s[ed_list].mean()) if ed_list else 0.0
                # Excess over uniform word share (len(ed_list)/nw)
                uniform_share = len(ed_list) / nw
                abs_excess_share = abs_mass - uniform_share
                p_var = preds[(iid, m, pred_map[cond])]
                item_stats[f'{cond}_n_ed'] = len(ed_list)
                item_stats[f'{cond}_abs_mass'] = abs_mass
                item_stats[f'{cond}_abs_excess'] = abs_excess_share
                item_stats[f'{cond}_pos_mass'] = pos_mass
                item_stats[f'{cond}_mean_abs'] = mean_abs_per_word
                item_stats[f'{cond}_abs_dp'] = abs(p_var - p_orig)
                item_stats[f'{cond}_signed_dp'] = p_var - p_orig
            rows_m.append(item_stats)

        evs = [r['event_id'] for r in rows_m]
        st_para_abs = cluster_mean_inference([r['bias_preserving_abs_mass'] for r in rows_m], evs, seed=SEED)
        st_ctrl_abs = cluster_mean_inference([r['control_abs_mass'] for r in rows_m], evs, seed=SEED)
        st_neut_abs = cluster_mean_inference([r['neutralized_abs_mass'] for r in rows_m], evs, seed=SEED)

        st_para_exc = cluster_mean_inference([r['bias_preserving_abs_excess'] for r in rows_m], evs, seed=SEED)
        st_ctrl_exc = cluster_mean_inference([r['control_abs_excess'] for r in rows_m], evs, seed=SEED)
        st_diff_abs = cluster_mean_inference([r['bias_preserving_abs_mass'] - r['control_abs_mass'] for r in rows_m], evs, seed=SEED)
        st_diff_exc = cluster_mean_inference([r['bias_preserving_abs_excess'] - r['control_abs_excess'] for r in rows_m], evs, seed=SEED)
        st_diff_perw = cluster_mean_inference([r['bias_preserving_mean_abs'] - r['control_mean_abs'] for r in rows_m], evs, seed=SEED)

        st_para_pos = cluster_mean_inference([r['bias_preserving_pos_mass'] for r in rows_m], evs, seed=SEED)
        st_ctrl_pos = cluster_mean_inference([r['control_pos_mass'] for r in rows_m], evs, seed=SEED)
        st_diff_pos = cluster_mean_inference([r['bias_preserving_pos_mass'] - r['control_pos_mass'] for r in rows_m], evs, seed=SEED)

        # Correlation between edited-word SHAP mass and |delta p| across paraphrases (and pooled para+ctrl)
        rho_para, p_rho_para = spearmanr([r['bias_preserving_abs_mass'] for r in rows_m], [r['bias_preserving_abs_dp'] for r in rows_m])
        rho_pos_para, p_rho_pos = spearmanr([r['bias_preserving_pos_mass'] for r in rows_m], [r['bias_preserving_abs_dp'] for r in rows_m])
        rho_neut, p_rho_neut = spearmanr([r['neutralized_pos_mass'] for r in rows_m], [-r['neutralized_signed_dp'] for r in rows_m])

        pvals_share.append(st_diff_exc['p_cluster_t'])
        pvals_mean.append(st_diff_perw['p_cluster_t'])
        keys_m.append(m)

        res[m] = dict(
            n=len(rows_m), events=len(set(evs)),
            para_abs_mass=st_para_abs, ctrl_abs_mass=st_ctrl_abs, neut_abs_mass=st_neut_abs,
            para_abs_excess=st_para_exc, ctrl_abs_excess=st_ctrl_exc,
            para_minus_ctrl_abs_mass=st_diff_abs,
            para_minus_ctrl_abs_excess=st_diff_exc,
            para_minus_ctrl_mean_abs_per_word=st_diff_perw,
            para_pos_mass=st_para_pos, ctrl_pos_mass=st_ctrl_pos,
            para_minus_ctrl_pos_mass=st_diff_pos,
            spearman_para_abs_vs_dp=dict(rho=float(rho_para), p=float(p_rho_para)),
            spearman_para_pos_vs_dp=dict(rho=float(rho_pos_para), p=float(p_rho_pos)),
            spearman_neut_pos_vs_drop=dict(rho=float(rho_neut), p=float(p_rho_neut)),
        )
        print(f"  {SHORT[m]:3s}: Para |SHAP| mass={st_para_abs['mean']:.3f} (exc {st_para_exc['mean']:+.3f}) vs "
              f"Ctrl={st_ctrl_abs['mean']:.3f} (exc {st_ctrl_exc['mean']:+.3f}) | "
              f"Diff={st_diff_abs['mean']:+.3f} [{st_diff_abs['ci95_lo']:+.3f}, {st_diff_abs['ci95_hi']:+.3f}] | "
              f"ExcDiff={st_diff_exc['mean']:+.3f} [{st_diff_exc['ci95_lo']:+.3f}, {st_diff_exc['ci95_hi']:+.3f}] (p={st_diff_exc['p_cluster_t']:.3g})")
        print(f"       Para +SHAP mass={st_para_pos['mean']:.3f} vs Ctrl={st_ctrl_pos['mean']:.3f} | "
              f"Diff={st_diff_pos['mean']:+.3f} [{st_diff_pos['ci95_lo']:+.3f}, {st_diff_pos['ci95_hi']:+.3f}] | "
              f"Spearman(para abs vs |dp|): rho={rho_para:.3f} (p={p_rho_para:.3g}), "
              f"Spearman(neut pos vs drop): rho={rho_neut:.3f} (p={p_rho_neut:.3g})")

    for m, hp1, hp2 in zip(keys_m, holm_adjust(pvals_share), holm_adjust(pvals_mean)):
        res[m]['para_minus_ctrl_abs_excess']['p_holm3'] = float(hp1)
        res[m]['para_minus_ctrl_mean_abs_per_word']['p_holm3'] = float(hp2)
    return res


def main():
    fresh_map = load_unified_fresh()
    out = dict(
        full_human_alignment=run_full_human_alignment(fresh_map),
        shap_rewrite_link=run_shap_rewrite_link(fresh_map),
    )
    (OUT / 'track2_results.json').write_text(json.dumps(out, indent=2) + '\n')
    print("\nSaved outputs/arr_jan2027/track2_results.json")


if __name__ == '__main__':
    main()
