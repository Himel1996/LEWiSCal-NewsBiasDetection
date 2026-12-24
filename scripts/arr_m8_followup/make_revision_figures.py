"""Figures and descriptive selection audit from finalized, immutable study outputs."""
from pathlib import Path
import collections
import csv
import json
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference

BASE = ROOT / 'outputs/arr_m8_followup'
OUT = ROOT / 'outputs/arr_m4e26_alt'
TEX = ROOT / 'overleaf_latex'
REFERENCE = BASE / 'human_imports/29696296e7fe9d07/adjudication_review'


def main():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 9, 'pdf.fonttype': 42})
    results = json.loads((REFERENCE / 'adjudicated_results/analysis_results.json').read_text())
    fig, ax = plt.subplots(figsize=(3.35, 1.85))
    for j, (name, color) in enumerate([('biasdetector', '#24749b'), ('daroberta', '#b4612a'), ('deberta', '#438155')]):
        x = results[name]['primary']
        mu, lo, hi = [100 * x[k] for k in ['mean', 'ci95_lo', 'ci95_hi']]
        ax.errorbar(mu, 2-j, xerr=[[mu-lo], [hi-mu]], fmt='o', color=color, capsize=3, ms=4, lw=1.5)
    ax.axvline(0, color='.5', ls='--', lw=.8)
    ax.set_yticks([2, 1, 0], ['BD', 'DR', 'Deb'])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlim(-.6, 21.5)
    ax.set_ylim(-.55, 2.55)
    ax.set_xlabel('Extra absolute score change (percentage points)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(pad=.4)
    for suffix in ['pdf', 'png']:
        fig.savefig(TEX / ('reporting_voice_rewrites.' + suffix), dpi=240)
    plt.close(fig)

    curves = [dict(model=r['model'], strategy=r['strategy'], fraction=float(r['fraction']),
                   mean=float(r['mean']), lo=float(r['lo']), hi=float(r['hi']))
              for r in csv.DictReader((ROOT / 'outputs/arr_m7_perturbation/curve_points.csv').open())
              if r['outcome'] == 'all']
    rows = list(csv.DictReader((BASE / 'deberta/source_preserving/percentage_predictions.csv').open()))
    cells = collections.defaultdict(list)
    events = {}
    for r in rows:
        cells[r['canonical_id'], r['strategy'], float(r['fraction'])].append(float(r['probability_drop']))
        events[r['canonical_id']] = r['event_id']
    ids = sorted(events)
    assert len(ids) == 200 and len(set(events.values())) == 78
    strategies = [('descending_signed', '#246f9c', 'Descending signed SHAP'),
                  ('uniform_random', '#c46626', 'Random words'),
                  ('lowest_absolute', '#52824e', 'Lowest absolute SHAP')]
    for strategy, _, _ in strategies:
        for fraction in [0, .1, .2, .3]:
            vals = [np.mean(cells[i, strategy, fraction]) for i in ids]
            result = cluster_mean_inference(vals, [events[i] for i in ids], seed=20261201)
            curves.append(dict(model='deberta', strategy=strategy, fraction=fraction,
                               mean=result['mean'], lo=result['ci95_lo'], hi=result['ci95_hi']))
    with (OUT / 'masking_curve_points.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.45), sharey=True)
    for ax, model, title in zip(axes, ['biasdetector', 'daroberta', 'deberta'],
                                ['(a) BD', '(b) DR', '(c) Deb (source-preserving)']):
        for strategy, color, label in strategies:
            selected = sorted((r for r in curves if r['model'] == model and r['strategy'] == strategy), key=lambda x: x['fraction'])
            xs = [100 * r['fraction'] for r in selected]
            ax.plot(xs, [100 * r['mean'] for r in selected], color=color, marker='o', ms=3, lw=1.3, label=label)
            ax.fill_between(xs, [100*r['lo'] for r in selected], [100*r['hi'] for r in selected], color=color, alpha=.13, linewidth=0)
        ax.axhline(0, color='.65', lw=.6)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xlabel('Words masked (%)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean probability drop (pp)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(.5, -.005))
    fig.tight_layout(pad=.4, rect=(0, .13, 1, 1))
    for suffix in ['pdf', 'png']:
        fig.savefig(TEX / ('percentage_masking_alt.' + suffix), dpi=240)
    plt.close(fig)

    # Descriptive, post-hoc audit; never feeds source selection or effect tests.
    candidates = json.loads((ROOT / 'outputs/arr_m6_reporting_voice_full/stage2_rewrites/candidates_frozen.json').read_text())
    source = {r['item_id']: r for r in json.loads((ROOT / 'outputs/arr_m6_reporting_voice_full/private_source_index.json').read_text())}
    accepted = {r['item_id'] for r in json.loads((REFERENCE / 'final_review_eligibility.json').read_text())['rows'] if r['passes']}
    audit = {'scope': 'Post-hoc descriptive audit of the52-case adjudicated reference versus38 rejected existing triples; not an eligibility criterion.'}
    for group, wanted in [('retained', True), ('rejected', False)]:
        selected = [c for c in candidates if (c['item_id'] in accepted) == wanted]
        audit[group] = dict(n=len(selected), events=len({c['event_id'] for c in selected}),
                            mean_words=float(np.mean([len(c['original'].split()) for c in selected])),
                            quoted_sources=sum(bool(c['protected_quotations']) for c in selected), mean_original_scores={})
        for model in ['biasdetector', 'daroberta', 'deberta']:
            cache = {(r['triplet_uuid'], int(r['outlet_idx']), int(r['sentence_idx'])): float(r['prob_biased'])
                     for r in csv.DictReader((ROOT / f'arr-review-artifacts/caches/basil_predictions/predictions_{model}.csv').open())}
            probs = [cache[source[c['item_id']]['event_id'], source[c['item_id']]['outlet_idx'], source[c['item_id']]['sentence_idx']]
                     for c in selected]
            audit[group]['mean_original_scores'][model] = float(np.mean(probs))
    (OUT / 'adjudicated_selection_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
