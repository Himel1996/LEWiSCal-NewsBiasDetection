"""Recompute manuscript rewrite and DeBERTa summaries from saved probabilities.

Run from the repository or release root. Requires NumPy and SciPy; no model inference.
"""
from pathlib import Path
import collections
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference, holm_adjust

BASE = ROOT / 'outputs/arr_m8_followup'
REFERENCE = BASE / 'human_imports/29696296e7fe9d07/adjudication_review/adjudicated_results'
ADDED = BASE / 'adjudicated_round_v1/human_imports/64c848bf5c864090/adjudication_review/adjudicated_results'
MODELS = ['biasdetector', 'daroberta', 'deberta']


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    old = load_csv(REFERENCE / 'predictions.csv')
    new = load_csv(ADDED / 'predictions.csv')
    expected = json.loads((REFERENCE / 'analysis_results.json').read_text())
    followup = json.loads((ADDED / 'analysis_results.json').read_text())
    result = {}
    for label, rows, n, events_n in [('reference', old, 52, 35), ('added', new, 3, 3), ('pooled', old + new, 55, 37)]:
        result[label] = {}
        for model in MODELS:
            table = {(r['item_id'], r['condition']): r for r in rows if r['model'] == model}
            ids = sorted({i for i, _ in table})
            assert len(ids) == n and len(table) == 4*n
            events = [table[i, 'original']['event_id'] for i in ids]
            assert len(set(events)) == events_n
            p = {c: np.array([float(table[i, c]['prob_biased']) for i in ids])
                 for c in ['original', 'neutralized', 'bias_preserving', 'control']}
            effect = abs(p['bias_preserving'] - p['original']) - abs(p['control'] - p['original'])
            if label == 'added':
                estimate = dict(mean=float(effect.mean()), descriptive_only=True)
                assert abs(estimate['mean'] - followup['added_cohort'][model]['primary']) < 1e-12
            else:
                estimate = cluster_mean_inference(effect, events)
                target = expected[model]['primary'] if label == 'reference' else followup['pooled_sensitivity'][model]['primary']
                for k in ['mean', 'ci95_lo', 'ci95_hi', 'p_cluster_t']:
                    assert abs(estimate[k] - target[k]) < 1e-12, (label, model, k)
            result[label][model] = estimate
        if label != 'added':
            adjusted = holm_adjust([result[label][m]['p_cluster_t'] for m in MODELS])
            for m, value in zip(MODELS, adjusted):
                result[label][m]['p_holm'] = float(value)
    result['deberta'] = {}
    expected_deb = json.loads((BASE / 'deberta/analysis_results.json').read_text())
    for mode in ['legacy', 'source_preserving']:
        cells, events = collections.defaultdict(list), {}
        for row in load_csv(BASE / 'deberta' / mode / 'percentage_predictions.csv'):
            fraction = float(row['fraction'])
            if fraction:
                cells[row['canonical_id'], row['strategy'], fraction].append(float(row['probability_drop']))
                events[row['canonical_id']] = row['event_id']
        ids = sorted(events)
        assert len(ids) == 200 and len(set(events.values())) == 78
        values = [np.mean([np.mean(cells[i, 'descending_signed', f]) - np.mean(cells[i, 'uniform_random', f])
                           for f in [.1, .2, .3]]) for i in ids]
        estimate = cluster_mean_inference(values, [events[i] for i in ids], seed=20261201)
        for k in ['mean', 'ci95_lo', 'ci95_hi']:
            assert abs(estimate[k] - expected_deb[mode]['aopc']['top_minus_random'][k]) < 1e-12
        result['deberta'][mode] = estimate
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
