"""Check the manuscript's corrected counts and cached robustness anchors."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'caches/rq_revision'


def rows(name):
    with (CACHE/name).open() as f:
        return list(csv.DictReader(f))


def main():
    perf = {r['Metric']: r for r in rows('model_performance_comparison.csv')}
    corrected = rows('babe_fpr_correction.csv')
    columns = list(next(iter(perf.values())))[1:3]
    for r, col in zip(corrected, columns):
        fp, tn = (int(float(perf[k][col])) for k in ('False Positives', 'True Negatives'))
        assert fp == int(r['FP']) and tn == int(r['TN'])
        assert abs(fp/(fp+tn) - float(r['FPR'])) < 1e-12
    print('PASS corrected BABE FPRs from confusion counts')
    subprocess.run([sys.executable, str(ROOT/'scripts/recompute_rq3_from_annotations.py')], check=True)
    primary = [r for r in rows('robustness_summary.csv') if r['section']=='coverage_matched' and r['metric']=='abs_minus_rand']
    sensitivity = rows('coverage_tolerance_sensitivity.csv')
    for r in sensitivity:
        assert float(r['ci_lo']) < 0 < float(r['ci_hi'])
        if float(r['tolerance']) == .05:
            p = next(x for x in primary if x['model']==r['model'])
            assert int(r['n_pairs']) == int(p['n'])
            assert abs(float(r['mean'])-float(p['mean'])) < 1e-12
    print('PASS primary coverage anchors and tolerance sensitivity')
    for r in rows('overlap_by_vocabulary_size.csv'):
        if int(r['k']) == 5:
            assert float(r['ci_lo']) > 0
    thresholds = rows('shared_error_threshold_sensitivity.csv')
    assert len(thresholds) == 8
    assert all(float(r['ci_lo']) > 0 for r in thresholds)
    print('PASS cache-conditional vocabulary/threshold overlap checks')
    audit = json.loads((CACHE/'dataset_overlap_audit.json').read_text())
    assert audit['split_sizes'] == {'train':3121, 'test':1000}
    assert audit['test_positives'] == 559
    assert all(v == 0 for k in ('exact','normalized') for v in audit[k].values())
    print('PASS pinned dataset-overlap audit anchors')


if __name__ == '__main__':
    main()
