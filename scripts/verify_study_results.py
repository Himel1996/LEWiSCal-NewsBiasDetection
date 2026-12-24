"""Independent checks for the evidence/error/calibration manuscript results."""
from pathlib import Path
import csv
import re
import numpy as np
from sklearn.metrics import brier_score_loss, f1_score

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    aliases={
      'basil_sentences.csv':'data/basil_sentences.csv',
      'outputs/arr_m2d/robustness_summary.csv':'caches/rq_revision/robustness_summary.csv',
      'outputs/arr_m2b/medium_summary.csv':'caches/rq1_faithfulness/medium_summary.csv',
      'outputs/arr_m2b/medium_sampling_manifest.csv':'caches/rq1_faithfulness/medium_sampling_manifest.csv',
      'outputs/arr_m2b/faithfulness_results.csv':'caches/rq_study/faithfulness_results.csv',
    }
    p=ROOT/name
    if not p.exists():
        if name.startswith('outputs/arr_m4e18/'):p=ROOT/'caches/rq_study'/Path(name).name
        elif name.startswith('outputs/basil/'):p=ROOT/'caches/basil_predictions'/Path(name).name
        else:p=ROOT/aliases[name]
    with p.open() as f:return list(csv.DictReader(f))


def main():
    s=read('basil_sentences.csv');ids=[(r['triplet_uuid'],r['outlet_idx'],r['sentence_idx']) for r in s]
    y=np.array([int(r['biased']) for r in s]);assert len(y)==7984 and y.sum()==1623
    cal=read('outputs/arr_m4e18/calibration_summary.csv');probs={}
    for r in cal:
        by={(x['triplet_uuid'],x['outlet_idx'],x['sentence_idx']):x for x in read('outputs/basil/predictions_'+r['model']+'.csv')}
        p=np.array([float(by[k]['prob_biased']) for k in ids]);probs[r['model']]=p
        assert abs(brier_score_loss(y,p)-float(r['brier']))<1e-12
        gap=0
        for j in range(10):
            keep=(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))
            if keep.any():gap+=keep.sum()*abs(p[keep].mean()-y[keep].mean())/len(y)
        assert abs(gap-float(r['ece10']))<1e-12
    print('PASS independent full-corpus Brier/ECE')
    old=read('outputs/arr_m2d/robustness_summary.csv')
    for r in read('outputs/arr_m4e18/alignment_outcome_cells.csv'):
        a=next(x for x in old if x['section']=='by_outcome' and x['model']==r['model'] and x['stratum']==r['type']+'|'+r['outcome'] and x['metric']=='abs_minus_rand')
        assert int(a['n'])==int(r['n']) and abs(float(a['mean'])-float(r['mean']))<1e-12
    print('PASS outcome means against original gold-span summaries')
    cells=read('outputs/arr_m4e18/masking_outcome_cells.csv');oldmask=read('outputs/arr_m2b/medium_summary.csv')
    for m in ('biasdetector','daroberta'):
        pooled=sum(int(r['n'])*float(r['mean']) for r in cells if r['model']==m)/200
        a=next(x for x in oldmask if x['section']=='delta_prob' and x['stratum']=='ALL' and x['model']==m and x['condition']=='A_pos' and x['budget']=='2')
        assert abs(pooled-float(a['mean']))<1e-12
    manifest={r['canonical_id'] for r in read('outputs/arr_m2b/medium_sampling_manifest.csv')}
    raw=read('outputs/arr_m2b/faithfulness_results.csv')
    assert {r['canonical_id'] for r in raw if r['phase']=='medium' and r['condition']=='A_pos' and r['budget']=='2'}==manifest
    assert len(manifest)==200
    print('PASS fixed masking sample and pooled original effects')
    folds=read('outputs/arr_m4e18/validation_event_folds.csv');assert len(folds)==100
    assignment={r['triplet_uuid']:int(r['heldout_fold']) for r in folds};f=np.array([assignment[r['triplet_uuid']] for r in s])
    performance=read('outputs/arr_m4e18/validation_threshold_performance.csv')
    for model,p in probs.items():
        pred=np.zeros(len(y),dtype=int)
        for r in [x for x in read('outputs/arr_m4e18/validation_thresholds.csv') if x['model']==model]:
            fold=int(r['fold']);test=f==fold;valid=~test;t=float(r['threshold'])
            assert len(set(np.array([x['triplet_uuid'] for x in s])[test]))==20
            assert abs(f1_score(y[valid],p[valid]>=t)-float(r['validation_f1']))<1e-12
            best=max(f1_score(y[valid],p[valid]>=q) for q in np.arange(.01,1,.01))
            assert abs(best-float(r['validation_f1']))<1e-12
            pred[test]=p[test]>=t
        saved=next(float(r['F1']) for r in performance if r['model']==model and r['operating_point']=='event_crossfit')
        assert abs(f1_score(y,pred)-saved)<1e-12
    print('PASS event-separated validation selection and held-out F1')
    text=(ROOT/'overleaf_latex/acl_latex.tex').read_text()
    alltex=text+'\n'+'\n'.join((ROOT/'overleaf_latex'/n).read_text() for n in ('context_examples.tex','robustness_checks.tex','study_details.tex'))
    refs=set(re.findall(r'\\(?:ref|eqref)\{([^}]+)',alltex));labels=re.findall(r'\\label\{([^}]+)',alltex)
    assert not refs-set(labels) and len(labels)==len(set(labels))
    for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)',alltex):assert (ROOT/'overleaf_latex'/name).exists()
    for bad in ('\\revnote{','An earlier draft','recovered fine-tuned','pre-update file','independently re-executed','primarily calibration'):
        assert bad not in alltex,bad
    print('PASS manuscript references, visual assets and claim-history scan')


if __name__=='__main__':main()
