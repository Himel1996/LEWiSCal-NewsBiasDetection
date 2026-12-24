"""Evidence/error comparisons and probability calibration from saved records.

All intervals resample BASIL events jointly (2,000 draws, seed 7).
Primary predictions are unchanged. A secondary threshold check fits
operating points only on event-separated validation folds, not test folds.
No checkpoint, explanation or probability calibrator is fitted.
"""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/arr_m4e18'
TEX=ROOT/'overleaf_latex'
MODELS=('biasdetector','daroberta','deberta')
LABELS={'biasdetector':'BD','daroberta':'DR','deberta':'Deb'}
USED=set()


def source(name):
    p=ROOT/name
    if not p.exists():
        aliases={
            'basil_sentences.csv':'data/basil_sentences.csv',
            'outputs/arr_m2c/gold_span_alignment.csv':'caches/rq2_gold_span/gold_span_alignment.csv',
            'outputs/arr_m2b/faithfulness_results.csv':'caches/rq_study/faithfulness_results.csv',
        }
        if name.startswith('outputs/basil/predictions_'):p=ROOT/'caches/basil_predictions'/Path(name).name
        elif name.startswith('outputs/arr_m4e9a/paired_similarity_validation/'):p=ROOT/'caches/rq4_similarity'/Path(name).name
        else:p=ROOT/aliases[name]
    USED.add((name,p))
    return p


def rows(name):
    with source(name).open() as f:return list(csv.DictReader(f))


def write(name,data):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def ci(x):return tuple(float(v) for v in np.quantile(x,[.025,.975]))


def weights(events):
    # Multinomial multiplicities are equivalent to sampling event IDs with replacement.
    return np.random.default_rng(7).multinomial(len(events),np.ones(len(events))/len(events),size=2000)


def aggregate(values,group,events):
    lookup={e:i for i,e in enumerate(events)}
    idx=np.array([lookup[e] for e in group])
    return np.bincount(idx,weights=values,minlength=len(events))


def group_stats(sub,field,events,W):
    v=np.array([float(r[field]) for r in sub]);g=[r['triplet_uuid'] for r in sub]
    counts=aggregate(np.ones(len(v)),g,events)
    sums=aggregate(v,g,events)
    den=W@counts
    assert np.all(den>0)
    boot=(W@sums)/den
    return float(v.mean()),ci(boot),boot


def calibration():
    s=rows('basil_sentences.csv');ids=[(r['triplet_uuid'],r['outlet_idx'],r['sentence_idx']) for r in s]
    assert len(set(ids))==7984
    y=np.array([int(r['biased']) for r in s]);assert y.sum()==1623
    ev=[r['triplet_uuid'] for r in s];events=sorted(set(ev));W=weights(events)
    counts=aggregate(np.ones(len(s)),ev,events);N=W@counts
    results=[];bins=[];sensitivity=[];boots={};scores={}
    for model in MODELS:
        pred=rows(f'outputs/basil/predictions_{model}.csv')
        by={(r['triplet_uuid'],r['outlet_idx'],r['sentence_idx']):r for r in pred}
        assert len(by)==len(ids) and set(by)==set(ids)
        p=np.array([float(by[i]['prob_biased']) for i in ids]);assert np.all((p>=0)&(p<=1))
        scores[model]=p
        bs=float(np.mean((p-y)**2));bsboot=(W@aggregate((p-y)**2,ev,events))/N
        for B in (5,10,15,20):
            ix=np.minimum((p*B).astype(int),B-1)
            cnt=np.bincount(ix,minlength=B)
            ps=np.bincount(ix,weights=p,minlength=B);ys=np.bincount(ix,weights=y,minlength=B)
            ece=float(np.abs(ps-ys).sum()/len(y))
            sensitivity.append(dict(model=model,n_bins=B,ece=ece))
            if B!=10:continue
            ps_event=np.column_stack([aggregate(np.where(ix==b,p,0),ev,events) for b in range(B)])
            ys_event=np.column_stack([aggregate(np.where(ix==b,y,0),ev,events) for b in range(B)])
            cnt_event=np.column_stack([aggregate((ix==b).astype(float),ev,events) for b in range(B)])
            ecboot=np.abs(W@ps_event-W@ys_event).sum(axis=1)/N
            boots[model]={'ece':ecboot,'brier':bsboot}
            elo,ehi=ci(ecboot);blo,bhi=ci(bsboot)
            results.append(dict(model=model,n=len(y),events=len(events),mean_probability=float(p.mean()),prevalence=float(y.mean()),ece10=ece,ece_ci_lo=elo,ece_ci_hi=ehi,brier=bs,brier_ci_lo=blo,brier_ci_hi=bhi))
            for b in range(B):
                if not cnt[b]:continue
                d=W@cnt_event[:,b];ok=d>0
                flo,fhi=ci((W@ys_event[:,b])[ok]/d[ok])
                bins.append(dict(model=model,bin=b,n=int(cnt[b]),mean_probability=float(ps[b]/cnt[b]),observed_positive_rate=float(ys[b]/cnt[b]),rate_ci_lo=flo,rate_ci_hi=fhi))
    pairs=[]
    bymod={r['model']:r for r in results}
    for a,b in [('daroberta','biasdetector'),('daroberta','deberta'),('biasdetector','deberta')]:
        for metric in ('ece','brier'):
            key='ece10' if metric=='ece' else 'brier'
            lo,hi=ci(boots[a][metric]-boots[b][metric])
            pairs.append(dict(model_a=a,model_b=b,metric=metric,difference=bymod[a][key]-bymod[b][key],ci_lo=lo,ci_hi=hi))
    write('calibration_summary.csv',results);write('calibration_bins.csv',bins);write('calibration_bin_sensitivity.csv',sensitivity);write('calibration_paired_contrasts.csv',pairs)
    # Hand-computed definitions and a constant-score baseline provide independent checks.
    baseline=float(y.mean()*(1-y.mean()))
    assert np.isclose(np.mean((np.full(len(y),y.mean())-y)**2),baseline)
    for p in scores.values():
        manual=sum(abs(float(p[(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))].sum())-float(y[(p>=j/10)&((p<(j+1)/10) if j<9 else (p<=1))].sum())) for j in range(10))/len(y)
        corresponding=next(r['ece10'] for r in results if np.isclose(r['mean_probability'],p.mean()))
        assert abs(manual-corresponding)<1e-12
    (OUT/'calibration_design.json').write_text(json.dumps(dict(n=7984,positive=1623,events=len(events),bins='10 equal-width probability bins; p=1 enters the final bin',bootstrap='2000 joint event-cluster resamples, seed 7',constant_prevalence_brier=baseline,calibrator_fitted=False,primary_threshold_tuned=False,secondary_threshold_selection="five event-separated validation folds"),indent=2))
    return results,bins,pairs


def outcomes():
    gold=rows('outputs/arr_m2c/gold_span_alignment.csv')
    s=rows('basil_sentences.csv');events=sorted({r['triplet_uuid'] for r in s});W=weights(events)
    cells=[];contrasts=[]
    for model in ('biasdetector','daroberta'):
        for cat in ('lex_only','inf_only'):
            keep={out:[r for r in gold if r['model']==model and r['ann_category']==cat and r['pred_type']==out] for out in ('TP','FN')}
            boot={};means={}
            for out,sub in keep.items():
                m,(lo,hi),v=group_stats(sub,'abs_minus_random_span',events,W);means[out]=m;boot[out]=v
                cells.append(dict(model=model,type=cat,outcome=out,n=len(sub),mean=m,ci_lo=lo,ci_hi=hi,mean_coverage=float(np.mean([float(r['gold_char_coverage']) for r in sub]))))
            lo,hi=ci(boot['TP']-boot['FN'])
            contrasts.append(dict(model=model,type=cat,n_tp=len(keep['TP']),n_fn=len(keep['FN']),difference=means['TP']-means['FN'],ci_lo=lo,ci_hi=hi))
    write('alignment_outcome_cells.csv',cells);write('alignment_tp_minus_fn.csv',contrasts)
    raw=rows('outputs/arr_m2b/faithfulness_results.csv')
    filtered=[r for r in raw if r['phase']=='medium' and r['condition']=='A_pos' and int(r['budget'])==2 and int(r['complete_budget'])==1]
    assert len(filtered)==400
    for r in filtered:r['triplet_uuid']=r['canonical_id'].split(':',1)[1].split('|')[0]
    mask=[];maskcontrasts=[]
    for model in ('biasdetector','daroberta'):
        store={}
        for cell in ('TP','FP','FN','TN'):
            sub=[r for r in filtered if r['model']==model and r['stratum']==cell]
            # TN n=3 is descriptive; no interval is presented as informative.
            m,(lo,hi),boot=group_stats(sub,'delta_prob',events,W) if cell!='TN' else (float(np.mean([float(r['delta_prob']) for r in sub])),(float('nan'),float('nan')),None)
            mask.append(dict(model=model,outcome=cell,n=len(sub),mean=m,ci_lo=lo,ci_hi=hi))
            if cell in ('TP','FP'):store[cell]=(m,boot)
        lo,hi=ci(store['FP'][1]-store['TP'][1])
        maskcontrasts.append(dict(model=model,contrast='FP minus TP signed delta P',difference=store['FP'][0]-store['TP'][0],ci_lo=lo,ci_hi=hi))
    write('masking_outcome_cells.csv',mask);write('masking_fp_minus_tp.csv',maskcontrasts)
    return cells,contrasts,mask


def threshold_sensitivity():
    s=rows('basil_sentences.csv');ids=[(r['triplet_uuid'],r['outlet_idx'],r['sentence_idx']) for r in s]
    y=np.array([int(r['biased']) for r in s]);ev=np.array([r['triplet_uuid'] for r in s])
    events=np.array(sorted(set(ev)));np.random.default_rng(7).shuffle(events)
    folds=np.array_split(events,5);preds={};membership=[];summary=[]
    write('validation_event_folds.csv',[dict(triplet_uuid=str(e),heldout_fold=f) for f,group in enumerate(folds) for e in group])
    for model in MODELS:
        by={(r['triplet_uuid'],r['outlet_idx'],r['sentence_idx']):float(r['prob_biased']) for r in rows(f'outputs/basil/predictions_{model}.csv')}
        p=np.array([by[i] for i in ids]);out=np.zeros(len(y),dtype=int)
        for fold,heldout in enumerate(folds):
            test=np.isin(ev,heldout);valid=~test
            grid=np.arange(.01,1,.01);values=[]
            assert set(ev[test]).isdisjoint(set(ev[valid]))
            for t in grid:
                pred=p[valid]>=t;truth=y[valid]
                tp=np.sum(pred & (truth==1));fp=np.sum(pred & (truth==0));fn=np.sum(~pred & (truth==1))
                values.append(2*tp/(2*tp+fp+fn))
            best=max(values);ties=[i for i,v in enumerate(values) if abs(v-best)<1e-12]
            chosen=min(ties,key=lambda i:(abs(grid[i]-.5),grid[i]));threshold=float(grid[chosen])
            out[test]=(p[test]>=threshold).astype(int)
            membership.append(dict(model=model,fold=fold,threshold=threshold,validation_events=80,test_events=20,validation_f1=best))
        preds[model]={f'basil:{i[0]}|{i[1]}|{i[2]}':int(v) for i,v in zip(ids,out)}
        for name,hat in [('fixed_0.5',(p>=.5).astype(int)),('event_crossfit',out)]:
            tp=int(np.sum((hat==1)&(y==1)));fp=int(np.sum((hat==1)&(y==0)));fn=int(np.sum((hat==0)&(y==1)))
            summary.append(dict(model=model,operating_point=name,TP=tp,FP=fp,FN=fn,F1=2*tp/(2*tp+fp+fn)))
    detail=rows('outputs/arr_m4e9a/paired_similarity_validation/basil_sentence_topk_null_detail.csv')
    byid={f'basil:{i[0]}|{i[1]}|{i[2]}':int(v) for i,v in zip(ids,y)}
    overlap=[]
    for cell in ('FP','FN'):
        sub=[r for r in detail if r['subset']=='bd∩dr_all' and byid[r['canonical_id']]==int(cell=='FN') and all(preds[m][r['canonical_id']]==int(cell=='FP') for m in ('biasdetector','daroberta'))]
        excess=[float(r['jac_k5'])-float(r['exp_jac_analytic_k5']) for r in sub]
        overlap.append(dict(operating_point='event_crossfit',cell=cell,n=len(sub),median_excess=float(np.median(excess))))
    write('validation_thresholds.csv',membership);write('validation_threshold_performance.csv',summary);write('validation_threshold_overlap.csv',overlap)
    return membership,summary,overlap


def figures(cells,contrasts,mask,bins):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.8),gridspec_kw={'width_ratios':[1.15,1]})
    names=[]
    for i,r in enumerate(contrasts):
        m,lo,hi=(r[k] for k in ('difference','ci_lo','ci_hi'))
        ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',capsize=3,color='#296b9c' if r['model']=='biasdetector' else '#a54726')
        names.append(f"{LABELS[r['model']]} {'lexical' if r['type']=='lex_only' else 'informational'}")
    ax.set(yticks=range(4),yticklabels=names,xlabel='TP − FN excess mass',title='(a) Alignment with gold evidence')
    ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8,ls='--');ax.grid(axis='x',alpha=.18)
    for model,color,offset in [('biasdetector','#296b9c',-.06),('daroberta','#a54726',.06)]:
        sub=[next(r for r in mask if r['model']==model and r['outcome']==c) for c in ('TP','FP','FN')]
        m=np.array([r['mean'] for r in sub]);lo=np.array([r['ci_lo'] for r in sub]);hi=np.array([r['ci_hi'] for r in sub])
        bx.errorbar(np.arange(3)+offset,m,yerr=[m-lo,hi-m],fmt='o-',color=color,capsize=3,ms=4,label=LABELS[model])
    bx.set(xticks=range(3),xticklabels=['TP','FP','FN'],ylabel='ΔP(biased)',title='(b) Positive-cue masking')
    bx.axhline(0,color='.4',lw=.8);bx.grid(axis='y',alpha=.18);bx.legend(frameon=False,fontsize=8)
    fig.subplots_adjust(left=.18,right=.975,bottom=.23,top=.87,wspace=.50)
    fig.savefig(TEX/'evidence_and_errors.pdf',metadata={'CreationDate':None});fig.savefig(OUT/'evidence_and_errors.png',dpi=180);plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.8))
    top=rows('outputs/arr_m4e9a/paired_similarity_validation/basil_topk_sensitivity_null.csv')
    top=[r for r in top if r['subset']=='bd∩dr_all' and r['definition'].startswith('k=')]
    ks=[int(r['definition'][2:]) for r in top]
    for field,label,color,marker in [('median_jaccard','Observed','#296b9c','o'),('median_exp_random_jaccard','Random expectation','.45','s'),('median_excess_over_random','Per-sentence excess','#a54726','D')]:
        ax.plot(ks,[float(r[field]) for r in top],marker=marker,color=color,label=label,ms=4,lw=1.3)
    ax.set(xlabel='Top-word budget k',ylabel='Median Jaccard / excess',xticks=ks,title='(a) BD–DR attribution agreement',ylim=(-.04,.9));ax.legend(frameon=False,fontsize=7.5);ax.grid(alpha=.18)
    bx.plot([0,1],[0,1],ls='--',color='.5',lw=.9,label='Ideal')
    for model,color,marker in [('biasdetector','#296b9c','o'),('daroberta','#a54726','s'),('deberta','#507b52','^')]:
        rs=[r for r in bins if r['model']==model]
        bx.plot([r['mean_probability'] for r in rs],[r['observed_positive_rate'] for r in rs],marker=marker,color=color,label=LABELS[model],lw=1.2,ms=3.5)
    bx.set(xlabel='Mean predicted P(biased)',ylabel='Observed biased fraction',title='(b) BASIL probability reliability',xlim=(0,1),ylim=(0,1));bx.grid(alpha=.18);bx.legend(frameon=False,fontsize=7.5,loc='upper left')
    fig.subplots_adjust(left=.085,right=.975,bottom=.23,top=.87,wspace=.38)
    fig.savefig(TEX/'agreement_and_calibration.pdf',metadata={'CreationDate':None});fig.savefig(OUT/'agreement_and_calibration.png',dpi=180);plt.close(fig)


def supplement(contrasts,mask,pairs):
    def table(header,data,caption,label):
        return '\n'.join([r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',
          r'\begin{tabular}{@{}'+'l'*len(header)+r'@{}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule',
          *[' & '.join(row)+r' \\' for row in data],r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}'])
    fmt=lambda v:f'{float(v):+.3f}'
    out=r'''\section{Outcome and Calibration Details}
\label{app:calibration_details}
\label{app:outcome_details}
Outcome and calibration intervals use the same $2{,}000$ resamples
of the $100$ BASIL event IDs (seed~$7$). Each draw includes all
sentences from the selected events, with multiplicity. RQ2 contrasts
are differences between pooled outcome means in each draw; they are
not differences between matched TP/FN sentences. The analyses are
conditional on the available explanations and exploratory; no global
multiplicity correction is applied.

Calibration uses the complete prediction population and unchanged
probabilities. A probability $p$ enters bin $\lfloor 10p\rfloor$,
with $p{=}1$ assigned to the final bin. Reliability points are the
mean predicted probability and observed positive fraction in each
occupied bin. The release includes counts and event-bootstrap intervals
for those fractions, ECE/Brier estimates, and paired model contrasts.
The ECE ordering is stable under $5/10/15/20$ equal-width bins
(Table~\ref{tab:ece_bins}). Brier score is a probability-accuracy
measure, not a pure measure of calibration.

'''
    out+=table(['Model','Type','$n_{TP}/n_{FN}$','TP$-$FN [95\% CI]'],
       [[LABELS[r['model']], 'Lex.' if r['type']=='lex_only' else 'Inf.',f"{r['n_tp']}/{r['n_fn']}",f"${fmt(r['difference'])}$ $[{fmt(r['ci_lo'])},{fmt(r['ci_hi'])}]$"] for r in contrasts],
       'BASIL excess-mass contrasts within annotation type, with event-cluster intervals.','tab:outcome_alignment')+'\n'
    out+=table(['Model','Cell','$n$','$\Delta P$ [95\% CI]'],
       [[LABELS[r['model']],r['outcome'],str(r['n']),f"${fmt(r['mean'])}$"+(f" $[{fmt(r['ci_lo'])},{fmt(r['ci_hi'])}]$" if r['outcome']!='TN' else ' (descriptive)')] for r in mask],
       'Highest-positive-word masking at budget two on the paired BASIL sample. TN counts are too small for informative intervals.','tab:outcome_masking')+'\n'
    out+=table(['Pair','Metric','Difference [95\% CI]'],
       [[LABELS[r['model_a']]+'$-$'+LABELS[r['model_b']],r['metric'].upper(),f"${fmt(r['difference'])}$ $[{fmt(r['ci_lo'])},{fmt(r['ci_hi'])}]$"] for r in pairs],
       'Paired event-cluster probability-metric contrasts on full BASIL. Negative differences favor the first model.','tab:calibration_pairs')+'\n'
    sens=list(csv.DictReader((OUT/'calibration_bin_sensitivity.csv').open()))
    out+=table(['Model','5 bins','10 bins','15 bins','20 bins'],
       [[LABELS[m]]+[f"{float(next(r['ece'] for r in sens if r['model']==m and int(r['n_bins'])==b)):.3f}" for b in (5,10,15,20)] for m in MODELS],
       'Positive-class ECE under alternative equal-width bin counts.','tab:ece_bins')+'\n'
    (TEX/'study_details.tex').write_text(out)


def threshold_supplement(thresholds,performance,overlap):
    out=r'''
\paragraph{Event-separated threshold selection.}
As a secondary target-adaptation check, we partition the $100$ BASIL
events into five shuffled folds (seed~$7$). For each model and fold,
the threshold maximizing positive-class F1 on the other $80$ events
is selected from $0.01,0.02,\ldots,0.99$; ties favor the value closest
to $0.5$. It is applied only to the held-out $20$ events. Primary
results at $t{=}0.5$ and all probability-calibration estimates remain
unchanged. This uses target-domain validation labels, so it is a
sensitivity study rather than the primary cross-corpus transfer setting.

\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
Model & Selected $t$ & Fixed F1 & Held-out F1 \\
\midrule
'''
    for m in MODELS:
        ts=[r['threshold'] for r in thresholds if r['model']==m]
        fixed=next(r['F1'] for r in performance if r['model']==m and r['operating_point']=='fixed_0.5')
        val=next(r['F1'] for r in performance if r['model']==m and r['operating_point']=='event_crossfit')
        assert min(ts)==max(ts)
        out+=f"{LABELS[m]} & {ts[0]:.2f} & {fixed:.3f} & {val:.3f}"+r' \\'+'\n'
    out+=r'''\bottomrule
\end{tabular}
\caption{Threshold sensitivity with event-separated validation. The
selected threshold is identical across the five folds for each model.
Held-out F1 pools the five test folds; differences are descriptive,
not a significance test between models.}
\label{tab:validation_thresholds}
\end{table}
'''
    a,b=overlap
    out+=f"Within the fixed $371$-sentence SHAP intersection, shared FP/FN\nsubsets have $n{{=}}{a['n']}/{b['n']}$ and median Jaccard@$5$ excess\n${a['median_excess']:.3f}/{b['median_excess']:.3f}$ over the exact conditional null.\n"
    out+=r'''Thus selective agreement persists under model-specific validation
thresholds, conditional on explanations originally sampled at $0.5$.
The analysis does not regenerate SHAP for the new full-corpus error
populations or identify a causal explanation of shared errors.
'''
    with (TEX/'study_details.tex').open('a') as f:f.write(out)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    cal,bins,pairs=calibration();cells,contrasts,mask=outcomes();figures(cells,contrasts,mask,bins);supplement(contrasts,mask,pairs)
    thresholds,performance,overlap=threshold_sensitivity()
    threshold_supplement(thresholds,performance,overlap)
    (OUT/'source_hashes.json').write_text(json.dumps({n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in sorted(USED)},indent=2))
    print('Calibration:',cal);print('Paired calibration:',pairs);print('Alignment TP−FN:',contrasts);print('Masking by outcome:',mask)


if __name__=='__main__':main()
