"""Reconcile cached results and generate publication assets; no model inference.

Run from the repository root with Python, numpy and matplotlib installed.
The primary 5 pp coverage match reuses the historical matching/bootstrap code.
Additional tolerances and cache-conditional length analyses are exploratory.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_m4e16'
TEX = ROOT / 'overleaf_latex'
sys.path.insert(0, str(ROOT))
from scripts.arr_m2d.stats_utils import coverage_matched_pairs, bootstrap_mean_ci


def source(path):
    """Use research paths or the equivalent paths in the standalone release."""
    local = ROOT / path
    if local.exists():
        return local
    aliases = {
        'outputs/model_performance_comparison.csv': 'caches/rq_revision/model_performance_comparison.csv',
        'outputs/arr_m3r/hh_span_by_item.csv': 'caches/rq_revision/hh_span_by_item.csv',
        'outputs/arr_m2c/gold_span_alignment.csv': 'caches/rq2_gold_span/gold_span_alignment.csv',
        'outputs/arr_m2d/robustness_summary.csv': 'caches/rq_revision/robustness_summary.csv',
        'outputs/arr_m2d/qualitative_examples.csv': 'caches/rq_revision/qualitative_examples.csv',
        'outputs/shap_samples.jsonl': 'caches/shap_babe/shap_samples_biasdetector.jsonl',
    }
    if path.startswith('outputs/arr_m4e9a/paired_similarity_validation/'):
        return ROOT / 'caches/rq4_similarity' / Path(path).name
    if path.startswith('outputs/basil/predictions_'):
        return ROOT / 'caches/basil_predictions' / Path(path).name
    return ROOT / aliases[path]


def read(path):
    with source(path).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def esc(s):
    return ''.join({'&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#',
                    '$': r'\$', '{': r'\{', '}': r'\}',
                    '\\': r'\textbackslash{}'}.get(c, c) for c in s)


def median_ci(vals):
    a = np.asarray(vals, dtype=float)
    # Historical upper-middle convention for even-sized samples.
    med = lambda x: float(np.sort(x)[len(x)//2])
    rng = np.random.default_rng(7)
    boots = sorted(med(rng.choice(a, len(a), replace=True)) for _ in range(2000))
    return med(a), boots[49], boots[1949]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    perf = read('outputs/model_performance_comparison.csv')
    pmap = {r['Metric']: r for r in perf}
    cols = list(perf[0])[1:3]
    fprs = []
    for model, col in zip(('BD', 'DR'), cols):
        fp = int(float(pmap['False Positives'][col]))
        tn = int(float(pmap['True Negatives'][col]))
        fprs.append(dict(model=model, FP=fp, TN=tn, FPR=fp/(fp+tn)))
    write('babe_fpr_correction.csv', fprs)

    # Confirm the reported human F1 uses all 120 pairs, including empty masks.
    spanrows = read('outputs/arr_m3r/hh_span_by_item.csv')
    f1 = np.mean([float(r['char_soft_f1']) for r in spanrows])
    assert len(spanrows) == 120 and abs(f1 - 0.4757576497352983) < 1e-12

    gold = read('outputs/arr_m2c/gold_span_alignment.csv')
    matched = []
    for model in ('biasdetector', 'daroberta'):
        lex = [r for r in gold if r['model'] == model and r['ann_category'] == 'lex_only']
        inf = [r for r in gold if r['model'] == model and r['ann_category'] == 'inf_only']
        for tol in (0.025, 0.05, 0.10):
            pairs = coverage_matched_pairs(lex, inf, tol=tol, seed=7)
            vals = [float(l['abs_minus_random_span']) - float(i['abs_minus_random_span']) for l, i in pairs]
            m, lo, hi = bootstrap_mean_ci(vals)
            matched.append(dict(model=model, tolerance=tol, n_pairs=len(vals), mean=m, ci_lo=lo, ci_hi=hi))
    write('coverage_tolerance_sensitivity.csv', matched)
    old = read('outputs/arr_m2d/robustness_summary.csv')
    for r in matched:
        if r['tolerance'] == .05:
            anchor = next(x for x in old if x['section']=='coverage_matched' and x['model']==r['model'] and x['metric']=='abs_minus_rand')
            assert r['n_pairs'] == int(anchor['n'])
            assert abs(r['mean'] - float(anchor['mean'])) < 1e-12

    detail = read('outputs/arr_m4e9a/paired_similarity_validation/basil_sentence_topk_null_detail.csv')
    detail = [r for r in detail if r['subset']=='bd∩dr_all']
    bins = []
    for low, high, label in ((1,20,'1--20'), (21,30,'21--30'), (31,100000,'31+')):
        sub = [r for r in detail if low <= int(r['n_type_union']) <= high]
        for k in (5,20):
            m,lo,hi = median_ci([float(r[f'excess_jac_mc_k{k}']) for r in sub])
            bins.append(dict(types=label, k=k, n=len(sub), median_excess=m, ci_lo=lo, ci_hi=hi))
    write('overlap_by_vocabulary_size.csv', bins)

    # Shared-error membership sensitivity on the same fixed cache intersection.
    preds = {}
    for model in ('biasdetector', 'daroberta'):
        preds[model] = {f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}":float(r['prob_biased'])
                        for r in read(f'outputs/basil/predictions_{model}.csv')}
    diag = {r['canonical_id']: r for r in read('outputs/arr_m4e9a/paired_similarity_validation/basil_bd_dr_sentence_diagnostics.csv')}
    thresholds=[]
    for t in (.3,.4,.5,.6):
        for cell in ('FP','FN'):
            sub = [r for r in detail if int(diag[r['canonical_id']]['gold']) == (cell=='FN') and
                   all((preds[m][r['canonical_id']] >= t) == (cell=='FP') for m in preds)]
            # Exact hypergeometric expectation avoids subset-specific Monte
            # Carlo draws in the historical tables; primary results stay intact.
            m,lo,hi = median_ci([float(r['jac_k5'])-float(r['exp_jac_analytic_k5']) for r in sub])
            thresholds.append(dict(threshold=t, cell=cell, n=len(sub), median_excess=m, ci_lo=lo, ci_hi=hi))
    write('shared_error_threshold_sensitivity.csv', thresholds)

    def table(caption, label, header, rows):
        return '\n'.join([r'\begin{table}[t]',r'\centering\small',
            r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}'+'l'*len(header)+r'@{}}',
            r'\toprule',' & '.join(header)+r' \\',r'\midrule',
            *[' & '.join(row)+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}',
            r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}'])

    coverage_table=table('Coverage-matched lexical minus informational excess mass. Greedy one-to-one matching and pair-level bootstrap reuse the primary protocol (seed 7; 2,000 resamples). The 5 pp rows reproduce the primary result.',
        'tab:coverage_sensitivity',['Model','Tol. (pp)','$n$','Difference','95\\% CI'],
        [[{'biasdetector':'BD','daroberta':'DR'}[r['model']],f"{100*r['tolerance']:g}",str(r['n_pairs']),f"${r['mean']:+.3f}$",f"$[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]$"] for r in matched])
    bin_table=table('Median per-sentence excess Jaccard by eligible union-vocabulary size on the same 371 paired sentences (sentence bootstrap; 95\\% CIs). Small-$k$ agreement persists in every group.',
        'tab:length_sensitivity',['Types','$k$','$n$','Excess','95\\% CI'],
        [[r['types'],str(r['k']),str(r['n']),f"{r['median_excess']:.3f}",f"$[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]$"] for r in bins])
    threshold_table=table('Shared-error sensitivity within the fixed cache intersection: median Jaccard@$5$ minus exact conditional random expectation, with sentence-bootstrap 95\\% CIs. Error groups are reconstructed at each common threshold; the SHAP caches are held fixed.',
        'tab:threshold_similarity',['$t$','Cell','$n$','Excess','95\\% CI'],
        [[f"{r['threshold']:.1f}",r['cell'],str(r['n']),f"{r['median_excess']:.3f}",f"$[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]$"] for r in thresholds])
    robustness=r'''\section{Sensitivity of the Central Findings}
\label{app:robustness}
These checks reuse existing prediction and attribution caches; they do
not expand the evaluation population. Table~\ref{tab:coverage_sensitivity}
varies the coverage-match tolerance around the primary 5 percentage-point
setting. All BD/DR intervals include zero at 2.5, 5, and 10 pp. This is
robust non-detection on small matched subsets, not evidence of equivalence.

Table~\ref{tab:length_sensitivity} separates the paired population by
eligible vocabulary size. Small-$k$ excess remains positive in every
group; median large-$k$ excess is zero in the shortest group. Under a
relative top-$20\%$ rule (rank unique types by summed absolute SHAP),
the median excess is $0.243$ $[0.208,0.285]$ on all $371$ IDs.
For fixed $k{=}3/5/10/20$, median excess is
$0.343/0.235/0.149/0.000$, respectively. These comparisons retain the
200-draw conditional random baseline.

Table~\ref{tab:threshold_similarity} changes shared-error membership at
$t\in\{0.3,0.4,0.5,0.6\}$ within the fixed intersection. Here the null
expectation is calculated exactly: for uniform sets of observed sizes
$a,b$ drawn from $N$ eligible types, $X$ is hypergeometric and expected
Jaccard is $E[X/(a+b-X)]$. This avoids subset-dependent Monte Carlo
variation, so values need not match the 200-draw primary rows
exactly. Positive excess persists for FP and FN groups, but comparisons
remain conditional on caches selected at $t{=}0.5$; they are not a
validation-tuned threshold study. None tests an FP--FN difference.
All new intervals use 2,000 resamples (seed 7); exploratory families are
not globally multiplicity-corrected.

'''
    (TEX/'robustness_checks.tex').write_text(robustness+'\n\n'.join([coverage_table,bin_table,threshold_table])+'\n')

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42})
    fig, (ax, bx) = plt.subplots(1,2,figsize=(7.0,2.65),gridspec_kw={'width_ratios':[1,1.12]})
    for i, model in enumerate(('biasdetector','daroberta')):
        for j, (section, stratum, color, marker, label) in enumerate((
            ('unmatched_ref','lex_minus_inf_indep','#296b9c','o','Unmatched'),
            ('coverage_matched','lex_minus_inf','#a54726','s','Coverage-matched'))):
            r=next(x for x in old if x['section']==section and x['stratum']==stratum and x['model']==model and x['metric']=='abs_minus_rand')
            m,lo,hi = (float(r[k]) for k in ('mean','ci95_lo','ci95_hi'))
            y=i+(j-.5)*.23
            ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=marker,color=color,capsize=3,label=label if i==0 else None)
    ax.axvline(0,color='.55',lw=.8,ls='--')
    ax.set(yticks=[0,1],yticklabels=['BD','DR'],ylim=(-.95,1.45),xlim=(-.09,.145),xlabel='Lexical − informational excess mass',title='(a) Evidence coverage',)
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.grid(axis='x',alpha=.18)
    top = [r for r in read('outputs/arr_m4e9a/paired_similarity_validation/basil_topk_sensitivity_null.csv') if r['subset']=='bd∩dr_all' and r['definition'].startswith('k=')]
    ks=[int(r['definition'][2:]) for r in top]
    for key,label,color,marker in [('median_jaccard','Observed','#296b9c','o'),('median_exp_random_jaccard','Random expectation','.4','s'),('median_excess_over_random','Sentence-level excess','#a54726','D')]:
        bx.plot(ks,[float(r[key]) for r in top],marker=marker,color=color,label=label,lw=1.3,ms=4)
    bx.set(xlabel='Selection budget k',ylabel='Median Jaccard / excess',xticks=ks,ylim=(-.04,.91),title='(b) Vocabulary saturation')
    bx.legend(loc='upper left',fontsize=7.5,frameon=False)
    bx.grid(alpha=.18)
    fig.subplots_adjust(left=.065,right=.99,bottom=.22,top=.88,wspace=.4)
    fig.savefig(TEX/'measurement_controls.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/'measurement_controls.png',dpi=180)
    plt.close(fig)

    # Contextual, explicitly selected illustrations with original signed values.
    babe = json.loads(source('outputs/shap_samples.jsonl').read_text().splitlines()[0])
    basil = read('outputs/arr_m2d/qualitative_examples.csv')
    examples=[('BABE sentence-level positive',babe['text'],float(babe['prob_pos']),
               'Sentence label: biased; BABE provides no gold spans for this example.',
               [(r['word'],r['shap']) for r in babe['word_attribs']]),]
    for role,title in [('high_faith_high_align','BASIL lexical positive'),('high_faith_poor_align','BASIL informational positive')]:
        r=next(x for x in basil if x['role']==role)
        spans=json.loads(r['gold_spans_json'])
        goldtext='Gold '+('lexical' if 'lexical' in title else 'informational')+' span: '+ '; '.join(s['txt'] for s in spans)
        if role=='high_faith_poor_align':goldtext+=' Raw mass = 1.000; excess over random = 0.000 (full-sentence coverage).'
        examples.append((title,r['sentence_text'],float(r['prob_pos']),goldtext,[(x['token'],x['shap']) for x in json.loads(r['top_shap_json'])]))
    lines=[r'\begin{table*}[t]',r'\centering\small',r'\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}X@{}}',r'\toprule',r'Example (BD) & Sentence and evidence \\',r'\midrule']
    records=[]
    for title,text,p,goldtext,words in examples:
        positive=sorted((x for x in words if x[1]>0),key=lambda x:-x[1])[:3]
        negative=sorted((x for x in words if x[1]<0),key=lambda x:x[1])[:1]
        attrib='; '.join(f'{w} ({s:+.3f})' for w,s in positive+negative)
        lines += [esc(title)+r'\newline $p{=}' + f'{p:.3f}' + r'$ & '+esc(text)+r'\newline '+esc(goldtext)+r'\newline Signed SHAP: '+esc(attrib)+r' \\',r'\addlinespace']
        records.append(dict(title=title,text=text,probability=p,gold_evidence=goldtext,signed_shap=positive+negative))
    lines += [r'\bottomrule',r'\end{tabularx}',r'\caption{Selected contextual examples from BD caches, not a representative sample. Positive/negative SHAP values respectively support/oppose the biased-class probability under the explainer. The informational example illustrates why high raw gold-span mass need not exceed a coverage-matched random baseline.}',r'\label{tab:context_examples}',r'\end{table*}']
    (TEX/'context_examples.tex').write_text('\n'.join(lines)+'\n')
    (OUT/'context_examples.json').write_text(json.dumps(records,indent=2))
    inputs=['outputs/model_performance_comparison.csv','outputs/arr_m3r/hh_span_by_item.csv','outputs/arr_m2c/gold_span_alignment.csv','outputs/arr_m2d/robustness_summary.csv','outputs/arr_m4e9a/paired_similarity_validation/basil_sentence_topk_null_detail.csv','outputs/arr_m4e9a/paired_similarity_validation/basil_topk_sensitivity_null.csv','outputs/arr_m2d/qualitative_examples.csv','outputs/shap_samples.jsonl','outputs/basil/predictions_biasdetector.csv','outputs/basil/predictions_daroberta.csv','outputs/arr_m4e9a/paired_similarity_validation/basil_bd_dr_sentence_diagnostics.csv']
    (OUT/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(source(p).read_bytes()).hexdigest() for p in inputs},indent=2))
    print('FPRs:',fprs)
    print('Coverage sensitivity:',matched)
    print('Vocabulary-size sensitivity:',bins)
    print('Threshold sensitivity:',thresholds)


if __name__=='__main__':
    main()
