"""Generate manuscript tables and figures from the completed frozen comparison."""
from pathlib import Path
import sys,csv,json,collections,shutil,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference
OUT=ROOT/'outputs/arr_m4e28_alt';DATA=ROOT/'outputs/arr_m9_compare';TEX=ROOT/'overleaf_latex'
MODELS=[('biasdetector','BD'),('daroberta','DR'),('deberta','Deb')]

def fmt(x):return f'{100*x:.2f}'
def interval(x):return f'${fmt(x["mean"])}$ $[{fmt(x["ci95_lo"])},{fmt(x["ci95_hi"])}]$'

def main():
 global DATA
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=DATA);args=ap.parse_args();DATA=args.data
 r=json.loads((DATA/'analysis_results.json').read_text());outs=[]
 for m,label in MODELS:
  rows=[x for x in csv.DictReader((DATA/'full'/m/'intervention_predictions.csv').open()) if x['cohort']=='original200' and x['strategy']=='shap' and x['intervention']=='mask_token' and x['budget_kind']=='fixed' and x['budget_value']=='2']
  assert len(rows)==200
  for outcome in ['TP','FP','FN','TN']:
   rs=[x for x in rows if x['own_outcome']==outcome];v=[float(x['target_probability_drop']) for x in rs];ev=[x['event_id'] for x in rs]
   s=cluster_mean_inference(v,ev,seed=20261202) if len(rs)>=10 and len(set(ev))>=10 else dict(n=len(rs),events=len(set(ev)),mean=float(np.mean(v)))
   outs.append(dict(model=m,label=label,outcome=outcome,**s))
 (OUT/'masking_outcome_cells.json').write_text(json.dumps(outs,indent=2)+'\n')
 lines=[r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}llrl@{}}',r'\toprule',r'Model & Cell & $n$ & Drop (pp) [95\% CI] \\',r'\midrule']
 for x in outs:
  val=interval(x) if 'ci95_lo' in x else f'${fmt(x["mean"])}$ (descriptive)'
  lines.append(f'{x["label"]} & {x["outcome"]} & {x["n"]} & {val} '+r'\\')
 lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Biased-class probability drops after masking the two highest signed-SHAP source words on the original 200 inputs. Outcomes are model-specific. Intervals resample events; the three BD/DR TNs are descriptive. The separate 100-TN cohort targets the non-biased class (Appendix~\ref{app:percentage_masking}).}',r'\label{tab:outcome_masking}',r'\end{table}']
 (TEX/'masking_outcome_table_alt.tex').write_text('\n'.join(lines)+'\n')
 source=(TEX/'study_details.tex').read_text();start=source.index('\\begin{table}[t]',source.index('\\label{tab:outcome_alignment}'));end=source.index('\\end{table}',start)+len('\\end{table}')
 source=source[:start]+r'\input{masking_outcome_table_alt}'+source[end:]
 source=source.replace('Outcome and calibration intervals use the same $2{,}000$ resamples','Gold-alignment outcome and calibration intervals use $2{,}000$ resamples')
 source=source.replace('multiplicity correction is applied.','multiplicity correction is applied. The separate fresh two-word masking summary in Table~\\ref{tab:outcome_masking} uses 10,000 event resamples (seed~20261202).',1)
 (TEX/'study_details_alt.tex').write_text(source)
 # Preserve the gold-alignment panel; update only the masking data and third model.
 plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
 contrasts=list(csv.DictReader((ROOT/'outputs/arr_m4e18/alignment_tp_minus_fn.csv').open()))
 fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.8),gridspec_kw={'width_ratios':[1.15,1]})
 names=[]
 for i,x in enumerate(contrasts):
  mu,lo,hi=[float(x[k]) for k in ['difference','ci_lo','ci_hi']]
  ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=3,color='#296b9c' if x['model']=='biasdetector' else '#a54726')
  names.append(('BD' if x['model']=='biasdetector' else 'DR')+(' lexical' if x['type']=='lex_only' else ' informational'))
 ax.set(yticks=range(4),yticklabels=names,xlabel='TP − FN excess mass',title='(a) Alignment with gold evidence');ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8,ls='--');ax.grid(axis='x',alpha=.18)
 for (m,label),color,offset in zip(MODELS,['#296b9c','#a54726','#36805e'],[-.10,0,.10]):
  rs=[next(x for x in outs if x['model']==m and x['outcome']==c) for c in ['TP','FP','FN']]
  mu=np.array([100*x['mean'] for x in rs]);lo=np.array([100*x['ci95_lo'] for x in rs]);hi=np.array([100*x['ci95_hi'] for x in rs])
  bx.errorbar(np.arange(3)+offset,mu,yerr=[mu-lo,hi-mu],fmt='o-',color=color,capsize=3,ms=4,label=label)
 bx.set(xticks=range(3),xticklabels=['TP','FP','FN'],ylabel='Probability drop (pp)',title='(b) Two-word SHAP masking');bx.axhline(0,color='.4',lw=.8);bx.grid(axis='y',alpha=.18);bx.legend(frameon=False,fontsize=8)
 fig.subplots_adjust(left=.18,right=.975,bottom=.23,top=.87,wspace=.50)
 fig.savefig(TEX/'evidence_and_errors_alt.pdf',metadata={'CreationDate':None});fig.savefig(OUT/'evidence_and_errors_alt.png',dpi=180);plt.close(fig)
 for cohort,name in [('original200','attribution_controls_alt'),('new_shared_TN100','true_negative_controls_alt')]:
  shutil.copy2(DATA/f'comparison_curves_{cohort}.pdf',TEX/f'{name}.pdf')
 tables=[]
 for cohort,cap,label in [('original200','Original 200 inputs (78 events), biased-class target.','tab:faithfulness'),('new_shared_TN100','Additional 100 shared true negatives (64 events), non-biased-class target.','tab:tn_controls')]:
  q=[r'\begin{table*}[t]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{@{}llrrrr@{}}',r'\toprule',r'Model & Removal & SHAP AOPC & SHAP $-$ random & SHAP $-$ LIME & SHAP $-$ occlusion \\',r'\midrule']
  for m,name in MODELS:
   for mode,operator in [('mask_token','Mask'),('word_deletion','Delete')]:
    x=r['results'][m][cohort][mode];cs=x['contrasts'];vals=[interval(cs['shap_minus_'+s]) for s in ['random','lime','occlusion']]
    q.append(f'{name} & {operator} & {fmt(x["strategies"]["shap"]["mean"])} & '+' & '.join(vals)+r' \\')
  q += [r'\bottomrule',r'\end{tabular}',r'\caption{'+cap+r' Values are probability percentage points. AOPC averages signed drops at 10/20/30\% word budgets. Contrasts pair methods within each source; brackets give unadjusted 95\% event-bootstrap intervals. Every SHAP--random and SHAP--LIME comparison survives Holm correction across all 36 primary tests. Occlusion differences are resolved for Deb in both cohorts and DR in the added TN cohort; the other differences remain uncertain.}',r'\label{'+label+'}',r'\end{table*}']
  tables.append('\n'.join(q))
 (TEX/'attribution_control_tables_alt.tex').write_text('\n\n'.join(tables)+'\n')
 print('Fresh two-word outcome summaries:')
 for x in outs:print(x['label'],x['outcome'],x['n'],fmt(x['mean']))

if __name__=='__main__':main()
