"""Integrate verified robustness checks and known-version BABE replacements into ALT."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
DATA=ROOT/'followups/robustness_checks' if (ROOT/'followups/robustness_checks').exists() else ROOT
TEX=ROOT/'overleaf_latex';OUT=ROOT/'outputs/arr_m4e29_alt';OUT.mkdir(parents=True,exist_ok=True);M10=DATA/'outputs/arr_m10_verdict';M11=DATA/'outputs/arr_m11_dec2025'
MODELS=[('biasdetector','BD'),('daroberta','DR'),('deberta','Deb')]
def load(p):return json.loads(p.read_text())
def interval(x,scale=1,dec=3,key='mean'):
 return f"{scale*x[key]:.{dec}f} [{scale*x['ci95_lo']:.{dec}f},{scale*x['ci95_hi']:.{dec}f}]"
def update_text():
 assert load(M11/'verification.json')['status']=='PASS'
 p=TEX/'acl_latex_alt.tex';s=p.read_text()
 def rep(a,b):
  nonlocal s
  assert a in s,a[:100];s=s.replace(a,b,1)
 rep("We explain the biased-class softmax probability using the SHAP\nlibrary's Explainer with a Text Masker configured for each model's\ntokenizer", "We explain the biased-class softmax probability using SHAP~0.51.0\nwith a Text Masker configured for each model's tokenizer")
 rep("and supplies the perturbed inputs used to estimate attributions.\nWe sum", "and supplies the perturbed inputs used to estimate attributions.\nNew BABE explanations and perturbation analyses use the Partition\nExplainer with 500 evaluations, batches of 64, and source-preserving\nmasking (Appendix~\\ref{app:software_versions}). We sum")
 rep("We apply the same distinctions to news-bias encoders---masking\nsensitivity, BASIL span controls, and a blind two-annotator\ncomparison---to examine model sensitivity and agreement with annotated\nevidence.\n", "")
 rep("results appear in Appendix~\\ref{app:percentage_masking}.", "results appear in Appendix~\\ref{app:percentage_masking}. We also match\nTP and FP inputs by original probability (maximum gap 0.05) before\ncomparing two-word drops (Appendix~\\ref{app:additional_controls}).")
 rep('plus threshold-independent AUPRC.', 'plus threshold-independent AUPRC and AUROC.')
 rep('AUPRC     & 0.953 & 0.957 & 0.948 & 0.391 & 0.412 & 0.364 '+r'\\', 'AUPRC     & 0.953 & 0.957 & 0.948 & 0.391 & 0.412 & 0.364 '+r'\\'+'\nAUROC     & 0.932 & 0.936 & 0.928 & 0.701 & 0.717 & 0.672 '+r'\\')
 rep('BABE Deb AUPRC uses the training-time test-split evaluation.', 'BABE Deb AUPRC uses the training-time test-split evaluation. AUROC\nintervals and score provenance appear in Appendix~\\ref{app:additional_controls}.')
 rep('The full-sentence informational example has raw mass $1$ but zero\nexcess over its random-span baseline.', 'The full-sentence informational example has raw mass $1$ but zero\nexcess over its random-span baseline. Lexical alignment also holds\nwith source-preserving explanations on 85 shared sentences\n(Appendix~\\ref{app:additional_controls}).')
 rep('\\includegraphics[width=\\textwidth]{evidence_and_errors_alt.pdf}', '\\includegraphics[width=\\textwidth]{evidence_and_errors_m4e29_alt.pdf}')
 rep('110/117$, $141/73$). (b) Fresh two-word SHAP masking on the same\n200 inputs for all three models. BD/DR TP/FP/FN $n{=}85/60/52$;\nDeb $n{=}60/44/77$. Positive values denote biased-class probability\ndrops. Error bars are 95\\% event-bootstrap intervals; outcomes are\nmodel-specific.', '110/117$, $141/73$). (b) FP-minus-TP two-word masking drops after\nmatching original probabilities (60/60/43 pairs for BD/DR/Deb).\nIntervals span zero for all three models. Both panels use 95\\%\nevent-bootstrap intervals; positive values denote larger TP alignment\nin (a) and larger FP probability drops in (b).')
 a=s.index('Figure~\\ref{fig:evidence_errors}(b) shows large');b=s.index('\\paragraph{Magnitude and contextual surface forms.}',a)
 s=s[:a]+r'''Two-word masking produces large drops in both TP and FP scores.
After matching their original probabilities, FP-minus-TP differences
are 4.24 pp $[-5.14,14.17]$ for BD, $-1.88$ pp $[-9.92,6.48]$ for
DR, and $-1.67$ pp $[-15.60,12.38]$ for Deb (60/60/43 pairs;
Figure~\ref{fig:evidence_errors}b). The intervals permit differences
in either direction. Influential cues accompany both outcomes;
these comparisons leave their relative sensitivity uncertain
(Appendix~\ref{app:additional_controls}).

''' + s[b:]
 rep('Shared highlighted words can arise through different model computations;', 'Shared highlighted words can arise through different model computations;')
 rep('expression\'s meaning alongside its measured influence. Word-removal\neffects persist under deletion, with larger drops from LIME rankings.\nShared cues and', "expression's meaning alongside its measured influence. Shared cues and")
 rep('while influential cues also support false positives. Human-adjudicated', 'while influential cues also support false positives. SHAP removal\neffects persist under deletion; LIME yields larger drops. Human-adjudicated')
 rep('prediction scores. Calibration is measured against BASIL definitions', 'prediction scores and sentence properties. Probability matching\nreduces score imbalance, while length differences remain\n(Appendix~\\ref{app:additional_controls}). Calibration is measured against BASIL definitions')
 rep('The exact historical BD/DR model revisions and earliest BABE software\nruntime remain unverified, limiting exact reproduction\n(Appendix~\\ref{app:repro_details}).', 'Current BABE BD/DR analyses use known-version replacements for the\n449 earliest explanations. Original checkpoint revisions and the\nsuperseded runtime remain unverified; reproduction checkpoints and\ncurrent runtimes are documented (Appendix~\\ref{app:repro_details}).')
 rep('to words (Sections~\\ref{sec:discussion}--\\ref{sec:limitations}).', 'to words (Figure~\\ref{fig:contextual_shap}; Appendix~\\ref{app:token_examples}).')
 rep('\\includegraphics[width=\\textwidth]{attribution_distributions.pdf}', '\\includegraphics[width=\\textwidth]{attribution_distributions_alt.pdf}')
 rep('(cosine $0.783$)', '(cosine $0.784$)')
 rep('$15.7\\%$ of the larger BABE BD--DR pairwise', '$14.2\\%$ of the larger BABE BD--DR pairwise')
 rep('BABE & all3 $\\cap$ & BD--DR & 59 & 0.625 & 0.783', 'BABE & all3 $\\cap$ & BD--DR & 59 & 0.625 & 0.784')
 rep('BABE & all3 $\\cap$ & DR--Deb & 59 & 0.500 & 0.627', 'BABE & all3 $\\cap$ & DR--Deb & 59 & 0.500 & 0.638')
 rep('\\input{robustness_checks}', '\\input{robustness_checks}\n\n\\input{additional_controls_alt}')
 rep('\\input{context_examples}', '\\input{context_examples_alt}')
 rep('positive SHAP $0.623$', 'positive SHAP $0.290$')
 a=s.index('\\paragraph{SHAP software versions.}');b=s.index('\\paragraph{SHAP sample construction.}',a)
 s=s[:a]+r'''\paragraph{SHAP software versions.}
\label{app:software_versions}
All explanation sets used in the current analyses have a recorded
SHAP~0.51.0 configuration. The 237 BD and 212 DR BABE TP/FP/TN
explanations were recomputed using Python~3.12.16, Transformers~4.57.6,
and PyTorch~2.8.0, with the source-preserving Partition configuration
specified in Section~\ref{sec:word_aggregation}. These 449 records
replace the earliest explanations in the BABE summaries and examples;
the later 100 false negatives per model are retained.
No prediction labels change, and median source-word ranking
correlations with the superseded explanations are 0.993 for BD and
0.986 for DR. The reporting aggregation reproduces all 449 original
word-score records and all 200 later FN records when applied to their
stored token scores; the same aggregation is applied to the replacements.

The retained environment specification for BASIL, all DeBERTa
explanations, and the later BABE BD/DR false negatives records
Python~3.13.2, Transformers~5.9.0, Tokenizers~0.22.2, and
PyTorch~2.12.0. These explanation sets are unchanged. The perturbation
comparison uses the same runtime as the new BABE explanations,
with LIME~0.2.0.1. Thus the SHAP release is shared, while other
runtime and masker settings differ across analysis sets. On the
matched BASIL subset, source-preserving alignment and overlap checks
are reported in Appendix~\ref{app:additional_controls}.
Full runtime manifests, reproduction revisions, and file hashes are
released. Superseded explanations are retained for audit; their exact
software versions and original model/tokenizer revisions remain
unverified. The comparison with those records measures robustness to
the combined configuration changes.

''' + s[b:]
 p.write_text(s)

def generate_figures():
 # The shared original table and figures remain intact for acl_latex.tex.
 x=(TEX/'context_examples.tex').read_text();assert 'restrictions (-0.147)' in x
 (TEX/'context_examples_alt.tex').write_text(x.replace('restrictions (-0.147)','restrictions (-0.145)'))
 from scripts.arr_m4e17 import visuals as v
 oldsource=v.source
 v.source=lambda name: M11/'version_repaired_caches'/Path(name).name if name in ['outputs/shap_samples.jsonl','outputs/shap_samples_daroberta.jsonl'] else oldsource(name)
 v.OUT=OUT
 def save(fig,name):
  fig.savefig(TEX/(name+'_alt.pdf'),metadata={'CreationDate':None});fig.savefig(OUT/(name+'_alt.png'),dpi=180);plt.close(fig)
 v.save=save;plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});v.distributions()
 # Figure: retain corpus alignment panel; pair it with the score-matched contrast.
 plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
 fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.8),gridspec_kw={'width_ratios':[1.18,1]})
 contrasts=list(csv.DictReader((ROOT/'outputs/arr_m4e18/alignment_tp_minus_fn.csv').open()));names=[]
 for i,x in enumerate(contrasts):
  mu,lo,hi=[float(x[k]) for k in ['difference','ci_lo','ci_hi']];ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=3,color='#296b9c' if x['model']=='biasdetector' else '#a54726');names.append(('BD' if x['model']=='biasdetector' else 'DR')+(' lexical' if x['type']=='lex_only' else ' informational'))
 ax.set(yticks=range(4),yticklabels=names,xlabel='TP − FN excess mass',title='(a) Alignment with gold evidence');ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8,ls='--');ax.grid(axis='x',alpha=.18)
 c=load(M10/'confidence_results.json')['results']
 for i,((m,label),col) in enumerate(zip(MODELS,['#296b9c','#a54726','#36805e'])):
  x=c[m]['calipers']['0.05'];mu=100*x['difference'];lo=100*x['ci95_lo'];hi=100*x['ci95_hi'];bx.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=3,color=col)
 bx.set(yticks=range(3),yticklabels=[label+' (n='+str(c[m]['calipers']['0.05']['n_pairs'])+')' for m,label in MODELS],xlabel='FP − TP probability drop (pp)',title='(b) Score-matched masking');bx.invert_yaxis();bx.axvline(0,color='.4',lw=.8,ls='--');bx.grid(axis='x',alpha=.18)
 fig.subplots_adjust(left=.18,right=.985,bottom=.23,top=.87,wspace=.61)
 fig.savefig(TEX/'evidence_and_errors_m4e29_alt.pdf',metadata={'CreationDate':None});fig.savefig(OUT/'evidence_and_errors_m4e29_alt.png',dpi=180);plt.close(fig)
 (OUT/'scientific_input_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [M11/'analysis_results.json',M11/'version_repaired_caches/shap_samples.jsonl',M11/'version_repaired_caches/shap_samples_daroberta.jsonl',M10/'alignment_results.json',M10/'overlap_results.json',M10/'confidence_results.json',M10/'auroc_results.json',M10/'phrase_results.json',M10/'calibration_results.json',M10/'matched_magnitude_results.json',M10/'seed_response_results.json']},indent=2)+'\n')
 print('Updated ALT manuscript, selected BABE examples, and affected figures.')
if __name__=='__main__':
 if '--figures-only' not in sys.argv:update_text()
 generate_figures()
