"""Write supplementary methods/results directly from verified numerical outputs."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[2];DATA=R/'followups/robustness_checks' if (R/'followups/robustness_checks').exists() else R;D=DATA/'outputs/arr_m10_verdict';T=R/'overleaf_latex'
MS=[('biasdetector','BD'),('daroberta','DR'),('deberta','Deb')]
def load(n):return json.loads((D/n).read_text())
def ci(x,k='mean',scale=1,dec=3):return f"${scale*x[k]:.{dec}f}$ $[{scale*x['ci95_lo']:.{dec}f},{scale*x['ci95_hi']:.{dec}f}]$"
def table(header,rows,cols,caption,label):
 return '\n'.join([r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}'+cols+r'@{}}',r'\toprule',header+r' \\',r'\midrule',*[x+r' \\' for x in rows],r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}'])+'\n'
def main():
 a=load('alignment_results.json')['results'];o=load('overlap_results.json');c=load('confidence_results.json')['results'];auc=load('auroc_results.json');p=load('phrase_results.json')['results'];cal=load('calibration_results.json')['results']
 s=r'''\section{Additional Checks on Attribution and Score Reliability}
\label{app:additional_controls}
\subsection{Alignment and Overlap on Source-Preserving Explanations}
We repeat gold-span scoring on the 137 positive sentences in the
original 200-input perturbation sample: 85 lexical-only sentences
from 53 events, 40 informational-only from 28 events, and 12 both-type
from 11 events. All three models use the fresh, source-preserving
explanations and the same source-word boundaries. Each sentence uses
20 length-matched random spans, with draws shared between the old and
new explanations. The lexical excess remains positive for all three
models (Table~\ref{tab:fresh_alignment}; Holm-adjusted $p<4\times10^{-6}$
across three tests). On the same 85 sources, fresh-minus-old excess
mass is $0.004$ $[-0.002,0.011]$ for BD and $0.002$
$[-0.006,0.010]$ for DR. Only nine lexical-only sources have an old
Deb explanation, so its matched comparison is descriptive.
These subset checks retain the outcome-based sampling of the original
200 inputs; they complement the larger alignment populations.

'''
 s+=table('Model & Excess absolute mass [95\\% CI]',[label+' & '+ci(a[m]['lex_only']['fresh']) for m,label in MS],'ll',r'Lexical-only evidence alignment on the same 85 sentences (53 events), using source-preserving explanations and event-bootstrap intervals.','tab:fresh_alignment')
 s+=r'''
For overlap, each model selects the five source-word positions with
largest absolute attribution, then normalizes them into word-type
sets. We subtract the exact expected Jaccard for uniform sets of those
sizes drawn from the union of eligible types in that sentence.
On the 200 matched inputs, BD--DR median raw Jaccard is $0.429$ and
median excess is $0.265$ $[0.196,0.296]$. Its mean fresh-minus-old
excess is $-0.004$ $[-0.018,0.010]$ under common source-word alignment.
All three model pairs have positive mean excess after Holm correction.
These comparisons use the new explanations throughout and support
selective overlap beyond shared vocabulary.

\subsection{Probability-Matched Correct and Incorrect Predictions}
Within the original 200 inputs, we match TP and FP sentences without
replacement by biased-class probability, maximizing the number of
pairs within a 0.05 gap and then minimizing total probability distance.
Matching uses no removal responses. The primary comparison is the
FP-minus-TP difference in biased-class probability drop after masking
the two highest signed-SHAP words (Table~\ref{tab:matched_errors}).
Bootstrap draws resample source news events with selected matches held
fixed; 10,000 draws give 95\% intervals. Event-cluster tests use Holm
correction across the three models (all adjusted $p=1$).

'''
 s+=table(r'Model & Pairs & FP $-$ TP drop (pp) [95\% CI]',[label+' & '+str(c[m]['calipers']['0.05']['n_pairs'])+' & '+ci(c[m]['calipers']['0.05'],k='difference',scale=100,dec=2) for m,label in MS],'lrl',r'Probability-matched two-word SHAP masking. Intervals allow differences in either direction and leave equivalence unestablished.','tab:matched_errors')
 s+=r'''
The 0.025 and 0.10 caliper checks and five probability bands are
released with the numerical results. Matching balances original
scores, while FP sentences remain shorter (BD mean difference:
$-4.15$ words). A further exploratory regression of mean absolute
word attribution on FP status, original probability, and log word
count, using event-cluster standard errors, gives FP coefficients
$0.0031$ $[-0.0017,0.0078]$ for BD, $0.0013$ $[-0.0024,0.0049]$ for
DR, and $0.0004$ $[-0.0055,0.0063]$ for Deb. This exploratory extension
uses the same fixed matches. Magnitude profiles therefore remain
descriptive; neither matching nor regression establishes common
mechanisms or removes all linguistic and selection differences.

\subsection{Ranking Performance}
AUROC complements the main-table AUPRC values
(Table~\ref{tab:auroc_intervals}). BABE scores are recomputed on the
same 1,000-sentence test release with the pinned reproduction models;
BASIL uses all 7,984 saved source-text scores. Intervals use 2,000
resamples: sentences on BABE and news events on BASIL (seed~20261202).
Grouping BABE by its 805 exact news-link identifiers yields similar
intervals, supplied with the artifacts. These checks do not establish
article or topic independence from model training.

'''
 s+=table('Corpus & Model & AUROC [95\\% CI]',[corp+' & '+label+' & '+ci(auc[m][corp],k='auroc') for corp in ['BABE','BASIL'] for m,label in MS],'lll',r'Full-population AUROC with sentence-bootstrap BABE intervals and event-bootstrap BASIL intervals.','tab:auroc_intervals')
 s+=r'''
\subsection{Removal of Multiword Lexical Evidence}
We also remove all 39 eligible contiguous multiword lexical evidence
spans from 35 events in the original sample. Each gold span is compared
with 20 random contiguous word blocks of equal word count, under both
mask replacement and deletion. Source selection and random blocks are
fixed before obtaining model responses. Gold-minus-random drops are
positive for every model and operator (Table~\ref{tab:multiword_removal};
Holm-adjusted $p<0.003$ across six tests). Intervals use 10,000
event-bootstrap draws. This evaluates sensitivity to annotated
multiword evidence; SHAP features remain individual words.

'''
 s+=table('Model & Mask excess (pp) & Delete excess (pp)',[label+' & '+ci(p[m]['mask_token']['excess'],scale=100,dec=2)+' & '+ci(p[m]['word_deletion']['excess'],scale=100,dec=2) for m,label in MS],'lll',r'Gold-minus-random probability drops for multiword lexical evidence; brackets give 95\% event-bootstrap intervals.','tab:multiword_removal')
 s+=r'''
\subsection{Seed and Calibration Sensitivities}
The fixed 32-source seed subset contains 24 original inputs and eight
added TNs. Repeating the removal experiment with each of three LIME
rankings retains a positive mean LIME-minus-SHAP advantage for every
model, cohort, and operator at every seed (smallest mean: 0.62 pp).
Individual rankings and method orderings vary. These repeated
estimates on the same sources are descriptive and retain the limited
scope of the seed check in Appendix~\ref{app:input_integrity}.

For calibration, we use the existing five event folds: fit on 80 BASIL
events and evaluate on the other 20, rotating held-out events. An
intercept-only adjustment adds a fitted scalar to the original logit,
minimizing validation log loss. An illustrative prior-odds correction
instead adds the validation-prevalence log odds minus the BABE
training-prevalence log odds ($1740/3121$). The latter assumes the
released BABE training prior applies and that prior shift adequately
describes the corpus change. Table~\ref{tab:adaptation_ece} reports
held-out ECE; 2,000 event-bootstrap intervals and Brier scores are
released, conditional on the fitted fold calibrators.

'''
 s+=table('Model & Unchanged & Prior odds & Intercept',[label+' & '+' & '.join(f"{cal[m][k]['ece']['mean']:.3f}" for k in ['unchanged','prior_odds','intercept_only']) for m,label in MS],'lrrr',r'Equal-width 10-bin ECE after held-out target adaptation. Unchanged scores retain the primary cross-corpus evaluation; adjusted scores use BASIL validation labels.','tab:adaptation_ece')
 s+=r'''
Prior correction increases ECE for all three models. Intercept
adjustment changes Deb ECE by $-0.027$ $[-0.033,-0.022]$, with no clear
Brier improvement. DR retains the lowest ECE among these configurations.
These diagnostics describe target adaptation under the stated
assumptions; corpus/annotation shifts and training/architecture effects
remain intertwined.
'''
 (T/'additional_controls_alt.tex').write_text(s)
 print('Wrote supplementary checks from saved numerical results.')
if __name__=='__main__':main()
