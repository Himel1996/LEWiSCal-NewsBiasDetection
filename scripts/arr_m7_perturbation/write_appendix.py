"""Generate measured appendix tables, never infer or invent missing labels."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/arr_m7_perturbation';r=json.loads((OUT/'analysis_results.json').read_text());examples=json.loads((OUT/'worked_examples.json').read_text())
def esc(s):
 s=s.replace('’', "'").replace('‘', "'").replace('“', '``').replace('”', "''").replace('—','---').replace('–','--')
 return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in s)
text=r'''\section{Percentage Masking and Worked Outcome Examples}
\label{app:percentage_masking}
\paragraph{Design.}
This sensitivity extension uses the same 200 paired BASIL sentences as
the fixed-word-budget experiment: 85 TP, 60 FP, 52 FN, and 3 TN,
covering 78 events. The checkpoints, original SHAP values, source-word
alignment, and $0.5$ outcome threshold are unchanged. For a sentence
with $N$ whitespace-delimited words, we mask $k=\lceil fN\rceil$ words
at $f\in\{0.1,0.2,0.3\}$, with the original sentence at $f=0$.
All strategies use the same word budget. Selected word spans are
replaced by the model's mask token using their original character
offsets. The target is the biased-class probability for every outcome.

We compare descending signed word SHAP, uniform random selection, and
lowest absolute SHAP. Rankings use the original attribution values,
with source-word order breaking ties. The descending strategy proceeds
through zero or negative values when the requested budget exceeds the
number of positive-attribution words. This occurs on 4/17/44 BD cases
and 2/4/15 DR cases at the 10/20/30\% budgets, respectively. Thus the
curve describes descending signed SHAP, with its exact selected values
retained for inspection. Rankings remain fixed throughout masking.

Random controls average ten repetitions per sentence, using nested
word permutations derived from stable sentence/repetition seeds. Random
positions are shared across models and budgets. All 200 cases pass
alignment and input-length checks. Original probabilities and historical
two-word masking responses reproduce within $4\times10^{-6}$.
Weights and original SHAP values are unchanged.

\paragraph{Curve summary and uncertainty.}
We summarize the curve by the average probability drop over its three
nonzero budgets (AOPC):
\[
\mathrm{AOPC}_i
=\frac{1}{3}\sum_{f\in\{0.1,0.2,0.3\}}
\left[p(x_i)-p(x_{i,f})\right].
\]
We subtract random AOPC from descending-SHAP AOPC within sentences,
averaging random repetitions first. Model-specific 95\% intervals use
10,000 shared event-bootstrap draws (seed~20261126), including all
sentences in sampled events with multiplicity. Sentences have equal
weight; budgets and repetitions are repeated measurements. This
exploratory extension reuses the original sample.

\begin{figure*}[p]
\centering
\includegraphics[width=\textwidth]{percentage_masking_alt.pdf}
\caption{Progressive word masking on the same 200 paired BASIL
sentences (78 events). Lines show mean drops in biased-class
probability; shading gives model-specific 95\% event-bootstrap
intervals. Random masking averages ten nested draws per sentence.
The target class and word budgets are identical across strategies.}
\label{fig:percentage_masking_alt}
\end{figure*}

\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
Model & SHAP & Random & Low-$|$SHAP$|$ \\
\midrule
'''
for m,label in [('biasdetector','BD'),('daroberta','DR')]:
 vals=[100*r[m]['all']['strategies'][st]['mean'] for st in ['descending_signed','uniform_random','lowest_absolute']];text+=f"{label} & {vals[0]:.2f} & {vals[1]:.2f} & {vals[2]:.2f} \\\\\n"
text+=r'''\bottomrule
\end{tabular}
\caption{Mean AOPC in probability percentage points (pp), over the
10/20/30\% budgets. SHAP means descending signed SHAP.}
\label{tab:percentage_aopc}
\end{table}

\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrl@{}}
\toprule
Model & Group & $n$ & Events & Excess AOPC [95\% CI] \\
\midrule
'''
for m,label in [('biasdetector','BD'),('daroberta','DR')]:
 for group in ['all','TP','FP','FN','TN']:
  x=r[m][group]['top_minus_random'];n=r[m][group]['n'];g=r[m][group]['events'];interval=f"$[{100*x['lo']:.2f},{100*x['hi']:.2f}]$" if group!='TN' else '(descriptive)'
  text+=f"{label} & {group} & {n} & {g} & ${100*x['mean']:.2f}$ {interval} \\\\\n"
text+=r'''\bottomrule
\end{tabular}
\caption{Descending-SHAP minus random AOPC in pp, with paired
event-bootstrap intervals. TN has only three sentences.}
\label{tab:percentage_outcomes}
\end{table}

The descending-SHAP advantage persists across the percentage budgets
(Figure~\ref{fig:percentage_masking_alt}). Outcome-specific effects
remain large on TP and FP sentences, while FN probability changes are
smaller (Table~\ref{tab:percentage_outcomes}). Logit-margin AOPC
contrasts also favor descending SHAP over random masking: pooled
BD $2.66$ $[2.44,2.88]$ and DR $1.74$ $[1.59,1.89]$.
The probability and logit responses concern the stated interventions;
the selected population and low original FN scores constrain
comparisons between outcome groups. Mask tokens can produce inputs
unlike ordinary news text, especially at larger budgets. The three TNs
support illustration only. These checks complement the readable-text
rewrite experiment in Appendix~\ref{app:rewrites}.

\paragraph{Worked examples and selection.}
\label{app:worked_masking_examples}
Table~\ref{tab:worked_masking_alt} links labels, annotated evidence,
signed SHAP, and measured masking responses. Selection uses historical
two-word results, independently of the percentage curves. Within each
outcome, eligible sentences have at most 45 words; positives require
valid BASIL spans. We minimize summed absolute distance from the two
models' outcome-specific median masking responses, breaking ties by
sentence identifier. TP/FP/FN mask the highest signed-SHAP words;
TN masks the most negative. Both models use the same original sentence.

The FN illustrates positive attribution to annotated ``wolfing'' despite
a below-threshold prediction. The FP illustrates sensitivity to quoted
wording under a negative corpus label. The TN has small, mixed masking
responses. These examples connect evidence alignment with prediction
outcomes; claims about spurious associations or structural blind spots
require repeated supporting evidence.

\begin{table*}[p]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabularx}{\textwidth}{@{}p{0.6cm}X>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{3.4cm}@{}}
\toprule
Cell & Sentence and BASIL expert evidence & BD: words (SHAP)\newline $p_o\to p_m$ & DR: words (SHAP)\newline $p_o\to p_m$ \\
\midrule
'''
for e in examples:
 sentence=esc(e['text']);spans=e['gold_spans'];gold= '; '.join(esc(s['text']) for s in spans) if spans else 'No annotated bias span (gold-negative).'
 cells=[]
 for m in ['biasdetector','daroberta']:
  x=e['models'][m];ws=x['selected_words'].split('|');vs=x['selected_shap'].split('|')
  wordtext='; '.join(esc(w)+f" (${float(v):+.3f}$)" for w,v in zip(ws,vs))
  cells.append(wordtext+f"\\newline ${float(x['orig_prob']):.3f}\\to{float(x['pert_prob']):.3f}$")
 text+=e['outcome']+' & '+sentence+'\\newline '+r'\textit{Expert evidence:} '+gold+' & '+cells[0]+' & '+cells[1]+r' \\'+'\n'+r'\addlinespace'+'\n'
text+=r'''\bottomrule
\end{tabularx}
\caption{Selected measured examples from the paired BASIL sample,
using the historical two-word masks. $p_o$ and $p_m$ are original and
masked biased-class probabilities. Outcomes use BASIL's
quoted-span-inclusive labels at $t{=}0.5$. Evidence spans are BASIL
expert annotations, distinct from the independent volunteer annotation study and
the narrower reporting-voice rewrite judgments. Signed SHAP scores
support or oppose the biased class; they do not guarantee a particular
masking response in every sentence.}
\label{tab:worked_masking_alt}
\end{table*}
'''
(ROOT/'overleaf_latex/percentage_masking_study_alt.tex').write_text(text)
print('Generated appendix and data-linked tables.')
