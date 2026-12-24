"""Event-cluster summaries, curves and auditable fixed-k worked examples."""
from pathlib import Path
import json,csv,hashlib,collections,statistics,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/arr_m7_perturbation'
MODELS=['biasdetector','daroberta'];STRATS=['descending_signed','uniform_random','lowest_absolute'];FRACS=[.1,.2,.3]
def ci(v,events):
 v=np.asarray(v,float);u,inv=np.unique(events,return_inverse=True);G=len(u);assert G>=2
 sums=np.bincount(inv,weights=v);ns=np.bincount(inv);rng=np.random.default_rng(20261126);draw=rng.integers(G,size=(10000,G));boot=sums[draw].sum(1)/ns[draw].sum(1);lo,hi=np.quantile(boot,[.025,.975])
 return dict(mean=float(v.mean()),lo=float(lo),hi=float(hi),n=len(v),events=G)
def main():
 prot=json.loads((OUT/'protocol.json').read_text());inputs=json.loads((OUT/'prepared_inputs.json').read_text());ids=[r['canonical_id'] for r in inputs];ix={r['canonical_id']:r for r in inputs};results={};case_rows=[];curves=[]
 for m in MODELS:
  rows=list(csv.DictReader((OUT/f'predictions_{m}.csv').open()));assert len(rows)==7800
  cells=collections.defaultdict(list)
  for r in rows:cells[(r['canonical_id'],r['strategy'],float(r['fraction']))].append(r)
  values={};logits={};nonpos={}
  for cid in ids:
   for st in STRATS:
    for frac in [0]+FRACS:
     rs=cells[cid,st,frac];assert len(rs)==(10 if st=='uniform_random' and frac>0 else 1)
     values[cid,st,frac]=statistics.mean(float(r['probability_drop']) for r in rs);logits[cid,st,frac]=statistics.mean(float(r['logit_drop']) for r in rs)
     if st=='descending_signed' and frac>0:nonpos[cid,frac]=int(rs[0]['nonpositive_selected'])
  result={}
  for outcome in ['all','TP','FP','FN','TN']:
   selected=[c for c in ids if outcome=='all' or ix[c]['outcome']==outcome];events=[ix[c]['event_id'] for c in selected];block={'n':len(selected),'events':len(set(events)),'strategies':{}}
   for st in STRATS:
    aopc=np.array([statistics.mean(values[c,st,f] for f in FRACS) for c in selected]);lg=np.array([statistics.mean(logits[c,st,f] for f in FRACS) for c in selected]);stat=ci(aopc,events) if outcome!='TN' else {'mean':float(aopc.mean()),'n':len(aopc),'events':len(set(events))}
    block['strategies'][st]=stat
    for c,v,l in zip(selected,aopc,lg):
     if outcome=='all':case_rows.append(dict(model=m,canonical_id=c,event_id=ix[c]['event_id'],outcome=ix[c]['outcome'],strategy=st,aopc=v,logit_aopc=l))
    for frac in [0]+FRACS:
     v=[values[c,st,frac] for c in selected];estimate=ci(v,events) if outcome!='TN' else {'mean':statistics.mean(v),'n':len(v),'events':len(set(events))}
     curves.append(dict(model=m,outcome=outcome,strategy=st,fraction=frac,**estimate))
   diff=[statistics.mean(values[c,'descending_signed',f]-values[c,'uniform_random',f] for f in FRACS) for c in selected]
   block['top_minus_random']=ci(diff,events) if outcome!='TN' else {'mean':statistics.mean(diff),'n':len(diff)}
   logdiff=[statistics.mean(logits[c,'descending_signed',f]-logits[c,'uniform_random',f] for f in FRACS) for c in selected]
   block['logit_top_minus_random']=ci(logdiff,events) if outcome!='TN' else {'mean':statistics.mean(logdiff),'n':len(logdiff)}
   result[outcome]=block
  result['nonpositive_selection_cases']={str(f):sum(nonpos[c,f]>0 for c in ids) for f in FRACS}
  result['mean_mask_budget']={str(f):statistics.mean(int(cells[c,'descending_signed',f][0]['budget']) for c in ids) for f in FRACS}
  results[m]=result
 (OUT/'analysis_results.json').write_text(json.dumps(results,indent=2)+'\n')
 for name,rs in [('case_aopc.csv',case_rows),('curve_points.csv',curves)]:
  with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
 # Pick illustrative cases using only historical fixed-two-word responses.
 old=list(csv.DictReader((ROOT/'outputs/arr_m2b/faithfulness_results.csv').open()));old=[r for r in old if r['budget']=='2' and r['condition'] in ['A_pos','B_neg']]
 lookup={(r['canonical_id'],r['model'],r['condition']):r for r in old}
 spans=collections.defaultdict(list)
 for r in csv.DictReader((ROOT/'outputs/arr_m1/basil_spans/gold_spans.csv').open()):
  cid=f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
  if cid in ix:
   start,end=int(r['start']),int(r['end']);assert ix[cid]['text'][start:end]==r['span_txt'];spans[cid].append(r)
 examples=[]
 for outcome in ['TP','FP','FN','TN']:
  st='B_neg' if outcome=='TN' else 'A_pos';pool=[c for c in ids if ix[c]['outcome']==outcome]
  med={m:statistics.median(float(lookup[c,m,st]['delta_prob']) for c in pool) for m in MODELS}
  eligible=[c for c in pool if len(ix[c]['text'].split())<=45 and (outcome not in ['TP','FN'] or spans[c])]
  chosen=min(eligible,key=lambda c:(sum(abs(float(lookup[c,m,st]['delta_prob'])-med[m]) for m in MODELS),c))
  example=dict(canonical_id=chosen,outcome=outcome,gold=ix[chosen]['gold'],text=ix[chosen]['text'],condition=st,gold_spans=[dict(text=r['span_txt'],start=int(r['start']),end=int(r['end']),type=r['bias']) for r in spans[chosen]],models={m:lookup[chosen,m,st] for m in MODELS})
  examples.append(example)
 (OUT/'worked_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
 plt.rcParams.update({'font.family':'serif','font.size':9,'pdf.fonttype':42})
 fig,axes=plt.subplots(1,2,figsize=(6.3,2.35),sharey=True)
 for ax,m,title in zip(axes,MODELS,['(a) bias-detector','(b) DA-RoBERTa']):
  for st,color,label in [('descending_signed','#246f9c','Descending signed SHAP'),('uniform_random','#c46626','Random'),('lowest_absolute','#52824e','Lowest absolute SHAP')]:
   v=[next(r for r in curves if r['model']==m and r['outcome']=='all' and r['strategy']==st and r['fraction']==f) for f in [0]+FRACS];xs=[0,10,20,30];ys=[100*r['mean'] for r in v]
   ax.plot(xs,ys,'o-',color=color,lw=1.4,ms=3,label=label);ax.fill_between(xs,[100*r['lo'] for r in v],[100*r['hi'] for r in v],color=color,alpha=.13)
  ax.axhline(0,color='.6',lw=.7);ax.set_title(title);ax.set_xlabel('Words masked (%)');ax.set_xticks([0,10,20,30]);ax.spines[['top','right']].set_visible(False)
 axes[0].set_ylabel('Mean probability drop (pp)');axes[1].legend(fontsize=7,loc='upper left')
 fig.tight_layout(pad=.55)
 for ext in ['pdf','png']:fig.savefig(ROOT/f'overleaf_latex/percentage_masking_alt.{ext}',dpi=230)
 print(json.dumps({m:{'pooled':results[m]['all'],'nonpositive':results[m]['nonpositive_selection_cases']} for m in MODELS},indent=2))
 print('Examples:',[(r['outcome'],r['canonical_id'],r['text']) for r in examples])
if __name__=='__main__':main()
