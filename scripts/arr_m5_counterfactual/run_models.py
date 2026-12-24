"""Run frozen controlled edits. Human-unvalidated outputs stay explicitly provisional."""
from pathlib import Path
import os
os.environ['HF_HUB_DISABLE_XET']='1'
import csv,json,hashlib,time,gc,sys
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/arr_m5_counterfactual'
REVISIONS={'biasdetector':('himel7/bias-detector','ff09404d60f2f6f23fbc09a0c489e64062deb18c'),'daroberta':('mediabiasgroup/DA-RoBERTa-BABE-FT','a1e1b9e2ac97f87387fb0b78e5a1914b5e25532f'),'deberta':(str(ROOT/'deberta-base-babe-ft'),None)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return (r['triplet_uuid'],int(r['outlet_idx']),int(r['sentence_idx']))
def predict(texts,tok,model,device,idx):
 out=[]
 for i in range(0,len(texts),12):
  enc=tok(texts[i:i+12],padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
  with torch.inference_mode():logits=model(**enc).logits.float()
  probs=logits.softmax(-1)[:,idx].cpu().tolist();margins=(logits[:,idx]-logits[:,1-idx]).cpu().tolist()
  out.extend(zip(probs,margins))
 return out

def main():
 torch.manual_seed(20261120);torch.set_num_threads(4)
 candidates=OUT/'candidates_frozen_v2.json'
 if not candidates.exists():candidates=OUT/'candidates_frozen.json'
 rows=json.loads(candidates.read_text())
 assert not (OUT/'predictions.csv').exists(),'Refuse overwrite prior predictions'
 device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
 audit=dict(torch=torch.__version__,device=str(device),candidate_file=candidates.name,candidate_sha256=sha(candidates),models={})
 allrows=[]
 for name,(src,rev) in REVISIONS.items():
  print('Loading',name,src,rev,flush=True)
  kw=dict(revision=rev) if rev else dict(local_files_only=True)
  tok=AutoTokenizer.from_pretrained(src,**kw)
  model=AutoModelForSequenceClassification.from_pretrained(src,**kw).eval().to(device)
  mapping={int(k):str(v) for k,v in model.config.id2label.items()}
  matches=[i for i,l in mapping.items() if 'bias' in l.lower() and not any(n in l.lower() for n in ['no','non','not','unbias','neutral'])]
  idx=matches[0] if len(matches)==1 else 1
  original=predict([r['original'] for r in rows],tok,model,device,idx)
  frozen={key(r):float(r['prob_biased']) for r in csv.DictReader((ROOT/f'arr-review-artifacts/caches/basil_predictions/predictions_{name}.csv').open())}
  ds=[abs(p-frozen[key(r)]) for r,(p,l) in zip(rows,original)]
  flips=sum((p>=.5)!=(frozen[key(r)]>=.5) for r,(p,l) in zip(rows,original))
  info=dict(source=src,revision=rev,id2label=mapping,biased_class_index=idx,max_original_probability_difference=max(ds),mean_original_probability_difference=sum(ds)/len(ds),original_label_flips=flips,n_originals=60,max_untruncated_tokens=max(len(tok.encode(r['original'])) for r in rows))
  audit['models'][name]=info
  (OUT/'inference_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
  print('Original parity',name,'max difference',max(ds),'flips',flips,flush=True)
  if max(ds)>1e-3 or flips:raise RuntimeError('Original prediction parity gate failed; edits not interpreted')
  entries=[(r,c,r['variants'][c]['text']) for r in rows for c in ['neutralized','bias_preserving','control']]
  edited=predict([x[2] for x in entries],tok,model,device,idx)
  op={r['item_id']:(p,l) for r,(p,l) in zip(rows,original)}
  for r,(p,l) in zip(rows,original):allrows.append(dict(item_id=r['item_id'],event_id=r['triplet_uuid'],model=name,condition='original',prob_biased=p,logit_margin=l,pred=int(p>=.5),original_probability=p,delta_probability=0.,delta_logit=0.,drop_probability=0.,changed_word_extent=0,pilot=r['pilot'],human_validated=False))
  for (r,c,text),(p,l) in zip(entries,edited):
   p0,l0=op[r['item_id']]
   allrows.append(dict(item_id=r['item_id'],event_id=r['triplet_uuid'],model=name,condition=c,prob_biased=p,logit_margin=l,pred=int(p>=.5),original_probability=p0,delta_probability=p-p0,delta_logit=l-l0,drop_probability=p0-p,changed_word_extent=r['variants'][c]['changed_word_extent'],pilot=r['pilot'],human_validated=False))
  print('Completed',name,'240 predictions',flush=True)
  del model,tok;gc.collect()
  if device.type=='mps':torch.mps.empty_cache()
 with (OUT/'predictions.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 audit['prediction_rows']=len(allrows);audit['predictions_sha256']=sha(OUT/'predictions.csv');audit['status']='COMPUTATIONAL RUN COMPLETE; HUMAN VALIDATION PENDING'
 (OUT/'inference_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(audit['status'],len(allrows),'rows',flush=True)
if __name__=='__main__':main()
