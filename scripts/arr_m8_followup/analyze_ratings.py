"""Import actual independent human exports; uncertainty is a category, never filled."""
from pathlib import Path
import argparse,json,hashlib,collections,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/arr_m8_followup';OLD=ROOT/'outputs/arr_m6_reporting_voice_full'
sys.path.insert(0,str(Path(__file__).parent));from packet_lib import BASE_FIELDS,PAIR_FIELDS

def kappa_from_counts(c,weighted=False):
 c=np.asarray(c,float);n=c.sum(axis=(-2,-1));safe=np.where(n>0,n,1);p=c/safe[...,None,None];a=p.sum(-1);b=p.sum(-2);K=c.shape[-1]
 if weighted:
  W=((np.arange(K)[:,None]-np.arange(K)[None,:])/(K-1))**2;obs=(p*W).sum((-2,-1));exp=(a[..., :,None]*b[...,None,:]*W).sum((-2,-1));den=exp;num=exp-obs
 else:obs=np.trace(p,axis1=-2,axis2=-1);exp=(a*b).sum(-1);den=1-exp;num=obs-exp
 return np.divide(num,den,out=np.full_like(np.asarray(den),np.nan,dtype=float),where=(den>1e-12)&(n>0))
def agreement(pairs,labels,weighted=False,seed=20261201):
 index={x:i for i,x in enumerate(labels)};kept=[x for x in pairs if x[0] in index and x[1] in index];events=sorted({x[2] for x in kept});K=len(labels);cts=np.zeros((len(events),K,K));ei={e:i for i,e in enumerate(events)}
 for a,b,e in kept:cts[ei[e],index[a],index[b]]+=1
 c=cts.sum(0);n=int(c.sum());result=dict(n=n,events=len(events),labels=labels,confusion=c.astype(int).tolist(),raw_agreement=float(np.trace(c)/n) if n else None,kappa=None)
 if not n:return result
 k=float(kappa_from_counts(c,weighted));result['kappa']=k if np.isfinite(k) else None
 if len(events)>=2:
  rng=np.random.default_rng(seed);draw=rng.integers(len(events),size=(10000,len(events)));boot=cts[draw].sum(1);ks=kappa_from_counts(boot,weighted);finite=ks[np.isfinite(ks)];tot=boot.sum((1,2));raw=np.trace(boot,axis1=1,axis2=2)/tot
  result.update(raw_ci95=np.quantile(raw,[.025,.975]).tolist(),kappa_ci95=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None,undefined_kappa_bootstraps=int((~np.isfinite(ks)).sum()),bootstrap_draws=10000)
 return result

def main():
 global BASE
 ap=argparse.ArgumentParser();ap.add_argument('responses',nargs=2,type=Path);ap.add_argument('--baselines',type=Path,help='paired_baselines.json from first independent review, required for regeneration eligibility');ap.add_argument('--round-root',type=Path);ap.add_argument('--adjudicated-baselines',type=Path,help='Final human-adjudicated originals, rather than duplicate independent baseline labels');args=ap.parse_args()
 if args.round_root:BASE=args.round_root.resolve()
 exports=[json.loads(p.read_text()) for p in args.responses];packet=exports[0]['packet_id'];assert packet in ['INDEPENDENT_V1','REGEN_V1','REGEN_ADJUDICATED_V1'] and all(e['packet_id']==packet for e in exports)
 keypath=BASE/'PRIVATE_COORDINATOR_ONLY'/('independent_key.json' if packet=='INDEPENDENT_V1' else 'regeneration_key.json');key=json.loads(keypath.read_text());mapping={(r['rater'],r['review_id']):r for r in key};raters={e['rater_id'] for e in exports};assert raters=={'R1','R2'}
 by={};exposure={};signature=hashlib.sha256(''.join(sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in args.responses)).encode()).hexdigest()[:16];dest=BASE/'human_imports'/signature;assert not dest.exists(),'Import already frozen'
 for e,p in zip(exports,args.responses):
  assert e['schema']=='reporting_voice_independent_human_v1' and e['annotation_source']=='human'
  meta=e['metadata'];assert meta.get('consent_to_research_use') is True,'Research consent not recorded';assert meta.get('role') and meta.get('prior_exposure'),'Missing rater metadata'
  if packet=='INDEPENDENT_V1':assert e['baseline_locked'] is True,'Original judgments not locked before pair stage'
  rid=e['rater_id'];exposure[rid]=meta;rows=e['rows'];expected={pub for rater,pub in mapping if rater==rid};assert len(rows)==len(expected) and {r['review_id'] for r in rows}==expected,'Missing, duplicate or unexpected IDs'
  for row in rows:
   m=mapping[rid,row['review_id']];assert row['kind']==m['kind'];fields=BASE_FIELDS if row['kind']=='baseline' else PAIR_FIELDS
   for f,values in fields.items():assert row.get(f) in values,(row['review_id'],f,'Incomplete/invalid')
   if row['kind']=='baseline' and row['reporter_bias']=='yes':assert str(row.get('evidence_text','')).strip(),'Yes requires supporting words/framing'
   by[rid,m['kind'],m['item_id'],m.get('condition','')]=row
 dest.mkdir(parents=True);(dest/'raw').mkdir()
 for e,p in zip(exports,args.responses):(dest/'raw'/(e['rater_id']+'.json')).write_bytes(p.read_bytes())
 analyses={};kinds={'baseline':BASE_FIELDS,'pair':PAIR_FIELDS}
 for kind,fields in kinds.items():
  units=[r for r in key if r['rater']=='R1' and r['kind']==kind]
  if not units:continue
  analyses[kind]={}
  for field,labels in fields.items():
   pairs=[(by['R1',kind,m['item_id'],m.get('condition','')][field],by['R2',kind,m['item_id'],m.get('condition','')][field],m['event_id']) for m in units]
   analyses[kind][field]=agreement(pairs,labels)
   if field=='framing':analyses[kind]['framing_confident_quadratic_weighted']=agreement(pairs,['less','similar','more'],weighted=True)
   if kind=='baseline' and field=='reporter_bias':analyses[kind]['presence_confident_binary']=agreement(pairs,['yes','no'])
 (dest/'agreement.json').write_text(json.dumps(dict(packet_id=packet,independent_rater_metadata=exposure,prior_exposure_disclosed=any(v['prior_exposure']!='none' for v in exposure.values()),interpretation='Agreement of separately collected human judgments; prior exposure can limit naivety. Weighted framing excludes uncertain only for that sensitivity; raw category agreement retains it.',results=analyses),indent=2)+'\n')
 sources={r['item_id']:r for r in json.loads((OLD/'private_source_index.json').read_text())};candidates={r['item_id']:r for r in json.loads(((OLD/'stage2_rewrites/candidates_frozen.json') if packet=='INDEPENDENT_V1' else (BASE/'regeneration/candidates_frozen.json')).read_text())}
 if packet=='INDEPENDENT_V1':
  baseline={i:{rid:by[rid,'baseline',i,''] for rid in ['R1','R2']} for i in sources};(dest/'paired_baselines.json').write_text(json.dumps(baseline,indent=2)+'\n')
 elif args.adjudicated_baselines:
  baseline=json.loads(args.adjudicated_baselines.read_text())
 else:
  assert args.baselines,'Provide paired independent baseline judgments for regeneration eligibility';baseline=json.loads(args.baselines.read_text())
 baseline_is_adjudicated=packet.startswith('REGEN_') and bool(args.adjudicated_baselines)
 if baseline_is_adjudicated:
  agreement_file=dest/'agreement.json';meta=json.loads(agreement_file.read_text());meta['baseline_reference']='Previously human-adjudicated original judgments; independent agreement in this round concerns the78 variant pairs only.';meta['baseline_reference_sha256']=hashlib.sha256(args.adjudicated_baselines.read_bytes()).hexdigest();agreement_file.write_text(json.dumps(meta,indent=2)+'\n')
 eligibility=[];disagreements=[];adjkey=[]
 for m in [r for r in key if r['rater']=='R1']:
  kind=m['kind'];cond=m.get('condition','');a=by['R1',kind,m['item_id'],cond];b=by['R2',kind,m['item_id'],cond];fields=kinds[kind]
  if any(a[f]!=b[f] for f in fields):
   adj_id='A'+hashlib.sha256((packet+m['item_id']+cond).encode()).hexdigest()[:14]
   entry=dict(adjudication_id=adj_id,kind=kind,original=sources[m['item_id']]['sentence'],rater_1={f:a[f] for f in fields},rater_2={f:b[f] for f in fields},rater_1_notes=a.get('notes',''),rater_2_notes=b.get('notes',''),final_judgment={f:None for f in fields},adjudication_reason=None)
   if kind=='pair':entry['edited']=candidates[m['item_id']]['variants'][cond]['text']
   disagreements.append(entry);adjkey.append(dict(adjudication_id=adj_id,item_id=m['item_id'],condition=cond,kind=kind))
 mechanics={}
 if packet.startswith('REGEN_'):mechanics=json.loads((BASE/'regeneration/mechanical_checks.json').read_text())
 for item,c in candidates.items():
  reasons=[]
  if packet.startswith('REGEN_') and not mechanics[item]['passes']:
   eligibility.append(dict(item_id=item,event_id=c['event_id'],strict_independent_consensus_pass=False,reasons=mechanics[item]['reasons']));continue
  for rid in ['R1','R2']:
   if (baseline[item]['reporter_bias'] if baseline_is_adjudicated else baseline[item][rid]['reporter_bias'])!='yes':reasons.append(('adjudicated_original' if baseline_is_adjudicated else rid)+':baseline_not_yes')
   for cond in ['neutralized','bias_preserving','control']:
    row=by[rid,'pair',item,cond];expected=dict(facts='preserved',fluency='yes',baseline_concern='no',reporter_bias='no' if cond=='neutralized' else 'yes',framing='less' if cond=='neutralized' else 'similar')
    if c['protected_quotations']:expected['quotations']='unchanged'
    elif row['quotations'] not in ['unchanged','no_quotes']:reasons.append(rid+':quotation_status')
    for f,v in expected.items():
     if row[f]!=v:reasons.append(rid+':'+cond+':'+f+'='+row[f])
  if packet.startswith('REGEN_') and not mechanics[item]['passes']:reasons.append('mechanical_or_not_rewritable_failure')
  eligibility.append(dict(item_id=item,event_id=c['event_id'],strict_independent_consensus_pass=not reasons,reasons=reasons))
 (dest/'normalized_judgments.json').write_text(json.dumps([dict(rater=k[0],kind=k[1],item_id=k[2],condition=k[3],judgment=v) for k,v in by.items()],indent=2)+'\n');(dest/'baseline_reference.json').write_text(json.dumps(baseline,indent=2)+'\n')
 (dest/'strict_consensus_eligibility.json').write_text(json.dumps(eligibility,indent=2)+'\n');(dest/'ADJUDICATE_AFTER_INDEPENDENT_REVIEW.json').write_text(json.dumps(dict(schema='reporting_voice_adjudication_v1',packet_id=packet,adjudicator_code=None,completed_at=None,target_model_outputs_consulted=None,rows=disagreements),indent=2)+'\n');(dest/'adjudication_key_PRIVATE.json').write_text(json.dumps(adjkey,indent=2)+'\n')
 print('Frozen independent imports:',dest,'; strict consensus triples',sum(r['strict_independent_consensus_pass'] for r in eligibility),'/',len(eligibility),'; adjudication items',len(disagreements))
 print('No target-model inference or eligibility changes to the historical55 were made.')
if __name__=='__main__':main()
