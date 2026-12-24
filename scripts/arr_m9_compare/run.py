"""Frozen matched SHAP/LIME/occlusion run, source integrity, masks and deletion.

Resumable per-source explanation records; no manuscript edits or old-cache writes.
"""
from pathlib import Path
import os,sys,json,csv,hashlib,time,random,math,gc,argparse,re
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_DISABLE_XET']='1'
import numpy as np
import torch,shap
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from transformers.utils.hub import cached_file
from lime.lime_text import LimeTextExplainer,IndexedString

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/arr_m9_compare'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts/arr_m2'))
from scripts.arr_m5_counterfactual.run_models import REVISIONS
from scripts.arr_m8_followup.source_preserving_masker import SourcePreservingText
from offset_alignment import align_record,source_word_spans


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def seed_for(cid,seed):return int(hashlib.sha256(f'{cid}|{seed}'.encode()).hexdigest()[:8],16)


def edit(text,words,indices,kind,token):
    result=text
    for j in sorted(indices,reverse=True):
        w=words[j];assert text[w.start:w.end]==w.surface
        result=result[:w.start]+(token if kind=='mask_token' else '')+result[w.end:]
    return result


class Predictor:
    def __init__(self,tok,model,device):
        self.tok,self.model,self.device=tok,model,device
        self.cache={};self.requested=0;self.evaluated=0;self.max_tokens=0
    def __call__(self,texts):
        if isinstance(texts,str):texts=[texts]
        texts=[str(t) for t in texts];self.requested+=len(texts)
        missing=list(dict.fromkeys(t for t in texts if t not in self.cache))
        for j in range(0,len(missing),64):
            chunk=missing[j:j+64]
            enc=self.tok(chunk,padding=True,truncation=False,return_tensors='pt')
            length=int(enc['input_ids'].shape[1]);self.max_tokens=max(self.max_tokens,length)
            assert length<=256,('Token limit exceeded',length)
            enc=enc.to(self.device)
            with torch.inference_mode():values=self.model(**enc).logits.float().softmax(-1).cpu().numpy()
            for text,value in zip(chunk,values):self.cache[text]=value.astype(float)
            self.evaluated+=len(chunk)
            # Release unused dynamic-shape allocations; inference inputs/settings are unchanged.
            del enc,values
            if self.device.type=='mps':torch.mps.empty_cache()
        return np.array([self.cache[t] for t in texts])


def load_records(path):
    records={}
    if path.exists():
        good=[];lines=path.read_text().splitlines()
        for j,line in enumerate(lines):
            try:row=json.loads(line)
            except json.JSONDecodeError:
                assert j==len(lines)-1
                path.with_suffix('.partial_tail.txt').write_text(line)
                path.write_text('\n'.join(good)+'\n');break
            assert row['canonical_id'] not in records
            records[row['canonical_id']]=row;good.append(line)
    return records


def explain(row,fn,tok,shap_explainer,standard_masker,seed):
    text=row['text'];cid=row['canonical_id'];words=source_word_spans(text);N=len(words)
    p0=float(fn([text])[0,1]);np.random.seed(seed_for(cid,seed))
    before=fn.evaluated;start=time.time()
    exp=shap_explainer([text],max_evals=500,batch_size=64,silent=True)
    tokens=[str(t) for t in exp.data[0]];vals=np.asarray(exp.values[0])[:,1]
    al=align_record(text,tokens,vals)
    assert al.alignment_ok and len(al.words)==N,(cid,'SHAP source alignment')
    residual=float(exp.base_values[0][1]+vals.sum()-p0);assert abs(residual)<.001
    shap_scores=[float(w.shap) for w in al.words]
    shap_info=dict(evaluations=fn.evaluated-before,seconds=time.time()-start,
                   base_probability=float(exp.base_values[0][1]),additivity_residual=residual)
    indexed=IndexedString(text,split_expression=r'\s+',bow=False,mask_string=tok.mask_token)
    assert indexed.num_words()==N and indexed.raw_string()==text
    for j,w in enumerate(words):
        assert indexed.word(j)==w.surface
        assert indexed.inverse_removing([j])==edit(text,words,[j],'mask_token',tok.mask_token)
    lime=LimeTextExplainer(bow=False,mask_string=tok.mask_token,split_expression=r'\s+',
                            random_state=seed_for(cid,seed),feature_selection='none',kernel_width=25)
    before=fn.evaluated;start=time.time()
    lexp=lime.explain_instance(text,fn,labels=(1,),num_features=N,num_samples=500)
    lime_scores=[0.]*N
    for j,v in lexp.local_exp[1]:lime_scores[int(j)]=float(v)
    lime_info=dict(evaluations=fn.evaluated-before,seconds=time.time()-start,
                   weighted_r2=float(lexp.score),local_prediction=float(np.asarray(lexp.local_pred).ravel()[0]),
                   intercept=float(lexp.intercept[1]))
    standard_text=str(standard_masker(np.ones(standard_masker.shape(text)[1],dtype=bool),text)[0][0])
    standard_probability=float(fn([standard_text])[0,1])
    return dict(seed=seed,shap_scores=shap_scores,lime_scores=lime_scores,shap_info=shap_info,
                lime_info=lime_info,tokens=tokens,shap_pos=vals.tolist(),
                standard_full_text_equal=standard_text==text,
                standard_full_probability_difference=standard_probability-p0)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--models',nargs='+',choices=list(REVISIONS),default=list(REVISIONS));args=ap.parse_args()
    prot=json.loads((OUT/'protocol.json').read_text());all_inputs=json.loads((OUT/'inputs_frozen.json').read_text())
    assert sha(OUT/'inputs_frozen.json')==prot['inputs_sha256']
    assert all(sha(ROOT/f)==value for f,value in prot['protected_sha256'].items()),'Protected source changed'
    inputs=[all_inputs[0],next(r for r in all_inputs if r['cohort']=='new_shared_TN100')] if args.smoke else all_inputs
    base=OUT/'smoke' if args.smoke else OUT/'full';base.mkdir(exist_ok=True)
    torch.manual_seed(20261202);torch.set_num_threads(4)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Starting',len(inputs),'sources;',args.models,'on',device,flush=True)
    for name in args.models:
        dest=base/name;dest.mkdir(exist_ok=True)
        if (dest/'completion_audit.json').exists():
            print(name,'already complete;preserved',flush=True);continue
        source,revision=REVISIONS[name];kwargs=dict(local_files_only=True)
        if revision:kwargs['revision']=revision
        tok=AutoTokenizer.from_pretrained(source,use_fast=True,**kwargs)
        model=AutoModelForSequenceClassification.from_pretrained(source,**kwargs).eval().to(device)
        fn=Predictor(tok,model,device);originals=fn([r['text'] for r in inputs])
        cache={(r['triplet_uuid'],int(r['outlet_idx']),int(r['sentence_idx'])):float(r['prob_biased'])
               for r in csv.DictReader((ROOT/f'arr-review-artifacts/caches/basil_predictions/predictions_{name}.csv').open())}
        parity=[];outcomes={}
        for row,p in zip(inputs,originals):
            ev,outlet,sent=row['canonical_id'][6:].split('|');old=cache[ev,int(outlet),int(sent)]
            parity.append(abs(float(p[1])-old));assert (p[1]>=.5)==(old>=.5)
            if row['cohort']=='new_shared_TN100':assert row['gold']==0 and p[1]<.5
            outcomes[row['canonical_id']]=('TP' if row['gold'] else 'FP') if p[1]>=.5 else ('FN' if row['gold'] else 'TN')
        assert max(parity)<.001
        masker=SourcePreservingText(tok);standard=shap.maskers.Text(tok)
        explainer=shap.Explainer(fn,masker)
        assert 'Partition' in type(explainer).__name__
        for row in inputs:
            text=row['text'];assert str(masker(np.ones(masker.shape(text)[1],dtype=bool),text)[0][0])==text
        records=load_records(dest/'explanations.jsonl');resumed_cases=len(records);started=time.time()
        with (dest/'explanations.jsonl').open('a') as f:
            for i,(row,p) in enumerate(zip(inputs,originals)):
                cid=row['canonical_id']
                if cid in records:continue
                fn.cache={row['text']:p}
                versions=[explain(row,fn,tok,explainer,standard,20261202)]
                if not args.smoke and cid in prot['stability_ids']:
                    versions += [explain(row,fn,tok,explainer,standard,seed) for seed in [20261203,20261204]]
                words=source_word_spans(row['text'])
                single=fn([edit(row['text'],words,[j],'mask_token',tok.mask_token) for j in range(len(words))])[:,1]
                entry=dict(**row,model=name,original_probability=float(p[1]),original_pred=int(p[1]>=.5),
                           own_outcome=outcomes[cid],words=[dict(index=w.index,start=w.start,end=w.end,surface=w.surface) for w in words],
                           explanations=versions,occlusion_scores=(p[1]-single).tolist())
                f.write(json.dumps(entry,ensure_ascii=False)+'\n');f.flush();records[cid]=entry
                if (i+1)%5==0 or args.smoke:
                    print(name,'explained',len(records),'/',len(inputs),'elapsed',round(time.time()-started),flush=True)
        assert set(records)=={r['canonical_id'] for r in inputs}
        # Source-position rankings are fixed; interventions never trigger re-explanation.
        entries=[]
        for row in inputs:
            e=records[row['canonical_id']];words=source_word_spans(row['text']);N=len(words);v=e['explanations'][0]
            target=0 if row['cohort']=='new_shared_TN100' else 1;sign=1 if target else -1
            scores={s:np.array(v[s+'_scores']) for s in ['shap','lime']};scores['occlusion']=np.array(e['occlusion_scores'])
            for strategy in ['shap','lime','occlusion','random','low_abs_shap']:
                for rep in range(10 if strategy=='random' else 1):
                    if strategy=='random':
                        rank=list(range(N));random.Random(seed_for(e['canonical_id']+'|random|'+str(rep),20261202)).shuffle(rank)
                    elif strategy=='low_abs_shap':rank=sorted(range(N),key=lambda j:(abs(scores['shap'][j]),j))
                    else:rank=sorted(range(N),key=lambda j:(-sign*scores[strategy][j],j))
                    budgets=[('fraction',f,math.ceil(f*N)) for f in [.1,.2,.3]]+[('fixed',k,k) for k in [1,2,3]]
                    for kind,value,k in budgets:
                        ix=rank[:k];assert len(ix)==k
                        for intervention in ['mask_token','word_deletion']:
                            text=edit(row['text'],words,ix,intervention,tok.mask_token)
                            entries.append(dict(canonical_id=e['canonical_id'],event_id=e['event_id'],cohort=e['cohort'],model=name,
                                own_outcome=e['own_outcome'],historical_sampling_stratum=e['historical_sampling_stratum'],gold=e['gold'],
                                strategy=strategy,random_rep=rep,budget_kind=kind,budget_value=value,budget=k,target_label=target,
                                intervention=intervention,selected_indices=json.dumps(ix),text=text,original_probability=e['original_probability'],
                                original_pred=e['original_pred']))
        fn.cache={};pred=fn([r['text'] for r in entries])[:,1]
        for row,p in zip(entries,pred):
            original=row['original_probability'];d=original-float(p)
            row.update(perturbed_probability=float(p),target_probability_drop=d if row['target_label'] else -d,
                       biased_probability_drop=d,predicted_class_probability_drop=d if row['original_pred'] else -d,
                       absolute_probability_change=abs(d),label_flip=int((p>=.5)!=bool(row['original_pred'])))
        with (dest/'intervention_predictions.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
        weight_hashes={}
        for filename in ['model.safetensors','pytorch_model.bin','config.json','tokenizer_config.json','tokenizer.json']:
            if Path(source).is_dir():path=Path(source)/filename
            else:
                value=cached_file(source,filename,revision=revision,local_files_only=True,
                                  _raise_exceptions_for_missing_entries=False,_raise_exceptions_for_connection_errors=False)
                path=Path(value) if value else None
            if path and path.is_file():weight_hashes[filename]=sha(path)
        protected=all(sha(ROOT/f)==value for f,value in prot['protected_sha256'].items());assert protected
        audit=dict(status='COMPLETE',model=name,source=source,revision=revision,config_commit=getattr(model.config,'_commit_hash',None),
                   file_sha256=weight_hashes,parameters=sum(p.numel() for p in model.parameters()),n_cases=len(inputs),
                   original_parity_max=max(parity),original_label_flips=0,source_preserving_reconstructions=len(inputs),
                   standard_masker_mismatch_count=sum(not r['explanations'][0]['standard_full_text_equal'] for r in records.values()),
                   max_standard_masker_probability_difference=max(abs(r['explanations'][0]['standard_full_probability_difference']) for r in records.values()),
                   runtime_seconds=time.time()-started,requested_predictions=fn.requested,evaluated_predictions=fn.evaluated,max_tokens=fn.max_tokens,
                   resumed_cases=resumed_cases,counter_scope='current invocation;excludes any interrupted invocation',
                   device=str(device),protocol_sha256=sha(OUT/'protocol.json'),protected_files_unchanged=protected,
                   outputs={n:sha(dest/n) for n in ['explanations.jsonl','intervention_predictions.csv']})
        (dest/'completion_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print(name,'COMPLETE',len(entries),'intervention rows;seconds',round(audit['runtime_seconds']),flush=True)
        del fn,model,tok;gc.collect()
        if device.type=='mps':torch.mps.empty_cache()


if __name__=='__main__':main()
