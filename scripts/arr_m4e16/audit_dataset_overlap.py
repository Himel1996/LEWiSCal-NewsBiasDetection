"""Audit current BABE split/text overlap (requires pyarrow; network access).

Current snapshot checks do not establish historical checkpoint training provenance.
"""
import urllib.request,json,hashlib,csv,re,unicodedata
import pyarrow.parquet as pq
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sha='749f72c1b90f9ed6a9fb9dc7169db18f82dd8754'
(root/'outputs/arr_m4e16').mkdir(parents=True,exist_ok=True)
data={};hashes={}
for split in ['train','test']:
 url=f'https://huggingface.co/datasets/mediabiasgroup/BABE/resolve/{sha}/data/{split}-00000-of-00001.parquet'
 raw=urllib.request.urlopen(url,timeout=25).read();p=root / 'outputs/arr_m4e16' / f'BABE-{split}.parquet';p.write_bytes(raw);data[split]=pq.read_table(p).to_pylist();hashes[split]=hashlib.sha256(raw).hexdigest()
basil_path=root/'basil_sentences.csv'
if not basil_path.exists():basil_path=root/'data/basil_sentences.csv'
basil=list(csv.DictReader(open(basil_path)))
def norm(x):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',x).casefold()).strip()
out={'release_revision':sha,'note':'Current release audit, not a recovered historical training-manifest audit. Normalization: NFKC, casefold, whitespace collapse. Article/topic overlap remains unverified.','sha256':hashes,'split_sizes':{s:len(v) for s,v in data.items()},'test_positives':sum(r['label'] for r in data['test'])}
for method,fn in [('exact',lambda x:x),('normalized',norm)]:
 sets={s:set(fn(r['text']) for r in v) for s,v in data.items()};bs=set(fn(r['text']) for r in basil)
 out[method]={'train_test_shared_types':len(sets['train']&sets['test']),'train_BASIL_shared_types':len(sets['train']&bs),'test_BASIL_shared_types':len(sets['test']&bs)}
(root/'outputs/arr_m4e16/dataset_overlap_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
