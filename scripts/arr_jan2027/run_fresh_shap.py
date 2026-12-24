"""ARR Jan 2027 Track 2: Generate fresh source-preserving SHAP explanations for
all missing human-span sentences (100% coverage of AnnA=67 & AnnB=59) and all
missing 52-case adjudicated rewrite originals (100% coverage of 52 triples).

Uses the exact pinned model revisions, SHAP 0.51.0 PartitionExplainer (max_evals=500,
batch_size=64), and SourcePreservingText masker from arr_m9_compare.
Resumable per model; writes to outputs/arr_jan2027/fresh_shap/{model}/explanations.jsonl.
"""
from pathlib import Path
import os, sys, json, csv, hashlib, time, argparse

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_XET'] = '1'

import numpy as np
import torch, shap
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027/fresh_shap'
OUT.mkdir(parents=True, exist_ok=True)
M9 = ROOT / 'outputs/arr_m9_compare'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))

from scripts.arr_m5_counterfactual.run_models import REVISIONS
from scripts.arr_m8_followup.source_preserving_masker import SourcePreservingText
from offset_alignment import align_record, source_word_spans

SEED = 20261202


def seed_for(cid, seed):
    return int(hashlib.sha256(f'{cid}|{seed}'.encode()).hexdigest()[:8], 16)


class Predictor:
    def __init__(self, tok, model, device):
        self.tok, self.model, self.device = tok, model, device
        self.cache = {}
        self.evaluated = 0
        self.max_tokens = 0

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in texts]
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for j in range(0, len(missing), 64):
            chunk = missing[j:j + 64]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=256, return_tensors='pt')
            length = int(enc['input_ids'].shape[1])
            self.max_tokens = max(self.max_tokens, length)
            enc = enc.to(self.device)
            with torch.inference_mode():
                values = self.model(**enc).logits.float().softmax(-1).cpu().numpy()
            for text, value in zip(chunk, values):
                self.cache[text] = value.astype(float)
            self.evaluated += len(chunk)
            del enc, values
        return np.array([self.cache[t] for t in texts])


def build_target_manifest():
    # 1. Human yes-with-spans union
    annA = json.loads((ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annA.json').read_text())
    annB = json.loads((ROOT / 'outputs/arr_m2d/human_raw/basil_blind_annotations_annB.json').read_text())
    h_items = json.loads((ROOT / 'human_annotation/items.json').read_text())['items']
    hid_to_cid = {x['item_id']: x['canonical_id'] for x in h_items}
    sa = {x['item_id'] for x in annA if x.get('bias_present') == 'yes' and x.get('spans')}
    sb = {x['item_id'] for x in annB if x.get('bias_present') == 'yes' and x.get('spans')}
    human_cids = {hid_to_cid[i] for i in (sa | sb)}

    # 2. 52 adjudicated rewrite originals
    elig = json.loads((ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07/adjudication_review/final_review_eligibility.json').read_text())
    pass_ids = {r['item_id'] for r in elig['rows'] if r['passes']}
    src_idx = json.loads((ROOT / 'outputs/arr_m6_reporting_voice_full/private_source_index.json').read_text())
    rid_to_cid = {x['item_id']: f"basil:{x['event_id']}|{x['outlet_idx']}|{x['sentence_idx']}" for x in src_idx}
    rewrite_cids = {rid_to_cid[i] for i in pass_ids}

    # 3. Exclude those already in arr_m9_compare
    m9_cids = {json.loads(l)['canonical_id'] for l in (M9 / 'full/biasdetector/explanations.jsonl').read_text().splitlines()}

    # Load BASIL sentences
    basil = {}
    with (ROOT / 'basil_sentences.csv').open() as f:
        for r in csv.DictReader(f):
            c = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            basil[c] = dict(canonical_id=c, event_id=r['triplet_uuid'], text=r['text'], gold=int(r['biased']))

    needed = sorted((human_cids | rewrite_cids) - m9_cids)
    manifest = []
    for c in needed:
        row = dict(basil[c])
        row['in_human_span'] = c in human_cids
        row['in_rewrite_52'] = c in rewrite_cids
        manifest.append(row)
    (OUT / 'target_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def load_records(path):
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                records[r['canonical_id']] = r
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', choices=list(REVISIONS), default=list(REVISIONS))
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()

    manifest = build_target_manifest()
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = torch.device('cpu')
    print(f"Fresh SHAP manifest: {len(manifest)} new sentences; models={args.models}; threads={args.threads}", flush=True)

    for name in args.models:
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        out_jsonl = dest / 'explanations.jsonl'
        records = load_records(out_jsonl)
        if len(records) == len(manifest):
            print(f"[{name}] already complete ({len(records)}/{len(manifest)})", flush=True)
            continue

        source, revision = REVISIONS[name]
        kwargs = dict(local_files_only=True)
        if revision:
            kwargs['revision'] = revision
        tok = AutoTokenizer.from_pretrained(source, use_fast=True, **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs).eval().to(device)
        fn = Predictor(tok, model, device)
        masker = SourcePreservingText(tok)
        explainer = shap.Explainer(fn, masker)
        assert 'Partition' in type(explainer).__name__

        # Load saved BASIL predictions for parity check
        cache = {}
        with (ROOT / f'outputs/basil/predictions_{name}.csv').open() as f:
            for r in csv.DictReader(f):
                cache[f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"] = float(r['prob_biased'])

        t0 = time.time()
        with out_jsonl.open('a') as f:
            for idx, row in enumerate(manifest):
                c = row['canonical_id']
                if c in records:
                    continue
                text = row['text']
                words = source_word_spans(text)
                assert str(masker(np.ones(masker.shape(text)[1], dtype=bool), text)[0][0]) == text
                p0_vec = fn([text])[0]
                p0 = float(p0_vec[1])
                assert abs(p0 - cache[c]) < 1e-3, (name, c, p0, cache[c])
                fn.cache = {text: p0_vec}
                np.random.seed(seed_for(c, SEED))
                before = fn.evaluated
                st = time.time()
                exp = explainer([text], max_evals=500, batch_size=64, silent=True)
                tokens = [str(t) for t in exp.data[0]]
                vals = np.asarray(exp.values[0])[:, 1]
                al = align_record(text, tokens, vals)
                assert al.alignment_ok and len(al.words) == len(words), (name, c)
                residual = float(exp.base_values[0][1] + vals.sum() - p0)
                assert abs(residual) < 1e-3, (name, c, residual)

                entry = dict(
                    canonical_id=c,
                    event_id=row['event_id'],
                    text=text,
                    gold=row['gold'],
                    model=name,
                    original_probability=p0,
                    original_pred=int(p0 >= 0.5),
                    words=[dict(index=w.index, start=w.start, end=w.end, surface=w.surface) for w in words],
                    shap_scores=[float(w.shap) for w in al.words],
                    shap_info=dict(
                        evaluations=fn.evaluated - before,
                        seconds=time.time() - st,
                        base_probability=float(exp.base_values[0][1]),
                        additivity_residual=residual,
                    ),
                )
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                f.flush()
                records[c] = entry
                if len(records) % 10 == 0 or len(records) == len(manifest):
                    print(f"[{name}] {len(records)}/{len(manifest)} done (elapsed {time.time()-t0:.1f}s)", flush=True)

        (dest / 'completion.json').write_text(json.dumps(dict(
            model=name, n=len(records), seed=SEED,
            elapsed_seconds=time.time() - t0, max_tokens=fn.max_tokens
        ), indent=2) + '\n')
        print(f"[{name}] COMPLETE in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
