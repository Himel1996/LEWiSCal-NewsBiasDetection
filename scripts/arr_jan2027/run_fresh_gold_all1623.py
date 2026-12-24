"""ARR Jan 2027 Analysis 2: Generate fresh source-preserving SHAP explanations for
ALL remaining BASIL gold positives (1,388 new + 235 existing = all 1,623 gold positives)
across all three models (BD, DR, Deb).

Uses exact pinned model revisions, SHAP 0.51.0 PartitionExplainer (max_evals=500,
batch_size=64), and SourcePreservingText masker. Resumable line-by-line.
"""
from pathlib import Path
import os, sys, json, csv, hashlib, time, argparse

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_XET'] = '1'

import numpy as np
import torch, shap
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027/fresh_gold_all1623'
OUT.mkdir(parents=True, exist_ok=True)
M9 = ROOT / 'outputs/arr_m9_compare/full'
FRESH_PRIOR = ROOT / 'outputs/arr_jan2027/fresh_shap'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/arr_m2'))

from scripts.arr_m5_counterfactual.run_models import REVISIONS
from scripts.arr_m8_followup.source_preserving_masker import SourcePreservingText
from offset_alignment import align_record, source_word_spans

SEED = 20261202


def seed_for(cid, seed):
    return int(hashlib.sha256(f'{cid}|{seed}'.encode()).hexdigest()[:8], 16)


class Predictor:
    def __init__(self, tok, model, device, batch_size=64):
        self.tok, self.model, self.device = tok, model, device
        self.batch_size = batch_size
        self.cache = {}
        self.evaluated = 0
        self.max_tokens = 0

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in texts]
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for j in range(0, len(missing), self.batch_size):
            chunk = missing[j:j + self.batch_size]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=256, return_tensors='pt')
            length = int(enc['input_ids'].shape[1])
            self.max_tokens = max(self.max_tokens, length)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                values = self.model(**enc).logits.float().softmax(-1).cpu().numpy()
            for text, value in zip(chunk, values):
                self.cache[text] = value.astype(float)
            self.evaluated += len(chunk)
            del enc, values
        return np.array([self.cache[t] for t in texts])


def build_manifest():
    existing = set()
    for p in [M9 / 'biasdetector/explanations.jsonl', FRESH_PRIOR / 'biasdetector/explanations.jsonl']:
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    existing.add(json.loads(line)['canonical_id'])

    lex_rows, inf_rows = [], []
    with (ROOT / 'basil_sentences.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['biased']) != 1:
                continue
            c = f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"
            if c in existing:
                continue
            item = dict(
                canonical_id=c,
                event_id=r['triplet_uuid'],
                text=r['text'],
                gold=1,
                has_lex=str(r['has_lex']) in ('1', 'True', 'true'),
                has_inf=str(r['has_inf']) in ('1', 'True', 'true'),
            )
            if item['has_lex']:
                lex_rows.append(item)
            else:
                inf_rows.append(item)
    lex_rows.sort(key=lambda x: x['canonical_id'])
    inf_rows.sort(key=lambda x: x['canonical_id'])
    manifest = lex_rows + inf_rows
    (OUT / 'target_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest, len(lex_rows), len(inf_rows)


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
    ap.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0, help='If >0, stop after N total records per model')
    args = ap.parse_args()

    manifest, n_lex, n_inf = build_manifest()
    if args.device == 'auto':
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    torch.manual_seed(SEED)
    print(f"All-1623 Fresh SHAP: {len(manifest)} new positives ({n_lex} lex+both first, {n_inf} inf-only); device={device}; models={args.models}", flush=True)

    target_manifest = manifest[:args.limit] if args.limit > 0 else manifest

    for name in args.models:
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        out_jsonl = dest / 'explanations.jsonl'
        records = load_records(out_jsonl)
        todo = [row for row in target_manifest if row['canonical_id'] not in records]
        if not todo:
            print(f"[{name}] already complete ({len(records)}/{len(target_manifest)})", flush=True)
            continue

        source, revision = REVISIONS[name]
        kwargs = dict(local_files_only=True)
        if revision:
            kwargs['revision'] = revision
        tok = AutoTokenizer.from_pretrained(source, use_fast=True, **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, attn_implementation='eager', **kwargs
        ).eval().to(device)
        fn = Predictor(tok, model, device, batch_size=args.batch_size)
        masker = SourcePreservingText(tok)
        explainer = shap.Explainer(fn, masker)
        assert 'Partition' in type(explainer).__name__

        cache = {}
        with (ROOT / f'outputs/basil/predictions_{name}.csv').open() as f:
            for r in csv.DictReader(f):
                cache[f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"] = float(r['prob_biased'])

        t0 = time.time()
        done_this_run = 0
        with out_jsonl.open('a') as f:
            for row in todo:
                c = row['canonical_id']
                text = row['text']
                words = source_word_spans(text)
                assert str(masker(np.ones(masker.shape(text)[1], dtype=bool), text)[0][0]) == text
                fn.cache = {}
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
                    gold=1,
                    has_lex=row['has_lex'],
                    has_inf=row['has_inf'],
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
                done_this_run += 1
                if done_this_run % 10 == 0 and device.type == 'mps':
                    torch.mps.empty_cache()
                if done_this_run % 25 == 0 or done_this_run == len(todo):
                    elapsed = time.time() - t0
                    rate = done_this_run / max(elapsed, 1e-6)
                    rem = (len(todo) - done_this_run) / max(rate, 1e-6)
                    print(f"[{name}] {len(records)}/{len(target_manifest)} done ({rate:.2f} sent/s, elapsed {elapsed:.1f}s, ETA {rem/60:.1f}m)", flush=True)

        if args.limit == 0:
            (dest / 'completion.json').write_text(json.dumps(dict(
                model=name, n=len(records), seed=SEED, device=str(device),
                elapsed_seconds=time.time() - t0, max_tokens=fn.max_tokens
            ), indent=2) + '\n')
        print(f"[{name}] RUN COMPLETE ({done_this_run} new in {time.time()-t0:.1f}s)", flush=True)
        del model, fn, explainer
        if device.type == 'mps':
            torch.mps.empty_cache()


if __name__ == '__main__':
    main()
