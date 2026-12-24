"""ARR Jan 2027 Option B2: Train 2 additional fine-tuning seeds (123, 2027) of
microsoft/deberta-base on the exact mediabiasgroup/BABE train/val split (2,808/313)
and evaluate BABE test & full BASIL classification, calibration (ECE, Brier, BSS),
and 5-fold event-separated Platt scaling to verify Deb's calibration is not a seed fluke.
"""
import csv
import json
import os
import random
import time
from pathlib import Path

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_XET'] = '1'

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027/deberta_multiseed'
OUT.mkdir(parents=True, exist_ok=True)


class TextDS(Dataset):
    def __init__(self, texts, labels):
        self.texts = list(texts)
        self.labels = list(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], int(self.labels[i])


def ece_brier(y, p, n_bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum(n_bins - 1, (p * n_bins).astype(int))
    ece = sum(abs(float((p[bins == b] - y[bins == b]).sum())) / len(y) for b in range(n_bins) if (bins == b).any())
    brier = float(np.mean((p - y) ** 2))
    prev = float(y.mean())
    bss = 1.0 - brier / (prev * (1 - prev))
    return dict(ece=ece, brier=brier, bss=bss, mean_prob=float(p.mean()))


def platt_5fold(y, p, ev_ids):
    y = np.asarray(y, float)
    z = logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))
    uev = sorted(set(ev_ids))
    rng = np.random.RandomState(7)
    perm = list(uev)
    rng.shuffle(perm)
    ev_f = {e: i % 5 for i, e in enumerate(perm)}
    folds = np.array([ev_f[e] for e in ev_ids])
    pp = np.zeros_like(z)
    for k in range(5):
        tr, te = folds != k, folds == k
        def nll(x):
            q = np.clip(expit(x[0] * z[tr] + x[1]), 1e-7, 1 - 1e-7)
            return -float(np.mean(y[tr] * np.log(q) + (1 - y[tr]) * np.log(1 - q)))
        r = minimize(nll, [1.0, 0.0], method='BFGS')
        pp[te] = expit(r.x[0] * z[te] + r.x[1])
    return ece_brier(y, pp)


def predict_probs(model, tok, texts, device, batch_size=64):
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=256, return_tensors='pt')
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            probs = model(**enc).logits.float().softmax(-1)[:, 1].cpu().numpy()
        out.append(probs)
    return np.concatenate(out)


def main():
    import sys
    import urllib.request
    sys.path.insert(0, '<HOME>/.cache/newsbias-data-io')
    import pyarrow.parquet as pq

    train_pq = OUT / 'babe_train.parquet'
    if not train_pq.exists():
        url = 'https://huggingface.co/datasets/mediabiasgroup/BABE/resolve/749f72c1b90f9ed6a9fb9dc7169db18f82dd8754/data/train-00000-of-00001.parquet'
        print('Downloading pinned BABE train parquet...', flush=True)
        urllib.request.urlretrieve(url, train_pq)

    tr_tbl = pq.read_table(train_pq).to_pylist()
    te_tbl = json.loads((ROOT / 'outputs/arr_m10_verdict/babe_test_records.json').read_text())
    basil_rows = list(csv.DictReader(open(ROOT / 'basil_sentences.csv')))

    tr_texts_all = [r['text'] for r in tr_tbl]
    tr_labels_all = [int(r['label']) for r in tr_tbl]
    te_texts = [r['text'] for r in te_tbl]
    te_labels = np.array([int(r['label']) for r in te_tbl])
    basil_texts = [r['text'] for r in basil_rows]
    basil_labels = np.array([int(r['biased']) for r in basil_rows])
    basil_evs = [r['triplet_uuid'] for r in basil_rows]

    # Exact same 90/10 stratified split (seed=42 -> 2808 train, 313 val)
    X_tr, X_val, y_tr, y_val = train_test_split(
        tr_texts_all, tr_labels_all, test_size=0.10, stratify=tr_labels_all, random_state=42
    )
    print(f'Split: train={len(X_tr)}, val={len(X_val)}, test={len(te_texts)}, basil={len(basil_texts)}', flush=True)

    torch.set_num_threads(4)
    device = torch.device('cpu')
    tok = AutoTokenizer.from_pretrained('microsoft/deberta-base', use_fast=True, local_files_only=True)

    def collate(batch):
        ts, ls = zip(*batch)
        enc = tok(list(ts), padding=True, truncation=True, max_length=256, return_tensors='pt')
        enc['labels'] = torch.tensor(ls, dtype=torch.long)
        return enc

    results = {}
    for seed in [123, 2027]:
        t0 = time.time()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            'microsoft/deberta-base', num_labels=2, local_files_only=True
        ).to(device)
        loader = DataLoader(TextDS(X_tr, y_tr), batch_size=16, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        total_steps = len(loader) * 3
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

        best_val_f1, best_epoch, best_state = -1.0, -1, None
        for ep in range(1, 4):
            model.train()
            for bi, batch in enumerate(loader, 1):
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch).loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if bi % 50 == 0 or bi == len(loader):
                    print(f'[seed={seed}] ep {ep} step {bi}/{len(loader)} loss={loss.item():.4f} ({time.time()-t0:.1f}s)', flush=True)
            vp = predict_probs(model, tok, X_val, device)
            vf1 = float(f1_score(y_val, (vp >= 0.5).astype(int), average='macro'))
            print(f'[seed={seed}] epoch {ep} val macro-F1={vf1:.4f} (elapsed {time.time()-t0:.1f}s)', flush=True)
            if vf1 > best_val_f1:
                best_val_f1, best_epoch = vf1, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        p_babe = predict_probs(model, tok, te_texts, device)
        p_basil = predict_probs(model, tok, basil_texts, device)

        babe_cal = ece_brier(te_labels, p_babe)
        basil_cal = ece_brier(basil_labels, p_basil)
        basil_cal['bin0_share'] = float(np.mean(p_basil < 0.1))
        basil_platt = platt_5fold(basil_labels, p_basil, basil_evs)

        results[str(seed)] = dict(
            seed=seed,
            best_epoch=best_epoch,
            best_val_macro_f1=best_val_f1,
            elapsed_seconds=time.time() - t0,
            babe=dict(
                pos_f1=float(f1_score(te_labels, (p_babe >= 0.5).astype(int))),
                macro_f1=float(f1_score(te_labels, (p_babe >= 0.5).astype(int), average='macro')),
                auprc=float(average_precision_score(te_labels, p_babe)),
                auroc=float(roc_auc_score(te_labels, p_babe)),
                **babe_cal,
            ),
            basil=dict(
                pos_f1=float(f1_score(basil_labels, (p_basil >= 0.5).astype(int))),
                auprc=float(average_precision_score(basil_labels, p_basil)),
                auroc=float(roc_auc_score(basil_labels, p_basil)),
                raw=basil_cal,
                platt=basil_platt,
            ),
        )
        (OUT / 'multiseed_results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(
            f"[seed={seed}] DONE ({time.time()-t0:.1f}s) | BABE F1={results[str(seed)]['babe']['pos_f1']:.3f} ECE={babe_cal['ece']:.3f} BSS={babe_cal['bss']:+.3f} "
            f"| BASIL F1={results[str(seed)]['basil']['pos_f1']:.3f} AUROC={results[str(seed)]['basil']['auroc']:.3f} "
            f"raw ECE={basil_cal['ece']:.3f} BSS={basil_cal['bss']:+.3f} bin0={basil_cal['bin0_share']:.3f} | Platt ECE={basil_platt['ece']:.3f} BSS={basil_platt['bss']:+.3f}",
            flush=True,
        )
        del model, best_state

    (OUT / 'multiseed_results.json').write_text(json.dumps(results, indent=2) + '\n')
    print('Saved outputs/arr_jan2027/deberta_multiseed/multiseed_results.json', flush=True)


if __name__ == '__main__':
    main()
