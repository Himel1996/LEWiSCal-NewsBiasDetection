#!/usr/bin/env python3
"""Re-run BASIL inference for BD and/or DR from public Hub IDs (preferred).

Default sources (M4E-12b):
  biasdetector → himel7/bias-detector
  daroberta    → mediabiasgroup/DA-RoBERTa-BABE-FT

Optional --local uses models/ under the package (offline copy).

Writes predictions under caches/basil_predictions/regen/.
Compares against frozen caches/basil_predictions/predictions_*.csv when present.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "basil_sentences.csv"
OUT_DIR = ROOT / "caches" / "basil_predictions" / "regen"
FROZEN = ROOT / "caches" / "basil_predictions"


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def biased_label_index(model):
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    negations = ("no", "non", "not", "un", "neutral")
    candidates = [
        idx
        for idx, name in id2label.items()
        if "bias" in name.lower() and not any(neg in name.lower() for neg in negations)
    ]
    if len(candidates) == 1:
        return candidates[0]
    return 1


def load_sentences():
    rows = []
    with CSV_PATH.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                (
                    r["triplet_uuid"],
                    int(r["outlet_idx"]),
                    int(r["sentence_idx"]),
                    r["text"],
                )
            )
    return rows


def run_batch(texts, tokenizer, model, device, biased_idx, max_length):
    enc = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1)[:, biased_idx]
    return probs.detach().cpu().tolist()


def compare(path_new: Path, path_old: Path) -> None:
    if not path_old.exists():
        print(f"No frozen cache at {path_old}; skip compare")
        return
    old = {}
    with path_old.open() as f:
        for r in csv.DictReader(f):
            old[(r["triplet_uuid"], int(r["outlet_idx"]), int(r["sentence_idx"]))] = float(
                r["prob_biased"]
            )
    diffs = []
    flips = 0
    with path_new.open() as f:
        for r in csv.DictReader(f):
            k = (r["triplet_uuid"], int(r["outlet_idx"]), int(r["sentence_idx"]))
            p = float(r["prob_biased"])
            d = abs(p - old[k])
            diffs.append(d)
            if (p >= 0.5) != (old[k] >= 0.5):
                flips += 1
    print(
        f"compare vs {path_old.name}: max_abs={max(diffs):.6g} "
        f"mean_abs={sum(diffs)/len(diffs):.6g} flips={flips}"
    )


def infer(model_src: Path | str, suffix: str, batch_size: int, max_length: int) -> Path:
    device = pick_device()
    src = str(model_src)
    print(f"Loading {src} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src)
    model.eval().to(device)
    bi = biased_label_index(model)
    sentences = load_sentences()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"predictions_{suffix}.csv"
    start = time.time()
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["triplet_uuid", "outlet_idx", "sentence_idx", "prob_biased", "pred"])
        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i : i + batch_size]
            probs = run_batch(
                [s[3] for s in chunk], tokenizer, model, device, bi, max_length
            )
            for (tu, oi, si, _), p in zip(chunk, probs):
                w.writerow([tu, oi, si, f"{p:.6f}", int(p >= 0.5)])
            if i == 0 or (i // batch_size) % 20 == 0:
                print(f"  {min(i+batch_size,len(sentences))}/{len(sentences)} [{time.time()-start:.1f}s]")
    print(f"Wrote {out_path}")
    compare(out_path, FROZEN / f"predictions_{suffix}.csv")
    return out_path


HUB = {
    "biasdetector": "himel7/bias-detector",
    "daroberta": "mediabiasgroup/DA-RoBERTa-BABE-FT",
}
LOCAL = {
    "biasdetector": ROOT / "models" / "bias-detector",
    "daroberta": ROOT / "models" / "da-roberta-babe-ft",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["biasdetector", "daroberta", "both"], default="both")
    ap.add_argument(
        "--local",
        action="store_true",
        help="Load from models/ directory instead of Hugging Face Hub IDs",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()
    if not CSV_PATH.exists():
        sys.exit(f"Missing {CSV_PATH}")
    targets = ["biasdetector", "daroberta"] if args.model == "both" else [args.model]
    for suffix in targets:
        if args.local:
            path = LOCAL[suffix]
            if not path.exists():
                print(
                    f"SKIP {suffix}: missing {path} "
                    f"(run download_third_party.py --bd/--dr, or omit --local)"
                )
                continue
            src = path
        else:
            src = HUB[suffix]
        infer(src, suffix, args.batch_size, args.max_length)


if __name__ == "__main__":
    main()
