#!/usr/bin/env python3
"""
Analysis #1: Full-population gold lexical-span removal on all 449 lexical(+both) BASIL positives.

Protocol (exact parity with arr_m10_verdict/prepare.py & run_models.py):
  - All 449 lexical(+both) BASIL positive sentences (405 lexical-only + 44 both-type) and all
    their BASIL gold lexical spans (bias == 'lex' from outputs/arr_m1/basil_spans/gold_spans.csv).
  - Each lexical span maps onto whitespace-delimited source words (>= 50% char overlap; fallback
    to max-overlap word if a sub-word span never reaches 50%).
  - For each span of word-count k, draw 20 contiguous random blocks of length k (overlap allowed,
    deterministic SHA-256 seed per span).
  - Run both mask_token and word_deletion across BD, DR, and Deb (local_files_only=True,
    exact pinned revisions from REVISIONS, max_length=256).
  - Average random repetitions within each span, then average spans within each sentence before
    event-clustered inference (10,000-draw event bootstrap 95% CI + CR1 event-clustered t-test +
    Holm-6 correction across 3 models x 2 operators).
  - Also reports subgroup breakdowns: single-word (k=1) vs multiword (k>=2) spans, and
    lexical-only (n=405) vs all lexical(+both) (n=449), plus TP vs FN (t=0.5).
"""
import csv
import gc
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.arr_m2.offset_alignment import source_word_spans
from scripts.arr_m5_counterfactual.run_models import REVISIONS
from scripts.arr_m6_reporting_voice_full.analysis_utils import cluster_mean_inference, holm_adjust
from scripts.arr_m9_compare.run import edit

OUT = ROOT / "outputs/arr_jan2027/gold_removal_449"
OUT.mkdir(parents=True, exist_ok=True)
SHORT = {"biasdetector": "BD", "daroberta": "DR", "deberta": "Deb"}
SEED = 20261218


def cid_from_row(r):
    return f"basil:{r['triplet_uuid']}|{r['outlet_idx']}|{r['sentence_idx']}"


def prepare_spans():
    basil_rows = {cid_from_row(r): r for r in csv.DictReader(open(ROOT / "basil_sentences.csv"))}
    lex_cids = {
        c for c, r in basil_rows.items()
        if str(r["has_lex"]) in ("1", "True", "true")
    }
    assert len(lex_cids) == 449, f"Expected 449 lexical(+both) sentences, got {len(lex_cids)}"

    spans = []
    fallback_count = 0
    for i, r in enumerate(csv.DictReader(open(ROOT / "outputs/arr_m1/basil_spans/gold_spans.csv"))):
        if r["bias"] != "lex":
            continue
        c = cid_from_row(r)
        if c not in lex_cids:
            continue
        row = basil_rows[c]
        text = row["text"]
        a, b = int(r["start"]), int(r["end"])
        assert text[a:b] == r["span_txt"], f"Span mismatch at {c}: {text[a:b]!r} vs {r['span_txt']!r}"
        words = list(re.finditer(r"\S+", text))
        ix = [
            j for j, w in enumerate(words)
            if max(0, min(w.end(), b) - max(w.start(), a)) / (w.end() - w.start()) >= 0.5
        ]
        if not ix:
            # Sub-word span (<50% of any whitespace token): attach to overlapping word(s)
            ix = [
                j for j, w in enumerate(words)
                if min(w.end(), b) > max(w.start(), a)
            ]
            fallback_count += 1
        assert ix, f"Zero word alignment for span {i} in {c}"
        # Contiguous span covering ix[0]..ix[-1]
        ix_contig = list(range(ix[0], ix[-1] + 1))
        k = len(ix_contig)
        # Ensure k <= len(words)
        rng = random.Random(int(hashlib.sha256(f"{c}|{i}|{SEED}".encode()).hexdigest()[:8], 16))
        max_start = len(words) - k + 1
        random_ix = [list(range((s := rng.randrange(max_start)), s + k)) for _ in range(20)]
        spans.append(
            dict(
                span_id=i,
                canonical_id=c,
                event_id=row["triplet_uuid"],
                has_inf=str(row["has_inf"]) in ("1", "True", "true"),
                text=text,
                n_words_sentence=len(words),
                span_text=r["span_txt"],
                gold_indices=ix_contig,
                random_indices=random_ix,
                k=k,
            )
        )

    covered_cids = {s["canonical_id"] for s in spans}
    assert len(covered_cids) == 449, f"Expected 449 covered sentences, got {len(covered_cids)}"
    print(
        f"Prepared {len(spans)} lexical gold spans across {len(covered_cids)} sentences "
        f"({len({s['event_id'] for s in spans})} events; k=1: {sum(s['k']==1 for s in spans)}, "
        f"k>=2: {sum(s['k']>=2 for s in spans)}; subword-fallback: {fallback_count})",
        flush=True,
    )
    return spans


def batch_predict(model, tok, device, texts, batch_size=64):
    """Deduplicated fast batched probability inference for class 1 (biased)."""
    uniq = list(dict.fromkeys(texts))
    # Sort by length to minimize padding waste (huge speedup on both CPU and MPS!)
    order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))
    scores = [0.0] * len(uniq)
    t0 = time.time()
    n_batches = (len(order) + batch_size - 1) // batch_size
    for bi in range(n_batches):
        idxs = order[bi * batch_size : (bi + 1) * batch_size]
        batch_texts = [uniq[i] for i in idxs]
        enc = tok(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            probs = model(**enc).logits.softmax(-1)[:, 1].cpu().tolist()
        for i, p in zip(idxs, probs):
            scores[i] = float(p)
        del enc
        if (bi + 1) % 50 == 0 or (bi + 1) == n_batches:
            print(
                f"    batch {bi+1}/{n_batches} ({len(uniq)} uniq texts) elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    if device.type == "mps":
        torch.mps.empty_cache()
    lookup = dict(zip(uniq, scores))
    return [lookup[t] for t in texts]


def run_model(name, src, rev, spans, device):
    cache_file = OUT / f"span_drops_{name}.json"
    if cache_file.exists():
        print(f"[{name}] Loading cached {cache_file}", flush=True)
        return json.loads(cache_file.read_text())

    t0 = time.time()
    kw = dict(local_files_only=True, use_fast=True)
    if rev:
        kw["revision"] = rev
    tok = AutoTokenizer.from_pretrained(src, **kw)
    kw.pop("use_fast")
    model = AutoModelForSequenceClassification.from_pretrained(src, **kw).eval().to(device)
    print(f"\nSTART {name} ({SHORT[name]}) on {device}", flush=True)

    # Pre-check parity against cached BASIL probabilities
    saved_p = {
        cid_from_row(r): float(r["prob_biased"])
        for r in csv.DictReader(open(ROOT / f"outputs/basil/predictions_{name}.csv"))
    }

    # Build all unique texts to score: originals + gold/random x mask/delete
    orig_texts = sorted({s["text"] for s in spans})
    orig_probs = dict(zip(orig_texts, batch_predict(model, tok, device, orig_texts, batch_size=64)))

    max_diff = max(abs(orig_probs[s["text"]] - saved_p[s["canonical_id"]]) for s in spans)
    print(f"  [{name}] Original probability parity max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, f"Parity mismatch for {name}: {max_diff}"

    # Build perturbation list
    all_texts = []
    meta = []  # (span_idx, strategy, intervention, rep)
    ws_cache = {}
    for si, s in enumerate(spans):
        txt = s["text"]
        if txt not in ws_cache:
            ws_cache[txt] = source_word_spans(txt)
        ws = ws_cache[txt]
        for intervention in ["mask_token", "word_deletion"]:
            # Gold
            all_texts.append(edit(txt, ws, s["gold_indices"], intervention, tok.mask_token))
            meta.append((si, "gold", intervention, 0))
            # 20 random draws
            for rep, rix in enumerate(s["random_indices"]):
                all_texts.append(edit(txt, ws, rix, intervention, tok.mask_token))
                meta.append((si, "random", intervention, rep))

    print(f"  [{name}] Total pert entries={len(all_texts)}, unique={len(set(all_texts))}", flush=True)
    pert_probs = batch_predict(model, tok, device, all_texts, batch_size=64)

    # Aggregate per span: gold_drop, mean_random_drop, diff (gold - random)
    per_span = [
        {
            "span_id": s["span_id"],
            "canonical_id": s["canonical_id"],
            "event_id": s["event_id"],
            "has_inf": s["has_inf"],
            "k": s["k"],
            "orig_p": orig_probs[s["text"]],
            "mask_token": {"gold_drop": 0.0, "rand_drops": []},
            "word_deletion": {"gold_drop": 0.0, "rand_drops": []},
        }
        for s in spans
    ]
    for (si, strat, interv, _), p in zip(meta, pert_probs):
        drop = per_span[si]["orig_p"] - p
        if strat == "gold":
            per_span[si][interv]["gold_drop"] = float(drop)
        else:
            per_span[si][interv]["rand_drops"].append(float(drop))

    # Summarize per-span means
    compact = []
    for ps in per_span:
        rec = {
            "span_id": ps["span_id"],
            "canonical_id": ps["canonical_id"],
            "event_id": ps["event_id"],
            "has_inf": ps["has_inf"],
            "k": ps["k"],
            "orig_p": ps["orig_p"],
        }
        for interv in ["mask_token", "word_deletion"]:
            gd = ps[interv]["gold_drop"]
            rd = float(np.mean(ps[interv]["rand_drops"]))
            rec[interv] = {"gold_drop": gd, "rand_drop": rd, "diff": gd - rd}
        compact.append(rec)

    cache_file.write_text(json.dumps(compact))
    print(f"  DONE {name} in {time.time()-t0:.1f}s -> {cache_file}", flush=True)
    del model, tok
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return compact


def summarize_subset(records, interv, seed_offset=0):
    """Average spans within sentence, then run CR1 event-clustered t-test + 10k event bootstrap."""
    by_sent = defaultdict(list)
    ev_map = {}
    for r in records:
        by_sent[r["canonical_id"]].append(r[interv])
        ev_map[r["canonical_id"]] = r["event_id"]
    cids = sorted(by_sent.keys())
    evs = [ev_map[c] for c in cids]
    gold_v = [100.0 * float(np.mean([x["gold_drop"] for x in by_sent[c]])) for c in cids]
    rand_v = [100.0 * float(np.mean([x["rand_drop"] for x in by_sent[c]])) for c in cids]
    diff_v = [100.0 * float(np.mean([x["diff"] for x in by_sent[c]])) for c in cids]

    inf_diff = cluster_mean_inference(diff_v, evs, n_boot=10000, seed=SEED + seed_offset)
    inf_gold = cluster_mean_inference(gold_v, evs, n_boot=2000, seed=SEED + seed_offset + 1)
    inf_rand = cluster_mean_inference(rand_v, evs, n_boot=2000, seed=SEED + seed_offset + 2)
    return {
        "n_sentences": len(cids),
        "n_spans": len(records),
        "n_events": len(set(evs)),
        "gold_drop_pp": float(inf_gold["mean"]),
        "rand_drop_pp": float(inf_rand["mean"]),
        "diff_pp": float(inf_diff["mean"]),
        "ci95_pp": [float(inf_diff["ci95_lo"]), float(inf_diff["ci95_hi"])],
        "p_value": float(inf_diff["p_cluster_t"]),
    }


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    spans = prepare_spans()
    all_model_data = {}
    for name, (src, rev) in REVISIONS.items():
        all_model_data[name] = run_model(name, src, rev, spans, device)

    # Primary 6 tests (all 449 lexical+both sentences, 3 models x 2 operators) + Holm-6
    summary = {"all_449": {}, "lex_only_405": {}, "single_word_k1": {}, "multiword_k2plus": {}, "tp_t05": {}, "fn_t05": {}}
    prim_keys = []
    prim_pvals = []
    idx = 0
    for name in ["biasdetector", "daroberta", "deberta"]:
        m = SHORT[name]
        recs = all_model_data[name]
        summary["all_449"][m] = {}
        summary["lex_only_405"][m] = {}
        summary["single_word_k1"][m] = {}
        summary["multiword_k2plus"][m] = {}
        summary["tp_t05"][m] = {}
        summary["fn_t05"][m] = {}
        for interv in ["mask_token", "word_deletion"]:
            r_all = summarize_subset(recs, interv, seed_offset=idx * 10)
            summary["all_449"][m][interv] = r_all
            prim_keys.append((m, interv))
            prim_pvals.append(r_all["p_value"])
            idx += 1

            summary["lex_only_405"][m][interv] = summarize_subset([r for r in recs if not r["has_inf"]], interv, seed_offset=idx * 10)
            summary["single_word_k1"][m][interv] = summarize_subset([r for r in recs if r["k"] == 1], interv, seed_offset=idx * 10 + 3)
            summary["multiword_k2plus"][m][interv] = summarize_subset([r for r in recs if r["k"] >= 2], interv, seed_offset=idx * 10 + 6)
            summary["tp_t05"][m][interv] = summarize_subset([r for r in recs if r["orig_p"] >= 0.5], interv, seed_offset=idx * 10 + 7)
            summary["fn_t05"][m][interv] = summarize_subset([r for r in recs if r["orig_p"] < 0.5], interv, seed_offset=idx * 10 + 8)

    adj = holm_adjust(prim_pvals)
    for (m, interv), p_adj in zip(prim_keys, adj):
        summary["all_449"][m][interv]["p_holm6"] = float(p_adj)

    out_json = OUT / "summary_449.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY: ALL 449 LEXICAL(+BOTH) GOLD-SPAN REMOVAL (pp) ===")
    for sub_name in ["all_449", "lex_only_405", "single_word_k1", "multiword_k2plus", "tp_t05", "fn_t05"]:
        print(f"\n--- {sub_name} ---")
        for m in ["BD", "DR", "Deb"]:
            for interv in ["mask_token", "word_deletion"]:
                r = summary[sub_name][m][interv]
                ph = f" Holm={r['p_holm6']:.2e}" if "p_holm6" in r else f" p={r['p_value']:.2e}"
                print(
                    f"  {m:3s} {interv:13s} (n={r['n_sentences']:3d}, spans={r['n_spans']:3d}, ev={r['n_events']:2d}): "
                    f"gold={r['gold_drop_pp']:+5.2f} rand={r['rand_drop_pp']:+5.2f} | "
                    f"diff={r['diff_pp']:+5.2f} [{r['ci95_pp'][0]:+5.2f}, {r['ci95_pp'][1]:+5.2f}]{ph}"
                )
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
