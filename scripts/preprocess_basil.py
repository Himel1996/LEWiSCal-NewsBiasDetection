#!/usr/bin/env python3
"""Convert BASIL into a sentence-level CSV (audited logic from the study).

Default: read data/BASIL (pin 4fdbc4f) → write data/basil_sentences_rebuilt.csv
Expected: 7984 sentences, 1623 positives, 1723 gold spans.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COLUMNS = [
    "triplet_uuid",
    "article_uuid",
    "outlet_idx",
    "source",
    "year",
    "paragraph_idx",
    "sentence_idx",
    "text",
    "biased",
    "has_lex",
    "has_inf",
    "has_both_types",
    "quote_status",
    "n_spans",
    "n_spans_in_quote",
    "n_spans_not_in_quote",
]


def flatten_sentences(body_paragraphs):
    sentence_idx = 0
    for paragraph_idx, paragraph in enumerate(body_paragraphs):
        for text in paragraph:
            yield sentence_idx, paragraph_idx, text
            sentence_idx += 1


def group_spans_by_sentence(annotations):
    by_sentence = defaultdict(list)
    for span in annotations.get("phrase-level-annotations", []):
        sid = span["id"]
        if sid == "title":
            continue
        by_sentence[int(sid[1:])].append(span)
    return by_sentence


def sentence_features(spans):
    n_spans = len(spans)
    types = {s["bias"] for s in spans}
    has_lex = int("lex" in types)
    has_inf = int("inf" in types)
    n_in_quote = sum(1 for s in spans if s.get("quote") == "yes")
    n_out_quote = n_spans - n_in_quote
    if n_spans == 0:
        quote_status = "none"
    elif n_in_quote == n_spans:
        quote_status = "all_in_quote"
    elif n_in_quote == 0:
        quote_status = "no_quote"
    else:
        quote_status = "mixed"
    return {
        "biased": int(n_spans > 0),
        "has_lex": has_lex,
        "has_inf": has_inf,
        "has_both_types": int(has_lex and has_inf),
        "quote_status": quote_status,
        "n_spans": n_spans,
        "n_spans_in_quote": n_in_quote,
        "n_spans_not_in_quote": n_out_quote,
    }


def build_rows(basil_root: Path):
    rows = []
    for art_path in sorted((basil_root / "articles").glob("*/*.json")):
        ann_path = (
            basil_root / "annotations" / art_path.parent.name / f"{art_path.stem}_ann.json"
        )
        article = json.loads(art_path.read_text(encoding="utf-8"))
        annotations = json.loads(ann_path.read_text(encoding="utf-8"))
        outlet_idx = int(art_path.stem.rsplit("_", 1)[1])
        year = art_path.parent.name
        spans_by_sentence = group_spans_by_sentence(annotations)
        for sid, pid, text in flatten_sentences(article["body-paragraphs"]):
            spans = spans_by_sentence.get(sid, [])
            rows.append(
                {
                    "triplet_uuid": article["triplet-uuid"],
                    "article_uuid": article["uuid"],
                    "outlet_idx": outlet_idx,
                    "source": article["source"].lower(),
                    "year": year,
                    "paragraph_idx": pid,
                    "sentence_idx": sid,
                    "text": text,
                    **sentence_features(spans),
                }
            )
    return rows


def print_summary(rows, out_path: Path):
    n = len(rows)
    positives = [r for r in rows if r["biased"]]
    pos = len(positives)
    lex_only = sum(1 for r in positives if r["has_lex"] and not r["has_inf"])
    inf_only = sum(1 for r in positives if r["has_inf"] and not r["has_lex"])
    both = sum(1 for r in positives if r["has_both_types"])
    quote_counts = Counter(r["quote_status"] for r in rows)
    print(f"Wrote {n} sentences to {out_path}")
    print(f"  positives: {pos} ({pos / n:.1%})")
    print(f"  bias-type split of positives: lex-only {lex_only}, inf-only {inf_only}, both {both}")
    print(
        f"  quote_status: all_in_quote {quote_counts['all_in_quote']}, "
        f"no_quote {quote_counts['no_quote']}, mixed {quote_counts['mixed']}, "
        f"none {quote_counts['none']}"
    )
    print(f"  n_spans total: {sum(r['n_spans'] for r in rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basil-root", type=Path, default=ROOT / "data" / "BASIL")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "basil_sentences_rebuilt.csv")
    args = ap.parse_args()
    if not (args.basil_root / "articles").exists():
        raise SystemExit(f"Missing BASIL articles under {args.basil_root}")
    rows = build_rows(args.basil_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print_summary(rows, args.out)


if __name__ == "__main__":
    main()
