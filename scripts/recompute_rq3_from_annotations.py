#!/usr/bin/env python3
"""Recompute RQ3 agreement anchors from packaged de-identified annotations.

Does not require model weights. Recomputes presence/type kappa and recorded
character-mask soft-F1, including the explicit both-empty/one-empty policy.
SHAP–human mass alignment is a separate cache-dependent analysis.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN_A = ROOT / "data" / "annotations" / "basil_blind_annotations_annA.json"
ANN_B = ROOT / "data" / "annotations" / "basil_blind_annotations_annB.json"


def load(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "annotations" in data:
        data = data["annotations"]
    return data


def norm_present(v):
    v = (v or "").strip().lower()
    if v in {"yes", "y", "true", "1"}:
        return "yes"
    if v in {"no", "n", "false", "0"}:
        return "no"
    return v


def norm_type(v):
    v = (v or "").strip().lower()
    aliases = {
        "lex": "lexical",
        "lexical": "lexical",
        "info": "informational",
        "informational": "informational",
        "both": "both",
        "none": "none",
        "": "",
    }
    return aliases.get(v, v)


def cohen_kappa(y1, y2, labels):
    # simple sklearn-free κ
    from collections import Counter

    n = len(y1)
    assert n == len(y2) and n > 0
    agree = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    if pe >= 1.0:
        return 1.0
    return (agree - pe) / (1 - pe)


def main() -> None:
    a = {r["item_id"]: r for r in load(ANN_A)}
    b = {r["item_id"]: r for r in load(ANN_B)}
    ids = sorted(set(a) & set(b))
    print(f"n_items={len(ids)} annA={len(a)} annB={len(b)}")
    assert len(ids) == 120

    pa = [norm_present(a[i]["bias_present"]) for i in ids]
    pb = [norm_present(b[i]["bias_present"]) for i in ids]
    k_pres = cohen_kappa(pa, pb, ["yes", "no"])
    print(f"presence κ={k_pres:.3f} (paper ≈0.439)")

    # type on items where both have types (exclude missing)
    ta, tb, labs = [], [], set()
    for i in ids:
        x, y = norm_type(a[i].get("bias_type")), norm_type(b[i].get("bias_type"))
        if not x or not y:
            continue
        ta.append(x)
        tb.append(y)
        labs.update([x, y])
    k_type = cohen_kappa(ta, tb, sorted(labs))
    print(f"type κ={k_type:.3f} on n={len(ta)} (paper ≈0.238)")
    assert len(ta) == 119 and abs(k_type - 0.23827266647558998) < 1e-12

    def mask(row):
        return {i for s in row.get("spans", []) for i in range(int(s["start"]), int(s["end"]))}

    scores = []
    for i in ids:
        ma, mb = mask(a[i]), mask(b[i])
        scores.append(2 * len(ma & mb) / (len(ma) + len(mb)) if ma or mb else 1.0)
    span_f1 = sum(scores) / len(scores)
    print(f"recorded-mask span soft-F1={span_f1:.3f} n={len(scores)} (both empty=1; one empty=0)")
    assert abs(span_f1 - 0.4757576497352983) < 1e-12

    yes_empty = sum(
        1
        for i in ids
        if norm_present(b[i]["bias_present"]) == "yes" and not (b[i].get("spans") or [])
    )
    print(f"annB yes-without-local-span={yes_empty} (paper 26)")
    assert yes_empty == 26 and abs(k_pres - 0.4394160583941607) < 1e-12

    # Cross-check packaged summary if present
    hh = ROOT / "caches" / "rq3_human" / "hh_agreement_summary.json"
    if hh.exists():
        blob = hh.read_text()
        print("packaged hh_agreement_summary present; contains 0.439:", "0.439" in blob)


if __name__ == "__main__":
    main()
