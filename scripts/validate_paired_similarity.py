#!/usr/bin/env python3
"""Validate paired attribution similarity (Jaccard@k / cosine).

Reconstructs M1 definitions, diagnoses top-k saturation, runs k-sensitivity,
length-relative top-p, and conditional random-set null baselines.
Does not modify caches. Seed=7 throughout.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "caches" / "rq4_similarity" / "recompute"
SEED = 7
N_NULL = 200  # Monte Carlo draws per sentence for random-set baseline

BABE = {
    "biasdetector": ROOT / "caches" / "shap_babe" / "shap_samples_biasdetector.jsonl",
    "daroberta": ROOT / "caches" / "shap_babe" / "shap_samples_daroberta.jsonl",
    "deberta": ROOT / "caches" / "shap_babe" / "shap_samples_deberta.jsonl",
}
BASIL = {
    "biasdetector": ROOT / "caches" / "shap_basil" / "samples_biasdetector.jsonl",
    "daroberta": ROOT / "caches" / "shap_basil" / "samples_daroberta.jsonl",
    "deberta": ROOT / "caches" / "shap_basil" / "samples_deberta.jsonl",
}

PUNCT = '.,!?;:"()[]{}'


def load_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def babe_sid(text: str) -> str:
    return "babe:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def basil_sid(r: dict) -> str:
    return f"basil:{r['triplet_uuid']}|{int(r['outlet_idx'])}|{int(r['sentence_idx'])}"


def pred_type(gold: int, pred: int) -> str:
    if gold == 1 and pred == 1:
        return "TP"
    if gold == 0 and pred == 1:
        return "FP"
    if gold == 0 and pred == 0:
        return "TN"
    return "FN"


def norm_word(w: str) -> str:
    return w.lower().strip(PUNCT)


def word_occ_list(r: dict) -> List[Tuple[str, float]]:
    """Occurrence list as stored in word_attribs (no dedup)."""
    out = []
    for wa in r.get("word_attribs") or []:
        w = (wa.get("word") or "").strip()
        if not w:
            continue
        out.append((w, float(wa["shap"])))
    return out


def eligible_types(r: dict) -> Dict[str, float]:
    """Unique lowercased surfaces → sum |SHAP| over occurrences (bag)."""
    bag: Dict[str, float] = defaultdict(float)
    for w, s in word_occ_list(r):
        t = norm_word(w)
        if t:
            bag[t] += abs(s)
    return dict(bag)


def top_k_words_m1(r: dict, k: int = 20) -> Set[str]:
    """Exact M1 definition: rank occurrences by |SHAP|, take first k, set-dedup."""
    wa = sorted(r.get("word_attribs") or [], key=lambda x: abs(x["shap"]), reverse=True)
    return {norm_word(w["word"]) for w in wa[:k] if (w.get("word") or "").strip()}


def top_k_types_by_abs(r: dict, k: int) -> Set[str]:
    """Alternative: rank unique types by aggregated |SHAP|, take min(k, n_types)."""
    bag = eligible_types(r)
    ranked = sorted(bag.items(), key=lambda kv: kv[1], reverse=True)
    return {t for t, _ in ranked[:k]}


def top_frac_types(r: dict, frac: float = 0.2) -> Set[str]:
    """Top ceil(frac * n_types) types by aggregated |SHAP| (at least 1 if nonempty)."""
    bag = eligible_types(r)
    if not bag:
        return set()
    k = max(1, int(math.ceil(frac * len(bag))))
    ranked = sorted(bag.items(), key=lambda kv: kv[1], reverse=True)
    return {t for t, _ in ranked[:k]}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return float("nan")
    u = a | b
    return len(a & b) / len(u) if u else float("nan")


def cosine_abs_aligned(ra: dict, rb: dict) -> float:
    """Exact M1 cosine: bags of abs SHAP by type; L1-normalize; cosine on union."""

    def bag(r):
        b: Dict[str, float] = defaultdict(float)
        for wa in r.get("word_attribs") or []:
            w = norm_word(wa.get("word") or "")
            if w:
                b[w] += abs(float(wa["shap"]))
        return b

    ba, bb = bag(ra), bag(rb)
    keys = set(ba) | set(bb)
    if not keys:
        return float("nan")
    va = [ba.get(k, 0.0) for k in keys]
    vb = [bb.get(k, 0.0) for k in keys]
    sa, sb = sum(va), sum(vb)
    if sa <= 0 or sb <= 0:
        return float("nan")
    va = [x / sa for x in va]
    vb = [x / sb for x in vb]
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    return dot / (na * nb) if na and nb else float("nan")


def quantiles(xs: Sequence[float], qs=(0.0, 0.25, 0.5, 0.75, 1.0)) -> Dict[str, float]:
    ys = sorted(float(x) for x in xs if x == x)
    if not ys:
        return {f"q{int(q*100)}": float("nan") for q in qs}
    out = {}
    n = len(ys)
    for q in qs:
        if q <= 0:
            out[f"q{int(q*100)}"] = ys[0]
        elif q >= 1:
            out[f"q{int(q*100)}"] = ys[-1]
        else:
            # nearest-rank style matching M1 median (len//2 for 0.5 on 0-index sorted)
            idx = int(round(q * (n - 1)))
            out[f"q{int(q*100)}"] = ys[idx]
    return out


def median(xs: Sequence[float]) -> float:
    ys = sorted(x for x in xs if x == x)
    if not ys:
        return float("nan")
    return ys[len(ys) // 2]  # M1 convention


def bootstrap_ci_median(
    xs: Sequence[float], n_boot: int = 2000, seed: int = SEED
) -> Tuple[float, float, float]:
    ys = [x for x in xs if x == x]
    if not ys:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    boots = []
    n = len(ys)
    for _ in range(n_boot):
        sample = [ys[rng.randrange(n)] for _ in range(n)]
        boots.append(median(sample))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    return median(ys), lo, hi


def expected_jaccard_hypergeometric(n: int, k1: int, k2: int) -> float:
    """E[|A∩B|/|A∪B|] under uniform random A,B of sizes k1,k2 from n types.

    Exact expectation via distribution of X=|A∩B| ~ Hypergeometric(N=n, K=k1, draws=k2):
    E[X/(k1+k2-X)] = sum P(X=x) * x/(k1+k2-x) for x where denom>0.
    """
    if n <= 0 or k1 <= 0 or k2 <= 0:
        return float("nan")
    k1, k2 = min(k1, n), min(k2, n)
    # Hypergeometric: population n, success states k1, draw k2 → X = intersection size
    xmin = max(0, k1 + k2 - n)
    xmax = min(k1, k2)

    def comb(a: int, b: int) -> float:
        if b < 0 or b > a:
            return 0.0
        return float(math.comb(a, b))

    denom_total = comb(n, k2)
    if denom_total <= 0:
        return float("nan")
    exp = 0.0
    for x in range(xmin, xmax + 1):
        # P(X=x) = C(k1,x)*C(n-k1,k2-x)/C(n,k2)
        px = comb(k1, x) * comb(n - k1, k2 - x) / denom_total
        union = k1 + k2 - x
        if union > 0:
            exp += px * (x / union)
    return exp


def monte_carlo_random_jaccard(
    vocab: Sequence[str], k1: int, k2: int, n_draw: int, rng: random.Random
) -> float:
    """Mean Jaccard of random sets of sizes k1,k2 from vocab (without replacement)."""
    n = len(vocab)
    if n == 0 or k1 <= 0 or k2 <= 0:
        return float("nan")
    k1, k2 = min(k1, n), min(k2, n)
    vals = []
    for _ in range(n_draw):
        a = set(rng.sample(list(vocab), k1))
        b = set(rng.sample(list(vocab), k2))
        vals.append(jaccard(a, b))
    return sum(vals) / len(vals) if vals else float("nan")


def write_csv(path: Path, rows: List[dict], fields: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def index_caches(paths: Dict[str, Path], sid_fn) -> Dict[str, Dict[str, dict]]:
    by_sid = {m: {} for m in paths}
    for m, p in paths.items():
        for r in load_jsonl(p):
            by_sid[m][sid_fn(r)] = r
    return by_sid


def pair_rows_basil(by_sid: Dict[str, Dict[str, dict]]) -> List[dict]:
    inter = set(by_sid["biasdetector"]) & set(by_sid["daroberta"])
    rows = []
    for sid in sorted(inter):
        ra = by_sid["biasdetector"][sid]
        rb = by_sid["daroberta"][sid]
        assert ra["gold"] == rb["gold"]
        occ_a, occ_b = word_occ_list(ra), word_occ_list(rb)
        types_a, types_b = eligible_types(ra), eligible_types(rb)
        # Prefer BD type count for "sentence eligible types" (same text; bags may differ
        # slightly if aggregation differs — use union of surfaces present in either)
        vocab_union = sorted(set(types_a) | set(types_b))
        vocab_inter = sorted(set(types_a) & set(types_b))
        # For null: each model samples from its own eligible type vocabulary
        # (types with any attribution entry after norm). Also report BD-only n.
        n_occ_bd, n_occ_dr = len(occ_a), len(occ_b)
        n_type_bd, n_type_dr = len(types_a), len(types_b)
        n_type_union = len(vocab_union)

        tk20_a = top_k_words_m1(ra, 20)
        tk20_b = top_k_words_m1(rb, 20)
        # saturation: top-20 set equals all eligible types for that model
        sat_bd = int(tk20_a == set(types_a.keys()) and n_type_bd > 0)
        sat_dr = int(tk20_b == set(types_b.keys()) and n_type_dr > 0)
        both_sat = int(sat_bd and sat_dr)

        row = {
            "canonical_id": sid,
            "gold": ra["gold"],
            "pred_bd": ra["pred"],
            "pred_dr": rb["pred"],
            "pred_type_bd": pred_type(ra["gold"], ra["pred"]),
            "pred_type_dr": pred_type(rb["gold"], rb["pred"]),
            "same_cell": int(
                pred_type(ra["gold"], ra["pred"]) == pred_type(rb["gold"], rb["pred"])
            ),
            "n_occ_bd": n_occ_bd,
            "n_occ_dr": n_occ_dr,
            "n_type_bd": n_type_bd,
            "n_type_dr": n_type_dr,
            "n_type_union": n_type_union,
            "n_type_inter": len(vocab_inter),
            "top20_set_size_bd": len(tk20_a),
            "top20_set_size_dr": len(tk20_b),
            "sat_bd_k20": sat_bd,
            "sat_dr_k20": sat_dr,
            "both_sat_k20": both_sat,
            "jaccard20_m1": jaccard(tk20_a, tk20_b),
            "cosine_abs_m1": cosine_abs_aligned(ra, rb),
            "shared_fp": int(ra["gold"] == 0 and ra["pred"] == 1 and rb["pred"] == 1),
            "shared_fn": int(ra["gold"] == 1 and ra["pred"] == 0 and rb["pred"] == 0),
        }
        rows.append(row)
    return rows


def summarize_subset(name: str, rows: List[dict]) -> Dict[str, Any]:
    def col(key):
        return [r[key] for r in rows if key in r]

    n = len(rows)
    out: Dict[str, Any] = {"subset": name, "n": n}
    for key in (
        "n_occ_bd",
        "n_type_bd",
        "n_type_union",
        "top20_set_size_bd",
        "top20_set_size_dr",
        "jaccard20_m1",
        "cosine_abs_m1",
    ):
        if not rows or key not in rows[0]:
            continue
        qs = quantiles(col(key))
        out[f"{key}_median"] = qs["q50"]
        out[f"{key}_q25"] = qs["q25"]
        out[f"{key}_q75"] = qs["q75"]
        out[f"{key}_min"] = qs["q0"]
        out[f"{key}_max"] = qs["q100"]

    n_type = col("n_type_bd")  # BD eligible unique words as primary length proxy
    for thr in (5, 10, 20):
        out[f"pct_n_type_bd_le_{thr}"] = (
            100.0 * sum(1 for x in n_type if x <= thr) / n if n else float("nan")
        )
    if rows and "both_sat_k20" in rows[0]:
        out["pct_both_sat_k20"] = (
            100.0 * sum(r.get("both_sat_k20", 0) for r in rows) / n if n else float("nan")
        )
    if rows and "sat_bd_k20" in rows[0]:
        out["pct_sat_bd_k20"] = (
            100.0 * sum(r.get("sat_bd_k20", 0) for r in rows) / n if n else float("nan")
        )
        out["pct_sat_dr_k20"] = (
            100.0 * sum(r.get("sat_dr_k20", 0) for r in rows) / n if n else float("nan")
        )
    if rows and "top20_set_size_bd" in rows[0]:
        out["pct_set_size_bd_lt_20"] = (
            100.0 * sum(1 for r in rows if r["top20_set_size_bd"] < 20) / n if n else float("nan")
        )
        out["pct_set_size_dr_lt_20"] = (
            100.0 * sum(1 for r in rows if r["top20_set_size_dr"] < 20) / n if n else float("nan")
        )
    med, lo, hi = bootstrap_ci_median(col("jaccard20_m1"))
    out["jaccard20_median"] = med
    out["jaccard20_ci_lo"] = lo
    out["jaccard20_ci_hi"] = hi
    medc, loc, hic = bootstrap_ci_median(col("cosine_abs_m1"))
    out["cosine_median"] = medc
    out["cosine_ci_lo"] = loc
    out["cosine_ci_hi"] = hic
    return out


def jaccard_by_length_bin(rows: List[dict]) -> List[dict]:
    bins = [(1, 10), (11, 20), (21, 30), (31, 50), (51, 10_000)]
    out = []
    for lo, hi in bins:
        sub = [r for r in rows if lo <= r["n_type_bd"] <= hi]
        if not sub:
            continue
        js = [r["jaccard20_m1"] for r in sub]
        out.append(
            {
                "n_type_bd_bin": f"{lo}-{hi if hi < 10_000 else 'inf'}",
                "n": len(sub),
                "median_jaccard20": median(js),
                "mean_jaccard20": sum(js) / len(js),
                "pct_both_sat_k20": 100.0 * sum(r["both_sat_k20"] for r in sub) / len(sub),
            }
        )
    return out


def sensitivity_and_null(
    by_sid: Dict[str, Dict[str, dict]],
    sids: Iterable[str],
    subset_name: str,
) -> Tuple[List[dict], List[dict]]:
    """Per-k sensitivity + null baselines for a SID list."""
    sens_rows = []
    sentence_detail = []
    rng = random.Random(SEED)

    ks = [3, 5, 10, 20]
    for sid in sorted(sids):
        ra = by_sid["biasdetector"][sid]
        rb = by_sid["daroberta"][sid]
        types_a = eligible_types(ra)
        types_b = eligible_types(rb)
        vocab_a = list(types_a.keys())
        vocab_b = list(types_b.keys())
        # Shared null vocabulary: union (conservative) AND intersection (stricter)
        vocab_union = sorted(set(vocab_a) | set(vocab_b))
        n_union = len(vocab_union)

        detail = {
            "subset": subset_name,
            "canonical_id": sid,
            "n_type_bd": len(vocab_a),
            "n_type_dr": len(vocab_b),
            "n_type_union": n_union,
            "cosine_abs": cosine_abs_aligned(ra, rb),
            "shared_fp": int(ra["gold"] == 0 and ra["pred"] == 1 and rb["pred"] == 1),
            "shared_fn": int(ra["gold"] == 1 and ra["pred"] == 0 and rb["pred"] == 0),
        }

        for k in ks:
            sa = top_k_words_m1(ra, k)
            sb = top_k_words_m1(rb, k)
            jac = jaccard(sa, sb)
            # saturation if either set equals that model's full type inventory
            sat_a = int(sa == set(vocab_a) and len(vocab_a) > 0)
            sat_b = int(sb == set(vocab_b) and len(vocab_b) > 0)
            k1, k2 = len(sa), len(sb)
            # Conditional null: sample sets of observed sizes from BD/DR vocabs separately
            # then Jaccard — but for fair shared-vocab null use union with sizes k1,k2
            exp_analytic = expected_jaccard_hypergeometric(n_union, k1, k2)
            # Monte Carlo with fixed seed stream (reproducible per sid+k)
            local = random.Random(rng.randrange(1 << 30))
            exp_mc = monte_carlo_random_jaccard(vocab_union, k1, k2, N_NULL, local)
            excess = jac - exp_mc if jac == jac and exp_mc == exp_mc else float("nan")

            detail[f"jac_k{k}"] = jac
            detail[f"set_size_bd_k{k}"] = k1
            detail[f"set_size_dr_k{k}"] = k2
            detail[f"both_sat_k{k}"] = int(sat_a and sat_b)
            detail[f"exp_jac_analytic_k{k}"] = exp_analytic
            detail[f"exp_jac_mc_k{k}"] = exp_mc
            detail[f"excess_jac_mc_k{k}"] = excess

        # length-relative: top 20% of each model's types by aggregated |SHAP|
        sa_p = top_frac_types(ra, 0.2)
        sb_p = top_frac_types(rb, 0.2)
        jac_p = jaccard(sa_p, sb_p)
        k1p, k2p = len(sa_p), len(sb_p)
        local = random.Random(rng.randrange(1 << 30))
        exp_p = monte_carlo_random_jaccard(vocab_union, k1p, k2p, N_NULL, local)
        detail["jac_top20pct"] = jac_p
        detail["set_size_bd_top20pct"] = k1p
        detail["set_size_dr_top20pct"] = k2p
        detail["exp_jac_mc_top20pct"] = exp_p
        detail["excess_jac_mc_top20pct"] = (
            jac_p - exp_p if jac_p == jac_p and exp_p == exp_p else float("nan")
        )
        sentence_detail.append(detail)

    # aggregate sensitivity table
    for label, key_jac, key_sat, key_exp, key_exc in [
        *[
            (
                f"k={k}",
                f"jac_k{k}",
                f"both_sat_k{k}",
                f"exp_jac_mc_k{k}",
                f"excess_jac_mc_k{k}",
            )
            for k in ks
        ],
        (
            "top20pct_types",
            "jac_top20pct",
            None,
            "exp_jac_mc_top20pct",
            "excess_jac_mc_top20pct",
        ),
    ]:
        js = [d[key_jac] for d in sentence_detail]
        med, lo, hi = bootstrap_ci_median(js)
        exs = [d[key_exc] for d in sentence_detail]
        med_e, lo_e, hi_e = bootstrap_ci_median(exs)
        exps = [d[key_exp] for d in sentence_detail]
        row = {
            "subset": subset_name,
            "definition": label,
            "n": len(sentence_detail),
            "median_jaccard": med,
            "jaccard_ci_lo": lo,
            "jaccard_ci_hi": hi,
            "median_exp_random_jaccard": median(exps),
            "median_excess_over_random": med_e,
            "excess_ci_lo": lo_e,
            "excess_ci_hi": hi_e,
            "pct_both_saturated": (
                100.0 * sum(d[key_sat] for d in sentence_detail) / len(sentence_detail)
                if key_sat
                else float("nan")
            ),
        }
        sens_rows.append(row)

    return sens_rows, sentence_detail


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # --- Phase 1 audit notes written as JSON ---
    audit = {
        "code": "scripts/arr_m1/run_paired_alignment.py",
        "functions": {
            "top_k_words": (
                "Sort word_attribs occurrences by |shap| desc; take first k "
                "occurrences; map to lowercased punct-stripped strings; SET dedup "
                "AFTER truncation. Set size may be <k if duplicates or short sentences."
            ),
            "jaccard": "|A∩B|/|A∪B|; NaN if both empty",
            "cosine_abs_aligned": (
                "Bag over ALL types (not top-20): sum |shap| per normalized type; "
                "L1-normalize each bag; cosine on union keys. Absolute SHAP only."
            ),
        },
        "pairing": {
            "BASIL": "basil:{triplet_uuid}|{outlet_idx}|{sentence_idx}",
            "BABE": "babe:sha256(text)[:16]",
            "shared_FP": "gold=0 & pred_bd=1 & pred_dr=1",
            "shared_FN": "gold=1 & pred_bd=0 & pred_dr=0",
        },
        "zero_attribution": "Included in top-k only if among top-k |shap| ranks (rare).",
        "special_tokens": "Whatever appears in word_attribs; no explicit special-token filter in top_k_words.",
        "published_match": True,
    }

    by_basil = index_caches(BASIL, basil_sid)
    by_babe = index_caches(BABE, lambda r: babe_sid(r["text"]))

    basil_rows = pair_rows_basil(by_basil)
    write_csv(OUT / "basil_bd_dr_sentence_diagnostics.csv", basil_rows)

    subsets = {
        "bd∩dr_all": basil_rows,
        "shared_FP": [r for r in basil_rows if r["shared_fp"] == 1],
        "shared_FN": [r for r in basil_rows if r["shared_fn"] == 1],
    }
    sat_summary = [summarize_subset(name, rows) for name, rows in subsets.items()]
    write_csv(OUT / "basil_saturation_summary.csv", sat_summary)

    length_bins = []
    for name, rows in subsets.items():
        for b in jaccard_by_length_bin(rows):
            length_bins.append({"subset": name, **b})
    write_csv(OUT / "basil_jaccard_by_length_bin.csv", length_bins)

    # Sensitivity + null for each subset
    all_sens = []
    all_detail = []
    for name, rows in subsets.items():
        sids = [r["canonical_id"] for r in rows]
        sens, detail = sensitivity_and_null(by_basil, sids, name)
        all_sens.extend(sens)
        all_detail.extend(detail)
    write_csv(OUT / "basil_topk_sensitivity_null.csv", all_sens)
    write_csv(OUT / "basil_sentence_topk_null_detail.csv", all_detail)

    # Secondary: BABE BD∩DR
    babe_inter = set(by_babe["biasdetector"]) & set(by_babe["daroberta"])
    babe_rows = []
    for sid in sorted(babe_inter):
        ra, rb = by_babe["biasdetector"][sid], by_babe["daroberta"][sid]
        types_a, types_b = eligible_types(ra), eligible_types(rb)
        tk_a, tk_b = top_k_words_m1(ra, 20), top_k_words_m1(rb, 20)
        babe_rows.append(
            {
                "canonical_id": sid,
                "n_type_bd": len(types_a),
                "n_type_dr": len(types_b),
                "top20_set_size_bd": len(tk_a),
                "top20_set_size_dr": len(tk_b),
                "both_sat_k20": int(
                    tk_a == set(types_a) and tk_b == set(types_b) and len(types_a) > 0
                ),
                "jaccard20_m1": jaccard(tk_a, tk_b),
                "cosine_abs_m1": cosine_abs_aligned(ra, rb),
                "shared_fp": int(ra["gold"] == 0 and ra["pred"] == 1 and rb["pred"] == 1),
                "shared_fn": int(ra["gold"] == 1 and ra["pred"] == 0 and rb["pred"] == 0),
            }
        )
    write_csv(OUT / "babe_bd_dr_sentence_diagnostics.csv", babe_rows)
    babe_summary = [summarize_subset("BABE_bd∩dr", babe_rows)]
    if any(r["shared_fp"] for r in babe_rows):
        babe_summary.append(
            summarize_subset("BABE_shared_FP", [r for r in babe_rows if r["shared_fp"]])
        )
    write_csv(OUT / "babe_saturation_summary.csv", babe_summary)

    # BASIL all3 BD–DR on three-model intersection
    all3 = (
        set(by_basil["biasdetector"])
        & set(by_basil["daroberta"])
        & set(by_basil["deberta"])
    )
    all3_rows = [r for r in basil_rows if r["canonical_id"] in all3]
    write_csv(
        OUT / "basil_all3_saturation_summary.csv",
        [summarize_subset("BASIL_all3_bd∩dr", all3_rows)],
    )

    # Verify published numbers
    pub = {
        "bd∩dr_all": (371, 0.762, 0.820),
        "shared_FP": (112, 0.818, 0.855),
        "shared_FN": (104, 0.727, 0.781),
    }
    verify = {}
    for name, (n, j, c) in pub.items():
        rows = subsets[name]
        verify[name] = {
            "n_match": len(rows) == n,
            "n": len(rows),
            "median_jaccard": median([r["jaccard20_m1"] for r in rows]),
            "median_cosine": median([r["cosine_abs_m1"] for r in rows]),
            "jaccard_rounds_to_published": round(median([r["jaccard20_m1"] for r in rows]), 3)
            == j,
            "cosine_rounds_to_published": round(median([r["cosine_abs_m1"] for r in rows]), 3)
            == c,
        }

    # Analytic vs MC check on a few sentences
    check_sid = subsets["bd∩dr_all"][0]["canonical_id"]
    ra = by_basil["biasdetector"][check_sid]
    rb = by_basil["daroberta"][check_sid]
    sa, sb = top_k_words_m1(ra, 20), top_k_words_m1(rb, 20)
    n_u = len(set(eligible_types(ra)) | set(eligible_types(rb)))
    analytic = expected_jaccard_hypergeometric(n_u, len(sa), len(sb))
    mc = monte_carlo_random_jaccard(
        sorted(set(eligible_types(ra)) | set(eligible_types(rb))),
        len(sa),
        len(sb),
        2000,
        random.Random(SEED),
    )

    meta = {
        "seed": SEED,
        "n_null_draws": N_NULL,
        "audit": audit,
        "published_verification": verify,
        "null_definition": (
            "For each sentence and k: let S_bd, S_dr be M1 top-k sets (sizes k1,k2). "
            "Eligible vocabulary V = union of normalized types in BD and DR word_attribs. "
            "Random baseline: draw A,B uniformly without replacement from V with |A|=k1, "
            "|B|=k2; Jaccard = |A∩B|/|A∪B|. Report Monte Carlo mean over N_NULL draws "
            "(seeded). Analytic E[J] via Hypergeometric intersection when sampling both "
            "from the same V. Excess = observed Jaccard − MC expected Jaccard. "
            "Cosine is separate (full-bag L1 |SHAP|)."
        ),
        "analytic_vs_mc_spotcheck": {
            "sid": check_sid,
            "n_union": n_u,
            "k1": len(sa),
            "k2": len(sb),
            "analytic_E_jaccard": analytic,
            "mc_mean_jaccard_2000": mc,
        },
        "saturation_summary": sat_summary,
        "sensitivity_null_summary": all_sens,
    }
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    print("[m4e9a] wrote", OUT)
    print("[m4e9a] published verify", json.dumps(verify, indent=2))
    print("[m4e9a] saturation")
    for s in sat_summary:
        print(
            f"  {s['subset']}: n={s['n']} jac={s['jaccard20_median']:.3f} "
            f"n_type_med={s['n_type_bd_median']} "
            f"%type<=20={s['pct_n_type_bd_le_20']:.1f} "
            f"%both_sat={s['pct_both_sat_k20']:.1f}"
        )
    print("[m4e9a] sensitivity (all / FP / FN) k=5,10,20 + top20%")
    for row in all_sens:
        if row["definition"] in ("k=5", "k=10", "k=20", "top20pct_types"):
            print(
                f"  {row['subset']:12} {row['definition']:14} "
                f"jac={row['median_jaccard']:.3f} "
                f"exp={row['median_exp_random_jaccard']:.3f} "
                f"exc={row['median_excess_over_random']:.3f} "
                f"sat%={row['pct_both_saturated']}"
            )


if __name__ == "__main__":
    main()
