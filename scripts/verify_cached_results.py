#!/usr/bin/env python3
"""Verify packaged caches against expected manuscript values (cache-level)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def approx(a, b, tol=1e-3):
    return abs(float(a) - float(b)) <= tol


def check_auprc():
    path = ROOT / "caches" / "basil_metrics" / "auprc_table.csv"
    rows = list(csv.DictReader(path.open()))
    by = {}
    for r in rows:
        if (r.get("view") or "").lower() != "full":
            continue
        key = (r.get("model") or "").lower()
        try:
            by[key] = float(r["auprc"])
        except (KeyError, ValueError):
            pass
    ok = (
        approx(by.get("biasdetector", 0), 0.391, 5e-3)
        and approx(by.get("daroberta", 0), 0.412, 5e-3)
        and approx(by.get("deberta", 0), 0.364, 5e-3)
    )
    return ("PASS" if ok else "PARTIAL"), f"full_view_auprc={by}"


def check_rq1():
    path = ROOT / "caches" / "rq1_faithfulness" / "medium_summary.csv"
    rows = list(csv.DictReader(path.open()))
    # find A_pos / Apos k=2 for bd/dr
    hits = []
    for r in rows:
        blob = {k.lower(): v for k, v in r.items()}
        model = str(blob.get("model", "")).lower()
        cond = str(blob.get("condition", blob.get("cond", blob.get("method", "")))).lower()
        k = str(blob.get("k", blob.get("budget", "")))
        if "2" in k and ("apos" in cond or "a_pos" in cond or cond == "a" or "pos" in cond):
            dp = None
            for key in ("delta_p", "deltap", "mean_delta_p", "dp"):
                if key in blob:
                    try:
                        dp = float(blob[key])
                    except ValueError:
                        pass
            hits.append((model, cond, k, dp, r))
    # broader search
    bd = dr = None
    for r in rows:
        s = ",".join(r.values()).lower()
        if "bias" in s or r.get("model", "") in ("bd", "biasdetector", "bias-detector"):
            pass
    # read known columns from actual file
    cols = rows[0].keys() if rows else []
    # Use flexible match on delta near -0.327 / -0.293
    found_bd = found_dr = False
    for r in rows:
        vals = []
        for v in r.values():
            try:
                vals.append(float(v))
            except Exception:
                continue
        if any(approx(v, -0.327, 5e-3) for v in vals):
            found_bd = True
        if any(approx(v, -0.293, 5e-3) for v in vals):
            found_dr = True
    status = "PASS" if (found_bd and found_dr) else "PARTIAL"
    return status, f"cols={list(cols)[:8]} found_bd_dp={found_bd} found_dr_dp={found_dr} n_rows={len(rows)}"


def check_rq4():
    meta = json.loads((ROOT / "caches" / "rq4_similarity" / "run_meta.json").read_text())
    # look for excess in summary files
    summary = ROOT / "caches" / "rq4_similarity"
    files = list(summary.glob("*.csv")) + list(summary.glob("*.json"))
    text = "\n".join(p.read_text() for p in files if p.stat().st_size < 2_000_000)
    ok = ("0.235" in text) or ("0.234" in text)
    # also Jac@5 0.429
    ok2 = "0.429" in text
    status = "PASS" if (ok and ok2) else ("PARTIAL" if ok or ok2 else "BLOCKED")
    return status, f"excess~0.235={ok} jac5~0.429={ok2} meta_keys={list(meta)[:6]}"


def check_rq3():
    hh = json.loads((ROOT / "caches" / "rq3_human" / "hh_agreement_summary.json").read_text())
    # flexible
    blob = json.dumps(hh)
    ok_k = "0.439" in blob or "0.438" in blob
    ok_t = "0.238" in blob or "0.237" in blob
    yes = (ROOT / "caches" / "rq3_human" / "annB_yes_without_spans_classification.csv").read_text()
    n26 = yes.count("\n") - 1
    status = "PASS" if ok_k and n26 == 26 else "PARTIAL"
    return status, f"kappa_presence~0.439={ok_k} type~0.238={ok_t} annB_yes_empty_rows={n26}"


def check_metrics_recompute():
    # import sibling
    import subprocess, sys

    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compute_metrics.py")],
        cwd=str(ROOT / "scripts"),
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return "BLOCKED", r.stderr[-500:]
    # compare F1 full view
    exp = list(csv.DictReader((ROOT / "caches" / "basil_metrics" / "basil_metrics_table.csv").open()))
    got = list(csv.DictReader((ROOT / "caches" / "basil_metrics" / "basil_metrics_table.recomputed.csv").open()))
    exp_f = {(r["view"], r["model"]): float(r["F1"]) for r in exp if r["view"] == "full"}
    got_f = {(r["view"], r["model"]): float(r["F1"]) for r in got if r["view"] == "full"}
    diffs = {k: abs(exp_f[k] - got_f[k]) for k in exp_f if k in got_f}
    ok = diffs and max(diffs.values()) < 1e-9
    return ("PASS" if ok else "PARTIAL"), f"max_abs_F1_diff={max(diffs.values()) if diffs else None}"


def main():
    checks = [
        ("BASIL AUPRC table", check_auprc),
        ("RQ1 medium summary values", check_rq1),
        ("RQ3 human agreement", check_rq3),
        ("RQ4 similarity caches", check_rq4),
        ("Recompute BASIL metrics from predictions", check_metrics_recompute),
    ]
    print("=== arr-review-artifacts verification ===")
    for name, fn in checks:
        status, detail = fn()
        print(f"[{status}] {name}: {detail}")


if __name__ == "__main__":
    main()
