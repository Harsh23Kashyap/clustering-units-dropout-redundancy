"""Primary analysis registered in PROTOCOL.md. Reads results/extension/*.json, writes results/extension-analysis.json.

Usage: environment/.venv/bin/python scripts/analyze_extension.py [--in results/extension] [--out results/extension-analysis.json]
"""
import argparse
import glob
import json
import math
import os
import sys

from scipy import stats

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, "src"))
sys.path.insert(0, os.path.join(PKG, "..", "..", "toolkit"))
from prt import integrity  # noqa: E402

import cohort  # noqa: E402


def mean(x):
    return sum(x) / len(x)


def welch(a, b):
    """Mean of a minus mean of b with a Welch 95% interval."""
    va, vb = stats.tvar(a) / len(a), stats.tvar(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else len(a) + len(b) - 2
    t = stats.t.ppf(0.975, df)
    diff = mean(a) - mean(b)
    return {"diff": diff, "se": se, "df": df, "ci95": [diff - t * se, diff + t * se]}


def network_values(rec, tau):
    d, red = [], []
    for lay in rec["layers"]:
        arm = next(a for a in lay["arms"] if a["tau"] == tau)
        d.append(mean(arm["q_random"]) - arm["q_dedup"])
        red.append(arm["redundancy_index"])
    return {"q_full": mean([lay["q_full"] for lay in rec["layers"]]), "d": mean(d), "redundancy": mean(red),
            "q_full_layers": [lay["q_full"] for lay in rec["layers"]], "d_layers": d}


def decide(did, gap, margin):
    lo, hi = did["ci95"]
    if lo > 0 and did["diff"] >= 0.5 * gap["diff"]:
        return "supports the redundancy reading"
    if lo > 0:
        return "partial: deduplication removes some but less than half of the dropout gap"
    if -margin <= lo and hi <= margin:
        return "tie: near-duplicates above the threshold do not carry the dropout effect"
    return "inconclusive"


def decision(vals, did, gap, margin):
    if min(len(v) for v in vals.values()) < len(cohort.RUNS) - 2:
        return "inconclusive: more than 2 networks excluded in an arm"
    if gap["ci95"][0] <= 0:
        return "not interpretable: the dropout ordering was not reproduced in the cohort"
    return decide(did, gap, margin)


def has_nan(rec, tau):
    for lay in rec["layers"]:
        arm = next(a for a in lay["arms"] if a["tau"] == tau)
        if any(math.isnan(q) for q in [lay["q_full"], arm["q_dedup"], *arm["q_random"]]):
            return True
    return False


def analyze(records, tau=cohort.TAU, margin=cohort.MARGIN):
    trained = [r for r in records if r["trained"]]
    accurate = [r for r in trained if r["test_acc"] >= cohort.MIN_TEST_ACC]
    kept = [r for r in accurate if not has_nan(r, tau)]
    vals = {drop: [network_values(r, tau) for r in kept if r["drop"] == drop] for drop in cohort.DROPS}
    lo_drop, hi_drop = cohort.DROPS
    gap = welch([v["q_full"] for v in vals[hi_drop]], [v["q_full"] for v in vals[lo_drop]])
    did = welch([v["d"] for v in vals[hi_drop]], [v["d"] for v in vals[lo_drop]])
    mech = welch([v["redundancy"] for v in vals[hi_drop]], [v["redundancy"] for v in vals[lo_drop]])
    untrained = [mean([lay["q_full"] for lay in r["layers"]]) for r in records if not r["trained"]]
    return {
        "tau": tau, "margin": margin,
        "n_trained": len(trained), "n_excluded_low_accuracy": len(trained) - len(accurate),
        "n_excluded_nan": len(accurate) - len(kept),
        "n_per_arm": {str(k): len(v) for k, v in vals.items()},
        "per_network": {str(k): v for k, v in vals.items()},
        "ordering_gap": gap, "ordering_reproduced": gap["ci95"][0] > 0,
        "mechanism_check": mech, "mechanism_holds": mech["ci95"][0] > 0,
        "primary_did": did, "did_share_of_gap": did["diff"] / gap["diff"] if gap["diff"] else float("nan"),
        "decision": decision(vals, did, gap, margin),
        "untrained_q_full": untrained,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(PKG, "results", "extension"))
    ap.add_argument("--out", default=os.path.join(PKG, "results", "extension-analysis.json"))
    args = ap.parse_args(argv)
    changed = integrity.check_seal(PKG)
    if changed:
        raise SystemExit("refusing to analyze: sealed files changed: " + "; ".join(changed))
    records = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.inp, "*.json")))]
    out = {"primary": analyze(records), "sensitivity_tau": analyze(records, tau=cohort.SENSITIVITY_TAU)}
    with integrity.open_new(args.out) as f:
        json.dump(out, f, indent=1)
    print(out["primary"]["decision"])


if __name__ == "__main__":
    main()
