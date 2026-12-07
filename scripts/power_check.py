"""Discriminating-power check on the development slice: can the design show the paper's ordering and resolve the endpoint?

Usage: environment/.venv/bin/python scripts/power_check.py results/baseline-dev results/power-check.json
"""
import glob
import json
import math
import os
import sys

from scipy import stats

TAU, MARGIN = 0.8, 0.007


def layer_mean(values):
    return sum(values) / len(values)


def main(dev_dir, out_path):
    nets = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(dev_dir, "trained-*.json")))]
    full, d = {0.0: [], 0.5: []}, {0.0: [], 0.5: []}
    for r in nets:
        full[r["drop"]].append(layer_mean([lay["q_full"] for lay in r["layers"]]))
        per_layer = []
        for lay in r["layers"]:
            arm = next(a for a in lay["arms"] if a["tau"] == TAU)
            per_layer.append(sum(arm["q_random"]) / len(arm["q_random"]) - arm["q_dedup"])
        d[r["drop"]].append(layer_mean(per_layer))

    def mean(x):
        return sum(x) / len(x)

    def sd(x):
        mu = mean(x)
        return math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1))

    gap = mean(full[0.5]) - mean(full[0.0])
    did = mean(d[0.5]) - mean(d[0.0])
    sd_full = max(sd(full[0.0]), sd(full[0.5]))
    sd_d = max(sd(d[0.0]), sd(d[0.5]))
    rows = []
    for n in range(3, 13):
        t = stats.t.ppf(0.975, 2 * n - 2)
        rows.append({"n_per_arm": n,
                     "ordering_t": gap / (sd_full * math.sqrt(2 / n)),
                     "did_halfwidth": t * sd_d * math.sqrt(2 / n)})
    smallest = next(r["n_per_arm"] for r in rows if r["did_halfwidth"] <= MARGIN and r["ordering_t"] > 3)
    out = {"tau": TAU, "margin": MARGIN, "dev_networks_per_arm": len(full[0.0]),
           "layer_mean_q_full": full, "layer_mean_d": d, "gap_full": gap, "did": did, "did_share_of_gap": did / gap,
           "sd_full_used": sd_full, "sd_d_used": sd_d, "sd_rule": "larger of the two arm SDs, applied to both arms",
           "table": rows, "smallest_n_per_arm": smallest}
    with open(out_path, "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(*sys.argv[1:3])
