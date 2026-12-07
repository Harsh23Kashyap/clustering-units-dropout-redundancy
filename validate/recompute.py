"""Independent validator for the sealed cohort outputs.

Written from the raw network JSON files, PROTOCOL.md and the paper's definition of Q (section 3.2: A is S with its
diagonal set to zero, scaled to sum to one; Q(A, P) = Tr(P'AP) - Tr(P'A11'AP) for hard assignments P). It imports
no producer module and does not retrain or re-search anything.

Usage: environment/.venv/bin/python -B validate/recompute.py [--in results/extension]
       [--analysis results/amend-1/extension-analysis.json] [--out results/extension-validation.json]
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy import stats
from scipy.sparse.csgraph import connected_components

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MNIST = os.path.join(PKG, "..", "..", "cache", "datasets", "mnist")
MNIST_SHA256 = {  # FEASIBILITY.md
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
PARTIAL_SHA256 = "c04e86102260e9420ba7b1463b0f0fb2c6dffed5d8fe45bf40730df5e269c782"  # AMENDMENT-1.md
RUNS, UNTRAINED_RUNS, EXPOSED = list(range(100, 109)), [100, 101, 102], {0, 1, 900}
TAUS, PRIMARY_TAU, MARGIN, MIN_ACC = [0.8, 0.7], 0.8, 0.007, 0.8
Q_TOL = 1e-5  # stored values are float32; Q recomputed in float64
STAT_TOL = 1e-9


def expected_names():
    names = [f"trained-p{p}-run{r}.json" for p in ("0.0", "0.5") for r in RUNS]
    return sorted(names + [f"untrained-p0.0-run{r}.json" for r in UNTRAINED_RUNS])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def modularity(sim, ids):
    a = np.array(sim, dtype=float)
    np.fill_diagonal(a, 0.0)
    a = a / a.sum()
    ids = np.asarray(ids, dtype=int)
    p = np.zeros((len(ids), ids.max() + 1))
    p[np.arange(len(ids)), ids] = 1.0
    k = p.T @ a.sum(axis=1)
    return float(np.trace(p.T @ a @ p) - k @ k)


def dedup(sim_live, live, tau):
    edges = sim_live > tau
    np.fill_diagonal(edges, False)
    n_comp, label = connected_components(edges, directed=False)
    keep = sorted(int(live[np.flatnonzero(label == c).min()]) for c in range(n_comp))
    return keep, float(edges.any(axis=1).mean())


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = float(x.mean() - y.mean())
    half = float(stats.t.ppf(0.975, df)) * se
    return {"diff": diff, "se": se, "df": df, "ci95": [diff - half, diff + half]}


def decision(n_excl, gap, did):
    if max(n_excl.values()) > 2:
        return "inconclusive"
    if not gap["ci95"][0] > 0:
        return "not interpretable"
    if did["ci95"][0] > 0 and did["diff"] >= 0.5 * gap["diff"]:
        return "supports the redundancy reading"
    if did["ci95"][0] > 0:
        return "partial"
    if -MARGIN <= did["ci95"][0] and did["ci95"][1] <= MARGIN:
        return "tie"
    return "inconclusive"


def close(a, b, tol):
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, str) or isinstance(b, str) or isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def check_network(name, rec):
    """Problems found in one network file: identity, split selection, matrices, Q, dedup and random draws."""
    bad = []
    kind, p, run = name[:-5].split("-")
    if (rec.get("trained"), str(rec.get("drop")), rec.get("run")) != (kind == "trained", p[1:], int(run[3:])):
        bad.append("identity fields differ from the file name")
    if rec.get("run") in EXPOSED:
        bad.append("exposed development run in cohort")
    if (rec.get("l2"), rec.get("max_epochs"), rec.get("mc_steps"), rec.get("taus"), rec.get("n_random")) != (
            1e-5, 20, 5000, TAUS, 8):
        bad.append("settings differ from PROTOCOL.md")
    if rec.get("trained"):
        tr = rec["train"]
        losses = [h["val_loss"] for h in tr["history"]]
        if len(losses) != tr["epochs_run"] or tr["epochs_run"] > 20:
            bad.append("history length differs from epochs_run or exceeds the 20-epoch cap")
        if tr["best_val_loss"] != min(losses) or losses.index(min(losses)) != tr["best_epoch"]:
            bad.append("restored epoch is not the minimum validation loss")
    for lay in rec["layers"]:
        tag = f"layer {lay['layer']}"
        s = np.array(lay["sim"], dtype=float)
        live = np.asarray(lay["live"], dtype=int)
        n = lay["n_units"]
        if s.shape != (n, n) or not np.isfinite(s).all() or not np.allclose(s, s.T, atol=1e-6):
            bad.append(f"{tag}: matrix not square, finite and symmetric")
            continue
        nonzero = np.flatnonzero(np.abs(s).sum(axis=1) > 0)
        if lay["n_live"] != len(live) or not np.array_equal(nonzero, live):
            bad.append(f"{tag}: live units differ from the nonzero rows")
        if len(lay["ids_full"]) != n or abs(modularity(s, lay["ids_full"]) - lay["q_full"]) > Q_TOL:
            bad.append(f"{tag}: q_full does not match Q recomputed from ids_full")
        s_live = s[np.ix_(live, live)]
        for arm in lay["arms"]:
            atag = f"{tag} tau {arm['tau']}"
            keep, red = dedup(s_live, live, arm["tau"])
            if keep != arm["keep_dedup"] or arm["n_keep"] != len(keep) or abs(red - arm["redundancy_index"]) > 1e-6:
                bad.append(f"{atag}: kept units or redundancy index differ from the recomputed groups")
            kd = np.asarray(arm["keep_dedup"], dtype=int)
            if len(arm["ids_dedup"]) != len(kd) or abs(
                    modularity(s[np.ix_(kd, kd)], arm["ids_dedup"]) - arm["q_dedup"]) > Q_TOL:
                bad.append(f"{atag}: q_dedup does not match")
            draws = list(zip(arm["keep_random"], arm["ids_random"], arm["q_random"]))
            if len(draws) != 8 or len(arm["keep_random"]) != 8 or len(arm["q_random"]) != 8:
                bad.append(f"{atag}: not 8 random draws")
            for i, (kr, ir, qr) in enumerate(draws):
                kr = np.asarray(kr, dtype=int)
                if len(set(kr.tolist())) != arm["n_keep"] or not set(kr.tolist()) <= set(live.tolist()):
                    bad.append(f"{atag} draw {i}: not {arm['n_keep']} distinct live units")
                elif len(ir) != len(kr) or abs(modularity(s[np.ix_(kr, kr)], ir) - qr) > Q_TOL:
                    bad.append(f"{atag} draw {i}: q_random does not match")
    return bad


def per_network(rec, tau):
    q, d, r = [], [], []
    for lay in rec["layers"]:
        arm = next(a for a in lay["arms"] if a["tau"] == tau)
        q.append(lay["q_full"])
        d.append(float(np.mean(arm["q_random"])) - arm["q_dedup"])
        r.append(arm["redundancy_index"])
    return {"q_full": float(np.mean(q)), "d": float(np.mean(d)), "redundancy": float(np.mean(r)),
            "q_full_layers": q, "d_layers": d}


def summarize(data, tau):
    out = {"tau": tau, "margin": MARGIN}
    trained = {p: [data[f"trained-p{p}-run{r}.json"] for r in RUNS if f"trained-p{p}-run{r}.json" in data]
               for p in ("0.0", "0.5")}
    out["n_trained"] = sum(len(v) for v in trained.values())
    kept, low, nan = {}, 0, 0
    for p, recs in trained.items():
        kept[p] = []
        for rec in recs:
            vals = per_network(rec, tau)
            if rec["test_acc"] < MIN_ACC:
                low += 1
            elif any(math.isnan(v) for v in vals["q_full_layers"] + vals["d_layers"]):
                nan += 1
            else:
                kept[p].append(vals)
    out.update({"n_excluded_low_accuracy": low, "n_excluded_nan": nan,
                "n_per_arm": {p: len(v) for p, v in kept.items()}, "per_network": kept})
    gap = welch([v["q_full"] for v in kept["0.5"]], [v["q_full"] for v in kept["0.0"]])
    did = welch([v["d"] for v in kept["0.5"]], [v["d"] for v in kept["0.0"]])
    mech = welch([v["redundancy"] for v in kept["0.5"]], [v["redundancy"] for v in kept["0.0"]])
    n_excl = {p: 9 - len(kept[p]) for p in trained}  # a missing network counts as excluded
    out.update({"ordering_gap": gap, "ordering_reproduced": gap["ci95"][0] > 0, "mechanism_check": mech,
                "mechanism_holds": mech["ci95"][0] > 0, "primary_did": did,
                "did_share_of_gap": did["diff"] / gap["diff"], "decision": decision(n_excl, gap, did),
                "untrained_q_full": [per_network(data[f"untrained-p0.0-run{r}.json"], tau)["q_full"]
                                     for r in UNTRAINED_RUNS if f"untrained-p0.0-run{r}.json" in data]})
    return out


def validate(data, progress, analysis, partial_bytes=None, analysis_bytes=None):
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    names = sorted(data)
    add("cohort identity: 18 trained (runs 100 to 108 at p 0.0 and 0.5) and 3 untrained files, no others",
        names == expected_names(), f"{len(names)} files; missing {sorted(set(expected_names()) - set(names))}; "
                                   f"extra {sorted(set(names) - set(expected_names()))}")
    problems = {}
    for n in names:
        try:
            problems[n] = check_network(n, data[n])
        except (KeyError, TypeError, ValueError, IndexError) as err:
            problems[n] = [f"malformed record ({type(err).__name__}: {err})"]
    flat = [f"{n}: {m}" for n, ms in problems.items() for m in ms]
    n_q = sum(1 + sum(1 + 8 for _ in lay["arms"]) for rec in data.values() for lay in rec["layers"])
    add("per-network identity, settings, split selection, live units, every Q, dedup groups and random draws",
        not flat, f"{n_q} Q values recomputed; {len(flat)} problems" + (f": {flat[:5]}" if flat else ""))
    prog = {row["file"]: row for row in progress}
    prog_ok = len(progress) == len(data) and set(prog) == set(data) and all(
        prog[n]["test_acc"] == data[n]["test_acc"] and prog[n]["q_full"] == [lay["q_full"] for lay in data[n]["layers"]]
        for n in data)
    add("progress.jsonl rows equal the network files (test accuracy and q_full)", prog_ok,
        f"{len(progress)} rows for {len(data)} files")
    recomputed = {}
    for key, tau in (("primary", PRIMARY_TAU), ("sensitivity_tau", 0.7)):
        try:
            mine = summarize(data, tau)
        except (KeyError, ZeroDivisionError, ValueError, StopIteration) as err:
            add(f"{key}: recompute from raw files", False, f"{type(err).__name__}: {err}")
            continue
        theirs = analysis.get(key, {})
        for field in mine:
            tol = STAT_TOL if field not in ("per_network", "untrained_q_full") else 1e-12
            add(f"{key}.{field} equals the reported value", close(mine[field], theirs.get(field), tol),
                "" if close(mine[field], theirs.get(field), tol) else
                f"recomputed {json.dumps(mine[field])[:200]} reported {json.dumps(theirs.get(field))[:200]}")
        recomputed[key] = {"did": mine["primary_did"]["diff"], "did_ci95": mine["primary_did"]["ci95"],
                           "gap": mine["ordering_gap"]["diff"], "gap_ci95": mine["ordering_gap"]["ci95"],
                           "did_share_of_gap": mine["did_share_of_gap"], "decision": mine["decision"],
                           "mechanism_diff": mine["mechanism_check"]["diff"], "n_per_arm": mine["n_per_arm"],
                           "excluded": [mine["n_excluded_low_accuracy"], mine["n_excluded_nan"]]}
    if partial_bytes is not None:
        add("first analysis output matches the sha256 in AMENDMENT-1.md and is a byte prefix of the amended output",
            hashlib.sha256(partial_bytes).hexdigest() == PARTIAL_SHA256 and analysis_bytes.startswith(partial_bytes),
            f"{len(partial_bytes)} of {len(analysis_bytes)} bytes")
    if "primary" in recomputed:
        recomputed["primary_endpoint"] = recomputed["primary"]["did"]
    return checks, recomputed


def load(in_dir):
    data = {}
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".json") and name.startswith(("trained-", "untrained-")):
            with open(os.path.join(in_dir, name)) as f:
                data[name] = json.load(f)
    with open(os.path.join(in_dir, "progress.jsonl")) as f:
        progress = [json.loads(line) for line in f if line.strip()]
    return data, progress


def corruptions(data, progress, analysis):
    first = "trained-p0.5-run100.json"

    def swap_arms(d, a):
        d["trained-p0.0-run100.json"], d[first] = d[first], d["trained-p0.0-run100.json"]

    def permute_matrix(d, a):
        s = np.array(d[first]["layers"][0]["sim"])[::-1, ::-1]
        d[first]["layers"][0]["sim"] = s.tolist()

    def bump_q(d, a):
        d[first]["layers"][1]["q_full"] += 0.002

    def bump_did(d, a):
        a["primary"]["primary_did"]["diff"] += 0.001

    def move_unit(d, a):
        lay = d[first]["layers"][0]
        u = lay["live"][0]
        other = next(i for i in lay["ids_full"] if i != lay["ids_full"][u])
        lay["ids_full"][u] = other

    def drop_kept_unit(d, a):
        arm = d[first]["layers"][1]["arms"][0]
        arm["keep_dedup"] = arm["keep_dedup"][1:]
        arm["n_keep"] -= 1

    def remove_network(d, a):
        del d["trained-p0.5-run108.json"]

    def flip_drop(d, a):
        d[first]["drop"] = 0.0

    def flip_trained(d, a):
        d["untrained-p0.0-run100.json"]["trained"] = True

    def flip_decision(d, a):
        a["primary"]["decision"] = "partial"

    tests = [("reorder: swap two network files across the dropout arms", swap_arms),
             ("reorder: reverse the unit order of one similarity matrix", permute_matrix),
             ("score change: q_full of one layer raised by 0.002", bump_q),
             ("score change: reported DiD raised by 0.001", bump_did),
             ("membership change: one unit moved to another cluster in ids_full", move_unit),
             ("membership change: one unit dropped from a near-duplicate keep set", drop_kept_unit),
             ("membership change: one p 0.5 network removed from the cohort", remove_network),
             ("label flip: dropout label of one p 0.5 network set to 0.0", flip_drop),
             ("label flip: one untrained network marked trained", flip_trained),
             ("label flip: reported decision changed to partial", flip_decision)]
    out = []
    for name, fn in tests:
        d, a = copy.deepcopy(data), copy.deepcopy(analysis)
        fn(d, a)
        checks, _ = validate(d, progress, a)
        out.append({"name": name, "rejected": not all(c["ok"] for c in checks)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="results/extension")
    ap.add_argument("--analysis", default="results/amend-1/extension-analysis.json")
    ap.add_argument("--partial", default="results/extension-analysis.json")
    ap.add_argument("--out", default="results/extension-validation.json")
    ap.add_argument("--no-corruptions", action="store_true")
    args = ap.parse_args(argv)
    os.chdir(PKG)
    data, progress = load(args.in_dir)
    with open(args.analysis, "rb") as f:
        analysis_bytes = f.read()
    analysis = json.loads(analysis_bytes)
    partial = None
    if args.partial and os.path.exists(args.partial):
        with open(args.partial, "rb") as f:
            partial = f.read()
    checks, recomputed = validate(data, progress, analysis, partial, analysis_bytes)
    mnist = {n: sha256(os.path.join(MNIST, n)) == h for n, h in MNIST_SHA256.items()}
    checks.append({"name": "MNIST IDX files match the sha256 values in FEASIBILITY.md", "ok": all(mnist.values()),
                   "detail": f"{sum(mnist.values())} of {len(mnist)} match"})
    inputs = {os.path.join(args.in_dir, n): sha256(os.path.join(args.in_dir, n)) for n in sorted(data)}
    inputs[os.path.join(args.in_dir, "progress.jsonl")] = sha256(os.path.join(args.in_dir, "progress.jsonl"))
    inputs[args.analysis] = hashlib.sha256(analysis_bytes).hexdigest()
    if partial is not None:
        inputs[args.partial] = hashlib.sha256(partial).hexdigest()
    tests = [] if args.no_corruptions else corruptions(data, progress, analysis)
    record = {"validator": "validate/recompute.py", "label": "separately implemented local validation",
              "inputs": inputs, "passed": all(c["ok"] for c in checks) and all(t["rejected"] for t in tests),
              "checks": checks, "corruption_tests": tests, "recomputed": recomputed,
              "not_checked": ["retraining", "whether the Monte Carlo search found the global maximum of Q",
                              "the other 7 similarity measures", "the 0.9/0.1 train and validation split itself "
                              "(only that the restored epoch is the minimum recorded validation loss)"]}
    text = json.dumps(record, indent=1)
    with open(args.out, "x") as f:
        f.write(text + "\n")
    print(f"passed {record['passed']}; {sum(c['ok'] for c in checks)} of {len(checks)} checks ok; "
          f"{sum(t['rejected'] for t in tests)} of {len(tests)} corruptions rejected; "
          f"DiD {recomputed.get('primary_endpoint')}")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
