"""Sealed runner for the evaluation cohort (src/cohort.py). Refuses to start unless the protocol seal is intact and
refuses to write into an existing output folder.

Usage: environment/.venv/bin/python scripts/run_extension.py [--out results/extension] [--workers 3]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, "src"))
sys.path.insert(0, os.path.join(PKG, "..", "..", "toolkit"))
from prt import integrity  # noqa: E402

import cohort  # noqa: E402
import modlib as m  # noqa: E402
import pipeline  # noqa: E402

DATA_DIR = os.path.join(PKG, "..", "..", "cache", "datasets", "mnist")


def require_seal(pkg):
    seal = os.path.join(pkg, "results", "freeze.json")
    if not os.path.exists(seal):
        raise SystemExit("refusing to run: no protocol seal at results/freeze.json")
    changed = integrity.check_seal(pkg)
    if changed:
        raise SystemExit("refusing to run: sealed files changed: " + "; ".join(changed))


def job(args):
    drop, run, trained, data_dir = args
    data = m.load_mnist(data_dir)
    return pipeline.score_network(data, drop, cohort.L2, run, trained, cohort.MAX_EPOCHS, cohort.MC_STEPS,
                                  taus=(cohort.TAU, cohort.SENSITIVITY_TAU), n_random=cohort.N_RANDOM, threads=2)


def record_name(rec):
    return f"{'trained' if rec['trained'] else 'untrained'}-p{rec['drop']}-run{rec['run']}.json"


def main(argv=None, pkg=PKG):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(pkg, "results", "extension"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--data-dir", default=DATA_DIR)
    args = ap.parse_args(argv)
    require_seal(pkg)
    assert not set(cohort.RUNS + cohort.UNTRAINED_RUNS) & set(cohort.EXPOSED_RUNS), "cohort overlaps exposed runs"
    os.makedirs(args.out, exist_ok=False)
    progress = os.path.join(args.out, "progress.jsonl")
    started, outputs = time.time(), []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for rec in pool.imap_unordered(job, [j + (args.data_dir,) for j in cohort.jobs()]):
            name = record_name(rec)
            with integrity.open_new(os.path.join(args.out, name)) as f:
                json.dump(rec, f)
            outputs.append(os.path.relpath(os.path.join(args.out, name), pkg))
            integrity.append_progress(progress, {"file": name, "seconds": rec["seconds"], "test_acc": rec["test_acc"],
                                                 "q_full": [lay["q_full"] for lay in rec["layers"]]})
            print(name, rec["seconds"], round(rec["test_acc"], 4), flush=True)
    summary = {"ran": True, "exit_code": 0, "seconds": round(time.time() - started, 1),
               "jobs": len(cohort.jobs()), "outputs": sorted(outputs)}
    with integrity.open_new(os.path.join(pkg, "results", "extension-run.json")) as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
