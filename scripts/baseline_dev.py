"""Baseline on the development slice (runs 0 and 1): p 0.0 vs p 0.5 at L2 1e-5, plus 2 untrained networks.

Usage: environment/.venv/bin/python scripts/baseline_dev.py <out_dir> [--max-epochs 20] [--workers 3]
Writes one JSON per network and progress.jsonl into <out_dir>; refuses to write into an existing <out_dir>.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, "src"))
sys.path.insert(0, os.path.join(PKG, "..", "..", "toolkit"))
from prt import integrity  # noqa: E402

import modlib as m  # noqa: E402
import pipeline  # noqa: E402

DATA_DIR = os.path.join(PKG, "..", "..", "cache", "datasets", "mnist")
JOBS = [(0.0, 0, True), (0.5, 0, True), (0.0, 1, True), (0.5, 1, True), (0.0, 0, False), (0.0, 1, False)]


def job(args):
    drop, run, trained, max_epochs = args
    data = m.load_mnist(DATA_DIR)
    return pipeline.score_network(data, drop, 1e-5, run, trained, max_epochs, mc_steps=5000,
                                  taus=(0.7, 0.8), n_random=4, threads=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=False)
    progress = os.path.join(args.out_dir, "progress.jsonl")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for rec in pool.imap_unordered(job, [j + (args.max_epochs,) for j in JOBS]):
            name = f"{'trained' if rec['trained'] else 'untrained'}-p{rec['drop']}-run{rec['run']}.json"
            with integrity.open_new(os.path.join(args.out_dir, name)) as f:
                json.dump(rec, f, indent=1)
            integrity.append_progress(progress, {"file": name, "seconds": rec["seconds"], "test_acc": rec["test_acc"],
                                                 "q_full": [lay["q_full"] for lay in rec["layers"]]})
            print(name, rec["seconds"], rec["test_acc"], [round(lay["q_full"], 4) for lay in rec["layers"]], flush=True)


if __name__ == "__main__":
    main()
