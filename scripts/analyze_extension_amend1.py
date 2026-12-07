"""AMENDMENT-1.md: the registered analysis from scripts/analyze_extension.py, called unchanged, written with numpy
scalars converted to plain Python values. The sealed script stopped inside json.dump on a numpy bool; its partial
output, results/extension-analysis.json, is kept as the first output.

Usage: environment/.venv/bin/python scripts/analyze_extension_amend1.py [--in results/extension]
       [--out results/amend-1/extension-analysis.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, "scripts"))
import analyze_extension as registered  # noqa: E402
import cohort  # noqa: E402
from prt import integrity  # noqa: E402


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(PKG, "results", "extension"))
    ap.add_argument("--out", default=os.path.join(PKG, "results", "amend-1", "extension-analysis.json"))
    args = ap.parse_args(argv)
    for seal in ("results/freeze.json", "results/freeze-amend-1.json"):
        changed = integrity.check_seal(PKG, seal)
        if changed:
            raise SystemExit(f"refusing to analyze: files sealed in {seal} changed: " + "; ".join(changed))
    records = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.inp, "*.json")))]
    out = plain({"primary": registered.analyze(records),
                 "sensitivity_tau": registered.analyze(records, tau=cohort.SENSITIVITY_TAU)})
    # Serialize before creating the file, so a second failure cannot leave another partial output.
    text = json.dumps(out, indent=1)
    with integrity.open_new(args.out) as f:
        f.write(text + "\n")
    print(out["primary"]["decision"])


if __name__ == "__main__":
    main()
