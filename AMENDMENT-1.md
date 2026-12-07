# Amendment 1: the registered analysis could not write its output

Written 2026-12-02, after the sealed cohort run and the failed analysis attempt, before the amended analysis ran.

## What failed

The cohort run (`results/extension/`, 21 of 21 networks, exit 0, receipt `results/extension-receipt.json.gz`) finished and is not changed by this amendment. The registered analysis, `scripts/analyze_extension.py`, then exited 1 with `TypeError: Object of type bool_ is not JSON serializable`. The fields `ordering_reproduced` and `mechanism_holds` compare a numpy float from scipy with 0, which gives a numpy bool, and the standard `json` module refuses it. The script had already created its output file, so `results/extension-analysis.json` holds 5578 bytes of partial JSON that stop at `"ordering_reproduced":` (sha256 c04e86102260e9420ba7b1463b0f0fb2c6dffed5d8fe45bf40730df5e269c782). That partial file is the first output and stays as it is. It already shows the per-network values and the ordering gap, so this amendment was written after those numbers were visible.

## Correction

`scripts/analyze_extension_amend1.py` imports the sealed module and calls its `analyze` function unchanged, on the same inputs and at the same two thresholds (0.8 primary, 0.7 sensitivity). It converts every numpy scalar to the plain Python value before writing, serializes to text before it creates the output file, and writes `results/amend-1/extension-analysis.json`. It refuses to start if a file in `results/freeze.json` or in `results/freeze-amend-1.json` has changed.

Unchanged: the cohort, the exclusion rules, D, G, DiD, the Welch intervals, the margin and the decision rule in `decision()`. The sealed files are not edited.

## Seal

This file and the new script are hashed into `results/freeze-amend-1.json` (label amendment-1) before the amended analysis runs. The protocol seal, `results/freeze.json`, is unchanged.
