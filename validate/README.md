# validate

- recompute.py: recomputes Q, the kept units, D, G, DiD, the Welch intervals and the decision from the stored files, without importing any producer module. Pass `--out` to write somewhere other than results/extension-validation.json.
- rerun_compare.py: compares results/rerun with results/extension by the PROTOCOL.md tolerance and writes results/rerun.json.
