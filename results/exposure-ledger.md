# Exposure ledger

Every model, seed and data split looked at before the protocol seal. The evaluation cohort must not overlap any row here.

| Date | What | Runs (seed = 286436723 + run) | Data seen | Purpose |
|---|---|---|---|---|
| 2026-12-02 | Timing probe: 1 epoch, p 0.5, L2 1e-5, S-hat^cov layer 1, 200 Monte Carlo steps | run 900 | MNIST train split of run 900, MNIST test set | Time per epoch (3.5 s) and per Monte Carlo step |
| 2026-12-02 | Baseline development slice: p 0.0 and p 0.5 at L2 1e-5, 20 epoch cap, plus 2 untrained models | runs 0 and 1 | MNIST train/val split of runs 0 and 1, MNIST test set | Baseline fidelity, discriminating-power check, choice of the redundancy threshold |

The MNIST test set is used by every model, as in the upstream eval.py; the independent unit is the trained network, so the cohort is defined by fresh runs, not fresh images.

Later rows:

| Date | What | Runs | Data seen | Purpose |
|---|---|---|---|---|
| 2026-12-02 | Power check computed from the development-slice JSON files (no new training) | runs 0 and 1 | none new | Cohort size (9 per arm), equivalence margin, threshold choice |
| 2026-12-02 | Unit tests: one 1-epoch training on random synthetic tensors, not MNIST | run 7 on synthetic data | none | Checks that stored matrices and cluster ids reproduce every Q |
| 2026-12-05 | Clean rerun of the sealed cohort into results/rerun (same code, seeds and locked environment; two earlier launches on 2026-12-02 wrote no network file) | runs 100 to 108 trained, 100 to 102 untrained, same as the cohort | same splits as the cohort, MNIST test set | Rerun check; adds no new runs or data |
