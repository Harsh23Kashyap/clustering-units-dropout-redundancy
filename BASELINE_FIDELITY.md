# Baseline fidelity

Written 2026-12-02 before the baseline ran. The Verdict section was added after the run.

The authors release code (MIT) but no trained checkpoints, logs or modularity outputs (the repository at commit 6b23dd8 holds scripts only), so there is nothing to replay. The baseline is the smallest training run that can show the reported ordering, on a development slice.

## Reported

Figure 3 of arXiv 2203.11815v1 (p10), the S-hat^cov panel (normalized covariance, upstream measure). Read off the plot as an image, so the levels are approximate:

- Dropout raises Q* more than L2 or L1 does. The dropout curve (L2 fixed at 1e-5, p from 0.05 to 0.7) climbs to about 0.25 at the highest p.
- The L2 and L1 curves mostly sit between about 0.1 and 0.17; the band of 500 untrained models sits near 0.1.
- The four example S-hat^cov matrices in the top row, at increasing dropout, print Q* = 0.128, 0.166, 0.196 and 0.232.
- Error bars are the standard error over 9 runs and 2 layers per setting.

## Ours

- Settings: dropout p = 0.0 and p = 0.5, both at L2 1e-5, no L1. p = 0.0 at L2 1e-5 is the first point of the paper's L2 sweep; p = 0.5 lies inside its dropout sweep (0.05 to 0.7).
- Seeds: runs 0 and 1 for each setting (upstream seed rule 286436723 + run), so 4 trained models against the paper's 9 per setting. Reference: 2 untrained models (runs 0 and 1) against the paper's 500.
- Model and analysis: the upstream `MnistSupervised` (784-64-64-10, dropout after each ReLU), the upstream `Covariance` class with normalization on the 10,000 test images, and the upstream `monte_carlo_modularity` at the eval defaults (5000 steps, target entropy 0.15). Q* is the Girvan and Newman score of the returned clusters, as in eval.py. Both hidden layers are scored.
- Training: a plain PyTorch loop in place of the Lightning wrapper, keeping Adam at 1e-3, ReduceLROnPlateau (factor 0.25, patience 3) on validation loss, early stopping with patience 6, batch 200, the seeded 0.9/0.1 split and the best validation checkpoint. Two differences: the epoch cap is 20 instead of 500, so early stopping may not trigger, and the batch order comes from torch's global generator rather than Lightning's sampler, so weights will not match a Lightning run bit for bit.
- Software: torch 2.5.1 on an Apple CPU against the paper's torch ~1.11.

## Tolerance

Stated before running. Unit: one trained network, its Q* taken as the mean over its 2 hidden layers.

1. Ordering (the reproduced claim): Q*(p = 0.5) > Q*(p = 0.0) within each of the 2 seed pairs, and the mean over seeds also higher. Both trained conditions above the larger of the 2 untrained Q* values is reported but does not decide the verdict, since the paper shows weakly regularized models close to the untrained band.
2. Levels (secondary): Q*(p = 0.0) in [0.07, 0.20] and Q*(p = 0.5) in [0.12, 0.30]. These are the plot readings widened by about 0.03 on each side for read-off error.
3. Verdict rule: "within tolerance" if 1 and 2 both hold; "ordering reproduced, level outside tolerance" if only 1 holds; "not reproduced" if 1 fails in either seed pair, in which case the extension is not run until the discrepancy is explained in an amendment.

## Verdict

Ran 2026-12-02: `scripts/baseline_dev.py` through `prt heavy` and `scripts/with_receipt.py`, 6 networks on 3 workers, 148.8 s wall time, exit code 0. Outputs: `results/baseline-dev/` (one JSON per network, `progress.jsonl`), log `results/baseline-dev.log`, receipt kept in `private/receipts/baseline-dev-receipt.json.gz` because it records absolute local paths, with a public summary in `results/baseline-dev-receipt-summary.json`. Evidence label: actual local execution, development slice only.

| Network | Test accuracy | Q* layer 1 | Q* layer 2 | Q* mean |
|---|---|---|---|---|
| p 0.0, run 0 | 0.9747 | 0.1160 | 0.1206 | 0.1183 |
| p 0.0, run 1 | 0.9725 | 0.1115 | 0.1411 | 0.1263 |
| p 0.5, run 0 | 0.9619 | 0.1426 | 0.1465 | 0.1445 |
| p 0.5, run 1 | 0.9612 | 0.1576 | 0.1556 | 0.1566 |
| untrained, run 0 | 0.1324 | 0.0998 | 0.1015 | 0.1007 |
| untrained, run 1 | 0.1339 | 0.0945 | 0.1112 | 0.1029 |

- Ordering: Q*(p 0.5) > Q*(p 0.0) in 2 of 2 seed pairs (0.1445 against 0.1183, 0.1566 against 0.1263); mean gap 0.0283. All 4 trained networks score above the larger untrained value (0.1029).
- Levels: p 0.0 at 0.118 and 0.126, inside [0.07, 0.20]; p 0.5 at 0.145 and 0.157, inside [0.12, 0.30].
- Verdict: within tolerance.
- Limits next to that verdict: the 20-epoch cap was binding (4 of 4 trained networks ran all 20 epochs; best validation epoch 15 to 19), so these networks are trained for less time than the paper's, whose early stopping allows up to 500 epochs. The p 0.5 values sit in the lower half of the level band, below the about 0.25 that Figure 3 shows at p 0.7. Two seeds per setting show the ordering; they do not estimate its size well.
- Monte Carlo rerun noise: where deduplication kept every live unit, the same matrix was searched again with a different seed. Across those 9 repeat searches the largest difference from the first search was 0.0017 (untrained run 1, layer 2: 0.1112 against 0.1095).
- Code version: this run used `src/pipeline.py` before two edits made ahead of the seal. The edits store the matrices, kept units and cluster ids, and widen the per-run seed spacing from 1,000 to 100,000. The Q* computation itself did not change, but a rerun of runs 0 and 1 with the sealed code would use different Monte Carlo seeds.
