# Protocol: does unit redundancy carry the dropout rise in modularity?

Registered 2026-12-02 for a scaled extension of Lange, Rolnick and Kording, "Clustering units in neural networks: upstream vs downstream information" (TMLR 2022; arXiv 2203.11815v1).

## Status at registration

UNRUN. Locally frozen: this file, the code it names and the lockfile are hashed into `results/freeze.json` by `prt seal`. Sealed twice on 2026-12-02. The first seal (09:12, kept as `results/freeze-superseded-1.json`) covered a version whose two Unrun commands held absolute local paths. Between the seals exactly two things changed: those commands now use relative paths, and `scripts/with_receipt.py` now starts the child from the package root so that receipts record no local paths (checked with a one-line command that prints the working folder). No network was trained or scored between the seals. The only results so far come from the development slice (runs 0 and 1 and a timing probe on run 900, all listed in `results/exposure-ledger.md`): the baseline in BASELINE_FIDELITY.md and the power check in `results/power-check.json`.

## Question

The paper reports that dropout raises Q* on unit similarity matrices and explains it as redundancy: units become near-copies within each cluster. Is the extra Q* in dropout networks carried by those near-copies?

## Hypothesis

Dropout at p = 0.5 creates near-duplicate hidden units, and they carry the extra Q*. Deleting all but one unit of each near-duplicate group lowers Q* more than deleting the same number of units at random, and it does so by more in p = 0.5 networks than in p = 0.0 networks, by at least half of the dropout gap in Q*.

Mechanism check: the redundancy index (fraction of live units with at least one partner whose S-hat^cov exceeds tau = 0.8), averaged over both hidden layers, is higher in p = 0.5 networks than in p = 0.0 networks.

## Data

MNIST, the four IDX files in `cache/datasets/mnist/` (sha256 values in FEASIBILITY.md; MD5 values match torchvision 0.20.1's list, 4 of 4). Training uses the 60,000 training images split 0.9/0.1 into train and validation by the upstream seeded rule; similarity matrices use the 10,000 test images, as the upstream eval.py does. MNIST license terms were not checked.

## Evaluation cohort

- Rule, fixed now: runs 100 to 108 (seed 286436723 + run) at each of p = 0.0 and p = 0.5, L2 1e-5, no L1: 18 trained networks, 9 per arm. Untrained reference: runs 100 to 102 at p = 0.0 (3 networks). Defined in `src/cohort.py`.
- No cohort run has been trained or scored. Runs 0, 1 and 900 were used before the seal and are excluded by an assertion in the runner.
- Why 9 per arm: the smallest count at which the planned 95% interval for the primary endpoint is no wider than the equivalence margin (half-width 0.0067 against 0.007) while the paper's ordering still clears t > 3 (t = 7.1), from the development slice (`scripts/power_check.py`, `results/power-check.json`). It matches the paper's 9 runs per setting.

## Methods

- Network: upstream `MnistSupervised` (784-64-64-10, ReLU then dropout in each hidden layer), unchanged copy in `src/third_party/modularity/mnist.py`.
- Training (`src/modlib.py`): Adam at 1e-3, ReduceLROnPlateau (factor 0.25, patience 3) on validation loss, early stopping with patience 6, at most 20 epochs, batch 200, L2 penalty 1e-5 on the sum of squared weights (matrices only), weights restored from the best validation epoch. The same as the upstream Lightning wrapper except the 20-epoch cap and the batch-order generator.
- Similarity: S-hat^cov of each hidden layer over the test set in eval mode, from the upstream `Covariance` class with normalization.
- Modularity: Q* from the upstream `monte_carlo_modularity` (spectral start, 5000 Monte Carlo steps, target entropy 0.15), scored with the upstream `girvan_newman`, as in eval.py.
- Targeted deletion: on the live units of a layer, build the graph with an edge wherever S-hat^cov > 0.8, keep the lowest-index unit of each connected component, and compute Q* on the submatrix of kept units (Q*_dedup).
- Size-matched random deletion: 8 draws of the same number of live units, chosen uniformly from the same layer; Q* on each submatrix; Q*_random is their mean.
- Per network: D = mean over the 2 layers of (Q*_random minus Q*_dedup). Q*_full = mean over the 2 layers of Q* on the full matrix.
- tau = 0.8 was chosen on the development slice: at tau = 0.7 the targeted deletion kept 14 of 64 units in the second layer of both p = 0.5 networks, too few for a stable search; at 0.8 it kept 31 to 62.

## Control

The control is the strongest equally informed alternative: size-matched random deletion from the same matrix, which removes as many units as the targeted deletion but ignores which ones are copies. p = 0.0 networks trained identically are the second difference, which removes any Q* change that deletion causes regardless of dropout.

## Primary endpoint

DiD = mean D over p = 0.5 networks minus mean D over p = 0.0 networks, in Q* units, at tau = 0.8.

Numerical target: DiD > 0 with a 95% interval that excludes 0, and DiD at least half of the dropout gap G = mean Q*_full(p 0.5) minus mean Q*_full(p 0.0). Development slice values, not part of the test: DiD 0.0213, G 0.0283, share 0.75.

## Analysis plan

- Independent unit: the trained network (one seed). The two layers of a network are averaged before analysis, and the 8 random draws are averaged within a layer, so no clustered value is treated as independent.
- Method: Welch two-sample t, 95% interval, for G, for DiD and for the mechanism check (`scripts/analyze_extension.py`).
- Minimum detectable effect: with 9 per arm and the larger development SD of D (0.0067) applied to both arms, the 80% power, two-sided 5% MDE for DiD is 0.0095; the planned interval half-width is 0.0067.
- Discordant-pair floor: not applicable. The endpoint is continuous and the two arms are unpaired; the pairing of targeted against random deletion on the same matrix sits inside D.
- Equivalence margin for a tie: plus or minus 0.007 in Q*, about a quarter of the development gap and 4 times the largest Monte Carlo repeat difference seen (0.0017).
- Decisions, applied in this order by `decision()` in `scripts/analyze_extension.py`: "inconclusive" if more than 2 of 9 networks in either arm are excluded; "not interpretable" if the G interval does not lie above 0 (the paper's ordering is not reproduced in the cohort); "supports the redundancy reading" if the DiD interval lies above 0 and DiD >= 0.5 G; "partial" if the DiD interval lies above 0 and DiD < 0.5 G; "tie" if the whole DiD interval lies within plus or minus 0.007; otherwise "inconclusive".
- The mechanism check (redundancy interval above 0) is reported next to the decision. A "supports" decision with a failed mechanism check is reported as such, not upgraded or dropped.
- Seeds: network seeds as above; Monte Carlo and draw seeds are fixed functions of run, layer, threshold and draw in `src/pipeline.py`.

## Secondary measures

- Q*_full and D for each layer separately (the paper reports a stronger dropout effect in the first hidden layer).
- The same analysis at tau = 0.7 (sensitivity).
- Soft cluster counts for full and deduplicated matrices (the paper's claim of small changes in the number of clusters).
- Test accuracy per network; Q* of the 3 untrained networks as a reference.
- DiD as a share of G.

## Costs

Development slice: 6 networks on 3 workers in 148.8 s, 66.8 to 73.6 s per network, with 22 Monte Carlo searches per network. The cohort has 21 networks with 38 searches each (2 layers, full plus 2 thresholds times 1 targeted and 8 random). Scaling the development time per search gives about 2 minutes per network and 10 to 15 minutes wall time on 3 workers; that is an estimate, not a timing. Outputs about 4 MB, estimated (each network keeps its 2 similarity matrices and cluster ids). CPU only, no network access, no credentials.

## Rerun tolerance

A clean rerun (same sealed code, same seeds, a new output folder) passes if every network's Q*_full is within 0.005 of the first run, DiD is within 0.005, and the decision is the same. CPU training with 2 threads may not repeat bit for bit, and repeated Monte Carlo searches on one matrix differed by up to 0.0017 on the development slice.

## Failure handling

- A crash leaves its partial output folder and log in place. The fix goes in `AMENDMENT-<n>.md` and the rerun writes to a new folder; first outputs are never overwritten (the runner uses exclusive file creation and refuses an existing folder).
- Networks with test accuracy under 0.8 are excluded, as in the paper, and counted. Networks with a NaN Q* in any arm are excluded and counted.
- If the seal check fails, the runner and the analysis refuse to start.

## Validation scope

A separate validator, written by a different agent from the raw JSON outputs, this protocol and the paper's Q definition, without importing `modlib`, `pipeline`, `cohort`, `run_extension` or `analyze_extension`, should:

- recompute every Q from the stored matrices and cluster ids with its own Girvan and Newman formula;
- recompute the near-duplicate groups, kept units and redundancy index from the stored matrices and tau;
- recompute D, G, DiD, the Welch intervals and the decision.

It does not retrain networks, does not check that the Monte Carlo search found the global maximum, and does not test the other 7 similarity measures.

## Unrun

- The evaluation cohort and its analysis. Exact commands, run from the research folder that holds `toolkit/` and `projects/` (the inner command runs with the package root as its working directory):
  - `cd toolkit && python3 -m prt heavy -- ../projects/clustering-units-dropout-redundancy/environment/.venv/bin/python ../projects/clustering-units-dropout-redundancy/scripts/with_receipt.py ../projects/clustering-units-dropout-redundancy/results/extension-receipt.json.gz 3600 -- environment/.venv/bin/python scripts/run_extension.py`
  - `cd projects/clustering-units-dropout-redundancy && environment/.venv/bin/python scripts/analyze_extension.py`
- The clean rerun and the independent validation.
- Training to the paper's early-stopping length (up to 500 epochs), the full 30-setting grid, the other 7 similarity measures, Figure 4 and the 500 untrained networks.
- Reading the TMLR camera-ready version and checking the MNIST license terms.
