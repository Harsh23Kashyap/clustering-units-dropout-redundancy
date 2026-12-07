# Findings

Paper: Lange, Rolnick and Kording, "Clustering units in neural networks: upstream vs downstream information" (TMLR 2022; arXiv 2203.11815v1). Code: github.com/wrongu/modularity at commit 6b23dd8 (MIT).

## Primary result

Question: dropout raises Q* (modularity of the unit similarity graph) in the paper. Do near-duplicate hidden units carry that rise?

In 9 of 9 trained MNIST networks per arm (784-64-64-10, p = 0.0 against p = 0.5, L2 1e-5, runs 100 to 108), with no network excluded (0 of 18 for accuracy under 0.8, 0 of 18 for a NaN Q*):

- Dropout gap in Q* on the full S-hat^cov matrix: G = 0.0282 (95% Welch interval 0.0229 to 0.0335). Mean Q* was 0.116 at p 0.0 and 0.144 at p 0.5. The paper's ordering holds in this cohort.
- Primary endpoint, difference in differences at tau = 0.8: DiD = 0.0214 (95% interval 0.0176 to 0.0253). That is 0.761 of G. The registered target was an interval above 0 and DiD of at least 0.5 G, so the registered decision is "supports the redundancy reading".
- Mechanism check: the share of live units that have a partner with S-hat^cov above 0.8 was 0.119 at p 0.0 and 0.436 at p 0.5, a difference of 0.317 (95% interval 0.274 to 0.361).

Label: actual local execution, checked by separately implemented local validation and a clean rerun.

## Control

The control was size-matched random deletion from the same matrix: 8 draws, each removing as many live units as the targeted deletion did. D is Q* after random deletion minus Q* after targeted deletion, averaged over the 2 hidden layers. Mean D was 0.0046 in p 0.0 networks and 0.0260 in p 0.5 networks. So in networks trained without dropout, removing the near-copies changes Q* by about as little as removing random units, and the p 0.0 arm serves as the second difference. Untrained reference networks (3 of 3) had Q* of 0.091, 0.101 and 0.096.

## Sensitivity

At tau = 0.7 (9 of 9 per arm): DiD = 0.0244 (95% interval 0.0140 to 0.0348), 0.867 of G, the same decision. The interval is wider because at 0.7 targeted deletion keeps few units in some second layers.

## Checks

- Independent recompute: a validator written without importing the producer code recomputed 798 Q values from the stored matrices and cluster ids, the kept units, D, G, DiD, the intervals and the decision. 35 of 35 checks passed, and 10 of 10 planted corruptions were rejected.
- Clean rerun: the sealed command run again into a new folder gave 21 of 21 network files equal except timings. DiD and the decision were the same at both thresholds. Same machine and same locked environment; a different machine or a fresh environment build was not tried.

## What failed

- The sealed analysis script crashed on its last step (a numpy bool passed to json.dump) after writing a partial file. AMENDMENT-1.md adds a wrapper that calls the sealed analysis unchanged and converts numpy scalars before writing. The partial file is a byte-exact prefix of the amended output.
- The runner writes results/extension-run.json whatever output folder it is given, so the rerun exited 1 at that last step after writing all 21 network files. This was expected and the outputs are complete.
- The first rerun attempt was stopped under heavy machine load and left no output.

## Limits

- Training was capped at 20 epochs. All 18 trained networks ran the full 20 epochs, so the result covers capped training only, not the paper's up to 500 epochs.
- One similarity measure (S-hat^cov), one L2 setting, one dataset (MNIST), one architecture.
- The Monte Carlo search was not checked for reaching the global maximum. Repeat searches on one matrix differed by up to 0.0017 on the development slice.
- Test accuracy was 0.9719 to 0.9767 at p 0.0 and 0.9594 to 0.9627 at p 0.5.
- MNIST license terms were not checked, and the TMLR camera-ready version was not read.

## Unrun

- Training to the paper's early-stopping length (up to 500 epochs), the full 30-setting grid, the other 7 similarity measures, Figure 4 and the 500 untrained networks.
- A rerun on a different machine or from a fresh environment build.
