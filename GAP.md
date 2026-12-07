# Gap

Paper: Lange, Rolnick and Kording, "Clustering units in neural networks: upstream vs downstream information", TMLR 2022 (arXiv 2203.11815v1 read at express depth: pages 1 to 3 and 5 to 12 in full, the rest skimmed).

## Demonstrated

- Setting: 784-64-64-10 fully connected networks on MNIST, 270 trained (9 runs of 30 regularization settings), 249 kept after dropping 21 with test accuracy under 80%, plus 500 untrained networks as a reference band. Units of each 64-unit hidden layer are clustered from 8 pairwise similarity matrices computed on the test set, by maximizing Girvan and Newman modularity Q with a spectral start and Monte Carlo search.
- Figure 3: dropout raises Q* the most of the three regularizers, most clearly in the upstream measures (about 0.25 for S-hat^cov at the highest dropout, read off the plot, against about 0.1 for untrained networks). L2 also raises Q*; L1 has a weak effect.
- Figure 4a: upstream measures agree with each other on cluster assignments, downstream measures agree with each other, and the two families disagree (element similarity near 0.4, read off the colorbar).
- Assumptions: similarity is pairwise; the Q null model (expected similarity as the product of average similarities) is taken as given, though the authors question its fit; clusters are hard; one dataset and one architecture.
- The dropout result comes with an explanation (p10 and p12): "dropout increases Q* by increasing the redundancy of hidden units", units "behaving like functional replicas of each other, separately for each cluster". The evidence offered is indirect: the number of clusters changes little (Figure S4), so the rise must come from sharper contrast between clusters. In the pages read, no experiment removes the redundant units and checks whether the Q* rise goes with them. The supplement (pp. 13 to 22) was only skimmed, so such a test there is not ruled out.

## Reproducible here

- The upstream model (`models/mnist.py`), the covariance similarity (`associations.py`) and the modularity search (`modularity.py`, `probability.py`) are MIT-licensed and run unchanged on torch 2.5.1 on this CPU (timing probe, 2026-12-02). Only the PyTorch Lightning training wrapper is replaced, by a plain loop with the same settings.
- Measured cost: 3.5 s per training epoch and 0.15 s for 200 Monte Carlo steps on a 64 x 64 matrix, so about 4 s for the 5000-step default (extrapolated, not timed at 5000).
- In reach: S-hat^cov Q* for a few seeds at 2 dropout settings, with an epoch cap. Out of reach in this package's budget: the full 30-setting grid at 9 runs, the 500 untrained networks, the 7 other similarity measures and Figure 4 (needs clusim, not installed).

## Weakness

1. The redundancy explanation of the dropout effect is an inference from cluster counts, not a tested mechanism. If it is right, deleting near-duplicate units should remove most of the extra Q* in dropout networks; if the clusters are broad groups of moderately correlated units, deleting near-duplicates should change little.
2. Q* has no size-matched null: comparisons across settings assume the score means the same thing whatever the number of live units.
3. The authors flag the null model and pairwise similarity as limits (sections 3 and 5); this package does not address those.

## Prior work

- Within the paper: Figure S4 (number of clusters against regularization) is the only evidence given for the redundancy reading; it was not read here (skimmed page).
- Closest paper met in the reading: Filan, Casper, Hod, Wild, Critch and Russell, "Clusterability in Neural Networks", arXiv 2103.03386 (2021), cited on p10 for dropout raising the clusterability of weights. That is a weight-graph result, not a test of unit redundancy.
- Later work: not searched (quick depth).

## Outcomes

- Useful: in dropout networks, deleting near-duplicate units lowers Q* well below deleting the same number of units at random, and the mechanism check holds (dropout networks have more near-duplicate units than networks without dropout). That supports the authors' reading with an intervention.
- Tie: the two deletions give Q* within the equivalence margin. Then near-duplicates above the threshold do not carry the dropout effect, and the reading needs another account.
- Failure: the baseline does not show Q*(p 0.5) above Q*(p 0.0) on the development slice, the mechanism check fails, or reruns of the Monte Carlo search disagree by more than the rerun tolerance.
