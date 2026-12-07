# Ideas

## Candidates

1. Redundancy deletion test (chosen). The paper explains the dropout rise in Q* as redundancy: units become near-copies within each cluster. Delete all but one unit of every near-duplicate group (pairs with S-hat^cov above a threshold) and compare Q* with deleting the same number of units at random from the same network. If the redundancy reading holds, targeted deletion lowers Q* in dropout networks far more than random deletion, and much more than it does in networks trained without dropout. Cost: 2 extra Monte Carlo searches per layer plus the random draws; no extra training.
2. Unit removal against unit noise. Train with multiplicative Gaussian noise whose variance matches Bernoulli dropout at p (variance p / (1 - p)) and compare Q* with Bernoulli dropout. If removal of whole units is what drives copying, Gaussian noise should raise Q* less. Weak point: averaging copies also cancels independent Gaussian noise, so both noise types may favor copies, and a tie would not separate the accounts. Cost: a second set of trained networks.
3. A size-matched null for Q*. Score each S-hat^cov against the same matrix after a random orthogonal rotation of its eigenvectors (spectrum kept, unit alignment destroyed) to ask how much of Q* comes from the eigenvalue spectrum alone. Useful for weakness 2 in GAP.md, but it does not test the redundancy mechanism directly, and the rotated matrix needs an absolute value step that changes its spectrum.

## Novelty check

Not searched (quick depth). Closest paper met in the reading: Filan, Casper, Hod, Wild, Critch and Russell, "Clusterability in Neural Networks", arXiv 2103.03386 (2021), cited on p10 of the chosen paper for dropout raising the clusterability of the weight graph. It works on weights, not on unit similarity, and the chosen paper's sections that were read do not report a deletion test of the redundancy reading. Neither point rules out a later paper that has done candidate 1.

## Chosen hypothesis

Dropout raises S-hat^cov modularity because it creates near-duplicate hidden units, and those duplicates carry the extra Q*.

- Mechanism check: networks trained with p = 0.5 have a higher redundancy index (the fraction of live units with at least one partner above the threshold) than networks trained with p = 0.0, in the mean over both hidden layers.
- Prediction (supports the reading): the drop in Q* from targeted deduplication, beyond the drop from size-matched random deletion, is larger in p = 0.5 networks than in p = 0.0 networks (difference-in-differences above zero, with a 95% interval that excludes zero), and it removes at least half of the dropout gap in Q*.
- Competing outcome (contradicts the reading): the difference-in-differences lies inside the equivalence margin, so near-duplicates above the threshold do not carry the dropout effect and the extra Q* sits in broader groups of moderately correlated units.
- These outcomes are told apart by the sign and size of one number per network, the paired gap between random and targeted deletion, with the margins fixed in PROTOCOL.md before the evaluation cohort is trained.
