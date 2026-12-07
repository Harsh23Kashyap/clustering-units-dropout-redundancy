# Substance

## What an expert learns

In 20-epoch MNIST networks, deleting the near-duplicate units (S-hat^cov above 0.8) removes 0.0214 of the 0.0282 dropout gap in Q* beyond size-matched random deletion (0.761 of it; 9 networks per arm), so most of the dropout rise in modularity on this similarity measure comes from near-copies of units.

## Strongest objection

Deleting near-copies changes the matrix in a way random deletion does not: it removes exactly the high-similarity entries that Q* rewards, so a drop in Q* could follow from the deletion rule itself rather than from what dropout does to the network. The p 0.0 arm controls for part of this (mean D there was 0.0046), but p 0.5 networks have far more near-copies (0.436 against 0.119 of units), so the two arms lose different numbers of units and the difference in differences mixes "dropout makes copies" with "deleting more units lowers Q* more". A version that matches the number of deleted units across arms, or that trains to the paper's full early-stopping length, would answer this. Neither was run.

## Auditor verdict

Accept (2026-12-05). The extension asks a question the paper left open, the result is above the stated precision floor with a size-matched random control, and it holds at tau 0.7. It is not thin; its weight is limited by the unequal deletion counts and the 20-epoch cap, both stated above and on the site.

