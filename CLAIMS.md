# Claims

Each claim below appears word for word in claims.json with its evidence pointers and display values. Labels follow the package standard.

| id | claim | label | evidence |
|---|---|---|---|
| C1 | In 9 of 9 trained networks per arm, dropout raised Q* by G = 0.0282 (95% interval 0.0229 to 0.0335), from a mean of 0.116 at p 0.0 to 0.144 at p 0.5. | clean rerun | results/amend-1/extension-analysis.json primary.ordering_gap |
| C2 | Removing near-duplicate units lowered Q* more than size-matched random deletion, by DiD = 0.0214 more in p 0.5 than in p 0.0 networks (95% interval 0.0176 to 0.0253), which is 0.761 of the dropout gap. | clean rerun | primary.primary_did, primary.did_share_of_gap; results/rerun.json |
| C3 | The registered decision is "supports the redundancy reading": the DiD interval lies above 0 and DiD is at least 0.5 of G. | clean rerun | primary.decision; PROTOCOL.md |
| C4 | Mean D (random minus targeted deletion) was 0.0046 in p 0.0 networks and 0.0260 in p 0.5 networks. | separately implemented local validation | primary.per_network; results/extension-validation.json |
| C5 | The share of units with a near-copy (S-hat^cov above 0.8) was 0.119 at p 0.0 and 0.436 at p 0.5, a difference of 0.317 (95% interval 0.274 to 0.361). | separately implemented local validation | primary.mechanism_check |
| C6 | At tau = 0.7, DiD was 0.0244 (95% interval 0.0140 to 0.0348), 0.867 of G, with the same decision. | clean rerun | sensitivity_tau.primary_did |
| C7 | Untrained reference networks (3 of 3) had Q* of 0.091, 0.101 and 0.096. | actual local execution | primary.untrained_q_full |
| C8 | No network was excluded: 0 of 18 for accuracy under 0.8 and 0 of 18 for a NaN Q*. Test accuracy was 0.9719 to 0.9767 at p 0.0 and 0.9594 to 0.9627 at p 0.5. | actual local execution | primary.n_excluded_*; results/extension/*.json test_acc |
| C9 | An independent validator passed 35 of 35 checks and rejected 10 of 10 planted corruptions. | separately implemented local validation | results/extension-validation.json |
| C10 | A clean rerun on the same machine and locked environment gave 21 of 21 network files equal except timings. | clean rerun | results/rerun.json |
| C11 | Training was capped at 20 epochs and all 18 trained networks used all 20, so the result covers capped training, not the paper's up to 500 epochs. | actual local execution | results/extension/*.json train.epochs_run; PROTOCOL.md |
| C12 | Training to 500 epochs, the 30-setting grid, the other 7 similarity measures and a rerun on another machine are unrun. | unrun | PROTOCOL.md Unrun; results/rerun.json environment |

Not claimed: any result beyond 20 epochs of training, any similarity measure other than S-hat^cov, or that the Monte Carlo search reached the global maximum of Q.
