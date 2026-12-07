# Clustering units: do near-duplicate units carry the dropout rise in modularity?

This package reproduces one result of, and runs one sealed extension on, Lange, Rolnick and Kording, "Clustering units in neural networks: upstream vs downstream information" (TMLR 2022; arXiv 2203.11815). The upstream code is https://github.com/wrongu/modularity at commit 6b23dd8 (MIT).

## Question

The paper finds that dropout raises Q*, the modularity of the graph of hidden-unit similarities, and reads the rise as redundancy: dropout makes units into near-copies of each other. We asked whether deleting the near-copies removes the rise.

## Finding

In 9 of 9 trained MNIST networks per arm (784-64-64-10, dropout p 0.0 against p 0.5, L2 1e-5, runs 100 to 108, at most 20 training epochs), with 0 of 18 excluded:

- Dropout raised Q* on the S-hat^cov matrix by G = 0.0282 (95% Welch interval 0.0229 to 0.0335), from a mean of 0.116 to 0.144.
- Control: size-matched random deletion from the same matrix (8 draws). D is Q* after random deletion minus Q* after deleting units with an S-hat^cov partner above 0.8. Mean D was 0.0046 at p 0.0 and 0.0260 at p 0.5.
- Primary endpoint: DiD = 0.0214 (95% interval 0.0176 to 0.0253), 0.761 of G. The registered decision is "supports the redundancy reading" (interval above 0 and DiD at least 0.5 G).
- At tau 0.7: DiD = 0.0244 (95% interval 0.0140 to 0.0348), 0.867 of G, same decision.

Limit next to this result: training was capped at 20 epochs and all 18 trained networks used all 20, so the result covers capped training, not the paper's early stopping at up to 500 epochs. Dropout networks also lose more units to the deletion (0.436 against 0.119 of units have a near-copy), so the DiD mixes "dropout makes copies" with "deleting more units lowers Q* more". A version that matches the deleted count across arms was not run.

## What was reproduced, extended and built

- Reproduced: the ordering Q*(p 0.5) above Q*(p 0.0) on a development slice (runs 0 and 1) and in the sealed cohort. See BASELINE_FIDELITY.md.
- Extended: the deletion test above, registered in PROTOCOL.md and sealed before the cohort ran (results/freeze.json). One amendment (AMENDMENT-1.md) fixed a crash in the analysis's last write step without changing the analysis.
- The site (website/) shows one saved layer with its near-copy pairs, a bench over all 21 networks with a three-step deletion walk, a chart of D per network and an export of a layer case card that website/tools/check_export.py checks.

## Run it

```
cd environment && uv sync --python 3.12 --frozen && cd ..
environment/.venv/bin/python -m pytest -q tests
environment/.venv/bin/python -B validate/recompute.py --out "$(mktemp -d)/validation.json"
environment/.venv/bin/python scripts/run_extension.py --out "$(mktemp -d)/cohort"
cd website && npm ci && npm run build && npm run check && npm run preview
```

MNIST files go in `../../cache/datasets/mnist/` (see environment/README.md). The cohort run took 1113 s on 3 CPU workers here. The runner also writes results/extension-run.json at its last step and exits 1 if that file exists; the network files are complete before that step.

## Evidence labels

- actual local execution: the cohort run (21 of 21 networks, exit 0).
- separately implemented local validation: validate/recompute.py, which imports no producer code, passed 35 of 35 checks and rejected 10 of 10 planted corruptions.
- clean rerun: the sealed command run again into a new folder gave 21 of 21 network files equal except timings, on the same machine and locked environment.
- unrun: training to 500 epochs, the 30-setting grid, the other 7 similarity measures, a rerun on another machine.

## Other limits

One similarity measure, one L2 setting, one dataset and one architecture. The Monte Carlo search was not checked for reaching the global maximum of Q. MNIST license terms were not checked.

## Licenses and credits

Our code is under the MIT License (LICENSE). The four upstream files in src/third_party/modularity/ are unchanged MIT copies; see THIRD_PARTY_NOTICES.md and DATA_AND_LICENSES.md.

Prepared by Harsh Kashyap with help from AI coding assistants. Not affiliated with, reviewed or endorsed by the paper's authors or their institutions.

## Running the scripts from this repository

The scripts import one helper module, prt.integrity (file hashes and run receipts), which is included in vendor/prt/. Run them from the repository root with PYTHONPATH=vendor, for example `PYTHONPATH=vendor python3 -B scripts/<script>.py`. Where a command above sets PYTHONPATH=../../toolkit, use PYTHONPATH=vendor instead.
