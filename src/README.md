# src

- modlib.py: training, S-hat^cov, Q* and the redundancy test. It calls the upstream model, similarity and modularity search unchanged and replaces only the Lightning training wrapper with a plain loop that keeps its settings.
- pipeline.py: one job per network: train (or leave untrained), score Q* per hidden layer, then the deduplicated and random-deletion arms. Each layer record keeps the matrix, kept units and cluster ids for the validator.
- cohort.py: the registered cohort and settings (runs 100 to 108 per arm, 3 untrained, 20-epoch cap).
- third_party/modularity/: four unchanged upstream files (MIT), see THIRD_PARTY_NOTICES.md.
