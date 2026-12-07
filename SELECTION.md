# Paper selection

Checked 2026-12-02. Speed-first selection: two candidates shortlisted from the professor's OpenAlex record (author A5036107630), each run through the feasibility gate in order, first pass taken. The gate needs a CPU-only Apple laptop, free tools, pip-installable code with a license, public data, and a primary experiment whose scaled run plus a clean rerun fits in about 30 minutes.

His 2026 papers were not shortlisted. By title and venue they are a conceptual paper on representation (NBDT 2026), a meta-analysis of 59 macaque studies (eLife reviewed preprint 2026) and a position paper (ICML 2026), so none has a small primary experiment to rerun.

## Candidate 1: Interpolating between sampling and variational inference with infinite stochastic mixtures

- Venue and year: UAI 2022, PMLR volume 180.
- Authors: Richard D. Lange (1 of 4), Ari Benjamin, Ralf M. Haefner, Xaq Pitkow. Authorship checked on arXiv and in OpenAlex: the same author record (A5036107630) carries his RIT affiliation. Affiliations printed in the paper were not checked, because the artifact check failed first.
- Open access: https://arxiv.org/abs/2110.09618 (v2), https://proceedings.mlr.press/v180/lange22a/lange22a.pdf
- Code: https://github.com/wrongu/sampling-variational-demos at commit d0baa201521e1314deb33c3634db54b56926f677. No LICENSE file in the repository.
- Data: Stan reference problems stored as `data.json` files inside the repository. No license stated.
- Feasibility gate:
  - authorship: pass
  - access: pass
  - artifact: fail. The method runs as an `isvi` command inside a fork of CmdStan (git submodule https://www.github.com/wrongu/cmdstan) that has to be compiled from C++ source, and the code has no license.
  - data: unclear (no license)
  - compute fit: not estimated. `run.sh` launches 92 runs per problem (4 NUTS chains, 4 ADVI runs, and 4 chains for each of 21 lambda values), most of them drawing 10,000 samples, through GNU parallel.
  - scale: not assessed
  - result: **fail** (compile-from-source toolchain, unlicensed code)
- Substance scores (recorded but not used, since the gate failed): scientific value 22/30, centrality 22/25, headroom 14/20, scale invariance 8/15, application and fit 2/10. Total 68/100.

## Candidate 2: Clustering units in neural networks: upstream vs downstream information

- Venue and year: Transactions on Machine Learning Research (TMLR), 2022. OpenReview forum Euf7KofunK. arXiv 2203.11815 v1 (22 Mar 2022).
- Authors: Richard D. Lange (1 of 3; Department of Neurobiology, University of Pennsylvania, in arXiv v1), David S. Rolnick (Mila Québec AI Institute, McGill University), Konrad P. Kording (Department of Neurobiology, University of Pennsylvania). He wrote it during his Penn postdoc. The same OpenAlex author record (A5036107630) carries his RIT affiliation, and the code's LICENSE names Richard Lange as copyright holder.
- Open access: https://arxiv.org/abs/2203.11815 and https://openreview.net/forum?id=Euf7KofunK
- Code: https://github.com/wrongu/modularity at commit 6b23dd8d695c6d049c28fe1ccae7c264b189d262 (9 Jun 2022). MIT License, "Copyright (c) 2022 Richard Lange" (LICENSE file read).
- Data: MNIST, downloaded by `torchvision.datasets.MNIST`. Public. The license terms were not checked at this stage.
- Feasibility gate:
  - authorship: pass
  - access: pass
  - artifact: pass. Pure Python: PyTorch, PyTorch Lightning, clusim 0.4, numpy, scipy, pandas and tqdm, all from pip. One risk: `train.py` passes `gpus=` and `auto_select_gpus=` to the Lightning Trainer, which only Lightning 1.x accepts, and `requirements.txt` pins torch ~1.11 but does not list Lightning. The environment stage either pins a Lightning 1.x release or wraps the unchanged model and analysis modules in a small driver.
  - data: pass (public download)
  - compute fit: pass, by estimate. Each model is a 784-64-64-10 fully connected network (`models/mnist.py`) trained with Adam at learning rate 1e-3 and batch size 200, with early stopping. A run with 2 regularization settings at 2 or 3 seeds, an epoch cap, and 2 of the 8 similarity measures is estimated at under 15 minutes on a laptop CPU. That is an estimate; nothing has been timed.
  - scale: pass. The paper's sweep has 270 trained models (9 runs of 30 settings) and 500 untrained models. In the four upstream panels of Figure 3, Q* climbs with dropout probability across the whole range, so two settings with a few seeds should still show the effect against the band of untrained models.
  - result: **pass**
- Substance scores: scientific value 21/30, centrality 20/25, headroom 15/20, scale invariance 12/15, application and fit 8/10. Total 76/100.

## Chosen paper

Chosen paper: "Clustering units in neural networks: upstream vs downstream information" (Lange, Rolnick and Kording, TMLR 2022).

Why it won: it is the first of the two candidates to pass the gate. He is first author, and it compares hidden-unit representations of small trained networks on public data, which is the question his lab page lists first ("What makes a good and useful neural representation and how do we compare them?"). The code is MIT-licensed and installs from pip.

Result to reproduce (proposed): at reduced scale, the Figure 3 finding that dropout raises the modularity score Q* more than L2 weight decay does, and the Figure 4a finding that upstream and downstream similarity measures disagree on cluster assignments.
