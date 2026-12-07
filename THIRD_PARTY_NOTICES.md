# Third-party notices

`src/third_party/modularity/` holds unchanged copies of four files from https://github.com/wrongu/modularity at commit 6b23dd8d695c6d049c28fe1ccae7c264b189d262: `associations.py`, `modularity.py`, `probability.py`, and `models/mnist.py` (saved as `mnist.py`). They are used under the MIT License, Copyright (c) 2022 Richard Lange; the full license text is in `src/third_party/modularity/LICENSE`.

The same files by full path: `src/third_party/modularity/associations.py`, `src/third_party/modularity/modularity.py`, `src/third_party/modularity/probability.py` and `src/third_party/modularity/mnist.py`.

Python dependencies (torch, torchvision, numpy, scipy, tqdm, pytest) are installed from PyPI under their own licenses and are not redistributed here; versions are pinned in `environment/uv.lock`.

MNIST (LeCun, Cortes and Burges) is read from a local copy and is not redistributed here. Its license terms were not checked.

The website's design review used Unslop by Damir Sokolovsky (https://heydamir.design/unslop), licensed CC BY 4.0, at commit 620163e: its SKILL.md and references/signs.md were read as a checklist. No Unslop text or code is copied into the site; the review is recorded in `website/UNSLOP_REVIEW.md`.

The website is built with Vite and TypeScript (MIT), installed from npm as build tools and not shipped in `website/dist/`.
