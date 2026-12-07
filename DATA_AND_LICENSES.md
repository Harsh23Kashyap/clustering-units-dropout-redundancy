# Data and licenses

| Item | Source | License | In this package |
|---|---|---|---|
| Our code (src/*.py, scripts/, tests/, validate/, website/) | written here | MIT (LICENSE) | yes |
| src/third_party/modularity/ (4 files) | https://github.com/wrongu/modularity at 6b23dd8 | MIT, Copyright (c) 2022 Richard Lange | yes, unchanged |
| MNIST (4 IDX files) | LeCun, Cortes and Burges; fetched by torchvision | not checked | no; sha256 values in FEASIBILITY.md |
| Python packages (torch, torchvision, numpy, scipy, tqdm, pytest) | PyPI, pinned in environment/uv.lock | their own | no |
| Vite, TypeScript | npm, pinned in website/package-lock.json | MIT | no (build tools only) |
| Saved results (results/) and site data (website/public/data.json) | produced here | MIT, as part of this package | yes |
| Paper | arXiv 2203.11815 | cited, not copied | no |
