# Feasibility

Checked 2026-12-02 on an Apple silicon laptop (14 cores, 48 GB RAM, CPU only).

## Tools

| Tool | Version | Source |
|---|---|---|
| uv | 0.11.31 | Homebrew |
| Python | 3.12.13 | uv-managed interpreter |
| torch | 2.5.1 | PyPI wheel (cp312, macOS arm64) |
| torchvision | 0.20.1 | PyPI wheel; used only to cross-check the MNIST MD5 list |
| numpy | 1.26.4 | PyPI wheel |
| scipy | 1.13.1 | PyPI wheel; t quantiles in the analysis |
| tqdm | 4.67.1 | PyPI wheel; imported by the upstream modules |
| pytest | 8.3.5 | PyPI wheel |

Lockfile: `environment/uv.lock` (34 packages resolved). Project file: `environment/pyproject.toml`.

## Install commands used

```
cd environment
uv lock --python 3.12        # resolved 34 packages in 0.94 s
uv sync --python 3.12 --frozen   # 11.6 s, wheels from the shared uv cache
```

Logs: `environment/uv-lock.log`, `environment/uv-sync.log`.

## Pinned inputs

- Upstream code: https://github.com/wrongu/modularity at 6b23dd8d695c6d049c28fe1ccae7c264b189d262, MIT. Five files copied unchanged into `src/third_party/modularity/` (sha256):
  - `associations.py` fe8046a7436b34d0974d5985c85564f700b6734e28cec1814aae4a143574f4c4
  - `modularity.py` a44c0a4697ae9f6388c16b8c96ce7dd4bfc44f7e145f63147b9fcba232659118
  - `probability.py` c83961fe58bdbf4e8565293d7175d84543778661c3732603474261a326fe057a
  - `mnist.py` (upstream `models/mnist.py`) e03dda894e9b595f5522e75e42249596f5f6ea3f19ddcfe01a0ecc97d0269eae
  - `LICENSE` 4c8625151ec13d0691e39398e2c0e1b9714b8cf4017e21efa86f8776a2b9dc86
- MNIST, the four IDX files in the shared cache `cache/datasets/mnist/` (sha256). Their MD5 values match the list in torchvision 0.20.1 (`torchvision/datasets/mnist.py`, lines 43 to 46), 4 of 4:
  - `train-images-idx3-ubyte.gz` 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
  - `train-labels-idx1-ubyte.gz` 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
  - `t10k-images-idx3-ubyte.gz` 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
  - `t10k-labels-idx1-ubyte.gz` f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
- MNIST license terms: not checked (open question carried from the reading stage).

## Decisions

- PyTorch Lightning is not installed. `train.py` needs the Lightning 1.x Trainer arguments (`gpus=`, `auto_select_gpus=`), and the training wrapper is short, so `src/modlib.py` reimplements its loop with the same optimizer, schedule, early stopping, split rule and checkpoint choice. Everything downstream of training is the upstream code.
- The data are read straight from the IDX files with numpy, scaled to [0, 1] as torchvision's `ToTensor` does, so no download happens at run time.
- clusim is not installed: Figure 4 (cluster agreement) is outside this package's scope.

## Preflight

- Import of the 4 upstream modules under torch 2.5.1: passed (timing probe, 2026-12-02).
- One training epoch (p 0.5, L2 1e-5, 54,000 training images, batch 200): 3.5 s, validation accuracy 0.902 after 1 epoch.
- 200 Monte Carlo modularity steps on one 64 x 64 S-hat^cov: 0.15 s.
- The baseline on the development slice: see BASELINE_FIDELITY.md for its timing and result.
- Unit tests: `environment/.venv/bin/python -m pytest -q tests`, 13 passed in 4.06 s (2026-12-02).
- The runner refused to start before the seal existed ("refusing to run: no protocol seal at results/freeze.json", exit code 1) and wrote nothing.
