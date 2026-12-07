# Environment setup on a fresh machine

Needs: uv (0.11 or later) and about 0.6 GB of disk for the environment (534 MB measured). CPU only; no GPU, no network access at run time once the data are in place.

```
cd environment
uv sync --python 3.12 --frozen      # installs exactly what uv.lock pins
```

Data: put the four MNIST IDX files (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`) in `../../cache/datasets/mnist/` relative to the package root, or pass another folder with `--data-dir`. Check them against the sha256 values in FEASIBILITY.md. torchvision's MNIST downloader fetches the same files (its MD5 list matched the cached copy): `uv run python -c "import torchvision; torchvision.datasets.MNIST('data', download=True)"` should write them under `data/MNIST/raw/`. That download command was not run here; this package used the cached copy.

Run the tests from the package root:

```
environment/.venv/bin/python -m pytest -q tests
```

The upstream modules in `src/third_party/modularity/` are unchanged copies of https://github.com/wrongu/modularity at 6b23dd8 under its MIT license (`src/third_party/modularity/LICENSE`).
