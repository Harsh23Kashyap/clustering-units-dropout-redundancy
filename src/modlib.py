"""Training, S-hat^cov and Q* for a scaled rerun of Lange, Rolnick and Kording (TMLR 2022), plus the redundancy test.

The model, the covariance similarity and the modularity search are the upstream MIT files in third_party/modularity,
unchanged. This module replaces only the PyTorch Lightning training wrapper with a plain loop that keeps its settings.
"""
import gzip
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import random_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "modularity"))
from associations import Covariance  # noqa: E402
from mnist import MnistSupervised  # noqa: E402
from modularity import cluster_id, girvan_newman, monte_carlo_modularity, soft_num_clusters  # noqa: E402

# Upstream LitWrapper default: seed = 286436723 + run.
SEED_BASE = 286436723


def read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(data_dir):
    """Returns ((x_train, y_train), (x_test, y_test)) scaled to [0, 1] like torchvision's ToTensor."""
    def pair(prefix):
        x = read_idx(os.path.join(data_dir, f"{prefix}-images-idx3-ubyte.gz"))
        y = read_idx(os.path.join(data_dir, f"{prefix}-labels-idx1-ubyte.gz"))
        return torch.from_numpy(x.copy()).float().div_(255.0).unsqueeze(1), torch.from_numpy(y.copy()).long()
    return pair("train"), pair("t10k")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def l2_norm(model):
    return sum((p ** 2).sum() for p in model.parameters() if p.ndim >= 2)


def train(data, drop, l2, run, max_epochs, patience=6, batch_size=200, threads=None):
    """Adam 1e-3, ReduceLROnPlateau(0.25, 3), early stopping on val loss (patience 6), 0.9/0.1 split, best-val weights."""
    if threads:
        torch.set_num_threads(threads)
    (x, y), _ = data
    seed = SEED_BASE + run
    n_train = int(len(x) * 0.9)
    tr, va = random_split(range(len(x)), [n_train, len(x) - n_train], generator=torch.Generator().manual_seed(seed))
    tr, va = torch.tensor(list(tr)), torch.tensor(list(va))
    seed_all(seed)
    model = MnistSupervised(pdrop=drop)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.25, patience=3)
    best_val, best_state, best_epoch, wait, history = float("inf"), None, -1, 0, []
    for epoch in range(max_epochs):
        model.train()
        order = tr[torch.randperm(len(tr))]
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            _, out = model(x[idx])
            loss = F.cross_entropy(out, y[idx]) + l2 * l2_norm(model)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            _, out = model(x[va])
            val_loss = F.cross_entropy(out, y[va]).item()
            val_acc = (out.argmax(1) == y[va]).float().mean().item()
        sched.step(val_loss)
        history.append({"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc})
        if val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "epochs_run": len(history), "best_val_loss": best_val,
                   "stopped_early": len(history) < max_epochs, "history": history}


def untrained(drop, run):
    seed_all(SEED_BASE + run)
    model = MnistSupervised(pdrop=drop)
    model.eval()
    return model


def test_accuracy(model, data):
    _, (x, y) = data
    with torch.no_grad():
        _, out = model(x)
    return (out.argmax(1) == y).float().mean().item()


def hidden_activity(model, data, batch_size=1000):
    _, (x, _) = data
    layers = None
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            hidden, _ = model(x[i:i + batch_size])
            layers = [[h] for h in hidden] if layers is None else [acc + [h] for acc, h in zip(layers, hidden)]
    return [torch.cat(chunks) for chunks in layers]


def norm_cov(acts, batch_size=100):
    """S-hat^cov from the upstream Covariance class (absolute correlation, dead units set to zero)."""
    sim = Covariance((acts.size(1),), True)
    for i in range(0, len(acts), batch_size):
        sim.batch_update(acts[i:i + batch_size])
    return sim.finalize()


def qstar(sim, mc_steps, seed, with_ids=False):
    """Q* and the soft cluster count from the upstream spectral start plus Monte Carlo search.

    With with_ids, also returns the cluster id of each row (-1 for a dead unit).
    """
    torch.manual_seed(seed)
    adj = sim - sim.diag().diag()
    if adj.size(0) < 2 or adj.sum() <= 0:
        out = (float("nan"), float("nan"))
        return out + ([-1] * adj.size(0),) if with_ids else out
    clusters, *_ = monte_carlo_modularity(adj, steps=mc_steps)
    out = (girvan_newman(adj, clusters).item(), soft_num_clusters(clusters).item())
    return out + (cluster_id(clusters).tolist(),) if with_ids else out


def live_units(acts, eps=1e-12):
    return torch.nonzero(acts.std(0) > eps).flatten()


def redundant_components(sim, units, tau):
    """Connected components of the graph on `units` with an edge wherever S-hat^cov exceeds tau."""
    parent = {int(u): int(u) for u in units}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ids = [int(u) for u in units]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if sim[a, b] > tau:
                parent[root(a)] = root(b)
    groups = {}
    for a in ids:
        groups.setdefault(root(a), []).append(a)
    return sorted(sorted(g) for g in groups.values())


def dedup_units(sim, units, tau):
    """One representative (lowest index) per redundant component."""
    return [g[0] for g in redundant_components(sim, units, tau)]


def redundancy_index(sim, units, tau):
    """Fraction of live units that have at least one partner above tau."""
    sub = sim[units][:, units].clone()
    sub.fill_diagonal_(0.0)
    return (sub.max(dim=1).values > tau).float().mean().item() if len(units) > 1 else float("nan")


def submatrix(sim, keep):
    keep = torch.as_tensor(keep, dtype=torch.long)
    return sim[keep][:, keep]
