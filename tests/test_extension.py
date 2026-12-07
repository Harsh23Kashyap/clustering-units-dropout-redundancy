import gzip
import json
import os
import struct
import sys

import numpy as np
import pytest
import torch

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, "src"))
sys.path.insert(0, os.path.join(PKG, "scripts"))
sys.path.insert(0, os.path.join(PKG, "..", "..", "toolkit"))

import analyze_extension  # noqa: E402
import cohort  # noqa: E402
import modlib as m  # noqa: E402
import pipeline  # noqa: E402
import run_extension  # noqa: E402
from prt import integrity  # noqa: E402


def gn_from_ids(sim, ids):
    """Girvan and Newman Q from a similarity matrix and cluster ids, written independently of the upstream code."""
    a = np.array(sim, dtype=float)
    np.fill_diagonal(a, 0.0)
    a = a / a.sum()
    deg = a.sum(axis=1)
    ids = np.array(ids)
    q = 0.0
    for c in set(ids.tolist()) - {-1}:
        mask = ids == c
        q += a[np.ix_(mask, mask)].sum() - deg[mask].sum() ** 2
    return q


def test_read_idx(tmp_path):
    path = tmp_path / "x-idx3-ubyte.gz"
    body = bytes(range(8))
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">BBBB", 0, 0, 8, 3) + struct.pack(">III", 2, 2, 2) + body)
    out = m.read_idx(str(path))
    assert out.shape == (2, 2, 2) and out.flatten().tolist() == list(range(8))


def test_components_dedup_and_redundancy():
    sim = torch.eye(4)
    sim[0, 1] = sim[1, 0] = 0.9
    sim[2, 3] = sim[3, 2] = 0.5
    units = torch.arange(4)
    assert m.redundant_components(sim, units, 0.8) == [[0, 1], [2], [3]]
    assert m.dedup_units(sim, units, 0.8) == [0, 2, 3]
    assert m.redundancy_index(sim, units, 0.8) == pytest.approx(0.5)


def test_qstar_finds_two_blocks():
    block = torch.ones(4, 4)
    sim = torch.block_diag(block, block)
    q, k, ids = m.qstar(sim, mc_steps=200, seed=0, with_ids=True)
    assert q == pytest.approx(0.5, abs=1e-6)
    assert gn_from_ids(sim.tolist(), ids) == pytest.approx(q, abs=1e-6)
    assert k == pytest.approx(2.0, abs=1e-4)


def test_pipeline_record_recomputes(monkeypatch):
    g = torch.Generator().manual_seed(0)
    data = ((torch.rand(400, 1, 28, 28, generator=g), torch.randint(0, 10, (400,), generator=g)),
            (torch.rand(200, 1, 28, 28, generator=g), torch.randint(0, 10, (200,), generator=g)))
    rec = pipeline.score_network(data, 0.5, 1e-5, run=7, trained=True, max_epochs=1, mc_steps=50,
                                 taus=(0.8,), n_random=2, threads=1)
    assert len(rec["layers"]) == 2
    for lay in rec["layers"]:
        assert gn_from_ids(lay["sim"], lay["ids_full"]) == pytest.approx(lay["q_full"], abs=1e-5)
        arm = lay["arms"][0]
        assert len(arm["q_random"]) == 2 and all(len(k) == arm["n_keep"] for k in arm["keep_random"])
        sub = np.array(lay["sim"])[np.ix_(arm["keep_dedup"], arm["keep_dedup"])]
        assert gn_from_ids(sub, arm["ids_dedup"]) == pytest.approx(arm["q_dedup"], abs=1e-5)


def test_runner_refuses_without_seal(tmp_path):
    with pytest.raises(SystemExit):
        run_extension.require_seal(str(tmp_path))


def test_runner_refuses_changed_seal(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "a.txt").write_text("one")
    integrity.seal(str(tmp_path), ["a.txt"])
    run_extension.require_seal(str(tmp_path))
    (tmp_path / "a.txt").write_text("two")
    with pytest.raises(SystemExit):
        run_extension.require_seal(str(tmp_path))


def test_runner_refuses_existing_output(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "a.txt").write_text("one")
    integrity.seal(str(tmp_path), ["a.txt"])
    out = tmp_path / "results" / "extension"
    out.mkdir()
    with pytest.raises(FileExistsError):
        run_extension.main(["--out", str(out)], pkg=str(tmp_path))


def test_seal_refuses_overwrite(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "a.txt").write_text("one")
    integrity.seal(str(tmp_path), ["a.txt"])
    with pytest.raises(FileExistsError):
        integrity.seal(str(tmp_path), ["a.txt"])


def fake_record(drop, run, q_full, q_dedup, q_random, red, acc=0.95):
    arm = {"tau": cohort.TAU, "redundancy_index": red, "q_dedup": q_dedup, "q_random": q_random}
    lay = {"q_full": q_full, "arms": [arm]}
    return {"drop": drop, "run": run, "trained": True, "test_acc": acc, "layers": [lay, lay]}


def test_analysis_on_known_values():
    recs = []
    for i in range(9):
        noise = (i - 4) * 0.001
        recs.append(fake_record(0.0, i, 0.12 + noise, 0.118 + noise, [0.12 + noise] * 2, 0.1))
        recs.append(fake_record(0.5, i, 0.15 + noise, 0.12 + noise, [0.15 + noise] * 2, 0.5))
    recs.append(fake_record(0.5, 9, 0.30, 0.0, [0.3, 0.3], 0.9, acc=0.5))
    out = analyze_extension.analyze(recs)
    assert out["n_excluded_low_accuracy"] == 1
    assert out["ordering_gap"]["diff"] == pytest.approx(0.03)
    assert out["primary_did"]["diff"] == pytest.approx(0.028)
    assert out["mechanism_holds"]
    assert out["decision"] == "supports the redundancy reading"


def test_analysis_tie():
    recs = []
    for i in range(9):
        noise = (i - 4) * 0.001
        recs.append(fake_record(0.0, i, 0.12 + noise, 0.12, [0.12 + noise, 0.12 - noise], 0.1))
        recs.append(fake_record(0.5, i, 0.15 + noise, 0.15, [0.15 - noise, 0.15 + noise], 0.5))
    assert analyze_extension.analyze(recs)["decision"].startswith("tie")


def test_cohort_is_fresh():
    assert not set(cohort.RUNS + cohort.UNTRAINED_RUNS) & set(cohort.EXPOSED_RUNS)
    assert len(cohort.RUNS) == 9 and len(cohort.jobs()) == 2 * 9 + 3
    assert json.dumps(cohort.jobs())


def test_analysis_excludes_nan_networks():
    recs = []
    for i, noise in enumerate((-0.002, 0.0, 0.002)):
        recs.append(fake_record(0.0, i, 0.12 + noise, 0.118 + noise, [0.12 + noise] * 2, 0.1))
        recs.append(fake_record(0.5, i, 0.15 + noise, 0.12 + noise, [0.15 + noise] * 2, 0.5))
    recs.append(fake_record(0.5, 9, 0.15, float("nan"), [0.15, 0.15], 0.5))
    out = analyze_extension.analyze(recs)
    assert out["n_excluded_nan"] == 1 and out["n_per_arm"]["0.5"] == 3
    assert out["decision"].startswith("inconclusive")


def test_analysis_ordering_failure():
    recs = []
    for i in range(9):
        noise = (i - 4) * 0.001
        recs.append(fake_record(0.0, i, 0.15 + noise, 0.12, [0.15] * 2, 0.1))
        recs.append(fake_record(0.5, i, 0.12 + noise, 0.10, [0.12] * 2, 0.5))
    assert analyze_extension.analyze(recs)["decision"].startswith("not interpretable")
