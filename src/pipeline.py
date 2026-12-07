"""One job = one network: train (or leave untrained), score Q* per hidden layer, then the deduplicated and random arms.

Each layer record keeps the S-hat^cov matrix, the kept unit indices and the cluster ids, so a validator can recompute
every Q from the raw output without this code.
"""
import time

import torch

import modlib as m


def score_network(data, drop, l2, run, trained, max_epochs, mc_steps, taus, n_random, threads=2):
    torch.set_num_threads(threads)
    started = time.time()
    if trained:
        model, train_info = m.train(data, drop, l2, run, max_epochs)
    else:
        model, train_info = m.untrained(drop, run), {"untrained": True}
    record = {"drop": drop, "l2": l2, "run": run, "trained": trained, "max_epochs": max_epochs,
              "mc_steps": mc_steps, "taus": list(taus), "n_random": n_random,
              "test_acc": m.test_accuracy(model, data), "train": train_info, "layers": []}
    for layer, acts in enumerate(m.hidden_activity(model, data)):
        sim = m.norm_cov(acts)
        live = m.live_units(acts)
        q_full, k_full, ids_full = m.qstar(sim, mc_steps, seed=run * 100000 + layer, with_ids=True)
        layer_rec = {"layer": layer, "n_units": sim.size(0), "live": live.tolist(), "n_live": len(live),
                     "sim": sim.tolist(), "q_full": q_full, "clusters_full": k_full, "ids_full": ids_full, "arms": []}
        for t_i, tau in enumerate(taus):
            keep = m.dedup_units(sim, live, tau)
            arm = {"tau": tau, "redundancy_index": m.redundancy_index(sim, live, tau), "n_keep": len(keep),
                   "keep_dedup": keep}
            arm["q_dedup"], arm["clusters_dedup"], arm["ids_dedup"] = m.qstar(
                m.submatrix(sim, keep), mc_steps, seed=run * 100000 + 100 + 10 * t_i + layer, with_ids=True)
            gen = torch.Generator().manual_seed(run * 100000 + 500 + 10 * t_i + layer)
            arm["q_random"], arm["keep_random"], arm["ids_random"] = [], [], []
            for r in range(n_random):
                pick = live[torch.randperm(len(live), generator=gen)[:len(keep)]].sort().values
                q, _, ids = m.qstar(m.submatrix(sim, pick), mc_steps,
                                    seed=run * 100000 + 700 + 100 * r + 10 * t_i + layer, with_ids=True)
                arm["q_random"].append(q)
                arm["keep_random"].append(pick.tolist())
                arm["ids_random"].append(ids)
            layer_rec["arms"].append(arm)
        record["layers"].append(layer_rec)
    record["seconds"] = round(time.time() - started, 1)
    return record
