"""Write public/data.json from validated results only. Fails if a validation did not pass or its input hash changed."""
import hashlib
import json
import os

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "..", "public", "data.json")
ANALYSIS = "results/amend-1/extension-analysis.json"
TAU = 0.8
SCALE = 10000  # similarity stored as integers out of 10000; the redundancy recount below must still match the record


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(rel):
    with open(os.path.join(PKG, rel)) as f:
        return json.load(f)


def redundancy(tri, n):
    """Share of the n live units with a partner above TAU, from the upper-triangle integer matrix."""
    has = [False] * n
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            if tri[k] > TAU * SCALE:
                has[i] = has[j] = True
            k += 1
    return sum(has) / n


def layer_record(layer, d_layer):
    live = layer["live"]
    sim = layer["sim"]
    tri = [round(sim[a][b] * SCALE) for i, a in enumerate(live) for b in live[i + 1:]]
    arm = next(x for x in layer["arms"] if x["tau"] == TAU)
    rec = {
        "layer": layer["layer"] + 1,
        "n_units": layer["n_units"],
        "live": live,
        "cluster": [layer["ids_full"][u] for u in live],
        "sim_tri": tri,
        "q_full": layer["q_full"],
        "redundancy": arm["redundancy_index"],
        "n_keep": arm["n_keep"],
        "keep": arm["keep_dedup"],
        "q_dedup": arm["q_dedup"],
        "d": d_layer,
    }
    assert abs(redundancy(tri, len(live)) - rec["redundancy"]) < 1e-6, "quantized matrix changes the near-copy count"
    return rec


def build_networks():
    per = load(ANALYSIS)["primary"]["per_network"]
    nets = []
    for arm in ("0.0", "0.5"):
        for i, run in enumerate(range(100, 109)):
            src = load(f"results/extension/trained-p{arm}-run{run}.json")
            row = per[arm][i]
            for a, b in zip(row["q_full_layers"], (L["q_full"] for L in src["layers"])):
                assert abs(a - b) < 1e-12, f"analysis row {arm}/{run} does not match its network file"
            nets.append({
                "id": f"p{arm}-run{run}", "trained": True, "dropout": float(arm), "run": run,
                "test_acc": src["test_acc"], "epochs_run": src["train"]["epochs_run"], "best_epoch": src["train"]["best_epoch"],
                "q_full": row["q_full"], "d": row["d"], "redundancy": row["redundancy"],
                "layers": [layer_record(L, row["d_layers"][k]) for k, L in enumerate(src["layers"])],
            })
    for run in range(100, 103):
        src = load(f"results/extension/untrained-p0.0-run{run}.json")
        nets.append({
            "id": f"untrained-run{run}", "trained": False, "dropout": 0.0, "run": run, "test_acc": src["test_acc"],
            "q_full": sum(L["q_full"] for L in src["layers"]) / len(src["layers"]), "d": None, "redundancy": None,
            "layers": [layer_record(L, None) for L in src["layers"]],
        })
    return nets


def main():
    validations = [f for f in os.listdir(os.path.join(PKG, "results")) if f.endswith("-validation.json")]
    assert validations, "no validation results"
    for name in validations:
        rec = load(os.path.join("results", name))
        assert rec["passed"] is True, f"{name} did not pass"
        for rel, digest in rec["inputs"].items():
            assert sha256(os.path.join(PKG, rel)) == digest, f"{rel} changed after {name}"
    assert load("results/rerun.json")["matched"] is True, "clean rerun did not match"
    claims = load("claims.json")["claims"]
    data = {
        "schema": 1, "package_version": "1.0.0", "tau": TAU, "sim_scale": SCALE,
        "source": {"analysis": ANALYSIS, "analysis_sha256": sha256(os.path.join(PKG, ANALYSIS))},
        "claims": [{k: c[k] for k in ("id", "text", "label", "display_values")} for c in claims],
        "networks": build_networks(),
    }
    body = json.dumps(data, sort_keys=True)
    data["data_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("wrote", os.path.relpath(OUT, PKG), len(data["networks"]), "networks")


if __name__ == "__main__":
    main()
