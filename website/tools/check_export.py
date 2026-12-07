"""Check an exported layer case card against the bundled data.json.

Usage: python3 website/tools/check_export.py <card.json>
Accepts the card only if its provenance matches the bundled data, every value equals the stored network record,
and the near-copy count recomputed from the exported matrix matches the stored redundancy index.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("live", "sim_tri", "redundancy", "n_keep", "q_full", "q_dedup", "d")


def bundled():
    for rel in ("../dist/data.json", "../public/data.json"):
        path = os.path.join(HERE, rel)
        if os.path.exists(path):
            return json.load(open(path))
    raise SystemExit("FAIL no bundled data.json")


def near_copies(tri, n, cut):
    has = [False] * n
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            if tri[k] > cut:
                has[i] = has[j] = True
            k += 1
    return sum(has)


def check(card, data):
    problems = []
    body = {k: v for k, v in data.items() if k != "data_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != data["data_sha256"]:
        problems.append("bundled data.json does not match its own sha256")
    for key in ("package_version", "data_sha256"):
        if card.get(key) != data.get(key):
            problems.append(f"{key} differs from the bundled data")
    ids = {c["id"] for c in data["claims"]}
    if not card.get("claim_ids") or not set(card["claim_ids"]) <= ids:
        problems.append("claim_ids missing or unknown")
    if card.get("tau") != data["tau"] or card.get("sim_scale") != data["sim_scale"]:
        problems.append("tau or sim_scale differs")
    nets = {n["id"]: n for n in data["networks"]}
    for side in ("case", "compare"):
        part = card.get(side) or {}
        net = nets.get(part.get("network"))
        if net is None or part.get("layer") not in (1, 2):
            problems.append(f"{side}: unknown network or layer")
            continue
        layer = net["layers"][part["layer"] - 1]
        for f in FIELDS:
            if part.get(f) != layer[f]:
                problems.append(f"{side}: {f} differs from the stored record")
        if part.get("test_acc") != net["test_acc"]:
            problems.append(f"{side}: test_acc differs")
        n = len(part.get("live", []))
        count = near_copies(part.get("sim_tri", []), n, data["tau"] * data["sim_scale"]) if n else -1
        if count != part.get("near_copy_units") or n == 0 or abs(count / n - layer["redundancy"]) > 1e-6:
            problems.append(f"{side}: near-copy count recomputed from the matrix does not match")
    return problems


def main():
    card = json.load(open(sys.argv[1]))
    problems = check(card, bundled())
    for p in problems:
        print("FAIL", p)
    print("export check", "FAIL" if problems else "PASS", card.get("case", {}).get("network"), "vs", card.get("compare", {}).get("network"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
