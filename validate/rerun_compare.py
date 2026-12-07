"""Compare the clean rerun with the first cohort run by the PROTOCOL.md rerun tolerance: every network's Q*_full
(mean over the 2 layers) within 0.005, DiD within 0.005 and the same decision. Exact equality is reported beside it
but is not a pass rule. The rerun's raw files are also checked with validate/recompute.py.

Usage: environment/.venv/bin/python -B validate/rerun_compare.py
"""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute as v  # noqa: E402

TOL = {"q_full_per_network": 0.005, "did": 0.005, "decision": "equal"}
COMMANDS = [
    "cd toolkit && env -i HOME PATH LANG TMPDIR PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=<empty folder in "
    "private/> python3 -m prt heavy -- ../projects/clustering-units-dropout-redundancy/environment/.venv/bin/python "
    "../projects/clustering-units-dropout-redundancy/scripts/with_receipt.py ../projects/clustering-units-dropout-redundancy/results/rerun-receipt.json.gz 3600 -- "
    "environment/.venv/bin/python scripts/run_extension.py --out results/rerun",
    "cd projects/clustering-units-dropout-redundancy && environment/.venv/bin/python -B scripts/analyze_extension_amend1.py --in results/rerun "
    "--out results/rerun/extension-analysis.json",
    "cd projects/clustering-units-dropout-redundancy && mv results/rerun-receipt.json.gz private/receipts/",
    "cd projects/clustering-units-dropout-redundancy && environment/.venv/bin/python -B validate/rerun_compare.py",
]


def main():
    os.chdir(v.PKG)
    first, first_prog = v.load("results/extension")
    second, second_prog = v.load("results/rerun")
    with open("results/amend-1/extension-analysis.json") as f:
        a1 = json.load(f)
    with open("results/rerun/extension-analysis.json") as f:
        a2 = json.load(f)
    with gzip.open("private/receipts/rerun-receipt.json.gz") as f:  # holds local paths in a traceback
        receipt = json.load(f)
    diffs, q_diffs, layer_diffs, identical = [], {}, [], 0
    if sorted(first) != sorted(second):
        diffs.append({"field": "file set", "first": sorted(first), "rerun": sorted(second)})
    for name in sorted(set(first) & set(second)):
        r1, r2 = first[name], second[name]
        q1 = sum(lay["q_full"] for lay in r1["layers"]) / len(r1["layers"])
        q2 = sum(lay["q_full"] for lay in r2["layers"]) / len(r2["layers"])
        q_diffs[name] = q2 - q1
        layer_diffs += [b["q_full"] - a["q_full"] for a, b in zip(r1["layers"], r2["layers"])]
        if abs(q2 - q1) > TOL["q_full_per_network"]:
            diffs.append({"field": f"{name} q_full mean over layers", "first": q1, "rerun": q2})
        strip = lambda r: {k: val for k, val in r.items() if k != "seconds"}  # noqa: E731
        identical += strip(r1) == strip(r2)
    did = {k: (a1[k]["primary_did"]["diff"], a2[k]["primary_did"]["diff"]) for k in ("primary", "sensitivity_tau")}
    if abs(did["primary"][1] - did["primary"][0]) > TOL["did"]:
        diffs.append({"field": "primary.primary_did.diff", "first": did["primary"][0], "rerun": did["primary"][1]})
    dec = {k: (a1[k]["decision"], a2[k]["decision"]) for k in ("primary", "sensitivity_tau")}
    if dec["primary"][0] != dec["primary"][1]:
        diffs.append({"field": "primary.decision", "first": dec["primary"][0], "rerun": dec["primary"][1]})
    checks, recomputed = v.validate(second, second_prog, a2)
    failed = [c["name"] for c in checks if not c["ok"]]
    if failed:
        diffs.append({"field": "independent recompute of the rerun files", "failed_checks": failed})
    last = [line for line in receipt["stderr"].splitlines() if line.strip()][-1:] or [""]
    final_error = {"exception": last[0].split(":")[0] if "Error" in last[0] else None,
                   "names_first_run_record": "results/extension-run.json" in last[0]}
    record = {
        "label": "clean rerun",
        "environment": "the sealed locked environment (environment/.venv, uv.lock unchanged, no new build); env -i "
                       "with HOME, PATH, LANG and TMPDIR only; PYTHONDONTWRITEBYTECODE=1 and PYTHONPYCACHEPREFIX set "
                       "to an empty folder, so no stored bytecode was read or written; new output folder results/rerun",
        "commands": COMMANDS,
        "compared": ["results/rerun/<21 network files>: layers[*].q_full mean over layers, per network",
                     "results/rerun/extension-analysis.json primary.primary_did.diff",
                     "results/rerun/extension-analysis.json primary.decision"],
        "excluded_fields": ["seconds (timings)", "progress.jsonl row order (workers finish in any order)",
                            "receipt seconds and stderr progress bars"],
        "receipt": "private/receipts/rerun-receipt.json.gz (kept private: its traceback holds local paths)",
        "tolerances": TOL,
        "matched": not diffs,
        "differences": diffs,
        "detail": {
            "networks_compared": len(q_diffs),
            "max_abs_q_full_diff_per_network": max(abs(x) for x in q_diffs.values()) if q_diffs else None,
            "max_abs_q_full_diff_per_layer": max(abs(x) for x in layer_diffs) if layer_diffs else None,
            "network_files_equal_except_seconds": f"{identical} of {len(q_diffs)}",
            "did_first_rerun": did, "decision_first_rerun": dec,
            "rerun_independent_recompute": f"{len(checks) - len(failed)} of {len(checks)} checks ok",
            "rerun_recomputed_primary": recomputed.get("primary"),
            "runner_returncode": receipt["returncode"], "runner_seconds": receipt["seconds"],
            "runner_final_error": final_error,
        },
    }
    text = json.dumps(record, indent=1)
    with open("results/rerun.json", "x") as f:
        f.write(text + "\n")
    print(f"matched {record['matched']}; {len(diffs)} differences; max per-network q_full diff "
          f"{record['detail']['max_abs_q_full_diff_per_network']}; identical {identical} of {len(q_diffs)}")


if __name__ == "__main__":
    main()
