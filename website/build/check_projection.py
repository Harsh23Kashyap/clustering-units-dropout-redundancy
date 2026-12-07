"""Compare every field in dist/data.json back to claims.json and results/. Exit 1 on any difference."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import project_data  # noqa: E402

DIST = os.path.join(os.path.dirname(__file__), "..", "dist", "data.json")


def main():
    data = json.load(open(DIST))
    problems = []
    claims = {c["id"]: c for c in project_data.load("claims.json")["claims"]}
    for c in data["claims"]:
        src = claims.get(c["id"])
        if not src:
            problems.append(f"claim {c['id']} not in claims.json")
        elif any(src[k] != c[k] for k in ("text", "label", "display_values")):
            problems.append(f"claim {c['id']} differs from claims.json")
    if len(data["claims"]) != len(claims):
        problems.append("claim count differs")
    fresh = project_data.build_networks()
    if json.dumps(fresh, sort_keys=True) != json.dumps(data["networks"], sort_keys=True):
        problems.append("networks differ from the network files and the amended analysis")
    if data["source"]["analysis_sha256"] != project_data.sha256(os.path.join(project_data.PKG, project_data.ANALYSIS)):
        problems.append("analysis hash differs")
    body = {k: v for k, v in data.items() if k != "data_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != data["data_sha256"]:
        problems.append("data_sha256 does not match the data")
    for p in problems:
        print("FAIL", p)
    print("projection check", "FAIL" if problems else "PASS")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
