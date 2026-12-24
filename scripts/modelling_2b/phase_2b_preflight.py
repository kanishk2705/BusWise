"""Phase 2B preflight: verify every frozen Phase 1.3C / Phase 2A artefact against its manifest, record the
environment, repository state, dataset fingerprints and the untouched holdout raw files (hash only; not read)."""
import argparse
import csv
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_manifest(path, root, select=lambda f: True):
    rows = list(csv.DictReader(open(path)))
    out = {"manifest": path, "checked": 0, "mismatch": [], "missing": []}
    for r in rows:
        f = r["file"]
        if f.startswith("repo:") or not select(f):
            continue
        p = os.path.join(root, f)
        if not os.path.exists(p):
            out["missing"].append(f)
            continue
        out["checked"] += 1
        if sha(p) != r["sha256"]:
            out["mismatch"].append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--results-root", default="/home/claude/results")
    ap.add_argument("--p2a-work", required=True)
    ap.add_argument("--holdout-raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = a.results_root
    rec = {}
    git = lambda *c: subprocess.run(["git", "-C", a.repo, *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
    rec["git"] = {"commit": git("rev-parse", "HEAD"), "status_porcelain_lines": len(git("status", "--porcelain").splitlines()), "branch": git("rev-parse", "--abbrev-ref", "HEAD")}
    rec["frozen_checks"] = {
        "phase_1_3c": check_manifest(os.path.join(R, "traveltimes_phase1_3c_validation", "phase_1_3c_manifest_sha256.csv"), R, lambda f: f.startswith("traveltimes_phase1_3c/") and "/charts/" not in f),
        "phase_2a": check_manifest(os.path.join(R, "modelling_phase2a_validation", "phase_2a_manifest_sha256.csv"), R,
                                   lambda f: f.startswith("modelling_phase2a/") and not f.startswith("modelling_phase2a/charts/05") and f not in ("modelling_phase2a/phase_2a_report.md",)),
        "phase_2a_audit": check_manifest(os.path.join(R, "modelling_phase2a", "audit", "phase_2a_audit_manifest_sha256.csv"), R),
    }
    # feature work inputs reused from Phase 2A (read-only): fingerprints
    fw = {}
    for root, _, files in os.walk(a.p2a_work):
        for f in files:
            if f.endswith(".parquet"):
                p = os.path.join(root, f)
                fw[os.path.relpath(p, a.p2a_work)] = sha(p)
    rec["phase_2a_feature_inputs_sha256"] = dict(sorted(fw.items()))
    rec["holdout_raw_files_sha256_not_read"] = {f: sha(os.path.join(a.holdout_raw, f)) for f in sorted(os.listdir(a.holdout_raw)) if f.endswith(".parquet")}
    pk = {}
    for m in ("numpy", "pandas", "pyarrow", "lightgbm", "sklearn", "scipy", "numba", "matplotlib"):
        try:
            pk[m] = importlib.import_module(m).__version__
        except Exception as e:  # noqa: BLE001
            pk[m] = f"unavailable: {type(e).__name__}"
    rec["environment"] = {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(), "packages": pk,
                          "mem_total_mb": int(open("/proc/meminfo").read().split()[1]) // 1024}
    json.dump(rec, open(os.path.join(a.out, "phase_2b_preflight.json"), "w"), indent=1)
    ok = all(not v["mismatch"] and not v["missing"] for v in rec["frozen_checks"].values())
    print(json.dumps({k: v for k, v in rec.items() if k != "phase_2a_feature_inputs_sha256"}, indent=1))
    print("frozen artefacts verified:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
