"""Phase 2C preflight (run BEFORE any holdout raw file is opened).

Checks, writing one JSON record:
  - the six holdout positions files (and their health files) match the SHA-256 hashes pre-registered in Phase 2B
    (reports/phase_2b/holdout_raw_sha256.txt and phase_2b_preflight.json); files are hashed, never parsed;
  - the frozen Phase 1.3A / 1.3B / 1.3C deliverables match their manifests;
  - the frozen reference sources (GTFS v32, Phase 1.2F inventory) match the Phase 1.3A source fingerprints;
  - the frozen Phase 2B model matches its freeze record and fingerprint file;
  - repository commit and worktree state, environment.
Exit code 0 only if every check passes."""
import argparse
import csv
import glob
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys

PHASE_2B_FINAL_COMMIT = "250c5e4"
HOLDOUT_DATES = ["2026-12-18", "2026-12-19", "2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(path, root, prefix=""):
    out = {"manifest": path, "checked": 0, "mismatch": [], "missing": []}
    for r in csv.DictReader(open(path)):
        f = r["file"]
        if f.startswith("repo:"):
            continue
        p = os.path.join(root, prefix + f) if prefix else os.path.join(root, f)
        if not os.path.exists(p):
            out["missing"].append(f)
            continue
        out["checked"] += 1
        if sha(p) != r["sha256"]:
            out["mismatch"].append(f)
    out["ok"] = not out["mismatch"] and not out["missing"] and out["checked"] > 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--holdout-raw", required=True)
    ap.add_argument("--gtfs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R, REPO = a.results, a.repo
    rec = {"phase": "2C preflight", "holdout_dates": HOLDOUT_DATES}
    g = lambda *c: subprocess.run(["git", "-C", REPO, *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
    rec["git"] = {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
                  "uncommitted_paths": g("status", "--porcelain").splitlines()}
    # ---- 1. holdout raw hashes against pre-registration (two independent records)
    pre_txt = {}
    for line in open(os.path.join(REPO, "reports", "phase_2b", "holdout_raw_sha256.txt")):
        if line.strip():
            h, f = line.split()
            pre_txt[f] = h
    pre_json = json.load(open(os.path.join(REPO, "reports", "phase_2b", "phase_2b_preflight.json")))["holdout_raw_files_sha256_not_read"]
    files = {}
    for d in HOLDOUT_DATES:
        for kind in ("positions", "health"):
            f = f"{kind}_{d}.parquet"
            p = os.path.join(a.holdout_raw, f)
            now = sha(p) if os.path.exists(p) else None
            files[f] = {"sha256_now": now, "pre_registered_txt": pre_txt.get(f), "pre_registered_preflight_json": pre_json.get(f),
                        "bytes": os.path.getsize(p) if now else None,
                        "match": now is not None and now == pre_txt.get(f) == pre_json.get(f)}
    extra = sorted(set(os.listdir(a.holdout_raw)) - set(files) - {"holdout_raw_sha256.txt"})
    rec["holdout_raw"] = {"folder": a.holdout_raw, "files": files, "all_match": all(v["match"] for v in files.values()), "unexpected_files": extra}
    # ---- 2. frozen deliverables
    rec["frozen_deliverables"] = {
        "phase_1_3a": manifest(os.path.join(R, "routes_phase1_3a_corrections", "phase_1_3a_deliverable_manifest.csv"), os.path.join(R, "routes_phase1_3a")),
        "phase_1_3b": manifest(os.path.join(R, "arrivals_phase1_3b_validation", "phase_1_3b_manifest.csv"), os.path.join(R, "arrivals_phase1_3b")),
        "phase_1_3c": manifest(os.path.join(R, "traveltimes_phase1_3c_validation", "phase_1_3c_manifest_sha256.csv"), R),
        "phase_2b": manifest(os.path.join(R, "modelling_phase2b", "phase_2b_manifest_sha256.csv"), R),
    }
    # phase_2b manifest has results: and repo: prefixes
    m2b = {"checked": 0, "mismatch": [], "missing": []}
    for r in csv.DictReader(open(os.path.join(R, "modelling_phase2b", "phase_2b_manifest_sha256.csv"))):
        f = r["file"]
        p = os.path.join(R, f[len("results:"):]) if f.startswith("results:") else os.path.join(REPO, f[len("repo:"):])
        if not os.path.exists(p):
            m2b["missing"].append(f)
            continue
        m2b["checked"] += 1
        if sha(p) != r["sha256"]:
            m2b["mismatch"].append(f)
    # the Phase 2C brief requires one append-only traceability clarification to the Phase 2B evaluation-boundary document:
    # accept that file only if its frozen version (at the Phase 2B final commit) still matches the manifest and the
    # current file is that version with text appended and nothing else changed
    amended = {}
    for f in list(m2b["mismatch"]):
        rel = f[len("repo:"):]
        if rel != "reports/phase_2b/phase_2b_evaluation_boundary.md":
            continue
        old = subprocess.run(["git", "-C", REPO, "show", f"{PHASE_2B_FINAL_COMMIT}:{rel}"], capture_output=True).stdout
        reg = next(r["sha256"] for r in csv.DictReader(open(os.path.join(R, "modelling_phase2b", "phase_2b_manifest_sha256.csv"))) if r["file"] == f)
        new = open(os.path.join(REPO, rel), "rb").read()
        ok = hashlib.sha256(old).hexdigest() == reg and new.startswith(old) and len(new) > len(old)
        amended[f] = {"frozen_version_commit": PHASE_2B_FINAL_COMMIT, "frozen_version_matches_manifest": hashlib.sha256(old).hexdigest() == reg,
                      "current_is_append_only": new.startswith(old), "appended_bytes": len(new) - len(old), "accepted": ok}
        if ok:
            m2b["mismatch"].remove(f)
    m2b["append_only_amendments"] = amended
    m2b["ok"] = not m2b["mismatch"] and not m2b["missing"]
    m2b["note"] = "results: and repo: entries; only the brief-required append-only amendment of the evaluation-boundary document is accepted"
    rec["frozen_deliverables"]["phase_2b"] = m2b
    # ---- 3. reference sources used by Phase 1.3A (GTFS, approved inventory)
    fp = json.load(open(os.path.join(R, "routes_phase1_3a", "fingerprints.json")))["after"]
    src = {"gtfs_v32": a.gtfs, "phase_1_2f": os.path.join(R, "stops_phase1_2f")}
    rs = {}
    for k, d in src.items():
        bad = [rel for rel, h in fp[k].items() if not os.path.exists(os.path.join(d, rel)) or sha(os.path.join(d, rel)) != h]
        rs[k] = {"files": len(fp[k]), "mismatch_or_missing": bad, "ok": not bad}
    rec["reference_sources"] = rs
    # ---- 4. frozen Phase 2B model
    fr = json.load(open(os.path.join(R, "modelling_phase2b", "final", "phase_2b_freeze_record.json")))
    fps = json.load(open(os.path.join(R, "modelling_phase2b", "final", "phase_2b_fingerprints.json")))
    mf = os.path.join(R, "modelling_phase2b", "final", "refit_A", "model.txt")
    rec["frozen_model"] = {"model_sha256_now": sha(mf), "freeze_record": fr["model_sha256"], "fingerprints": fps["model_sha256"],
                           "repo_copy": sha(os.path.join(REPO, "reports", "phase_2b", "freeze", "phase_2b_frozen_model.txt")),
                           "freeze_record_sha256_now": sha(os.path.join(R, "modelling_phase2b", "final", "phase_2b_freeze_record.json")),
                           "freeze_record_sha256_registered": fps["freeze_record_sha256"]}
    fm = rec["frozen_model"]
    fm["ok"] = fm["model_sha256_now"] == fm["freeze_record"] == fm["fingerprints"] == fm["repo_copy"] and fm["freeze_record_sha256_now"] == fm["freeze_record_sha256_registered"]
    # ---- 5. environment
    pk = {}
    for m in ("numpy", "pandas", "pyarrow", "scipy", "lightgbm", "matplotlib"):
        try:
            pk[m] = importlib.import_module(m).__version__
        except Exception as e:  # noqa: BLE001
            pk[m] = f"unavailable: {type(e).__name__}"
    rec["environment"] = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(), "packages": pk}
    ok = rec["holdout_raw"]["all_match"] and not extra and all(v["ok"] for v in rec["frozen_deliverables"].values()) and \
        all(v["ok"] for v in rs.values()) and fm["ok"]
    rec["all_checks_pass"] = bool(ok)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rec, open(os.path.join(a.out, "phase_2c_preflight.json"), "w"), indent=1)
    print(json.dumps({k: (v if k != "holdout_raw" else {"all_match": v["all_match"], "unexpected_files": v["unexpected_files"]}) for k, v in rec.items()}, indent=1, default=str)[:6000])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
