"""Refresh the Phase 2C manifest after the review gate: re-hash every listed file, report which changed, and add the
review deliverables. Writes the manifest and a change list; frozen and holdout_raw entries must be unchanged."""
import csv, glob, hashlib, json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOTS = {"repo": REPO, "results": "/home/claude/results", "work": os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache")}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
man = os.path.join(REPO, "reports/phase_2c/phase_2c_manifest_sha256.csv")
rows = list(csv.DictReader(open(man)))
seen = {r["file"] for r in rows}
changed, missing = [], []
def path_of(f):
    k, _, rest = f.partition(":")
    if k == "holdout_raw": return None
    return os.path.join(ROOTS[k], rest)
for r in rows:
    p = path_of(r["file"])
    if p is None: continue
    if not os.path.exists(p): missing.append(r["file"]); continue
    s = sha(p)
    if s != r["sha256"]:
        changed.append({"file": r["file"], "old": r["sha256"], "new": s}); r["sha256"], r["bytes"] = s, str(os.path.getsize(p))
add = [("repo", x) for pat in ("reports/phase_2c/review/**/*", "reports/phase_2c/phase_2c_review_corrections.md", "reports/phase_2c/phase_2c_evaluation_protocol.md",
       "reports/phase_2c/phase_2c_readiness_report.md", "scripts/holdout_2c/phase_2c_review_audit.py", "scripts/holdout_2c/phase_2c_replay_audit.py",
       "scripts/holdout_2c/phase_2c_batch_sensitivity.py", "scripts/audit/phase_2c_review_mutations.py", "scripts/audit/phase_2c_update_manifest.py",
       "scripts/audit/phase_2c_run_suite.py", "tests/holdout_2c/checks_2c_review.py", "tests/holdout_2c/test_phase_2c_review.py") for x in glob.glob(os.path.join(REPO, pat), recursive=True)]
add += [("results", x) for x in glob.glob("/home/claude/results/holdout_phase2c/review/**/*", recursive=True)]
added = []
for k, p in add:
    if not os.path.isfile(p): continue
    f = f"{k}:{os.path.relpath(p, ROOTS[k])}"
    if f in seen: continue
    rows.append({"file": f, "bytes": str(os.path.getsize(p)), "sha256": sha(p)}); seen.add(f); added.append(f)
with open(man, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "bytes", "sha256"]); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["file"]))
bad = [c for c in changed if not c["file"].startswith(("repo:reports/phase_2c", "repo:scripts/holdout_2c/phase_2c_config.json", "repo:tests/holdout_2c", "repo:scripts/audit/phase_2c", "repo:scripts/holdout_2c/phase_2c_replay"))]
out = {"changed": changed, "missing": missing, "added": added, "unexpected_changes": bad}
json.dump(out, open(os.path.join(REPO, "reports/phase_2c/review/phase_2c_manifest_changes.json"), "w"), indent=1)
print(json.dumps({k: (v if k != "added" else len(v)) for k, v in out.items()}, indent=1))
sys.exit(1 if bad or missing else 0)
