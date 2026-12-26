"""Run the whole test suite (Phase 1.2-2D) and the Phase 2C/2D mutation scripts in a clean git worktree of a commit; write a log.
Phase 2D steps use synthetic fixtures only; the real model is never loaded."""
import argparse, datetime, os, platform, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument("--commit", required=True); ap.add_argument("--log", required=True)
ap.add_argument("--clean", default="/tmp/p2d_clean")
ap.add_argument("--steps", default=None, help="comma list of step numbers (1-based) to run; the log is appended to, not replaced"); a = ap.parse_args()
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache"); R = "/home/claude/results"
subprocess.run(["git", "-C", REPO, "worktree", "remove", "--force", a.clean], capture_output=True)
subprocess.run(["git", "-C", REPO, "worktree", "add", "--detach", a.clean, a.commit], check=True, capture_output=True)
head = subprocess.run(["git", "-C", a.clean, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "-C", a.clean, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
E = lambda **k: k  # noqa: E731
CMDS = [
 ({}, ["-m", "pytest", "-v", "-rs", "tests/holdout_2d"]),
 ({}, ["-m", "pytest", "-v", "-rs", "tests/holdout_2c"]),
 ({}, ["-m", "pytest", "-v", "-rs", "tests/modelling_2b"]),
 (E(BUSWISE_P2A_WORK=f"{W}/p2a", BUSWISE_P2A_OUT=f"{R}/modelling_phase2a", BUSWISE_P13C=f"{R}/traveltimes_phase1_3c",
    BUSWISE_P13C_MANIFEST=f"{R}/traveltimes_phase1_3c_validation/phase_1_3c_manifest_sha256.csv", BUSWISE_P2A_DET=f"{W}/p2a_det",
    BUSWISE_P2A_VALIDATION=f"{R}/modelling_phase2a_validation"), ["-m", "pytest", "-v", "-rs", "tests/modelling"]),
 (E(BUSWISE_P13C=f"{R}/traveltimes_phase1_3c", BUSWISE_P13B=f"{R}/arrivals_phase1_3b", BUSWISE_P13C_SOURCES=f"{W}/p13c_sources.json"), ["-m", "pytest", "-v", "-rs", "tests/traveltimes"]),
 (E(BUSWISE_P13B=f"{R}/arrivals_phase1_3b", BUSWISE_P13A=f"{R}/routes_phase1_3a", BUSWISE_P13A_WORK=f"{W}/p13a/work",
    BUSWISE_P12F=f"{R}/stops_phase1_2f/stop_inventory_phase_1_2f_approved.csv", BUSWISE_GTFS=f"{W}/gtfs_v32", BUSWISE_P13B_SOURCES=f"{W}/p13b_sources.json"), ["-m", "pytest", "-v", "-rs", "tests/arrivals"]),
 (E(BUSWISE_GTFS=f"{W}/gtfs_v32", BUSWISE_P12F=f"{R}/stops_phase1_2f/stop_inventory_phase_1_2f_approved.csv", BUSWISE_P13A=f"{R}/routes_phase1_3a",
    BUSWISE_P13A_WORK=f"{W}/p13a/work", BUSWISE_P13A_SOURCES=f"{W}/p13a/sources.json"), ["-m", "pytest", "-v", "-rs", "tests/routes"]),
 (E(BUSWISE_GTFS=f"{W}/gtfs_v32", BUSWISE_P12A=f"{W}/stops_full", BUSWISE_P12B=f"{R}/stops_phase1_2b", BUSWISE_P12C=f"{R}/stops_phase1_2c",
    BUSWISE_P12D=f"{R}/stops_phase1_2d", BUSWISE_P12E=f"{R}/stops_phase1_2e", BUSWISE_P12F=f"{R}/stops_phase1_2f"), ["-m", "pytest", "-v", "-rs", "tests/stops"]),
 ({}, ["scripts/audit/phase_2c_mutations.py", "--cache", W, "--out", "/tmp/p2c_mutations_clean.json"]),
 ({}, ["scripts/audit/phase_2c_review_mutations.py", "--cache", W, "--out", "/tmp/p2c_review_mutations_clean.json"]),
 ({}, ["scripts/audit/phase_2d_scoring_mutations.py", "--out", "/tmp/p2d_mutations_clean.json"]),
]
def short(s): return s.replace(W, "<work>").replace(R, "<results>")
sel = None if a.steps is None else {int(x) for x in a.steps.split(",")}
with open(a.log, "w" if sel is None else "a") as L:
    L.write(f"Phase 2D scoring-script test execution log (model never loaded; Phase 2D tests use synthetic fixtures)\nstarted (UTC): {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n"
            f"clean worktree: {a.clean} at commit {head}; uncommitted changes: {len(dirty.splitlines()) if dirty else 0}\n"
            f"python: {platform.python_version()}; platform: {platform.platform()}\npaths below: <work> = the Claude Science work folder's .cache; <results> = /home/claude/results\n\n")
    if sel is not None:
        L.write(f"\n===== partial re-run of step(s) {sorted(sel)} in a new clean worktree =====\n")
    codes = []
    for i, (env, args) in enumerate(CMDS, 1):
        if sel is not None and i not in sel:
            continue
        e = dict(os.environ); e.update(env); e["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run([sys.executable] + args, cwd=a.clean, env=e, capture_output=True, text=True)
        codes.append(p.returncode)
        L.write(f"===== $ {short(' '.join(f'{k}={v}' for k, v in env.items()))} python {short(' '.join(args))}   (exit {p.returncode}) =====\n")
        L.write(short(p.stdout) + ("\n" + short(p.stderr[-4000:]) if p.returncode else "") + "\n\n"); L.flush()
        print(args[-1] if args[0] == "-m" else args[0], p.returncode, short(p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""), flush=True)
    L.write(f"\nfinished (UTC): {datetime.datetime.now(datetime.timezone.utc).isoformat()}\nall exit codes 0: {all(c == 0 for c in codes)}\n")
subprocess.run(["git", "-C", REPO, "worktree", "remove", "--force", a.clean], capture_output=True)
sys.exit(0 if all(c == 0 for c in codes) else 1)
