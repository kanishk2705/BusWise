"""Phase 2B experiment driver. Runs the pre-declared experiments one at a time, each in its own process, and resumes:
an experiment whose result.json exists is skipped. E3 uses the route variant chosen from E2 by the pre-declared rule
(phase_2b_select.choose_route)."""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phase_2b_select as SEL  # noqa: E402


def run(work, out, name, fit, val, cap, route, frac, excl):
    o = os.path.join(out, name)
    if os.path.exists(os.path.join(o, "result.json")):
        print("skip", name, flush=True)
        return
    cmd = [sys.executable, os.path.join(HERE, "phase_2b_train.py"), "--stage", "fit", "--work", work, "--out", o, "--name", name,
           "--fit", *fit, "--validate", *val, "--cap", cap, "--route", route, "--fraction", str(frac)] + (["--exclude-nonpositive"] if excl else [])
    print("run", " ".join(cmd[2:]), flush=True)
    os.makedirs(o, exist_ok=True)
    with open(os.path.join(o, "train.log"), "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"{name} failed ({r.returncode}); see {o}/train.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", choices=["main", "rolling", "all"], default="all")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "phase_2b_config.json")))
    M = next(o for o in cfg["rolling_origin"]["origins"] if o["id"] == "MAIN")
    if a.plan in ("main", "all"):
        for e in cfg["experiments"]:
            if e["id"].startswith("E3"):
                continue
            run(a.work, a.out, e["id"], M["fit"], M["validate"], M["history_cap"], e["route"], e["fraction"], e["exclude_nonpositive"])
        route = SEL.choose_route(a.out, cfg)["selected"]
        print("route selected on validation:", route, flush=True)
        for e in cfg["experiments"]:
            if e["id"].startswith("E3"):
                run(a.work, a.out, e["id"], M["fit"], M["validate"], M["history_cap"], route, e["fraction"], e["exclude_nonpositive"])
    if a.plan in ("rolling", "all"):
        ro = cfg["rolling_origin"]
        for o in ro["origins"]:
            if o["id"] == "MAIN":
                continue
            for v in ro["variants"]:
                run(a.work, a.out, f"{o['id']}_{v}", o["fit"], o["validate"], o["history_cap"], v, ro["fraction"], True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
