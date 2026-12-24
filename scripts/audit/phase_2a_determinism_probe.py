"""Phase 2A audit: controlled LightGBM determinism experiment. Training and validation data only (no test rows).

--stage prepare : fixed 1M-row training sample (whole runs) + validation rows -> npz
--stage worker  : one fit in its own process with given overrides; prints the model SHA-256 and the histogram mode
                  LightGBM chose; scores the validation rows
--stage drive   : runs every configuration in separate processes (different PYTHONHASHSEED, with/without CPU load)"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))

ROUNDS = 60


def prepare(a):
    import pandas as pd
    import phase_2a_common as C
    import phase_2a_models as M
    cfg = C.load_cfg()
    cap = cfg["split"]["validation"][0]
    Tr = M.lgb_training_rows(a.work, ["train"], cap, cfg)
    keep = (pd.util.hash_pandas_object(Tr.run, index=False).to_numpy() % 1000) < 250
    Tr = Tr[keep].reset_index(drop=True)
    Tr["ha_init"] = M.ha_init(Tr)
    V = M.attach_hist(M.load_rows(a.work, ["validation"]), a.work, cap)
    V["ha_init"] = M.ha_init(V)
    np.savez(a.data, Xtr=M.lgb_features(Tr).to_numpy(np.float32), init_tr=Tr.ha_init.to_numpy(), lo_tr=Tr.travel_time_lower_s.to_numpy(),
             up_tr=Tr.travel_time_upper_s.to_numpy(), mid_tr=Tr.mid_c.to_numpy(), Xva=M.lgb_features(V).to_numpy(np.float32), init_va=V.ha_init.to_numpy(),
             lo_va=V.travel_time_lower_s.to_numpy(), up_va=V.travel_time_upper_s.to_numpy(), features=np.array(M.FEATURES))
    print("prepared", len(Tr), len(V))


def worker(a):
    import lightgbm as lgb
    import phase_2a_common as C
    import phase_2a_models as M
    cfg = C.load_cfg()
    d = np.load(a.data)
    ov = json.loads(a.overrides)
    fx = dict(cfg["models"]["lightgbm"]["fixed"])
    fx.pop("max_rounds"); fx.pop("early_stopping_rounds")
    p = {**fx, "num_leaves": 63, "verbose": 1, "metric": "None"}
    p.update({k: v for k, v in ov.items() if k not in ("kind", "early_stop")})
    feats = list(d["features"])
    import pandas as pd
    Xtr = pd.DataFrame(d["Xtr"], columns=feats)
    if ov["kind"] == "interval":
        lo_log = np.where(d["lo_tr"] > 0, np.log(np.maximum(d["lo_tr"], 1e-9)), -np.inf)
        gh = M.aft_objective(lo_log, np.log(np.maximum(d["up_tr"], 1.0)), 0.25)
        p["objective"] = lambda preds, data: gh(preds)[:2]
        ds = lgb.Dataset(Xtr, label=np.zeros(len(Xtr)), init_score=np.log(d["init_tr"]), categorical_feature=["route_code"])
    else:
        p["objective"] = "l1"
        ds = lgb.Dataset(Xtr, label=d["mid_tr"], init_score=d["init_tr"], categorical_feature=["route_code"])
    t = time.time()
    extra = {}
    if ov.get("early_stop"):
        p.pop("early_stop", None)
        dva = lgb.Dataset(pd.DataFrame(d["Xva"], columns=feats), label=np.zeros(len(d["init_va"])), init_score=np.log(d["init_va"]) if ov["kind"] == "interval" else d["init_va"], reference=ds, categorical_feature=["route_code"])

        def fe(preds, data):
            pr = np.exp(preds) if ov["kind"] == "interval" else preds
            return "mean_violation", float(C.violation(np.maximum(pr, 1.0), d["lo_va"], d["up_va"]).mean()), False
        b = lgb.train(p, ds, num_boost_round=1000, valid_sets=[dva], feval=fe, callbacks=[lgb.early_stopping(50, verbose=False)])
        extra = {"best_iteration": b.best_iteration}
    else:
        b = lgb.train(p, ds, num_boost_round=ROUNDS)
    s = b.model_to_string()
    s = re.sub(r"\[objective: .*?\]\n", "", s)          # the custom objective's repr holds a memory address
    s = s.split("\nparameters:")[0]                      # trees and feature info only
    raw = b.predict(pd.DataFrame(d["Xva"], columns=feats), raw_score=True, num_iteration=extra.get("best_iteration"))
    pred = np.exp(np.log(d["init_va"]) + raw) if ov["kind"] == "interval" else d["init_va"] + raw
    pred = np.maximum(pred, 1.0)
    viol = C.violation(pred, d["lo_va"], d["up_va"])
    np.save(a.pred_out, pred)
    print(json.dumps({"model_sha256": hashlib.sha256(s.encode()).hexdigest(), "val_mean_violation_s": float(viol.mean()), "seconds": round(time.time() - t, 1), **extra}))


def amplify(a):
    """Full-length fits with early stopping: do tiny row-wise vs col-wise differences change the stopping iteration?"""
    rows = []
    for name, ov in (("force_row_wise", {"force_row_wise": True}), ("force_col_wise", {"force_col_wise": True}), ("force_row_wise_repeat", {"force_row_wise": True})):
        po = os.path.join(a.out, f"pred_amplify_{name}.npy")
        o = {"num_threads": 2, "deterministic": True, **ov, "kind": "interval", "early_stop": True}
        r = subprocess.run([sys.executable, __file__, "--stage", "worker", "--data", a.data, "--pred-out", po, "--overrides", json.dumps(o)], capture_output=True, text=True)
        res = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1]) if r.returncode == 0 else {"error": r.stderr[-500:]}
        rows.append({"config": name, **res, "pred_file": po})
        print(rows[-1], flush=True)
    ref = np.load(rows[0]["pred_file"])
    for r in rows:
        r["max_abs_pred_diff_vs_row_wise_s"] = float(np.abs(np.load(r["pred_file"]) - ref).max())
    json.dump(rows, open(os.path.join(a.out, "determinism_amplify.json"), "w"), indent=1)


def drive(a):
    configs = []
    for kind in ("interval", "midpoint_l1"):
        configs += [
            ("phase2a_as_run", kind, {"num_threads": 2, "deterministic": True}),
            ("force_col_wise_2thr", kind, {"num_threads": 2, "deterministic": True, "force_col_wise": True}),
            ("force_row_wise_2thr", kind, {"num_threads": 2, "deterministic": True, "force_row_wise": True}),
            ("auto_1thr", kind, {"num_threads": 1, "deterministic": True}),
            ("deterministic_false_auto_2thr", kind, {"num_threads": 2, "deterministic": False}),
        ]
    reps = [("seed101", "101", False), ("seed202", "202", False), ("seed101_cpu_load", "101", True)]
    rows = []
    os.makedirs(a.out, exist_ok=True)
    for name, kind, ov in configs:
        for rep, hs, load in reps:
            busy = None
            if load:
                busy = subprocess.Popen([sys.executable, "-c", "import time\nt=time.time()\nwhile time.time()-t<600: pass"])
                time.sleep(1)
            po = os.path.join(a.out, f"pred_{name}_{kind}_{rep}.npy")
            r = subprocess.run([sys.executable, __file__, "--stage", "worker", "--data", a.data, "--pred-out", po, "--overrides", json.dumps({**ov, "kind": kind})],
                               capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": hs})
            if busy:
                busy.kill()
            mode = re.findall(r"Auto-choosing (\S+) multi-threading", r.stdout)
            res = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1]) if r.returncode == 0 else {}
            rows.append({"config": name, "kind": kind, "replicate": rep, "PYTHONHASHSEED": hs, "cpu_load": load, **{k: v for k, v in ov.items()},
                         "auto_chosen_mode": mode[0] if mode else "forced_or_not_reported", "returncode": r.returncode, **res, "pred_file": po})
            print(rows[-1], flush=True)
    json.dump(rows, open(os.path.join(a.out, "determinism_runs.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prepare", "worker", "drive", "amplify"])
    ap.add_argument("--work")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--pred-out")
    ap.add_argument("--overrides", default="{}")
    a = ap.parse_args()
    {"prepare": prepare, "worker": worker, "drive": drive, "amplify": amplify}[a.stage](a)


if __name__ == "__main__":
    main()
