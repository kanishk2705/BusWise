"""Phase 2B mutation tests: corrupt copies of real Phase 2B artefacts in memory (or in a temp folder) and confirm the
Phase 2B checks catch every corruption, while the unmutated controls pass. Nothing on disk is modified."""
import argparse
import copy
import csv
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling_2b"))
sys.path.insert(0, os.path.join(REPO, "tests", "modelling_2b"))
import phase_2b_train as T  # noqa: E402
import phase_2b_select as SEL  # noqa: E402
import checks_2b as K  # noqa: E402
import test_phase_2b_outputs as TO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = T.load_cfg()
    EXP = os.path.join(a.results, "modelling_phase2b", "experiments")
    TAB = os.path.join(a.results, "modelling_phase2b", "tables")
    res = []

    def rec(name, kind, errs, expect_fail):
        caught = bool(errs)
        res.append({"name": name, "kind": kind, "expected": "fail" if expect_fail else "pass", "outcome": "fail" if caught else "pass",
                    "ok": caught == expect_fail, "messages": errs[:3]})
        print(f"{'OK ' if caught == expect_fail else 'BAD'} {kind:8s} {name}: {errs[:1]}", flush=True)

    r_cat = json.load(open(os.path.join(EXP, "E2_cat", "result.json")))
    r_grp = json.load(open(os.path.join(EXP, "E2_grp", "result.json")))
    rd_cat = json.load(open(os.path.join(EXP, "E2_cat", "route_dictionary.json")))
    rd_grp = json.load(open(os.path.join(EXP, "E2_grp", "route_dictionary.json")))
    fit_cat = TO.fit_route_ids(r_cat)
    fit_grp = TO.fit_route_ids(r_grp)
    main_origin = TO.ORIGINS["MAIN"]

    # ---------------- route mapping
    rec("route dictionary (categorical)", "control", K.check_route_dict(rd_cat, fit_cat, "categorical_train_dict"), False)
    rec("route dictionary (grouped)", "control", K.check_route_dict(rd_grp, fit_grp, "grouped_regularised"), False)
    v = pq.read_table(os.path.join(TO.WORK, "rows.parquet"), columns=["route_id"], filters=[("partition", "==", "validation")]).to_pandas().route_id.astype(str)
    val_only = sorted(set(v) - set(fit_cat))
    m = copy.deepcopy(rd_cat)
    m["map"][val_only[0] if val_only else "__val_only__"] = max(m["map"].values()) + 1
    rec("validation route added to dictionary", "mutation", K.check_route_dict(m, fit_cat, "categorical_train_dict"), True)
    m = copy.deepcopy(rd_cat)
    m["unseen_code"] = 0
    rec("unseen code collides with a training route", "mutation", K.check_route_dict(m, fit_cat, "categorical_train_dict"), True)
    rec("unseen route mapped (control)", "control", K.check_unseen_mapping(T.route_feature, rd_cat), False)
    rec("unseen route mapped to code 0", "mutation", K.check_unseen_mapping(lambda ids, rd: np.where(np.array([i in rd["map"] for i in ids]), T.route_feature(ids, rd), 0.0), rd_cat), True)
    m = copy.deepcopy(rd_grp)
    big = max(set(fit_grp), key=list(fit_grp).count) if len(fit_grp) < 10 else pd.Series(fit_grp).value_counts().index[0]
    m["map"][big] = m["rare_code"]
    rec("large route pooled as rare", "mutation", K.check_route_dict(m, fit_grp, "grouped_regularised"), True)

    # ---------------- split integrity / causality
    rec("split (E2_cat)", "control", K.check_split(r_cat, main_origin), False)
    m = dict(r_cat, fit_dates=["2026-11-15", "2026-11-29"])
    rec("fit dates overlap validation", "mutation", K.check_split(m, main_origin), True)
    m = dict(r_cat, history_cap="2026-11-30")
    rec("history cap after first validation date", "mutation", K.check_split(m, main_origin), True)
    m = dict(r_cat, validate_dates=["2026-11-29", "2026-12-03"])
    rec("validation reaches a test date", "mutation", K.check_split(m, main_origin), True)
    day = "2026-11-30"
    a_ok = T.build_rows(TO.WORK, [day], "2026-11-29", 1.0)
    j = T.BASE_FEATURES.index("h_seg_q50")
    t = pq.read_table(os.path.join(TO.WORK, "rows.parquet"), columns=["rid", "seg"], filters=[("service_date", "==", day)]).to_pandas().set_index("rid")
    s = pd.read_parquet(os.path.join(TO.WORK, "hist", "H=2026-11-29", "seg.parquet")).set_index("seg")
    direct = s.q50.reindex(t.seg.reindex(a_ok["rid"]).to_numpy()).to_numpy()
    rec("history cap respected", "control", K.check_causal_cap(a_ok["X"][:, j], direct), False)
    a_bad = T.build_rows(TO.WORK, [day], "2026-12-01", 1.0)
    rec("history table includes the row's own date", "mutation", K.check_causal_cap(a_bad["X"][:, j], direct), True)

    # ---------------- LightGBM configuration
    rec("LightGBM configuration", "control", K.check_lgb_config(r_cat["lgb_params"], "4.7.0"), False)
    for k, val in (("force_row_wise", False), ("deterministic", False), ("num_threads", 0), ("seed", 1)):
        rec(f"LightGBM {k}={val}", "mutation", K.check_lgb_config(dict(r_cat["lgb_params"], **{k: val}), "4.7.0"), True)
    rec("LightGBM version drift", "mutation", K.check_lgb_config(r_cat["lgb_params"], "4.6.0"), True)

    # ---------------- exclusion and audit
    rows = list(csv.DictReader(open(os.path.join(TAB, "phase_2b_excluded_label_audit.csv"))))
    rec("excluded-label audit", "control", K.check_audit(rows), False)
    rec("audit row dropped", "mutation", K.check_audit(rows[1:]), True)
    m = copy.deepcopy(rows)
    import pandas.util as pu
    h_str = pu.hash_pandas_object(pd.Series([int(x["run"]) for x in m]).astype(str), index=False).to_numpy() % 1000
    for x, h in zip(m, h_str):
        x["in_sample_50"] = str(bool(h < 500))
    rec("sample membership hashed on string run IDs", "mutation", K.check_audit(m), True)
    n_exp = sum(x["service_date"] <= "2026-11-28" and x["service_date"] > "2026-11-14" and x["in_sample_50"] == "True" for x in rows)
    rec("exclusion count (E2_cat)", "control", K.check_exclusion(r_cat, n_exp, True), False)
    rec("exclusion flag off", "mutation", K.check_exclusion(dict(r_cat, exclude_nonpositive=False), n_exp, True), True)
    rec("exclusion count off by one", "mutation", K.check_exclusion(dict(r_cat, nonpositive_rows_in_fit_dates_sample=n_exp + 1), n_exp, True), True)

    # ---------------- predictions, metrics, fingerprints
    P = pd.read_parquet(os.path.join(EXP, "E2_cat", "validation_predictions.parquet"))
    L = pq.read_table(os.path.join(TO.WORK, "rows.parquet"), columns=["rid", "travel_time_lower_s", "travel_time_upper_s"],
                      filters=[("partition", "==", "validation")]).to_pandas()
    D = P.merge(L, on="rid")
    rec("validation predictions", "control", K.check_predictions(P.rid.to_numpy(), P.pred.to_numpy(), len(L)), False)
    p2 = P.pred.to_numpy().copy(); p2[0] = 0.5
    rec("prediction below 1 s", "mutation", K.check_predictions(P.rid.to_numpy(), p2, len(L)), True)
    p2 = P.pred.to_numpy().copy(); p2[1] = np.nan
    rec("NaN prediction", "mutation", K.check_predictions(P.rid.to_numpy(), p2, len(L)), True)
    r2 = P.rid.to_numpy().copy(); r2[1] = r2[0]
    rec("duplicate rid", "mutation", K.check_predictions(r2, P.pred.to_numpy(), len(L)), True)
    rec("dropped prediction rows", "mutation", K.check_predictions(P.rid.to_numpy()[:-10], P.pred.to_numpy()[:-10], len(L)), True)
    args = (D.pred.to_numpy(), D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy())
    rec("metric recomputation", "control", K.check_metric(*args, r_cat["val_mean_violation_s"], r_cat["val_coverage"]), False)
    rec("reported mean violation altered by 0.001 s", "mutation", K.check_metric(*args, r_cat["val_mean_violation_s"] + 1e-3, r_cat["val_coverage"]), True)
    rec("reported coverage altered by 0.0001", "mutation", K.check_metric(*args, r_cat["val_mean_violation_s"], r_cat["val_coverage"] + 1e-4), True)
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "model.txt")
        shutil.copy(os.path.join(EXP, "E2_cat", "model.txt"), f)
        rec("model fingerprint", "control", K.check_fingerprint(f, r_cat["model_sha256"]), False)
        b = bytearray(open(f, "rb").read()); b[len(b) // 2] ^= 1; open(f, "wb").write(bytes(b))
        rec("one bit flipped in model file", "mutation", K.check_fingerprint(f, r_cat["model_sha256"]), True)
        # frozen artefact preservation on a temp copy of two manifest entries
        man = os.path.join(a.results, "modelling_phase2a_validation", "phase_2a_manifest_sha256.csv")
        sel_files = ["modelling_phase2a/model_selection.json", "modelling_phase2a/dataset_split_summary.csv"]
        for fn in sel_files:
            os.makedirs(os.path.join(td, os.path.dirname(fn)), exist_ok=True)
            shutil.copy(os.path.join(a.results, fn), os.path.join(td, fn))
        rec("Phase 2A artefacts (temp copy)", "control", K.check_manifest(man, td, lambda x: x in sel_files), False)
        with open(os.path.join(td, sel_files[1]), "a") as fh:
            fh.write("\n")
        rec("Phase 2A artefact edited", "mutation", K.check_manifest(man, td, lambda x: x in sel_files), True)
        os.remove(os.path.join(td, sel_files[0]))
        rec("Phase 2A artefact deleted", "mutation", K.check_manifest(man, td, lambda x: x == sel_files[0]), True)

    # ---------------- selection
    stored = json.load(open(os.path.join(TAB, "phase_2b_selection.json")))
    rc = SEL.choose_route(EXP, cfg)
    rec("route selection reproduced", "control", K.check_selection(rc["selected"], stored["route_choice"]["selected"]), False)
    other = next(v for v in ("none", "categorical_train_dict", "grouped_regularised") if v != rc["selected"])
    rec("stored route choice altered", "mutation", K.check_selection(rc["selected"], other), True)

    out = {"n": len(res), "mutations": sum(r["kind"] == "mutation" for r in res), "controls": sum(r["kind"] == "control" for r in res),
           "mutations_caught": sum(r["kind"] == "mutation" and r["outcome"] == "fail" for r in res),
           "controls_passed": sum(r["kind"] == "control" and r["outcome"] == "pass" for r in res), "all_ok": all(r["ok"] for r in res), "results": res}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print({k: v for k, v in out.items() if k != "results"})
    sys.exit(0 if out["all_ok"] else 1)


if __name__ == "__main__":
    main()
