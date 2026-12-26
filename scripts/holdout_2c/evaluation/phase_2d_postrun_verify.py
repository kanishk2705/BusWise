"""Phase 2D post-run integrity verification. It reads the outputs and the frozen inputs only; it never loads the model.

It checks:
- output hashes against the outputs list, the run record and the ledger;
- the population and the subgroup counts in both prediction files;
- that each prediction file used its own feature file (ha_init equals that file's values) and history cap;
- the prediction and violation formulas;
- that every metric in the metrics JSON and the long CSV equals a recompute with the frozen interval_metrics;
- the run record: model loaded once after the preflight, inputs unchanged after the run, git head.
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling"))
import phase_2a_common as C2A  # noqa: E402

OUT = "/home/claude/results/holdout_phase2d/scoring"
LED = "/home/claude/results/holdout_phase2d"
WORK = os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache", "p2c")
LABELS = "/home/claude/results/holdout_phase2c/tables/phase_2c_holdout_labels.parquet"
EXP = {"n": 3302804, "status_strong_attachment": 1582097, "status_acceptable_with_caution": 729732, "status_partial_run": 649981,
       "status_ambiguous_attachment": 340994, "nonpositive_geometry": 3350, "nonpositive_geometry_upper_le_0": 16, "unseen_segment_history": 1452}
DATES = {"2026-12-18": 539236, "2026-12-19": 549708, "2026-12-20": 594687, "2026-12-21": 550009, "2026-12-22": 554213, "2026-12-23": 514951}
M, H = "lightgbm_interval_phase2b", "historical_average"
checks = []


def ok(name, cond, detail=""):
    checks.append({"check": name, "pass": bool(cond), "detail": detail})
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()).hexdigest()


def close(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
    return a == b


def main():
    # 1. hashes
    listed = {r["file"]: r for r in csv.DictReader(open(os.path.join(OUT, "phase_2d_outputs_sha256.csv")))}
    files = sorted(os.listdir(OUT))
    ok("output folder holds exactly the six schema files", files == sorted(list(listed) + ["phase_2d_outputs_sha256.csv"]), ", ".join(files))
    ok("no .partial folder left", not os.path.exists(OUT + ".partial"))
    for f, r in listed.items():
        ok(f"hash of {f} equals the outputs list", sha(os.path.join(OUT, f)) == r["sha256"] and os.path.getsize(os.path.join(OUT, f)) == int(r["bytes"]))
    RR = json.load(open(os.path.join(OUT, "phase_2d_run_record.json")))
    for f in ("phase_2d_predictions_primary.parquet", "phase_2d_predictions_sensitivity.parquet", "phase_2d_holdout_metrics.json", "phase_2d_holdout_metrics_long.csv"):
        ok(f"run record hash of {f} equals the file", RR["outputs"][f]["sha256"] == sha(os.path.join(OUT, f)))
    led = sorted(os.listdir(LED))
    started = [x for x in led if x.startswith("phase_2d_scoring_started_") and not x.endswith(".model_loaded.json")]
    finished = [x for x in led if x.startswith("phase_2d_scoring_finished_")]
    loaded = [x for x in led if x.endswith(".model_loaded.json")]
    ok("ledger: one started marker, one model-loaded note, one finished record", (len(started), len(loaded), len(finished)) == (1, 1, 1), ", ".join(led))
    LR = json.load(open(os.path.join(LED, finished[0])))
    ok("ledger record holds the run-record hash", LR["run_record_sha256"] == sha(os.path.join(OUT, "phase_2d_run_record.json")))
    MJ = json.load(open(os.path.join(OUT, "phase_2d_holdout_metrics.json")))
    ok("ledger prediction hashes equal the metrics file and the run record",
       LR["metrics_prediction_sha256"] == {k: MJ[k]["prediction_sha256"] for k in ("primary", "sensitivity")} == RR["prediction_sha256"])
    # 2. run record
    ok("run record: all preflight checks passed", RR["all_preflight_checks_pass"] is True)
    ok("run record: model loaded after preflight, 790 trees, feature names match",
       RR["model"]["loaded_after_preflight"] and RR["model"]["trees"] == 790 and RR["model"]["feature_names_match"])
    ok("run record: model loaded after the preflight finished", RR["model"]["loaded_utc"] > RR["preflight_finished_utc"])
    ok("run record: git head is the approved commit", RR["git_head"] == "9f0bfb47f9c46288a0e3afc4af056c3b51ccda3f")
    ok("run record: script hash", RR["script_sha256"] == "cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674")
    ok("run record: every input unchanged after the run", RR["inputs_after_run"] == {k: v["sha256"] for k, v in RR["inputs"].items()})
    ok("run record: frozen manifests and raw files re-verified after the run", "frozen_after_run" in RR and RR["raw_after_run"]["files_checked"] == 12)
    ok("run record: LightGBM module from the installed distribution", "site-packages/lightgbm" in RR.get("lightgbm_module_file", ""), RR.get("lightgbm_module_file"))
    ok("run record: not a rerun", RR["rerun_reason"] is None and RR["earlier_markers"] == [])
    # 3. population, subgroups, separation, formulas, metrics
    L = pd.read_parquet(LABELS, columns=["holdout_rid", "travel_time_lower_s", "travel_time_upper_s", "attachment_status"]).sort_values("holdout_rid").reset_index(drop=True)
    for label, feat, cap in (("primary", "holdout_feature_rows_primary.parquet", "2026-12-18"), ("sensitivity", "holdout_feature_rows_alternative.parquet", "2026-12-03")):
        P = pd.read_parquet(os.path.join(OUT, f"phase_2d_predictions_{label}.parquet"))
        ok(f"{label}: {EXP['n']} rows, unique ids, same ids and bounds as the labels",
           len(P) == EXP["n"] and P.holdout_rid.is_unique and np.array_equal(P.holdout_rid.to_numpy(), L.holdout_rid.to_numpy())
           and np.array_equal(P.travel_time_lower_s.to_numpy(), L.travel_time_lower_s.to_numpy()) and np.array_equal(P.travel_time_upper_s.to_numpy(), L.travel_time_upper_s.to_numpy()))
        sg = {"status_strong_attachment": int((P.attachment_status == "strong_attachment").sum()), "status_acceptable_with_caution": int((P.attachment_status == "acceptable_with_caution").sum()),
              "status_partial_run": int((P.attachment_status == "partial_run").sum()), "status_ambiguous_attachment": int((P.attachment_status == "ambiguous_attachment").sum()),
              "nonpositive_geometry": int(P.flag_nonpositive_segment_length.sum()),
              "nonpositive_geometry_upper_le_0": int((P.flag_nonpositive_segment_length & (P.travel_time_upper_s <= 0)).sum()),
              "unseen_segment_history": int(P.segment_unseen_in_frozen_rows.sum())}
        ok(f"{label}: subgroup counts equal the frozen counts", sg == {k: v for k, v in EXP.items() if k != "n"}, str(sg))
        ok(f"{label}: date counts equal the frozen counts", {str(k): int(v) for k, v in P.service_date.value_counts().items()} == DATES)
        F = pd.read_parquet(os.path.join(WORK, feat), columns=["holdout_rid", "ha_init", "H"]).sort_values("holdout_rid").reset_index(drop=True)
        ok(f"{label}: ha_init is the {feat} value (correct feature file)", np.array_equal(P.ha_init.to_numpy(), F.ha_init.to_numpy()))
        ok(f"{label}: history cap {cap} in metrics and in the feature file", MJ[label]["history_cap"] == cap and (F.H.astype(str) <= cap).all() and (F.H.astype(str) == cap).any())
        pm = np.maximum(np.exp(np.log(P.ha_init.to_numpy()) + P.raw_score.to_numpy()), 1.0)
        ok(f"{label}: pred_model = max(exp(log(ha_init)+raw),1)", np.array_equal(pm, P.pred_model.to_numpy()))
        ok(f"{label}: pred_ha = max(ha_init,1)", np.array_equal(np.maximum(P.ha_init.to_numpy(), 1.0), P.pred_ha.to_numpy()))
        lo, up = P.travel_time_lower_s.to_numpy(), P.travel_time_upper_s.to_numpy()
        ok(f"{label}: violations recompute", np.array_equal(C2A.violation(P.pred_model.to_numpy(), lo, up), P.viol_model.to_numpy())
           and np.array_equal(C2A.violation(P.pred_ha.to_numpy(), lo, up), P.viol_ha.to_numpy()))
        ok(f"{label}: prediction hashes equal the metrics file", MJ[label]["prediction_sha256"] == {"model": arr_sha(P.pred_model), "ha": arr_sha(P.pred_ha), "raw_score": arr_sha(P.raw_score)})
        ok(f"{label}: all predictions finite and >= 1", np.isfinite(P.pred_model).all() and (P.pred_model >= 1).all())
        R = MJ[label]
        ok(f"{label}: overall metrics recompute",
           close(R["overall"][M], C2A.interval_metrics(P.pred_model, lo, up)) and close(R["overall"][H], C2A.interval_metrics(P.pred_ha, lo, up)))
        masks = {"status_strong_attachment": P.attachment_status == "strong_attachment", "status_acceptable_with_caution": P.attachment_status == "acceptable_with_caution",
                 "status_partial_run": P.attachment_status == "partial_run", "status_ambiguous_attachment": P.attachment_status == "ambiguous_attachment",
                 "nonpositive_geometry": P.flag_nonpositive_segment_length, "nonpositive_geometry_upper_le_0": P.flag_nonpositive_segment_length & (P.travel_time_upper_s <= 0),
                 "unseen_segment_history": P.segment_unseen_in_frozen_rows}
        good = all(close(R["subgroups"][k][M], C2A.interval_metrics(P.pred_model[m], lo[m.to_numpy()], up[m.to_numpy()]))
                   and close(R["subgroups"][k][H], C2A.interval_metrics(P.pred_ha[m], lo[m.to_numpy()], up[m.to_numpy()])) for k, m in masks.items())
        ok(f"{label}: all 7 subgroup metrics recompute", good and set(R["subgroups"]) == set(masks))
        bd_ok = True
        for col in ("service_date", "quality_tier", "route_confidence", "ha_level", "cutoff_hour_ist", "non_positive_lower"):
            g = R["breakdowns"][col]
            bd_ok &= sum(v[M]["n"] for v in g.values()) == EXP["n"]
            for v, idx in P.groupby(col, observed=True, dropna=False).indices.items():
                bd_ok &= close(g[str(v)][M], C2A.interval_metrics(P.pred_model.to_numpy()[idx], lo[idx], up[idx]))
        ok(f"{label}: all six breakdowns recompute and cover every row", bd_ok)
        b = R["bootstrap"]
        ok(f"{label}: bootstrap B=2000, seed 2026, route_id clusters", b["B"] == 2000 and b["seed"] == 2026 and b["cluster_key"] == "route_id", f"clusters={b['clusters']}")
        del P, F
    ok("sensitivity labelled and separate from primary",
       MJ["sensitivity"]["analysis"] == "sensitivity" and MJ["sensitivity"]["note"].startswith("SENSITIVITY ANALYSIS") and MJ["primary"]["analysis"] == "primary"
       and "note" not in MJ["primary"] and MJ["primary"]["features_sha256"] != MJ["sensitivity"]["features_sha256"]
       and MJ["primary"]["features_sha256"] == "3fcea8a6971b9dc963147e4f87a4c84a8a357f1dc1928823e9bf6c2f47a7e5bf"
       and MJ["sensitivity"]["features_sha256"] == "f48a3875093f90428ee2207904dff2410553984b4de7839f8915273d259d04c8")
    ok("context labelled as not holdout", MJ["context"]["label"].startswith("CONTEXT ONLY") and "not holdout" in MJ["context"]["phase_2b_validation"]["label"])
    LC = pd.read_csv(os.path.join(OUT, "phase_2d_holdout_metrics_long.csv"))
    rows = LC[(LC.grouping == "overall")]
    ok("long CSV overall rows equal the metrics JSON",
       all(abs(rows[(rows.analysis == a) & (rows.model == m)].mean_violation_s.iloc[0] - MJ[a]["overall"][m]["mean_violation_s"]) < 1e-9 for a in ("primary", "sensitivity") for m in (M, H)))
    out = {"n_checks": len(checks), "n_pass": sum(c["pass"] for c in checks), "all_pass": all(c["pass"] for c in checks), "model_loaded_by_this_check": False, "checks": checks}
    json.dump(out, open(sys.argv[1], "x"), indent=1)
    print({k: v for k, v in out.items() if k != "checks"})
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
