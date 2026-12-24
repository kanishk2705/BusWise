"""Phase 2B output tests on the real artefacts: split integrity, training-only route mapping, exclusion counts and audit,
historical causality, reproducible features, prediction validity, metric recomputation, selection reproducibility,
freeze determinism and fingerprints, and preservation of the frozen Phase 2A / 1.3C artefacts."""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "modelling_2b"))
sys.path.insert(0, HERE)
import phase_2b_train as T  # noqa: E402
import phase_2b_select as SEL  # noqa: E402
import checks_2b as K  # noqa: E402

RES = os.environ.get("P2B_RESULTS", "/home/claude/results")
O = os.path.join(RES, "modelling_phase2b")
EXP = os.path.join(O, "experiments")
TAB = os.path.join(O, "tables")
FIN = os.path.join(O, "final")
WORK = os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache", "p2a")
CFG = T.load_cfg()
pytestmark = pytest.mark.skipif(not os.path.isdir(EXP), reason="Phase 2B experiments not present")

ORIGINS = {o["id"]: o for o in CFG["rolling_origin"]["origins"]}


def results():
    out = {}
    for n in sorted(os.listdir(EXP)):
        p = os.path.join(EXP, n, "result.json")
        if os.path.exists(p):
            out[n] = json.load(open(p))
    return out


def origin_of(name):
    return ORIGINS[name.split("_")[0] + "_" + name.split("_")[1]] if name.startswith("RO_") else ORIGINS["MAIN"]


def fit_route_ids(r):
    """Route IDs of the exact fit rows (fit dates, run sample, exclusion) recomputed from the frozen rows table."""
    days = [d for d in T.dates(*r["fit_dates"]) if d > "2026-11-14"]
    t = pq.read_table(os.path.join(WORK, "rows.parquet"), columns=["route_id", "run", "travel_time_upper_s"],
                      filters=[("service_date", "in", days)]).to_pandas()
    keep = (pd.util.hash_pandas_object(t.run, index=False).to_numpy() % 1000) < int(round(r["fraction"] * 1000))
    if r["exclude_nonpositive"]:
        keep &= t.travel_time_upper_s.to_numpy() > 0
    return t.route_id.astype(str).to_numpy(dtype=object)[keep]


def test_every_experiment_was_predeclared_and_respects_the_split():
    R = results()
    declared = {e["id"] for e in CFG["experiments"]} | {f"{o}_{v}" for o in ("RO_A", "RO_B") for v in CFG["rolling_origin"]["variants"]}
    assert set(R) <= declared, set(R) - declared
    for n, r in R.items():
        assert K.check_split(r, origin_of(n)) == [], n
        e = next((e for e in CFG["experiments"] if e["id"] == n), None)
        if e and e["route"] != "<selected in E2>":
            assert r["route"] == e["route"] and r["fraction"] == e["fraction"], n


def test_lightgbm_configuration_recorded_in_every_run():
    for n, r in results().items():
        assert K.check_lgb_config(r["lgb_params"], "4.7.0") == [], n


def test_route_dictionaries_are_training_only():
    for n, r in results().items():
        if r["route"] not in ("categorical_train_dict", "grouped_regularised"):
            continue
        rd = json.load(open(os.path.join(EXP, n, "route_dictionary.json")))
        assert K.check_route_dict(rd, fit_route_ids(r), r["route"]) == [], n
        assert K.check_unseen_mapping(T.route_feature, rd) == [], n


def test_exclusion_counts_match_the_audit():
    rows = list(csv.DictReader(open(os.path.join(TAB, "phase_2b_excluded_label_audit.csv"))))
    assert K.check_audit(rows) == []
    for n, r in results().items():
        days = [d for d in T.dates(*r["fit_dates"]) if d > "2026-11-14"]
        col = "in_sample_50" if r["fraction"] == 0.5 else ("in_sample_75" if r["fraction"] == 0.75 else None)
        exp = sum(x["service_date"] in days and (col is None or x[col] == "True") for x in rows)
        e = next((e for e in CFG["experiments"] if e["id"] == n), {"exclude_nonpositive": True})
        assert K.check_exclusion(r, exp, e["exclude_nonpositive"]) == [], n
        if not r["exclude_nonpositive"]:
            assert r["fit_rows"] == 3922022, "E0/E1 sample must equal the Phase 2A fold-V sample"
        else:
            assert r["fit_rows"] >= 1


def test_validation_predictions_valid_and_metrics_recompute():
    lab = pq.read_table(os.path.join(WORK, "rows.parquet"), columns=["rid", "travel_time_lower_s", "travel_time_upper_s", "service_date"]).to_pandas()
    lab["service_date"] = lab.service_date.astype(str)
    for n, r in results().items():
        P = pd.read_parquet(os.path.join(EXP, n, "validation_predictions.parquet"))
        L = lab[lab.service_date.between(*r["validate_dates"])]
        assert K.check_predictions(P.rid.to_numpy(), P.pred.to_numpy(), len(L)) == [], n
        D = P.merge(L, on="rid", how="inner")
        assert len(D) == len(L), n
        assert K.check_metric(D.pred.to_numpy(), D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy(),
                              r["val_mean_violation_s"], r["val_coverage"]) == [], n
        assert K.check_fingerprint(os.path.join(EXP, n, "model.txt"), r["model_sha256"]) == [], n


def test_history_features_are_causal_and_reproducible():
    day, cap = "2026-11-30", "2026-11-29"
    a = T.build_rows(WORK, [day], cap, 1.0)
    b = T.build_rows(WORK, [day], cap, 1.0)
    assert np.array_equal(a["X"], b["X"], equal_nan=True) and np.array_equal(a["rid"], b["rid"])
    j = T.BASE_FEATURES.index("h_seg_q50")
    t = pq.read_table(os.path.join(WORK, "rows.parquet"), columns=["rid", "seg"], filters=[("service_date", "==", day)]).to_pandas().set_index("rid")
    s = pd.read_parquet(os.path.join(WORK, "hist", f"H={cap}", "seg.parquet")).set_index("seg")
    direct = s.q50.reindex(t.seg.reindex(a["rid"]).to_numpy()).to_numpy()
    assert K.check_causal_cap(a["X"][:, j], direct) == []
    later = T.build_rows(WORK, [day], "2026-12-01", 1.0)    # a cap after the row's date would let same-day labels in
    assert K.check_causal_cap(later["X"][:, j], direct) != []


def test_selection_is_reproduced_from_validation_results():
    stored = json.load(open(os.path.join(TAB, "phase_2b_selection.json")))
    rc = SEL.choose_route(EXP, CFG)
    assert K.check_selection(rc["selected"], stored["route_choice"]["selected"]) == []
    if stored["fraction_choice"]:
        assert K.check_selection(SEL.choose_fraction(EXP, rc)["selected_fraction"], stored["fraction_choice"]["selected_fraction"]) == []


@pytest.mark.skipif(not os.path.exists(os.path.join(FIN, "phase_2b_fingerprints.json")), reason="freeze not run")
def test_freeze_is_deterministic_and_fingerprinted():
    fp = json.load(open(os.path.join(FIN, "phase_2b_fingerprints.json")))
    rec = json.load(open(os.path.join(FIN, "phase_2b_freeze_record.json")))
    assert all(rec["refit_A_vs_B_identical"].values()) and fp["predictions_A_vs_B_identical"]
    assert K.check_fingerprint(os.path.join(FIN, "refit_A", "model.txt"), fp["model_sha256"]) == []
    assert K.check_fingerprint(os.path.join(FIN, "refit_B", "model.txt"), fp["model_sha256"]) == []
    assert K.check_fingerprint(os.path.join(FIN, "phase_2b_freeze_record.json"), fp["freeze_record_sha256"]) == []
    P = pd.read_parquet(os.path.join(FIN, "historical_benchmark_predictions_A.parquet"))
    assert K.check_predictions(P.rid.to_numpy(), P.pred.to_numpy(), fp["benchmark_rows"]) == []
    assert K.check_lgb_config(rec["hyperparameters"], rec["lightgbm_version"]) == []


def test_frozen_phase_2a_and_1_3c_artefacts_unchanged():
    errs = K.check_manifest(os.path.join(RES, "traveltimes_phase1_3c_validation", "phase_1_3c_manifest_sha256.csv"), RES,
                            lambda f: f.startswith("traveltimes_phase1_3c/") and "/charts/" not in f)
    errs += K.check_manifest(os.path.join(RES, "modelling_phase2a_validation", "phase_2a_manifest_sha256.csv"), RES,
                             lambda f: f.startswith("modelling_phase2a/") and not f.startswith("modelling_phase2a/charts/05") and f != "modelling_phase2a/phase_2a_report.md")
    errs += K.check_manifest(os.path.join(RES, "modelling_phase2a", "audit", "phase_2a_audit_manifest_sha256.csv"), RES)
    assert errs == []
