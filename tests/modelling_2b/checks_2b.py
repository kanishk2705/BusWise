"""Phase 2B checks. Each check takes plain inputs and returns a list of problems (empty = pass), so the same function
serves the pytest suite (real artefacts) and the mutation script (corrupted copies)."""
import csv
import hashlib
import json
import os

import numpy as np

SPLIT = {"fit_last": "2026-11-28", "val": ["2026-11-29", "2026-12-02"], "tests": ["2026-12-03", "2026-12-06", "2026-12-16", "2026-12-17"],
         "holdout": ["2026-12-18", "2026-12-23"]}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_lgb_config(params, version):
    errs = []
    for k, v in (("deterministic", True), ("force_row_wise", True), ("num_threads", 2), ("seed", 2026)):
        if params.get(k) != v:
            errs.append(f"lightgbm param {k}={params.get(k)!r}, expected {v!r}")
    if params.get("force_col_wise"):
        errs.append("force_col_wise set")
    if version != "4.7.0":
        errs.append(f"lightgbm version {version}")
    return errs


def check_split(result, origin):
    """fit dates end before validation starts; history cap is the first validation date; validation never in a test or holdout date."""
    errs = []
    f0, f1 = result["fit_dates"]
    v0, v1 = result["validate_dates"]
    if not f1 < v0:
        errs.append(f"fit end {f1} not before validation start {v0}")
    if result["history_cap"] != v0:
        errs.append(f"history cap {result['history_cap']} != first validation date {v0}")
    if f0 <= "2026-11-14":
        errs.append("fit includes 14 Nov (no history)")
    if [v0, v1] != origin["validate"] or [f0, f1] != origin["fit"]:
        errs.append(f"dates {f0}..{f1}/{v0}..{v1} differ from pre-declared origin {origin['id']}")
    if v1 >= SPLIT["tests"][0]:
        errs.append("validation reaches a test date")
    return errs


def check_route_dict(rd, fit_route_ids, variant, rare_threshold=1000):
    """Dictionary keys must be exactly the fit routes (training only); unseen code reserved and unused; rare pooling correct."""
    errs = []
    keys = set(rd["map"])
    fit = set(fit_route_ids)
    if keys - fit:
        errs.append(f"{len(keys - fit)} dictionary routes not in the fit rows (non-training IDs leaked)")
    if fit - keys:
        errs.append(f"{len(fit - keys)} fit routes missing from the dictionary")
    codes = set(rd["map"].values())
    if rd["unseen_code"] in codes:
        errs.append("unseen code also assigned to a training route")
    if variant == "categorical_train_dict":
        if sorted(rd["map"], key=lambda r: rd["map"][r]) != sorted(rd["map"]):
            errs.append("codes not in sorted route-ID order")
        if rd.get("rare_code") is not None:
            errs.append("categorical variant has a rare code")
    if variant == "grouped_regularised":
        import collections
        cnt = collections.Counter(fit_route_ids)
        for r, c in cnt.items():
            want_rare = c < rare_threshold
            if want_rare != (rd["map"][r] == rd["rare_code"]):
                errs.append(f"route {r} ({c} rows) wrongly {'pooled' if not want_rare else 'kept'}")
                break
    return errs


def check_unseen_mapping(route_feature_fn, rd):
    errs = []
    probe = np.array(["__never_seen_route__", next(iter(rd["map"]))], dtype=object)
    v = route_feature_fn(probe, rd)
    if v[0] != rd["unseen_code"]:
        errs.append(f"unseen route mapped to {v[0]}, expected {rd['unseen_code']}")
    if v[1] != rd["map"][probe[1]]:
        errs.append("seen route not mapped to its code")
    return errs


def check_exclusion(result, expected_in_sample, excl_flag):
    errs = []
    if result["exclude_nonpositive"] != excl_flag:
        errs.append("exclusion flag differs from the pre-declared experiment")
    if result["nonpositive_rows_in_fit_dates_sample"] != expected_in_sample:
        errs.append(f"{result['nonpositive_rows_in_fit_dates_sample']} non-positive rows in fit sample, expected {expected_in_sample}")
    return errs


def check_audit(rows):
    errs = []
    if len(rows) != 45:
        errs.append(f"audit has {len(rows)} rows, expected 45")
    if any(float(r["travel_time_upper_s"]) != 0.0 for r in rows):
        errs.append("audit row with upper != 0")
    byp = {}
    for r in rows:
        byp[r["partition"]] = byp.get(r["partition"], 0) + 1
    if byp != {"train": 31, "validation": 5, "test_in_period": 6, "test_post_gap": 3}:
        errs.append(f"partition counts {byp}")
    n50 = sum(r["in_sample_50"] == "True" and r["partition"] == "train" for r in rows)
    if n50 != 17:
        errs.append(f"{n50} train audit rows in the 50% sample, expected 17 (Phase 2A audit)")
    return errs


def check_predictions(rid, pred, n_expected):
    errs = []
    if len(pred) != n_expected:
        errs.append(f"{len(pred)} predictions, expected {n_expected}")
    if not np.all(np.isfinite(pred)):
        errs.append("non-finite prediction")
    if np.any(pred < 1.0):
        errs.append("prediction below the 1 s floor")
    if len(np.unique(rid)) != len(rid):
        errs.append("duplicate rid")
    return errs


def check_metric(pred, lo, up, reported_mean, reported_cov, tol=1e-9):
    v = np.maximum(np.maximum(lo - pred, 0.0), pred - up)
    errs = []
    if abs(v.mean() - reported_mean) > tol:
        errs.append(f"mean violation {v.mean()} != reported {reported_mean}")
    if abs((v == 0).mean() - reported_cov) > tol:
        errs.append(f"coverage {(v == 0).mean()} != reported {reported_cov}")
    return errs


def check_fingerprint(path, expected):
    return [] if sha(path) == expected else [f"fingerprint mismatch: {os.path.basename(path)}"]


def check_manifest(manifest, root, select=lambda f: True):
    errs = []
    for r in csv.DictReader(open(manifest)):
        f = r["file"]
        if f.startswith("repo:") or not select(f):
            continue
        p = os.path.join(root, f)
        if not os.path.exists(p):
            errs.append(f"missing {f}")
        elif sha(p) != r["sha256"]:
            errs.append(f"changed {f}")
    return errs


def check_causal_cap(h_with_cap, h_direct):
    """History features for validation rows must equal those from the table built with dates < cap."""
    a, b = np.asarray(h_with_cap, float), np.asarray(h_direct, float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return [] if same.all() else [f"{(~same).sum()} history values differ from the cap table"]


def check_selection(recomputed, stored):
    return [] if recomputed == stored else [f"selection {stored} not reproduced ({recomputed})"]
