"""Synthetic fixtures for the Phase 2D scoring-script tests.

The fixtures build a small fake environment with three roots:
  - repo/: protocol, freeze record, reconciliation, raw hash list;
  - results/: labels, frozen manifests, model header;
  - work/: feature files, raw files.

Pinned hashes, expected counts and a mock booster are made to match it, so the real scoring path runs end to end
with no real model and no real data.

The script under test is imported from BUSWISE_2D_SCRIPT if that is set (used by the mutation runner), otherwise
from the repository.
"""
import csv
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SCRIPT = os.environ.get("BUSWISE_2D_SCRIPT", os.path.join(REPO, "scripts", "holdout_2c", "evaluation", "phase_2d_scoring_script.py"))


def load_script():
    spec = importlib.util.spec_from_file_location("phase_2d_scoring_script_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


S = load_script()


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


PROTOCOL_TEXT = """# BusWise — One-time holdout evaluation protocol (synthetic fixture)
**Protocol version 1.0 (frozen).**
Primary history cutoff = **2026-12-18**. Metric phase_2a_common.interval_metrics. Bootstrap B = 2,000 and seed 2026.
"""
STATUSES = ["strong_attachment", "acceptable_with_caution", "partial_run", "ambiguous_attachment"]
DATES = ["2026-12-18", "2026-12-19"]


class MockBooster:
    """Stands in for lightgbm.Booster. Its raw score is a fixed linear function of the features, so runs are deterministic."""
    instances = []

    def __init__(self, path, names, trees=790):
        self.path, self.names, self.trees, self.calls = path, list(names), trees, 0
        MockBooster.instances.append(self)

    def feature_name(self):
        return list(self.names)

    def num_trees(self):
        return self.trees

    def predict(self, X, raw_score=False):
        assert raw_score is True, "the script must request raw scores"
        assert X.dtype == np.float32, "the model matrix must be float32"
        self.calls += 1
        Z = np.nan_to_num(X.astype(np.float64))
        return 0.01 * np.tanh(Z @ np.linspace(-0.05, 0.05, X.shape[1]))


def factory(names, trees=790, log=None):
    def f(path):
        if log is not None:
            log.append("model_loaded")
        return MockBooster(path, names, trees)
    return f


def build(tmp, n_per=12, seed=0):
    """Writes the fake environment and returns (R, pinned, expected)."""
    rng = np.random.default_rng(seed)
    R = {k: os.path.join(tmp, k) for k in ("repo", "results", "work")}
    for d in R.values():
        os.makedirs(d, exist_ok=True)
    names = list(S.T2B.BASE_FEATURES)
    rows = []
    rid = 1000
    for d in DATES:
        for st in STATUSES:
            for i in range(n_per):
                rid += 1
                lo = float(rng.integers(-5, 60))
                up = lo + float(rng.integers(6, 90))          # upper >= 1 except the one row set below
                rows.append({"holdout_rid": rid, "pair_id": f"p{rid}", "run": 50 + rid % 7, "route_id": f"R{rid % 5}", "service_date": d,
                             "attachment_status": st, "run_class": "partial_trip" if st == "partial_run" else "full_trip",
                             "quality_tier": "passage_interval" if i % 3 else "overlapping_or_non_positive",
                             "route_confidence": "high" if i % 2 else "medium", "cutoff_hour_ist": int(6 + i % 12),
                             "travel_time_lower_s": lo, "travel_time_upper_s": up, "non_positive_lower": lo <= 0,
                             "flag_nonpositive_segment_length": i == 0, "segment_unseen_in_frozen_rows": i == 1})
    L = pd.DataFrame(rows)
    L.loc[L.index[0], "travel_time_upper_s"] = 0.0        # one upper <= 0 row, on a flagged segment
    L.loc[L.index[0], "travel_time_lower_s"] = -11.0
    L.loc[L.index[0], "non_positive_lower"] = True
    L = L.sample(frac=1, random_state=seed).reset_index(drop=True)   # unsorted on disk: the script must sort
    os.makedirs(os.path.join(R["results"], "holdout_phase2c", "tables"), exist_ok=True)
    lp = os.path.join(R["results"], "holdout_phase2c", "tables", "phase_2c_holdout_labels.parquet")
    L.to_parquet(lp, index=False)

    def features(cap):
        F = L[S.FEATURE_KEYS].copy()
        for j, c in enumerate(names):
            F[c] = rng.normal(10 + j, 3, len(F)).astype(np.float32)
        for c in ("h_seg_n", "h_segh_n", "h_segdh_n"):
            F[c] = rng.integers(0, 6, len(F)).astype(np.float32)
        F.loc[F.segment_unseen_in_frozen_rows, ["h_seg_q25", "h_seg_q50", "h_seg_q75", "h_segh_q50", "h_segdh_q50"]] = np.nan
        F.loc[F.segment_unseen_in_frozen_rows, ["h_seg_n", "h_segh_n", "h_segdh_n"]] = 0
        F["h_pace_len"] = np.abs(F.h_pace_len).astype(np.float32) + 5
        F["H"] = np.minimum(F.service_date.to_numpy(dtype=object), cap)
        p, lv = S.M2A.ha_predict(F, S.HA_CHAIN, S.HA_MIN_COUNT)
        F["ha_init"], F["ha_level"] = p, lv.astype(str)
        return F.sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    os.makedirs(os.path.join(R["work"], "p2c"), exist_ok=True)
    fp = os.path.join(R["work"], "p2c", "holdout_feature_rows_primary.parquet")
    fa = os.path.join(R["work"], "p2c", "holdout_feature_rows_alternative.parquet")
    features("2026-12-18").to_parquet(fp, index=False)
    features("2026-12-03").to_parquet(fa, index=False)
    # repo files
    for rel, text in (("reports/phase_2c/phase_2c_evaluation_protocol.md", PROTOCOL_TEXT),):
        os.makedirs(os.path.dirname(os.path.join(R["repo"], rel)), exist_ok=True)
        open(os.path.join(R["repo"], rel), "w").write(text)
    mp = os.path.join(R["results"], "modelling_phase2b/final/refit_A/model.txt")
    os.makedirs(os.path.dirname(mp), exist_ok=True)
    open(mp, "w").write("tree\nversion=v4\nfeature_names=" + " ".join(names) + "\n")
    fr = os.path.join(R["repo"], "reports/phase_2b/freeze/phase_2b_freeze_record.json")
    os.makedirs(os.path.dirname(fr), exist_ok=True)
    json.dump({"features": names, "route_policy": {"variant": "none"}, "rounds": 790, "lightgbm_version": "4.7.0", "model_sha256": sha(mp),
               "selection": {"fraction_choice": {"selected_experiment": "E3_075"}}}, open(fr, "w"))
    tb = os.path.join(R["results"], "modelling_phase2b/tables")
    os.makedirs(tb, exist_ok=True)
    pd.DataFrame({"stratum": ["all", "all", "hour"], "value": ["all", "all", "7"], "n": [10, 10, 4], "coverage": [0.8, 0.7, np.nan],
                  "mean_violation_s": [6.3, 7.0, 5.0], "experiment": ["E3_075", "E0", "E3_075"]}).to_csv(os.path.join(tb, "phase_2b_validation_results.csv"), index=False)
    pd.DataFrame({"partition": ["test_in_period"], "model": ["phase_2b_lightgbm_interval"], "status": ["historical benchmark - already examined, not unseen"],
                  "n": [5], "coverage": [0.81], "mean_violation_s": [6.5]}).to_csv(os.path.join(tb, "phase_2b_historical_benchmark.csv"), index=False)
    rc = os.path.join(R["repo"], "reports/phase_2c/review/phase_2c_status_reconciliation.csv")
    os.makedirs(os.path.dirname(rc), exist_ok=True)
    with open(rc, "w", newline="") as f:
        w = csv.DictWriter(f, ["record", "final_status", "passage_labels", "passage_labels_in_label_file", "service_date"])
        w.writeheader()
        for st, n in L.attachment_status.value_counts().items():
            w.writerow({"record": "status", "final_status": st, "passage_labels": n, "passage_labels_in_label_file": n})
        w.writerow({"record": "status", "final_status": "unmatched_run", "passage_labels": 0, "passage_labels_in_label_file": 0})
        for (st, d), n in L.groupby(["attachment_status", "service_date"]).size().items():
            w.writerow({"record": "status_by_date", "final_status": st, "passage_labels": n, "service_date": d})
    # frozen manifests (one file each) and raw files
    man = {}
    for key, (root, sub) in S.FROZEN_MANIFEST_ROOTS.items():
        d = os.path.join(R[root], sub) if sub else R[root]
        os.makedirs(os.path.join(d, "frozen"), exist_ok=True)
        fpath = os.path.join(d, "frozen", f"{key}.csv")
        open(fpath, "w").write(f"frozen,{key}\n")
        mrel = S.PINNED[key][1]
        os.makedirs(os.path.dirname(os.path.join(R["results"], mrel)), exist_ok=True)
        with open(os.path.join(R["results"], mrel), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "bytes", "sha256"])
            w.writerow([f"frozen/{key}.csv", os.path.getsize(fpath), sha(fpath)])
            w.writerow(["repo:ignored.py", 1, "0" * 64])
        man[key] = mrel
    raw = os.path.join(R[S.RAW_DIR[0]], S.RAW_DIR[1])
    os.makedirs(raw, exist_ok=True)
    lines = []
    for d in DATES:
        p = os.path.join(raw, f"positions_{d}.parquet")
        open(p, "wb").write(os.urandom(64))
        lines.append(f"{sha(p)}  positions_{d}.parquet")
    rl = os.path.join(R["repo"], "reports/phase_2b/holdout_raw_sha256.txt")
    open(rl, "w").write("\n".join(lines) + "\n")
    pinned = {}
    for role, (root, rel, _) in S.PINNED.items():
        if role.startswith("code_") or role == "config_2b":
            root, base = "repo", REPO      # real frozen code and config, real hashes
            pinned[role] = ("repo_real", rel, sha(os.path.join(base, rel)))
            continue
        pinned[role] = (root, rel, sha(os.path.join(R[root], rel)))
    R["repo_real"] = REPO
    exp = {
        "n_labels": len(L), "dates": L.service_date.value_counts().to_dict(), "status": L.attachment_status.value_counts().to_dict(),
        "upper_le_0": 1,
        "history_cap": {"features_primary": "2026-12-18", "features_alternative": "2026-12-03"}, "rounds": 790, "lightgbm_version": "4.7.0",
        # written out from the construction above, independently of the script's subgroup definitions
        "subgroup_n": {"status_strong_attachment": 2 * n_per, "status_acceptable_with_caution": 2 * n_per, "status_partial_run": 2 * n_per,
                       "status_ambiguous_attachment": 2 * n_per, "nonpositive_geometry": 8, "nonpositive_geometry_upper_le_0": 1,
                       "unseen_segment_history": 8},
    }
    return R, pinned, exp


def repin(pinned, R, role):
    root, rel, _ = pinned[role]
    q = dict(pinned)
    q[role] = (root, rel, sha(os.path.join(R[root], rel)))
    return q
