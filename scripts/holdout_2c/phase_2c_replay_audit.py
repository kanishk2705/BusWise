"""Phase 2C replay-residual audit.
  1. the frozen Phase 1.3A/1.3B/1.3C code is unchanged (git history and SHA-256);
  2. the replay was re-run from scratch into a second folder: every intermediate file must be byte-identical and the
     comparison with the frozen labels must give the same differences;
  3. every differing label (68) and every extra label (2) is enumerated with frozen and replay values."""
import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FROZEN_CODE = ["scripts/routes/phase_1_3a.py", "scripts/arrivals/phase_1_3b.py", "scripts/traveltimes/phase_1_3c.py", "scripts/routes/phase_1_3a_config.json",
               "scripts/arrivals/phase_1_3b_config.json", "scripts/traveltimes/phase_1_3c_config.json", "scripts/stops/discover_stops.py"]
LK = ["vehicle_id", "trip_id", "t0", "pattern_id", "from_scheduled_order", "to_scheduled_order"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="original replay work folder")
    ap.add_argument("--rerun", required=True, help="second, independent replay work folder")
    ap.add_argument("--orig-check", required=True)
    ap.add_argument("--rerun-check", required=True)
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = lambda *c: subprocess.run(["git", "-C", REPO, *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
    code = {}
    m13c = {r["file"][5:]: r["sha256"] for r in csv.DictReader(open(os.path.join(a.results, "traveltimes_phase1_3c_validation", "phase_1_3c_manifest_sha256.csv"))) if r["file"].startswith("repo:")}
    for f in FROZEN_CODE:
        code[f] = {"last_commit": g("log", "-1", "--format=%h %ad %s", "--date=iso", "--", f), "sha256_now": sha(os.path.join(REPO, f)),
                   "unchanged_since_phase_2b_final_250c5e4": g("diff", "--stat", "250c5e4", "HEAD", "--", f) == "",
                   "unchanged_since_phase_1_3c_manifest": (m13c.get(f) == sha(os.path.join(REPO, f))) if f in m13c else "not in the 1.3C manifest"}
    res = {"frozen_code": code, "phase_2c_commits_touching_frozen_code": g("log", "--format=%h", "250c5e4..HEAD", "--", *FROZEN_CODE).split()}
    # byte-identical rerun of every intermediate file
    same, diff = [], []
    for sub in ("segments", "classify", "extract"):
        for f in sorted(glob.glob(os.path.join(a.orig, sub, "*.parquet"))):
            o = os.path.join(a.rerun, sub, os.path.basename(f))
            (same if os.path.exists(o) and sha(f) == sha(o) else diff).append(f"{sub}/{os.path.basename(f)}")
    o1, o2 = os.path.join(a.orig, "run_attachment.parquet"), os.path.join(a.rerun, "run_attachment.parquet")
    res["rerun"] = {"files_compared": len(same) + len(diff), "byte_identical": len(same), "different": diff,
                    "run_attachment_identical": sha(o1) == sha(o2)}
    c1 = json.load(open(os.path.join(a.orig_check, "phase_2c_replay_check.json")))
    c2 = json.load(open(os.path.join(a.rerun_check, "phase_2c_replay_check.json")))
    strip = lambda c: {k: v for k, v in c.items() if k != "interpretation"}  # noqa: E731
    d1 = pd.read_csv(os.path.join(a.orig_check, "phase_2c_replay_differences.csv"), low_memory=False)
    d2 = pd.read_csv(os.path.join(a.rerun_check, "phase_2c_replay_differences.csv"), low_memory=False)
    res["rerun"]["comparison_summary_identical"] = strip(c1) == strip(c2)
    res["rerun"]["difference_files_identical"] = bool(d1.equals(d2))
    # enumerate per label
    lab = d1[d1.what.isin(["travel_time_lower_s", "travel_time_upper_s", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "quality_tier",
                           "cutoff_ts", "label_available_ts", "non_positive_lower"])]
    rows = []
    for k, grp in lab.groupby(LK, dropna=False):
        r = dict(zip(LK, k))
        f = sorted(grp.what.unique())
        r["category"] = "bounds_differ" if ("travel_time_lower_s" in f or "travel_time_upper_s" in f) else "other_field_only"
        r["fields_differing"] = ";".join(f)
        for c in ("travel_time_lower_s", "travel_time_upper_s", "from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts", "quality_tier", "label_available_ts"):
            x = grp[grp.what == c]
            r[f"{c}_frozen"] = x[c + "_frozen"].iloc[0] if len(x) else None
            r[f"{c}_replay"] = x[c + "_replay"].iloc[0] if len(x) else None
        if r["travel_time_lower_s_frozen"] is not None:
            r["delta_lower_s"] = r["travel_time_lower_s_replay"] - r["travel_time_lower_s_frozen"]
            r["delta_upper_s"] = r["travel_time_upper_s_replay"] - r["travel_time_upper_s_frozen"]
        rows.append(r)
    for _, x in d1[d1.what == "label_right_only"].iterrows():
        rows.append({**{k: x[k] for k in LK}, "category": "extra_replay_label", "fields_differing": "label exists only in the replay"})
    for _, x in d1[d1.what == "label_left_only"].iterrows():
        rows.append({**{k: x[k] for k in LK}, "category": "missing_frozen_label", "fields_differing": "frozen label absent from the replay"})
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(a.out, "phase_2c_replay_residual_audit.csv"), index=False)
    m = c1["passage_fields_equal_of_matched"]["matched"]
    nb = int((E.category == "bounds_differ").sum())
    ne = int((E.category == "extra_replay_label").sum())
    nmiss = int((E.category == "missing_frozen_label").sum())
    no = int((E.category == "other_field_only").sum())
    res["residual"] = {"denominator_matched_frozen_labels": m, "frozen_labels_total": c1["passage_labels_frozen"], "replay_labels_total": c1["passage_labels_replay"],
                       "labels_with_different_bounds": nb, "share_of_matched": nb / m,
                       "labels_with_same_bounds_other_field_differs": no, "other_fields_differing": sorted(E[E.category == "other_field_only"].fields_differing.unique().tolist()), "extra_replay_labels": ne, "share_of_replay_labels": ne / c1["passage_labels_replay"],
                       "frozen_labels_missing_in_replay": nmiss, "labels_with_identical_bounds": c1["passage_fields_equal_of_matched"]["travel_time_lower_s"],
                       "abs_delta_lower_s": E.delta_lower_s.abs().describe().to_dict() if "delta_lower_s" in E else {},
                       "abs_delta_upper_s": E.delta_upper_s.abs().describe().to_dict() if "delta_upper_s" in E else {},
                       "patterns_involved": int(E.pattern_id.nunique()), "runs_involved": int(E.groupby(["vehicle_id", "trip_id", "t0"]).ngroups)}
    json.dump(res, open(os.path.join(a.out, "phase_2c_replay_residual_audit.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
