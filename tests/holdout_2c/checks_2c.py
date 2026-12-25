"""Phase 2C checks. Each returns a list of problems (empty = pass) so the same function serves the pytest suite (real
outputs) and the mutation script (corrupted copies)."""
import csv
import hashlib
import os

import numpy as np
import pandas as pd

LABEL_STATUSES = {"strong_attachment", "acceptable_with_caution", "partial_run", "ambiguous_attachment"}
ALL_STATUSES = LABEL_STATUSES | {"unmatched_run", "insufficient_gps_evidence", "rejected_data_quality"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prereg_hashes(path):
    out = {}
    for line in open(path):
        if line.strip():
            h, f = line.split()
            out[f] = h
    return out


def check_raw_hashes(folder, prereg, dates):
    errs = []
    for d in dates:
        f = f"positions_{d}.parquet"
        p = os.path.join(folder, f)
        if not os.path.exists(p):
            errs.append(f"missing {f}")
        elif sha(p) != prereg.get(f):
            errs.append(f"hash of {f} differs from pre-registration")
    return errs


def check_manifest(manifest, root, repo=None):
    """repo:<path> entries are checked against the repository working tree when repo is given."""
    errs = []
    for r in csv.DictReader(open(manifest)):
        if r["file"].startswith("repo:"):
            if repo is None:
                continue
            p = os.path.join(repo, r["file"][len("repo:"):])
        else:
            p = os.path.join(root, r["file"])
        if not os.path.exists(p):
            errs.append(f"missing {r['file']}")
        elif sha(p) != r["sha256"]:
            errs.append(f"changed {r['file']}")
    return errs


def frozen_segments(S):
    """Frozen segments: consecutive scheduled orders of a frozen pattern, both stops placed in order."""
    s = S.sort_values(["pattern_id", "scheduled_order"])
    nxt = s.groupby("pattern_id").shift(-1)
    seg = pd.DataFrame({"route_id": s.route_id, "pattern_id": s.pattern_id, "from_scheduled_order": s.scheduled_order,
                        "to_scheduled_order": nxt.scheduled_order, "from_gtfs_stop_id": s.gtfs_stop_id, "to_gtfs_stop_id": nxt.gtfs_stop_id,
                        "from_ok": s.route_order_status == "in_order", "to_ok": nxt.route_order_status == "in_order",
                        "length": nxt.measure_on_reference_m - s.measure_on_reference_m}).dropna(subset=["to_scheduled_order"])
    seg["to_scheduled_order"] = seg.to_scheduled_order.astype(int)
    return seg[seg.from_ok & seg.to_ok].set_index(["pattern_id", "from_scheduled_order"])


def check_labels_on_frozen_segments(L, FS, tol=1e-6):
    """Every label is a frozen segment of a frozen pattern of its own route, with the frozen stops and frozen length."""
    errs = []
    k = pd.MultiIndex.from_arrays([L.pattern_id.astype(str), L.from_scheduled_order.astype(int)])
    miss = ~k.isin(FS.index)
    if miss.any():
        errs.append(f"{int(miss.sum())} labels on a segment absent from the frozen reference")
    ok = ~miss
    if ok.any():
        f = FS.reindex(k[ok])
        sub = L[ok]
        for c, fc in (("to_scheduled_order", "to_scheduled_order"), ("from_gtfs_stop_id", "from_gtfs_stop_id"), ("to_gtfs_stop_id", "to_gtfs_stop_id"), ("route_id", "route_id")):
            bad = sub[c].astype(str).to_numpy() != f[fc].astype(str).to_numpy()
            if bad.any():
                errs.append(f"{int(bad.sum())} labels whose {c} differs from the frozen pattern")
        bad = np.abs(sub.segment_length_m.to_numpy(float) - f.length.to_numpy(float)) > tol
        if bad.any():
            errs.append(f"{int(bad.sum())} labels whose segment length differs from the frozen stop measures")
    return errs


def check_segment_codes(L, smap):
    """Frozen (pattern, from_order) -> seg kept; unseen segments flagged and coded above the frozen maximum."""
    errs = []
    k = pd.MultiIndex.from_arrays([L.pattern_id.astype(str), L.from_scheduled_order.astype(int)])
    known = k.isin(smap.index)
    if (L.segment_unseen_in_frozen_rows.to_numpy(bool) == known).any():
        errs.append("segment_unseen flag disagrees with the frozen segment map")
    if known.any() and not (smap.reindex(k[known]).to_numpy() == L.seg.to_numpy()[known]).all():
        errs.append("frozen segment code changed")
    if (~known).any() and not (L.seg.to_numpy()[~known] > smap.max()).all():
        errs.append("unseen segment reuses a frozen segment code")
    return errs


def check_run_traceability(RA, pts_counts):
    """Every label-producing run has its raw file, raw row range and the same number of stored source observations."""
    errs = []
    acc = RA[RA.produces_labels]
    if acc.raw_file.isna().any() or (acc.raw_row_min < 0).any() or (acc.raw_row_max < acc.raw_row_min).any():
        errs.append("accepted run without raw provenance")
    n = pts_counts.reindex(acc.run).fillna(0).to_numpy()
    if (n != acc.n_points.to_numpy()).any():
        errs.append(f"{int((n != acc.n_points.to_numpy()).sum())} accepted runs whose stored observations differ from n_points")
    return errs


def check_direction(RA, L, S):
    """Labels only from forward full/partial runs, on a pattern of the run's own route; reverse/off-path never labelled."""
    errs = []
    acc = RA[RA.produces_labels]
    if (~acc.run_class.isin(["full_trip", "partial_trip"])).any():
        errs.append("label-producing run that is not a forward full/partial trip")
    if (acc.forward_frac < 0.8).any():
        errs.append("label-producing run with forward share below 0.8")
    j = L[["run", "route_id", "pattern_id"]].drop_duplicates().merge(RA[["run", "route_id", "attachment_status", "run_class"]], on="run", how="left", suffixes=("", "_run"))
    if (j.route_id.astype(str) != j.route_id_run.astype(str)).any():
        errs.append("label route differs from its run's live route")
    proute = S.drop_duplicates("pattern_id").set_index("pattern_id").route_id
    if (j.pattern_id.astype(str).map(proute).astype(str) != j.route_id.astype(str)).any():
        errs.append("label pattern belongs to another route (wrong direction/route)")
    if j.run_class.isin(["reverse_direction", "off_path", "mixed_direction"]).any():
        errs.append("label from a reverse / off-path / mixed run")
    return errs


def check_no_gap_bridging(RA, L, max_gap=600, max_bracket=120):
    errs = []
    if (RA.max_internal_gap_s.fillna(0) > max_gap).any():
        errs.append(f"{int((RA.max_internal_gap_s > max_gap).sum())} runs contain a gap > {max_gap} s")
    for e in ("from", "to"):
        w = L[f"{e}_upper_ts"] - L[f"{e}_lower_ts"]
        if (w > max_bracket).any():
            errs.append(f"{int((w > max_bracket).sum())} passage endpoints bracketed by observations > {max_bracket} s apart")
    return errs


def check_ambiguous_flagged(RA, L):
    errs = []
    st = L[["run"]].merge(RA[["run", "attachment_status", "pattern_association"]], on="run", how="left")
    if (L.attachment_status.to_numpy() != st.attachment_status.to_numpy()).any():
        errs.append("label status differs from its run's status")
    if not L.attachment_status.isin(LABEL_STATUSES).all():
        errs.append("label from a run whose status does not produce labels")
    tied = L.pattern_association.astype(str) == "tied"
    if (tied != (L.attachment_status == "ambiguous_attachment")).any():
        errs.append("tied (ambiguous) run labelled under another status")
    return errs


def check_nonpositive_segments(L):
    errs = []
    flag = L.flag_nonpositive_segment_length.to_numpy(bool)
    nonpos = L.segment_length_m.to_numpy(float) <= 0
    if (flag != nonpos).any():
        errs.append(f"{int((flag != nonpos).sum())} labels whose non-positive-length flag disagrees with the frozen length")
    return errs


def check_no_future(L, RA):
    """Bounds inside the run's own observation window; cutoff = first bound; label time after every bound and evidence."""
    errs = []
    b = L[["from_lower_ts", "from_upper_ts", "to_lower_ts", "to_upper_ts"]].to_numpy(float)
    if not ((b[:, 0] <= b[:, 1]) & (b[:, 2] <= b[:, 3])).all():
        errs.append("passage bracket with lower bound after upper bound")
    inv = b[:, 2] < b[:, 0]          # B bracket starts before A's: allowed by the frozen definition only as a non-positive interval
    if (inv & ~L.non_positive_lower.to_numpy(bool)).any():
        errs.append("endpoint order inverted without the non-positive flag")
    if (L.cutoff_ts.to_numpy(float) != np.round(L.from_lower_ts.to_numpy(float))).any():
        errs.append("cutoff is not the first bound")
    if (L.label_available_ts.to_numpy(float) < np.round(b.max(axis=1))).any():
        errs.append("label available before its last bound (future observation)")
    w = L[["run"]].merge(RA[["run", "t0", "t1"]], on="run", how="left")
    if ((b.min(axis=1) < w.t0.to_numpy()) | (b.max(axis=1) > w.t1.to_numpy())).any():
        errs.append("bound outside the run's own observations")
    return errs


def check_bounds(L):
    errs = []
    lo = L.to_lower_ts - L.from_upper_ts
    up = L.to_upper_ts - L.from_lower_ts
    if not (np.allclose(lo, L.travel_time_lower_s) and np.allclose(up, L.travel_time_upper_s)):
        errs.append("bounds not computed by the frozen passage-to-passage definition")
    if not np.allclose(L.interval_width_s, up - lo) or (L.interval_width_s < 0).any():
        errs.append("interval width invalid")
    if ((L.travel_time_lower_s <= 0) != L.non_positive_lower.astype(bool)).any():
        errs.append("non_positive_lower flag wrong")
    tier = np.where(L.non_positive_lower.astype(bool), "overlapping_or_non_positive_bounds", "passage_interval")
    if (L.quality_tier.astype(str).to_numpy() != tier).any():
        errs.append("quality tier differs from the frozen rule")
    if not (L.to_scheduled_order - L.from_scheduled_order == 1).all():
        errs.append("pair not consecutive (bridged stop)")
    return errs


def check_unique(L):
    errs = []
    if not L.pair_id.is_unique:
        errs.append(f"{int(L.pair_id.duplicated().sum())} duplicate pair_id")
    if L.duplicated(["run", "pattern_id", "from_scheduled_order", "cutoff_ts"]).any():
        errs.append("duplicate run/segment/cutoff record")
    return errs


def check_counts_reconcile(RA, L, DC, EX):
    errs = []
    n = L.groupby("run").size().reindex(RA.run).fillna(0).to_numpy()
    if (n != RA.passage_labels.to_numpy()).any():
        errs.append("label rows differ from the per-run label counts (dropped or duplicated labels)")
    if DC.passage_labels.sum() != len(L):
        errs.append("daily coverage does not add up to the label file")
    st = [c for c in DC.columns if c.startswith("runs_")]
    if (DC[st].sum(axis=1) != DC.candidate_runs).any():
        errs.append("daily status counts do not add up to candidate runs")
    if DC.candidate_runs.sum() != len(RA):
        errs.append("daily candidate runs do not add up to the run attachment table")
    exr = EX[EX.exception_level == "run"]
    want = int((~RA.produces_labels).sum() + (RA.attachment_status == "ambiguous_attachment").sum())
    if len(exr) != want:
        errs.append(f"exception rows {len(exr)} != non-label + ambiguous runs {want}")
    if not RA.attachment_status.isin(ALL_STATUSES).all() or RA.status_reason.isna().any() or (RA.status_reason == "").any():
        errs.append("run without an explicit status and reason")
    return errs


def check_features(Fe, L, cap):
    errs = []
    if len(Fe) != len(L) or not (np.sort(Fe.holdout_rid.to_numpy()) == np.sort(L.holdout_rid.to_numpy())).all():
        errs.append("feature rows do not correspond one-to-one with labels")
    cut = Fe.cutoff_ts.to_numpy(float)
    for c in ("src_pb_label_ts", "src_up_label_ts"):
        v = Fe[c].to_numpy(float)
        if (np.isfinite(v) & (v > cut)).any():
            errs.append(f"{c}: real-time source label not available at the cutoff")
    if (Fe.H.astype(str) != cap).any():
        errs.append("history tables not capped at the declared cap")
    return errs


def check_selection_free(texts):
    """Holdout processing code must not load a model, score, or read Phase 2A/2B test metrics."""
    errs = []
    for name, t in texts.items():
        for bad in ("import lightgbm", "lgb.", "Booster(", ".predict(", "historical_benchmark", "test_predictions", "model_comparison", "interval_metrics("):
            if bad in t:
                errs.append(f"{name} contains '{bad}'")
    return errs
