"""Phase 2C review checks (status priority, batch composition, feature interface, joins, history purity, protocol).
Each returns a list of problems (empty = pass) for use by both the tests and the mutation script."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "holdout_2c"))
import phase_2c_review_audit as AUD  # noqa: E402

LABEL_STATUSES = set(AUD.LABEL_STATUSES)
ALL_STATUSES = set(AUD.ALL_STATUSES)


def check_status_assignment(RA):
    """Exactly one recorded status per run, equal to the first matching canonical rule; reason text of that rule."""
    errs = []
    if not RA.run.is_unique:
        errs.append("a run appears more than once")
    if not RA.attachment_status.isin(ALL_STATUSES).all():
        errs.append("unknown or missing status")
    rule, status, M = AUD.assign(RA)
    if (rule == "").any():
        errs.append(f"{int((rule == '').sum())} runs match no rule")
    bad = status != RA.attachment_status.to_numpy()
    if bad.any():
        errs.append(f"{int(bad.sum())} runs whose recorded status is not the first matching rule (priority error)")
    rs = np.array([str(t).startswith(AUD.REASON_PREFIX.get(r, "\0")) for t, r in zip(RA.status_reason, rule)])
    if (~rs).any():
        errs.append(f"{int((~rs).sum())} runs whose reason is not the first matching rule's")
    if (RA.produces_labels.to_numpy() != RA.attachment_status.isin(LABEL_STATUSES).to_numpy()).any():
        errs.append("produces_labels disagrees with the status")
    return errs


def check_status_counts(RA, L, expected_total=672744):
    errs = []
    if len(RA) != expected_total or RA.attachment_status.value_counts().sum() != expected_total:
        errs.append(f"status counts sum to {RA.attachment_status.value_counts().sum()} not {expected_total}")
    nl = ~RA.attachment_status.isin(LABEL_STATUSES)
    if (RA.passage_labels[nl] > 0).any() or (RA.arrival_labels[nl] > 0).any() or L.run.isin(RA.run[nl]).any():
        errs.append("a rejected/unmatched/insufficient run produced labels")
    lc = L.groupby("attachment_status").size()
    rc = RA.groupby("attachment_status").passage_labels.sum()
    for st in LABEL_STATUSES:
        if int(lc.get(st, 0)) != int(rc.get(st, 0)):
            errs.append(f"{st}: {int(lc.get(st, 0))} labels in the label file vs {int(rc.get(st, 0))} by run")
    return errs


def check_partial_ambiguous(L, RA):
    errs = []
    j = L[["run", "attachment_status", "run_class", "pattern_association"]].merge(RA[["run", "attachment_status", "run_class", "pattern_association"]], on="run", suffixes=("", "_run"))
    if (j.attachment_status != j.attachment_status_run).any():
        errs.append("label status differs from its run")
    if (j.run_class != j.run_class_run).any():
        errs.append("label run class differs from its run")
    if ((j.attachment_status == "partial_run") != ((j.run_class == "partial_trip") & (j.pattern_association == "unique"))).any():
        errs.append("partial status and partial run class disagree")
    if ((j.attachment_status == "ambiguous_attachment") != (j.pattern_association == "tied")).any():
        errs.append("ambiguous status and tied association disagree")
    return errs


def check_batch(meta, n_days=6):
    errs = []
    full = list(range(n_days))
    for b, v in meta["buckets"].items():
        if v["runs"] and v["days_in_batch"] != full:
            errs.append(f"bucket {b} batch holds days {v['days_in_batch']} instead of all {n_days}")
    if not meta["label_file_equals_extract_files"]:
        errs.append("label file differs from the extraction outputs")
    if not all(c == 1 for c in meta["extract_log_lines_per_bucket"].values()):
        errs.append("a bucket was extracted more than once (rerun overwrite)")
    return errs


def check_feature_schema(columns_types, model_names):
    """columns_types: {name: arrow type string} of a feature file; model_names: frozen feature_names in order."""
    errs = []
    miss = [c for c in model_names if c not in columns_types]
    if miss:
        errs.append(f"model columns missing: {miss}")
    wrong = [c for c in model_names if c in columns_types and columns_types[c] != "float"]
    if wrong:
        errs.append(f"model columns not float32: {wrong}")
    if len(model_names) != 27 or len(set(model_names)) != 27:
        errs.append("frozen interface is not 27 distinct features")
    for c in ("seg", "route_code", "route_feature", "rid", "holdout_rid"):
        if c in model_names:
            errs.append(f"{c} is passed as a model input")
    return errs


def check_join(L, F):
    errs = []
    if not L.holdout_rid.is_unique or not F.holdout_rid.is_unique:
        errs.append("holdout_rid not unique")
    m = L[["holdout_rid", "pair_id"]].merge(F[["holdout_rid", "pair_id"]], on="holdout_rid", how="outer", indicator=True, suffixes=("_l", "_f"))
    if (m._merge != "both").any():
        errs.append(f"{int((m._merge != 'both').sum())} rows without a partner")
    b = m[m._merge == "both"]
    if (b.pair_id_l != b.pair_id_f).any():
        errs.append("feature row joined to the wrong label")
    return errs


def check_history_pure(saved, recomputed):
    """saved / recomputed: {table name: DataFrame}; history built from frozen labels only must equal the saved tables."""
    errs = []
    for k, a in saved.items():
        b = recomputed.get(k)
        if b is None or a.shape != b.shape or not a.equals(b):
            errs.append(f"history table {k} differs from the frozen-only recompute")
    return errs


def check_unseen_fallback(Fe):
    errs = []
    u = Fe.segment_unseen_in_frozen_rows.to_numpy(bool)
    if not Fe.loc[u, ["h_seg_q25", "h_seg_q50", "h_seg_q75", "h_segh_q50", "h_segdh_q50"]].isna().all().all():
        errs.append("unseen segment has segment history")
    if not (Fe.loc[u, ["h_seg_n", "h_segh_n", "h_segdh_n"]] == 0).all().all():
        errs.append("unseen segment history count not zero")
    if not (Fe.ha_level[u] == "pace").all():
        errs.append("unseen segment not on the pace fallback")
    return errs


def check_protocol(text):
    errs = []
    for need in ("Primary history cutoff", "2026-12-18", "all passage-to-passage labels", "strong", "acceptable_with_caution", "partial_run", "ambiguous_attachment",
                 "flag_nonpositive_segment_length", "segment_unseen_in_frozen_rows", "phase_2a_common.interval_metrics", "sensitivity", "7369136956eb8e02"):
        if need not in text:
            errs.append(f"protocol lacks '{need}'")
    return errs
