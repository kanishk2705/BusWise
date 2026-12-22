"""Phase 1.3B limitation figures, computed bucket by bucket from the delivered event and exception parquets.

Every share has its denominator in the output: counts are kept next to shares. Writes
phase_1_3b_limitations.json and phase_1_3b_category_reasons.csv to --out.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

CATS = ["strong_arrival", "moderate_arrival", "departure_only", "passage_only", "ambiguous_stop_or_traffic", "ambiguous_stop_association",
        "ambiguous_pattern", "insufficient_gps_evidence", "no_observed_passage", "invalid_or_excluded"]


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def table(counts):
    t = counts.unstack(fill_value=0).reindex(columns=CATS, fill_value=0)
    n = t.sum(axis=1)
    return {"denominator_expected_visits": {str(k): int(v) for k, v in n.items()},
            "counts": {str(k): {c: int(t.loc[k, c]) for c in CATS} for k in t.index},
            "shares": {str(k): {c: round(float(t.loc[k, c] / n[k]), 4) if n[k] else None for c in CATS} for k in t.index}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["p13b", "p13a", "inventory", "out"]:
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.p13b, "phase_1_3b_config.json")))
    S = pd.read_csv(os.path.join(a.p13a, "reconstructed_stop_sequences.csv"), dtype={"gtfs_stop_id": str},
                    usecols=["pattern_id", "scheduled_order", "gtfs_stop_id", "measure_on_reference_m", "route_order_status"])
    s = S[S.route_order_status == "in_order"].sort_values(["pattern_id", "measure_on_reference_m"]).copy()
    prev = s.groupby("pattern_id").measure_on_reference_m.diff().abs()
    nxt = s.groupby("pattern_id").measure_on_reference_m.diff(-1).abs()
    s["close"] = np.fmin(prev.fillna(np.inf), nxt.fillna(np.inf)) <= cfg["stop_zone"]["outer_along_m"]
    close = s.set_index(["pattern_id", "scheduled_order"]).close
    inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str, "opposite_stop_id": str})
    I = inv.set_index("gtfs_stop_id")
    op = inv[inv.opposite_stop_id.notna() & inv.opposite_stop_id.isin(I.index)]
    dist = hav(op.working_lat.to_numpy(), op.working_lon.to_numpy(), I.loc[op.opposite_stop_id, "working_lat"].to_numpy(), I.loc[op.opposite_stop_id, "working_lon"].to_numpy())
    near_op = set(op.gtfs_stop_id[dist <= 60])
    agg = {k: [] for k in ["reason", "run_class", "confidence", "terminal", "close", "opposite"]}
    hd = {"heading_diff_at_stop_gt90": 0, "event_rows_with_heading": 0}
    widths = []
    back = 0
    for f in sorted(glob.glob(os.path.join(a.p13b, "evidence", "events_b*.parquet"))) + sorted(glob.glob(os.path.join(a.p13b, "evidence", "exceptions_b*.parquet"))):
        ev = os.path.basename(f).startswith("events")
        cols = ["category_reason", "run_class", "route_confidence", "is_terminal", "gtfs_stop_id", "pattern_id", "scheduled_order"]
        D = pd.read_parquet(f, columns=cols + (["evidence_category", "heading_diff_at_stop_deg", "arrival_lower_ts", "arrival_upper_ts", "run", "event_ts_repr"] if ev else ["exception_type"]))
        if not ev:
            D = D.rename(columns={"exception_type": "evidence_category"})
        c = D.evidence_category
        agg["reason"].append(D.groupby(["evidence_category", "category_reason"]).size())
        agg["run_class"].append(D.groupby(["run_class", "evidence_category"]).size())
        agg["confidence"].append(D.groupby(["route_confidence", "evidence_category"]).size())
        agg["terminal"].append(D.groupby(["is_terminal", "evidence_category"]).size())
        cl = close.reindex(pd.MultiIndex.from_arrays([D.pattern_id, D.scheduled_order])).fillna(False).to_numpy()
        agg["close"].append(pd.Series(1, index=pd.MultiIndex.from_arrays([cl, c], names=["close", "evidence_category"])).groupby(level=[0, 1]).sum())
        agg["opposite"].append(D.groupby([D.gtfs_stop_id.isin(near_op).rename("opposite_within_60m"), "evidence_category"]).size())
        if ev:
            h = D.heading_diff_at_stop_deg.dropna()
            hd["event_rows_with_heading"] += len(h)
            hd["heading_diff_at_stop_gt90"] += int((h > 90).sum())
            w = D[c.isin(["strong_arrival", "moderate_arrival"])]
            widths.append((w.arrival_upper_ts - w.arrival_lower_ts).to_numpy())
            o = D.sort_values(["run", "scheduled_order"])
            same = o.run.to_numpy()[1:] == o.run.to_numpy()[:-1]
            back += int(((np.diff(o.event_ts_repr.to_numpy()) < 0) & same).sum())
    R = pd.concat(agg["reason"]).groupby(level=[0, 1]).sum().rename("visits").reset_index()
    N = int(R.visits.sum())
    R["share_of_all_expected_visits"] = (R.visits / N).round(5)
    R.to_csv(os.path.join(a.out, "phase_1_3b_category_reasons.csv"), index=False)
    w = np.concatenate(widths)
    cov = pd.read_csv(os.path.join(a.p13b, "stop_visit_coverage.csv"), dtype={"gtfs_stop_id": str})
    g = cov.groupby("gtfs_stop_id")[["expected_visits", "arrival_supported", "observed_any"]].sum()
    RA = pd.read_parquet(os.path.join(a.p13b, "evidence", "run_association.parquet"))
    dm = pd.read_csv(os.path.join(a.p13b, "stop_arrival_daily_metrics.csv"))
    dates = pd.to_datetime(dm.service_date)
    span = pd.date_range(dates.min(), dates.max())
    items = pd.read_csv(os.path.join(a.p13b, "evidence", "evidence_items_summary.csv"))
    out = {
        "expected_visits": N,
        "by_run_class": table(pd.concat(agg["run_class"]).groupby(level=[0, 1]).sum()),
        "by_route_confidence": table(pd.concat(agg["confidence"]).groupby(level=[0, 1]).sum()),
        "by_terminal_stop": table(pd.concat(agg["terminal"]).groupby(level=[0, 1]).sum()),
        "by_close_neighbour_within_outer_zone": table(pd.concat(agg["close"]).groupby(level=[0, 1]).sum()),
        "by_opposite_stop_within_60m": table(pd.concat(agg["opposite"]).groupby(level=[0, 1]).sum()),
        "arrival_interval_s": {"n": int(len(w)), "median": float(np.median(w)), "p75": float(np.percentile(w, 75)), "p90": float(np.percentile(w, 90)),
                               "share_le_33s": round(float((w <= 33).mean()), 4), "share_le_120s": round(float((w <= 120).mean()), 4)},
        "heading_at_stop": hd,
        "consecutive_stop_pairs_with_earlier_representative_time": back,
        "stops": {"stops_in_patterns": int(len(g)), "no_expected_visit": int((g.expected_visits == 0).sum()),
                  "expected_but_no_arrival_evidence": int(((g.expected_visits > 0) & (g.arrival_supported == 0)).sum()),
                  "expected_but_nothing_observed": int(((g.expected_visits > 0) & (g.observed_any == 0)).sum()),
                  "arrival_share_below_5pct": int(((g.expected_visits > 0) & (g.arrival_supported < 0.05 * g.expected_visits)).sum())},
        "runs": {"scanned": int(len(RA)), "association": RA.pattern_association.value_counts().to_dict(),
                 "runs_with_loop_points_resolved": int((RA.loop_points_resolved > 0).sum()), "loop_points_resolved": int(RA.loop_points_resolved.sum())},
        "days": {"collected": int(len(dm)), "span_days": int(len(span)), "missing": [str(d.date()) for d in span.difference(dates)]},
        "evidence_items": items.to_dict(orient="records"),
    }
    json.dump(out, open(os.path.join(a.out, "phase_1_3b_limitations.json"), "w"), indent=1, default=int)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_run_class", "by_route_confidence", "by_terminal_stop", "by_close_neighbour_within_outer_zone", "by_opposite_stop_within_60m")}, indent=1, default=int))
    print(R.to_string())


if __name__ == "__main__":
    main()
