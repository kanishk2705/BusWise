"""Phase 2B: audit of the non-positive-upper labels excluded from the likelihood. Reads the frozen Phase 2A rows (labels
and identifiers only; no predictions). Writes one row per excluded record with provenance, plus counts by partition and
by training-fraction sample, and a sampling-bias check (what share of each affected route/pattern/hour the exclusion removes)."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cols = ["rid", "run", "vehicle_id", "service_date", "partition", "route_id", "pattern_id", "from_scheduled_order", "to_scheduled_order",
            "segment_length_m", "travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "quality_tier", "run_class", "route_confidence",
            "cutoff_hour_ist", "seg"]
    T = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=cols).to_pandas()
    # sample membership must hash the run ID in its stored dtype (int64), exactly as the training loader does
    h = pd.util.hash_pandas_object(T.run, index=False).to_numpy() % 1000
    for c in ("service_date", "partition", "route_id", "pattern_id", "quality_tier", "run_class", "route_confidence", "vehicle_id"):
        T[c] = T[c].astype(str)
    T["in_sample_50"] = h < 500
    T["in_sample_75"] = h < 750
    E = T[T.travel_time_upper_s <= 0].copy()
    E["fit_dates_main"] = (E.service_date > "2026-11-14") & (E.service_date <= "2026-11-28")
    E["fit_dates_refit"] = (E.service_date > "2026-11-14") & (E.service_date <= "2026-12-02")
    E["likelihood_treatment_2a"] = "kept; upper floored to 1 s"
    E["likelihood_treatment_2b"] = np.where(E.fit_dates_refit, "excluded from likelihood (kept in all evaluation)", "not a fitting row (evaluation only, unchanged)")
    E.sort_values("rid").to_csv(os.path.join(a.out, "phase_2b_excluded_label_audit.csv"), index=False)
    by = E.groupby("partition").agg(rows=("rid", "size"), in_sample_50=("in_sample_50", "sum"), in_sample_75=("in_sample_75", "sum")).reset_index()
    # sampling-bias check: share of rows the exclusion removes within each affected group, in the fitting dates
    F = T[(T.service_date > "2026-11-14") & (T.service_date <= "2026-11-28")]
    bias = []
    for key in ("pattern_id", "route_id", "seg"):
        for v in E[key].unique():
            g = F[F[key] == v]
            bias.append({"group": key, "value": str(v), "fit_rows_100pct": len(g), "excluded_100pct": int((g.travel_time_upper_s <= 0).sum()),
                         "share_removed_100pct": float((g.travel_time_upper_s <= 0).mean()) if len(g) else np.nan,
                         "fit_rows_50pct": int(g.in_sample_50.sum()), "excluded_50pct": int(((g.travel_time_upper_s <= 0) & g.in_sample_50).sum())})
    for hr in sorted(E.cutoff_hour_ist.unique()):
        g = F[F.cutoff_hour_ist == hr]
        bias.append({"group": "cutoff_hour_ist", "value": str(hr), "fit_rows_100pct": len(g), "excluded_100pct": int((g.travel_time_upper_s <= 0).sum()),
                     "share_removed_100pct": float((g.travel_time_upper_s <= 0).mean()), "fit_rows_50pct": int(g.in_sample_50.sum()),
                     "excluded_50pct": int(((g.travel_time_upper_s <= 0) & g.in_sample_50).sum())})
    pd.DataFrame(bias).to_csv(os.path.join(a.out, "excluded_label_sampling_bias.csv"), index=False)
    summ = {"total": int(len(E)), "all_upper_exactly_zero": bool((E.travel_time_upper_s == 0).all()),
            "by_partition": by.to_dict("records"), "fit_dates_main_100pct": int(E.fit_dates_main.sum()),
            "fit_dates_main_50pct": int((E.fit_dates_main & E.in_sample_50).sum()), "fit_dates_main_75pct": int((E.fit_dates_main & E.in_sample_75).sum()),
            "fit_rows_main_100pct": int(len(F)), "patterns": sorted(E.pattern_id.unique().tolist()),
            "max_share_removed_any_group": float(pd.DataFrame(bias).share_removed_100pct.max())}
    json.dump(summ, open(os.path.join(a.out, "excluded_label_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
