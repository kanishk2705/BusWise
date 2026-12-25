"""Phase 2C diagnostic charts and map (plain matplotlib). Reads Phase 2C tables and feature rows and the frozen Phase 2A
rows table (label widths only); no model output."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400})
GRID = dict(color="#e5e5e5", zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/claude/results")
    ap.add_argument("--work", required=True)
    ap.add_argument("--p2a-work", required=True)
    a = ap.parse_args()
    R = a.results
    T, CH = f"{R}/holdout_phase2c/tables", f"{R}/holdout_phase2c/charts"
    os.makedirs(CH, exist_ok=True)
    # 01 daily attachment status
    DC = pd.read_csv(f"{T}/phase_2c_daily_coverage.csv")
    DC["day"] = pd.to_datetime(DC.service_date).dt.strftime("%a %d Dec")
    st = [("runs_strong_attachment", "Strong attachment", "#1f5fa6", None), ("runs_acceptable_with_caution", "Acceptable with caution", "#6fa0d8", None),
          ("runs_partial_run", "Partial run", "#a9c6e8", None), ("runs_ambiguous_attachment", "Ambiguous (tied patterns)", "#e0a24c", "//"),
          ("runs_unmatched_run", "Unmatched", "#9a9a9a", "xx"), ("runs_insufficient_gps_evidence", "Insufficient GPS evidence", "#cfcfcf", ".."),
          ("runs_rejected_data_quality", "Rejected (data quality)", "#4d4d4d", None)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bottom = np.zeros(len(DC))
    for c, lab, col, h in st:
        ax.bar(DC.day, DC[c] / 1000, bottom=bottom, color=col, edgecolor="black", linewidth=0.4, hatch=h, label=lab, zorder=2)
        bottom += DC[c] / 1000
    ax.set_ylabel("Candidate runs (thousands)"); ax.set_title("Label-producing runs are stable across the six holdout days")
    ax.yaxis.grid(True, **GRID); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(f"{CH}/01_daily_attachment_status.png", bbox_inches="tight"); plt.close(fig)
    # 02 labels by day
    L = pd.read_parquet(f"{T}/phase_2c_holdout_labels.parquet", columns=["service_date", "attachment_status", "interval_width_s"])
    L["day"] = pd.to_datetime(L.service_date).dt.strftime("%a %d Dec")
    days = sorted(L.day.unique(), key=lambda s: s[4:])
    P = L.groupby(["day", "attachment_status"]).size().unstack(fill_value=0).reindex(days)
    cols = [("strong_attachment", "Strong attachment", "#1f5fa6", None), ("acceptable_with_caution", "Acceptable with caution", "#6fa0d8", None),
            ("partial_run", "Partial run", "#a9c6e8", None), ("ambiguous_attachment", "Ambiguous (tied patterns)", "#e0a24c", "//")]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    b = np.zeros(len(days))
    tot = P[[c for c, *_ in cols]].sum(axis=1).to_numpy()
    for c, lab, col, h in cols:
        ax.bar(days, P[c] / 1000, bottom=b, color=col, edgecolor="black", linewidth=0.4, hatch=h, label=lab, zorder=2)
        b += P[c].to_numpy() / 1000
    for i in range(len(days)):
        ax.text(i, tot[i] / 1000 + 8, f"{int(tot[i]):,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Passage labels (thousands)"); ax.set_ylim(0, 700); ax.set_title("Holdout passage-to-passage labels by day and attachment status")
    ax.yaxis.grid(True, **GRID); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(f"{CH}/02_daily_passage_labels.png", bbox_inches="tight"); plt.close(fig)
    # 03 segment coverage map
    SC = pd.read_csv(f"{T}/phase_2c_segment_coverage.csv", dtype={"from_gtfs_stop_id": str, "to_gtfs_stop_id": str})
    inv = pd.read_csv(f"{R}/stops_phase1_2f/stop_inventory_phase_1_2f_approved.csv", dtype={"gtfs_stop_id": str}, usecols=["gtfs_stop_id", "working_lat", "working_lon"]).set_index("gtfs_stop_id")
    p0, p1 = inv.reindex(SC.from_gtfs_stop_id), inv.reindex(SC.to_gtfs_stop_id)
    seg = np.stack([np.column_stack([p0.working_lon, p0.working_lat]), np.column_stack([p1.working_lon, p1.working_lat])], axis=1)
    ok = np.isfinite(seg).all(axis=(1, 2))
    n = SC.holdout_passage_labels.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 8.6))
    ax.add_collection(LineCollection(seg[ok & (n == 0)], colors="#d0d0d0", linewidths=0.4, zorder=1))
    o = ok & (n > 0)
    order = np.argsort(n[o])
    lc = LineCollection(seg[o][order], array=n[o][order], cmap="viridis", norm=mpl.colors.LogNorm(vmin=1, vmax=max(n.max(), 10)), linewidths=0.7, zorder=2)
    ax.add_collection(lc)
    ax.set_aspect(1 / np.cos(np.radians(np.nanmedian(seg[ok][:, :, 1]))))
    ax.set_xlim(np.nanpercentile(seg[ok][:, :, 0], 0.2) - 0.02, np.nanpercentile(seg[ok][:, :, 0], 99.8) + 0.02)
    ax.set_ylim(np.nanpercentile(seg[ok][:, :, 1], 0.2) - 0.02, np.nanpercentile(seg[ok][:, :, 1], 99.8) + 0.02)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Holdout labels cover {int((n > 0).sum()):,} of {len(SC):,} frozen segments")
    cb = fig.colorbar(lc, ax=ax, shrink=0.7, pad=0.02); cb.set_label("Holdout passage labels per segment (18-23 Dec)")
    ax.plot([], [], color="#d0d0d0", lw=2, label="Frozen segment, no holdout label"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.savefig(f"{CH}/03_segment_coverage_map.png", bbox_inches="tight", dpi=220); plt.close(fig)
    # 04 widths vs frozen
    F = pq.read_table(f"{a.p2a_work}/rows.parquet", columns=["interval_width_s"]).to_pandas()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for v, lab, col, ls in ((F.interval_width_s.to_numpy(), "Frozen labels (14 Nov-17 Dec)", "#8c8c8c", "--"), (L.interval_width_s.to_numpy(), "Holdout labels (18-23 Dec)", "#1f5fa6", "-")):
        x = np.sort(np.maximum(v, 1)); y = np.arange(1, len(x) + 1) / len(x); s = slice(None, None, max(1, len(x) // 4000))
        ax.plot(x[s], y[s], ls, color=col, lw=1.8, label=lab)
    ax.set_xscale("log"); ax.set_xlim(8, 600); ax.set_xlabel("Interval width (s)"); ax.set_ylabel("Cumulative share of labels")
    ax.set_xticks([10, 30, 60, 120, 300, 600]); ax.set_xticklabels(["10", "30", "60", "120", "300", "600"]); ax.minorticks_off()
    ax.set_title("Holdout interval widths match the frozen labels"); ax.grid(True, **GRID); ax.legend(loc="lower right")
    fig.savefig(f"{CH}/04_interval_width_vs_frozen.png", bbox_inches="tight"); plt.close(fig)
    # 05 missing history
    rows = []
    for name in ("primary", "alternative"):
        Fe = pd.read_parquet(f"{a.work}/holdout_feature_rows_{name}.parquet", columns=["service_date", "ha_level"])
        t = Fe.groupby(["service_date", "ha_level"]).size().unstack(fill_value=0); t = t.div(t.sum(axis=1), axis=0); t["cap"] = name
        rows.append(t)
    H = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    dd = sorted(H.index.unique()); x = np.arange(len(dd))
    for k, (name, lab, col, h) in enumerate((("primary", "History to 17 Dec (cap 18 Dec, primary)", "#1f5fa6", None), ("alternative", "History to 2 Dec (cap 3 Dec, alternative)", "#9a9a9a", "//"))):
        t = H[H.cap == name].reindex(dd)
        ax.bar(x + (k - 0.5) * 0.38, (1 - t["segment x hour"]) * 100, 0.36, color=col, edgecolor="black", linewidth=0.4, hatch=h, label=lab, zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(pd.to_datetime(pd.Series(dd)).dt.strftime("%a %d Dec")); ax.set_ylabel("Labels without segment x hour history (%)")
    ax.set_title("Few holdout labels lack segment x hour history"); ax.yaxis.grid(True, **GRID); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    fig.savefig(f"{CH}/05_missing_history_by_day.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
