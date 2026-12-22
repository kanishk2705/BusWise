"""Phase 1.3B diagnostic charts (plain matplotlib, deterministic). Reads the assembled outputs only, except chart 04,
which re-projects one example run with the Phase 1.3B code to draw its time-distance trace.

01 visit evidence by route confidence   02 width of time bounds   03 map of stops by evidence
04 one run's time-distance trace with classified stop visits      05 daily expected visits by evidence category
"""

import argparse
import glob
import json
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.titlelocation": "left", "pdf.fonttype": 42})
ORDER = ["strong_arrival", "moderate_arrival", "departure_only", "passage_only", "ambiguous_stop_or_traffic", "ambiguous_stop_association",
         "ambiguous_pattern", "insufficient_gps_evidence", "no_observed_passage", "invalid_or_excluded"]
LABEL = {"strong_arrival": "strong arrival", "moderate_arrival": "moderate arrival", "departure_only": "departure only",
         "passage_only": "passage only", "ambiguous_stop_or_traffic": "ambiguous: stop or traffic", "ambiguous_stop_association": "ambiguous: two stops",
         "ambiguous_pattern": "ambiguous: pattern", "insufficient_gps_evidence": "insufficient GPS", "no_observed_passage": "no observed passage",
         "invalid_or_excluded": "excluded stop"}
COL = {"strong_arrival": "#1b5e20", "moderate_arrival": "#66bb6a", "departure_only": "#a5d6a7", "passage_only": "#1f77b4",
       "ambiguous_stop_or_traffic": "#ef6c00", "ambiguous_stop_association": "#ffb74d", "ambiguous_pattern": "#ffe0b2",
       "insufficient_gps_evidence": "#9e9e9e", "no_observed_passage": "#616161", "invalid_or_excluded": "#212121"}
HATCH = {"departure_only": "//", "ambiguous_stop_association": "..", "ambiguous_pattern": "xx", "no_observed_passage": "\\\\"}


def chart01(out, cov):
    conf = ["high", "medium", "low", "insufficient_evidence"]
    t = cov.groupby("route_confidence")[ORDER].sum().reindex(conf).fillna(0)
    n = t.sum(axis=1)
    sh = t.div(n.replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    left = np.zeros(len(t))
    for c in ORDER:
        ax.barh(range(len(t)), sh[c], left=left, color=COL[c], hatch=HATCH.get(c), edgecolor="white", linewidth=0.4, label=LABEL[c])
        left += sh[c].fillna(0).to_numpy()
    ax.set_yticks(range(len(t)), [f"{c.replace('_', ' ')} routes\n({int(v):,} expected visits)" for c, v in zip(conf, n)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of expected stop visits")
    ax.set_title("At every route confidence level, arrival evidence is a small share; passages dominate")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.28))
    fig.savefig(os.path.join(out, "01_visit_evidence_by_route_confidence.png"))
    plt.close(fig)


def chart02(out, ev_files):
    aw, pw = [], []
    for f in ev_files:
        E = pd.read_parquet(f, columns=["evidence_category", "arrival_lower_ts", "arrival_upper_ts", "passage_lower_ts", "passage_upper_ts"])
        a = E[E.evidence_category.isin(["strong_arrival", "moderate_arrival"])]
        aw.append((a.arrival_upper_ts - a.arrival_lower_ts).to_numpy())
        p = E[E.evidence_category == "passage_only"]
        pw.append((p.passage_upper_ts - p.passage_lower_ts).to_numpy())
    aw, pw = np.concatenate(aw), np.concatenate(pw)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for v, lab, ls in [(aw, f"arrival bound (n={len(aw):,})", "-"), (pw, f"passage bound (n={len(pw):,})", "--")]:
        s = np.sort(v)
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), ls, color="black", lw=1.2, label=lab)
    ax.axvline(33, color="#9e9e9e", lw=0.8)
    ax.text(35, 0.06, "median GPS\ninterval 33 s", fontsize=7, color="#6B6B6B")
    ax.axvline(120, color="#9e9e9e", lw=0.8, ls=":")
    ax.text(122, 0.30, "strong-arrival\nlimit 120 s", fontsize=7, color="#6B6B6B")
    ax.set_xlim(0, 400)
    ax.set_xlabel("width of the time bound (s)")
    ax.set_ylabel("cumulative share")
    ax.set_title("Event times are intervals, not instants")
    ax.legend(loc="center right")
    fig.savefig(os.path.join(out, "02_time_bound_widths.png"))
    plt.close(fig)
    return {"arrival_width_median_s": float(np.median(aw)), "arrival_width_p90_s": float(np.percentile(aw, 90)),
            "passage_width_median_s": float(np.median(pw)), "passage_width_p90_s": float(np.percentile(pw, 90))}


def chart03(out, cov, S):
    g = cov.groupby("gtfs_stop_id")[["expected_visits", "strong_arrival", "moderate_arrival", "ambiguous_stop_or_traffic", "ambiguous_stop_association"]].sum()
    xy = S.drop_duplicates("gtfs_stop_id").set_index("gtfs_stop_id")[["working_lat", "working_lon"]]
    g = g.join(xy, how="left")
    g["arr"] = (g.strong_arrival + g.moderate_arrival) / g.expected_visits.replace(0, np.nan)
    g["amb"] = (g.ambiguous_stop_or_traffic + g.ambiguous_stop_association) / g.expected_visits.replace(0, np.nan)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.8), sharex=True, sharey=True)
    none = g[g.expected_visits == 0]
    for ax, col, title, cmap in [(axs[0], "arr", "Share of expected visits with arrival evidence", "viridis"),
                                 (axs[1], "amb", "Share ambiguous (stop vs traffic, or two stops)", "magma_r")]:
        ax.scatter(none.working_lon, none.working_lat, s=2, c="#d9d9d9", label=f"no expected visit ({len(none):,} stops)", rasterized=True)
        h = g[g.expected_visits > 0].sort_values(col)
        sc = ax.scatter(h.working_lon, h.working_lat, s=2, c=h[col], cmap=cmap, vmin=0, vmax=1, rasterized=True)
        ax.set_title(title)
        ax.set_aspect(1 / np.cos(np.deg2rad(28.6)))
        ax.set_xlabel("longitude")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
        cb = fig.colorbar(sc, ax=ax, shrink=0.7, orientation="horizontal", pad=0.16)
        cb.set_label("share of the stop's expected visits")
    axs[0].set_ylabel("latitude")
    fig.text(0.5, 0.0, f"grey points: stops with no expected visit ({len(none):,} stops)", ha="center", fontsize=8, color="#6B6B6B")
    fig.savefig(os.path.join(out, "03_stop_map_evidence.png"))
    plt.close(fig)
    return {"stops_with_expected_visits": int((g.expected_visits > 0).sum()), "stops_without_expected_visits": int(len(none))}


def chart04(out, ev_dir, ex_dir, args):
    """Example run, chosen by rule: the high-confidence route run (lowest run number) that has at least one strong
    arrival, one passage and one ambiguous stop-or-traffic visit in bucket 0."""
    sys.path.insert(0, HERE)
    import phase_1_3b as B
    P = B.P
    E = pd.read_parquet(os.path.join(ev_dir, "events_b00.parquet"))
    X = pd.read_parquet(os.path.join(ex_dir, "exceptions_b00.parquet"))
    A = pd.concat([E, X.rename(columns={"exception_type": "evidence_category", "visit_id": "event_id"})], ignore_index=True)
    A = A[A.route_confidence == "high"]
    have = A.groupby("run").evidence_category.agg(set)
    want = {"strong_arrival", "passage_only", "ambiguous_stop_or_traffic"}
    run = int(sorted(r for r, s in have.items() if want <= s)[0])
    V = A[A.run == run].sort_values("scheduled_order")
    rid = V.route_id.iloc[0]
    cfg13 = json.load(open(os.path.join(HERE, "..", "routes", "phase_1_3a_config.json")))
    cfg = json.load(open(os.path.join(HERE, "phase_1_3b_config.json")))
    inv = pd.read_csv(args.inventory, dtype={"gtfs_stop_id": str})
    routes, trips, pats, shapes = P.load_static(args.gtfs_dir, inv)
    rs = sorted(set(trips[trips.route_id == rid].shape_id))
    shp = max(rs, key=lambda k: np.hypot(*np.diff(shapes[k], axis=0).T).sum())
    ref = P.Ref(shapes[shp], cfg13["projection"]["densify_m"], shp)
    pts = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(args.p13a_work, "segments", "b00_*.parquet"))])
    g = pts[pts.run == run].sort_values("ts")
    hd = B.fill_heading(g.run.to_numpy(), g.hd.to_numpy().astype(float))
    m, lat, _ = B.project_runs(ref, B.loop_mask(ref, cfg["projection"]), g.run.to_numpy(), g.ts.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), hd, cfg13, cfg["projection"])
    t0 = g.ts.min()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot((g.ts - t0) / 60, m / 1000, "-", color="#bdbdbd", lw=0.8, zorder=1)
    ax.plot((g.ts - t0) / 60, m / 1000, "o", color="black", ms=2.2, zorder=2, label="GPS observation (projected)")
    marks = {"strong_arrival": "s", "moderate_arrival": "D", "departure_only": "^", "passage_only": "o", "ambiguous_stop_or_traffic": "X",
             "ambiguous_stop_association": "P", "insufficient_gps_evidence": "v", "no_observed_passage": "v"}
    for c in ORDER:
        q = V[V.evidence_category == c]
        if not len(q):
            continue
        tt = np.where(q.arrival_upper_ts.notna(), (q.arrival_lower_ts + q.arrival_upper_ts) / 2,
                      np.where(q.passage_upper_ts.notna(), (q.passage_lower_ts + q.passage_upper_ts) / 2, np.nan))
        ok = np.isfinite(tt)
        if ok.any():
            ax.scatter((tt[ok] - t0) / 60, q.stop_measure_m[ok] / 1000, marker=marks.get(c, "o"), s=36, facecolor=COL[c], edgecolor="black", lw=0.5,
                       zorder=3, label=f"{LABEL[c]} ({int(ok.sum())})")
            a = q[ok & q.arrival_upper_ts.notna().to_numpy()]
            ax.hlines(a.stop_measure_m / 1000, (a.arrival_lower_ts - t0) / 60, (a.arrival_upper_ts - t0) / 60, color=COL[c], lw=3, zorder=2)
        if (~ok).any():
            ax.scatter(np.full((~ok).sum(), -1.5), q.stop_measure_m[~ok] / 1000, marker="<", s=22, facecolor=COL[c], edgecolor="black", lw=0.4,
                       label=f"{LABEL[c]}, no time ({int((~ok).sum())})", zorder=3, clip_on=False)
    for ms in V.stop_measure_m:
        ax.axhline(ms / 1000, color="#eeeeee", lw=0.5, zorder=0)
    ax.set_xlabel(f"minutes since the run's first observation (run {run}, route {rid}, {V.service_date.iloc[0]})")
    ax.set_ylabel("distance along route reference (km)")
    ax.set_title("One run: GPS trace, scheduled stops (grey lines) and each visit's classification; bars = arrival bounds")
    ax.legend(loc="lower right", fontsize=7)
    ax.margins(0.03)
    fig.savefig(os.path.join(out, "04_example_run_time_distance.png"))
    plt.close(fig)
    return {"example_run": run, "route_id": rid, "visits": len(V), "categories": V.evidence_category.value_counts().to_dict()}


def chart05(out, dm):
    dm = dm.copy()
    dm["d"] = pd.to_datetime(dm.service_date)
    full = pd.DataFrame({"d": pd.date_range(dm.d.min(), dm.d.max())}).merge(dm, on="d", how="left")
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    bottom = np.zeros(len(full))
    groups = [("arrival evidence", ["strong_arrival", "moderate_arrival", "departure_only"], "#2e7d32", None),
              ("passage only", ["passage_only"], "#1f77b4", None),
              ("ambiguous", ["ambiguous_stop_or_traffic", "ambiguous_stop_association", "ambiguous_pattern"], "#ef6c00", "//"),
              ("insufficient / unobserved / excluded", ["insufficient_gps_evidence", "no_observed_passage", "invalid_or_excluded"], "#9e9e9e", "..")]
    for lab, cols, c, h in groups:
        v = full[cols].sum(axis=1, min_count=1).fillna(0).to_numpy() / 1e6
        ax.bar(full.d, v, bottom=bottom, color=c, hatch=h, edgecolor="white", linewidth=0.3, label=lab, width=0.85)
        bottom += v
    miss = full[full.expected_visits.isna()].d
    for d in miss:
        ax.axvspan(d - pd.Timedelta(hours=10), d + pd.Timedelta(hours=10), color="#f5f5f5", zorder=0)
    ax.text(miss.iloc[len(miss) // 2] if len(miss) else full.d.iloc[0], bottom.max() * 0.5, "no data\ncollected", ha="center", fontsize=7, color="#6B6B6B")
    ax.set_ylabel("expected stop visits (millions)")
    ax.set_title("Expected stop visits per service day, by evidence class")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.autofmt_xdate()
    fig.savefig(os.path.join(out, "05_daily_visits_by_evidence.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Phase 1.3B output folder")
    ap.add_argument("--p13a", required=True)
    ap.add_argument("--p13a-work", required=True)
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--inventory", required=True)
    a = ap.parse_args()
    cdir = os.path.join(a.out, "charts")
    os.makedirs(cdir, exist_ok=True)
    cov = pd.read_csv(os.path.join(a.out, "stop_visit_coverage.csv"), dtype={"route_id": str, "gtfs_stop_id": str})
    S = pd.read_csv(os.path.join(a.p13a, "reconstructed_stop_sequences.csv"), dtype={"gtfs_stop_id": str})
    ev = sorted(glob.glob(os.path.join(a.out, "evidence", "events_b*.parquet")))
    info = {}
    chart01(cdir, cov)
    info["02"] = chart02(cdir, ev)
    info["03"] = chart03(cdir, cov, S)
    info["04"] = chart04(cdir, os.path.join(a.out, "evidence"), os.path.join(a.out, "evidence"), a)
    chart05(cdir, pd.read_csv(os.path.join(a.out, "stop_arrival_daily_metrics.csv")))
    json.dump(info, open(os.path.join(cdir, "chart_values.json"), "w"), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
