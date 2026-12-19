"""Diagnostic charts for Phase 1.3A. Example routes are chosen by fixed rules, stated in each chart title."""

import glob
import os

import numpy as np
import pandas as pd

import phase_1_3a as P

CONF_COL = {"high": "#2A6F97", "medium": "#7FB3D5", "low": "#E09F3E", "insufficient_evidence": "#B0B0B0"}
SUP_COL = {"gps_passage_and_stopping": "#2A6F97", "gps_passage_only": "#7FB3D5", "off_observed_path": "#9E2A2B",
           "no_gps_passage": "#B0B0B0", "route_not_observed": "#DDDDDD"}


def route_points(work, rid, nb, n=6000, seed=0):
    b = P.bucket_of(rid, nb)
    fs = sorted(glob.glob(os.path.join(work, "segments", f"b{b:02d}_*.parquet")))
    parts = []
    for f in fs:
        d = pd.read_parquet(f, columns=["route_id", "run", "x", "y"])
        parts.append(d[d.route_id == rid])
    d = pd.concat(parts) if parts else pd.DataFrame(columns=["route_id", "run", "x", "y"])
    return d.sample(min(n, len(d)), random_state=seed) if len(d) > n else d, d


def draw(work, out, M, S, BINS, RUNS, REC, shapes, trips, R, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    cd = os.path.join(out, "charts")
    os.makedirs(cd, exist_ok=True)
    nb = cfg["buckets"]
    Mi = M.set_index("route_id")
    route_shape = trips.groupby("route_id").shape_id.agg(lambda s: sorted(set(s))).to_dict()
    name = lambda r: f"{r} ({R.route_short_name.get(r, 'live-only')})"

    def km(ax):
        ax.set_aspect(1)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("km east", fontsize=7)
        ax.set_ylabel("km north", fontsize=7)

    def path_of(rid):
        b = BINS[(BINS.route_id == rid)].sort_values("bin")
        return b

    # 1. overview
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.4})
    order = ["high", "medium", "low", "insufficient_evidence"]
    st = M[M.has_static.astype(bool)].confidence.value_counts().reindex(order).fillna(0)
    lo = M[~M.has_static.astype(bool)].confidence.value_counts().reindex(order).fillna(0)
    axs[0].barh(range(4), st, color=[CONF_COL[o] for o in order], label="route IDs in GTFS v32")
    axs[0].barh(range(4), lo, left=st, color=[CONF_COL[o] for o in order], hatch="///", edgecolor="white", label="live-only route IDs")
    for i, (a_, b_) in enumerate(zip(st, lo)):
        axs[0].text(a_ + b_, i, f" {int(a_)} + {int(b_)}", va="center", fontsize=7)
    axs[0].set_yticks(range(4)); axs[0].set_yticklabels(["high", "medium", "low", "insufficient"]); axs[0].invert_yaxis()
    axs[0].set_xlabel("route IDs"); axs[0].set_title("Reconstruction confidence")
    axs[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    axs[0].set_xlim(0, max(st + lo) * 1.3)
    obs = M[M.n_points.fillna(0) > 0]
    axs[1].hist(obs.path_coverage, bins=np.linspace(0, 1, 21), color="#2A6F97")
    axs[1].set_xlabel("share of path with GPS support"); axs[1].set_ylabel("route IDs")
    axs[1].set_title(f"GPS coverage along path ({len(obs):,} observed route IDs)")
    fig.savefig(os.path.join(cd, "01_confidence_and_coverage.png")); plt.close(fig)

    # 2. city-wide reconstructed paths by confidence
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    for c in ["insufficient_evidence", "low", "medium", "high"]:
        ids = set(M.route_id[M.confidence == c])
        s = BINS[BINS.route_id.isin(ids) & BINS.supported]
        lat, lon = P.to_latlon(s.mx.to_numpy(), s.my.to_numpy())
        ax.scatter(lon, lat, s=0.05, c=CONF_COL[c], lw=0, rasterized=True)
    ax.set_xlim(76.84, 77.36); ax.set_ylim(28.40, 28.88); ax.set_aspect(1 / np.cos(np.radians(28.6)))
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Observed GPS route paths (25 m slices with GPS support), coloured by route confidence")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CONF_COL[c], label=c.replace("_", " ")) for c in order], frameon=False, loc="lower right")
    fig.savefig(os.path.join(cd, "02_citywide_observed_paths.png")); plt.close(fig)

    # examples, chosen by rule
    st_m = M[M.has_static.astype(bool) & (M.n_points.fillna(0) > 0)]
    ex_good = st_m[st_m.confidence == "high"].sort_values("trips", ascending=False).route_id.iloc[0] if (st_m.confidence == "high").any() else st_m.sort_values("trips").route_id.iloc[-1]
    disc = st_m[st_m.n_points > 5000].sort_values("share_within_50m_of_own_shapes").route_id.iloc[0]
    live = M[~M.has_static.astype(bool)].sort_values("n_points", ascending=False).route_id.iloc[0]
    partner = REC.set_index("static_route_id").opposite_direction_route_ids.get(ex_good, "")
    partner = partner.split()[0] if isinstance(partner, str) and partner.split() else None

    # 3. GPS traces vs GTFS shapes
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4), gridspec_kw={"hspace": 0.35, "wspace": 0.3})
    panels = [(ex_good, "most trips among high-confidence routes"), (disc, "lowest GPS agreement with its own GTFS shape (>5,000 points)"),
              (live, "live-only route ID with most GPS points"), (partner or ex_good, "opposite-direction partner of the first route")]
    for ax, (rid, why) in zip(axs.flat, panels):
        smp, _ = route_points(work, rid, nb)
        x0, y0 = (smp.x.median(), smp.y.median()) if len(smp) else (0, 0)
        ax.scatter((smp.x - x0) / 1000, (smp.y - y0) / 1000, s=0.3, c="#C8C8C8", lw=0, rasterized=True)
        for k in route_shape.get(rid, []):
            ax.plot((shapes[k][:, 0] - x0) / 1000, (shapes[k][:, 1] - y0) / 1000, color="black", lw=0.8, ls="--")
        if rid == live and REC.set_index("live_route_id").suggested_static_candidate.get(rid):
            cand = REC.set_index("live_route_id").suggested_static_candidate[rid]
            for k in route_shape.get(cand, []):
                ax.plot((shapes[k][:, 0] - x0) / 1000, (shapes[k][:, 1] - y0) / 1000, color="#E09F3E", lw=0.8, ls="--")
        b = path_of(rid)
        s = b[b.supported]
        ax.scatter((s.mx - x0) / 1000, (s.my - y0) / 1000, s=0.6, c="#2A6F97", lw=0)
        m = Mi.loc[rid]
        ax.set_title(f"{name(rid)}: {m.confidence.replace('_', ' ')}\n{why}\ncoverage {m.path_coverage:.0%}, {int(m.trips)} trips, {int(m.buses)} buses", fontsize=7)
        ext = [b.work_x, b.work_y] if len(b) else [smp.x, smp.y]
        for k in route_shape.get(rid, []):
            ext = [np.r_[ext[0], shapes[k][:, 0]], np.r_[ext[1], shapes[k][:, 1]]]
        ax.set_xlim((np.min(ext[0]) - x0) / 1000 - 1.5, (np.max(ext[0]) - x0) / 1000 + 1.5)
        ax.set_ylim((np.min(ext[1]) - y0) / 1000 - 1.5, (np.max(ext[1]) - y0) / 1000 + 1.5)
        km(ax)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#C8C8C8", label="raw GPS positions (sample)"),
                        Line2D([], [], marker="o", ls="", color="#2A6F97", label="observed GPS path (25 m medians)"),
                        Line2D([], [], color="black", ls="--", label="GTFS shape(s) of the route"),
                        Line2D([], [], color="#E09F3E", ls="--", label="suggested static candidate (not a match)")],
               frameon=False, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(os.path.join(cd, "03_gps_vs_gtfs_shapes.png")); plt.close(fig)

    # 4. directional paths of an opposite pair, and 5. ordered stops along a route
    def stops_panel(ax, rid, title):
        b = path_of(rid)
        s = b[b.supported]
        pid = S[S.route_id == rid].groupby("pattern_id").pattern_n_trips.first().idxmax()
        q = S[S.pattern_id == pid]
        sx, sy = P.to_xy(q.working_lat.to_numpy(), q.working_lon.to_numpy())
        x0, y0 = np.median(sx), np.median(sy)
        ax.plot((b.work_x - x0) / 1000, (b.work_y - y0) / 1000, color="#DDDDDD", lw=3, zorder=1)
        ax.scatter((s.mx - x0) / 1000, (s.my - y0) / 1000, s=0.8, c="#2A6F97", lw=0, zorder=2)
        ax.scatter((sx - x0) / 1000, (sy - y0) / 1000, s=14, c=[SUP_COL.get(v, "#777") for v in q.stop_support_status],
                   edgecolors=["black" if o != "in_order" else "none" for o in q.route_order_status], lw=1, zorder=3)
        for i, (xx, yy, o) in enumerate(zip(sx, sy, q.scheduled_order)):
            if i % max(1, len(q) // 12) == 0 or i == len(q) - 1:
                ax.annotate(str(o), ((xx - x0) / 1000, (yy - y0) / 1000), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_title(title, fontsize=7)
        km(ax)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.2), gridspec_kw={"wspace": 0.3})
    for ax, rid in zip(axs, [ex_good, partner or ex_good]):
        m = Mi.loc[rid]
        stops_panel(ax, rid, f"{name(rid)}: scheduled stops in order\n{m.confidence} confidence, order consistency {m.stop_order_consistency:.0%}\n{int(m.stops_with_gps_passage)} of {int(m.scheduled_stop_rows_all)} stop rows with GPS passage")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k.replace("_", " ")) for k, c in SUP_COL.items()] +
                       [Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="order conflict or off-route (black edge)"),
                        Line2D([], [], color="#DDDDDD", lw=3, label="reconciled working path"),
                        Line2D([], [], marker="o", ls="", color="#2A6F97", ms=2, label="observed GPS path")],
               frameon=False, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(os.path.join(cd, "04_ordered_stops_opposite_pair.png")); plt.close(fig)

    # 5. route-order conflicts: the route with the most conflicts or off-route stops
    cm = M[M.has_static.astype(bool) & (M.n_points.fillna(0) > 0)].assign(bad=lambda d: d.order_conflicts.fillna(0) + d.off_route_stops.fillna(0))
    worst = cm.sort_values("bad", ascending=False).route_id.iloc[0]
    q_ = BINS[BINS.route_id == worst]
    ext = (q_.work_x.max() - q_.work_x.min(), q_.work_y.max() - q_.work_y.min())
    fig, ax = plt.subplots(figsize=(7.2, min(7.0, max(3.2, 7.2 * ext[1] / max(ext[0], 1) + 1.2))))
    stops_panel(ax, worst, f"{name(worst)}: route with the most order conflicts and off-route stops ({int(cm.set_index('route_id').bad[worst])} stop rows)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k.replace("_", " ")) for k, c in SUP_COL.items()] +
                      [Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="order conflict or off-route")], frameon=False, fontsize=6.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3)
    fig.savefig(os.path.join(cd, "05_route_order_conflicts.png")); plt.close(fig)

    # 6. unmatched GPS segments: route with most off-path runs
    om = M[M.n_points.fillna(0) > 0].sort_values("off_path_runs", ascending=False).route_id.iloc[0]
    _, allp = route_points(work, om, nb, n=10 ** 9)
    offr = set(RUNS[(RUNS.route_id == om) & (RUNS.run_class == "off_path")].run)
    fig, ax = plt.subplots(figsize=(7.2, 5))
    x0, y0 = allp.x.median(), allp.y.median()
    on = allp[~allp.run.isin(offr)]
    of = allp[allp.run.isin(offr)]
    ax.scatter((on.x - x0) / 1000, (on.y - y0) / 1000, s=0.3, c="#C8C8C8", lw=0, rasterized=True, label="GPS points of on-path runs")
    ax.scatter((of.x - x0) / 1000, (of.y - y0) / 1000, s=0.6, c="#9E2A2B", lw=0, rasterized=True, label=f"off-path runs ({len(offr)})")
    b = path_of(om)
    ax.plot((b.work_x - x0) / 1000, (b.work_y - y0) / 1000, color="#2A6F97", lw=1, label="reconciled working path")
    ax.set_title(f"{name(om)}: route ID with the most GPS runs away from its path (unmatched GPS segments)")
    ax.legend(frameon=False, fontsize=7, markerscale=8)
    km(ax)
    fig.savefig(os.path.join(cd, "06_unmatched_gps_segments.png")); plt.close(fig)
    return {"success": ex_good, "discrepancy": disc, "live_only": live, "partner": partner, "conflicts": worst, "off_path": om}
