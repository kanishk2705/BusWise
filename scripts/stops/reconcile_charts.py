"""Charts for reconcile_stops.py. Official GTFS records are always black or dark markers;
GPS-derived observations are coloured, so the two can never be confused."""

import os

import numpy as np
import pandas as pd

LAT0 = 28.6
ASPECT = 1 / np.cos(np.radians(LAT0))
OFFICIAL = "#111111"
PASS = "#2A6F97"
OTHER = "#B8C4CC"
CATCOL = {"1": "#2A6F97", "2": "#8FB8D8", "3": "#D9D9D9", "6": "#9E2A2B", "7": "#E09F3E"}


def draw(stops, cand, pairs, review, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    cdir = os.path.join(out, "charts")
    os.makedirs(cdir, exist_ok=True)
    passenger = cand["class"].isin(cfg["passenger_classes"])
    ext = [76.84, 77.36, 28.40, 28.88]

    # 1. overlay map, city and a central zoom
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, box, s1, s2 in [(axs[0], ext, 0.6, 0.8), (axs[1], [77.195, 77.235, 28.615, 28.650], 3, 10)]:
        inb = lambda d: d.lon.between(box[0], box[1]) & d.lat.between(box[2], box[3])
        c0 = cand[~passenger & inb(cand)]
        c1 = cand[passenger & inb(cand)]
        so = stops[inb(stops)]
        ax.scatter(c0.lon, c0.lat, s=s1, c=OTHER, lw=0)
        ax.scatter(c1.lon, c1.lat, s=s1 * 2, c=PASS, lw=0)
        ax.scatter(so.lon, so.lat, s=s2, c=OFFICIAL, marker="x" if s2 > 5 else "o", lw=0.8 if s2 > 5 else 0)
        ax.set_xlim(box[:2]); ax.set_ylim(box[2:]); ax.set_aspect(ASPECT)
        ax.set_xlabel("Longitude")
    axs[0].set_ylabel("Latitude")
    axs[0].set_title("Official stops and GPS candidates")
    axs[1].set_title("Central Delhi (about 4 x 4 km)")
    axs[0].add_patch(matplotlib.patches.Rectangle((77.195, 28.615), 0.04, 0.035, fill=False, lw=0.8, color="#9E2A2B"))
    axs[1].legend(handles=[Line2D([], [], marker="x", ls="", color=OFFICIAL, label=f"official stop (GTFS v32, {len(stops):,})"),
                           Line2D([], [], marker="o", ls="", color=PASS, label=f"GPS: possible passenger stop ({int(passenger.sum()):,})"),
                           Line2D([], [], marker="o", ls="", color=OTHER, label=f"GPS: other stopping behaviour ({int((~passenger).sum()):,})")],
                  frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.savefig(os.path.join(cdir, "01_official_vs_gps_map.png")); plt.close(fig)

    # 2. matched / unmatched distribution
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.9})
    oc = stops.reconciliation_category.value_counts().sort_index()
    axs[0].barh(range(len(oc)), oc.values, color=[CATCOL[k[0]] for k in oc.index])
    axs[0].set_yticks(range(len(oc)))
    axs[0].set_yticklabels([k[2:].replace("official stop ", "").replace(" requiring manual review", "") for k in oc.index], fontsize=7)
    axs[0].invert_yaxis()
    for i, v in enumerate(oc.values):
        axs[0].text(v, i, f" {v:,}", va="center", fontsize=7)
    axs[0].set_xlabel("Official stops")
    axs[0].set_title("Official stops (GTFS)")
    order = cfg["passenger_classes"] + cfg["non_passenger_classes"] + cfg["uncertain_classes"]
    g = cand.groupby("class").agg(n=("candidate_id", "size"), m=("assigned_stop", lambda s: s.notna().sum())).reindex(order).dropna()
    share = 100 * g.m / g.n
    axs[1].barh(range(len(g)), share, color=[PASS if k in cfg["passenger_classes"] else OTHER for k in g.index])
    axs[1].set_yticks(range(len(g)))
    axs[1].set_yticklabels([k.replace("likely ", "").replace("uncertain: ", "uncertain, ") for k in g.index], fontsize=7)
    axs[1].invert_yaxis()
    for i, (v, nn) in enumerate(zip(share, g.n)):
        axs[1].text(v, i, f" {v:.0f}% of {int(nn):,}", va="center", fontsize=7)
    axs[1].set_xlim(0, 100)
    axs[1].set_xlabel("Matched to an official stop (%)")
    axs[1].set_title("GPS candidates (by Phase 1.2A class)")
    fig.savefig(os.path.join(cdir, "02_matched_unmatched.png")); plt.close(fig)

    # 3. candidate-to-official distance distribution
    mc = cfg["matching"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    bins = np.arange(0, mc["search_radius_m"] + 5, 5)
    for sel, lab, col in [(passenger, "possible passenger stops", PASS), (~passenger, "other GPS stopping places", "#7A8A94")]:
        d = cand.nearest_eligible_m[sel].dropna()
        ax.hist(d, bins=bins, histtype="step", lw=1.5, color=col, density=True, label=f"{lab} (n={len(d):,} with a stop within {mc['search_radius_m']} m)")
    for v, lab in [(mc["strong_m"], "strong"), (mc["plausible_m"], "plausible")]:
        ax.axvline(v, color="#9E2A2B", ls="--", lw=0.8)
        ax.text(v + 1, ax.get_ylim()[1] * 0.9, lab, color="#9E2A2B", fontsize=7)
    ax.set_xlabel("Distance from GPS candidate to nearest direction- and route-compatible official stop (m)")
    ax.set_ylabel("Density")
    ax.set_title("How far GPS stopping places are from official stops")
    ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1, 1.0))
    fig.savefig(os.path.join(cdir, "03_distance_distribution.png")); plt.close(fig)

    # 4. official stop density
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    hb, _, _ = np.histogram2d(stops.lon, stops.lat, bins=[np.linspace(ext[0], ext[1], 105), np.linspace(ext[2], ext[3], 108)])
    im = ax.imshow(np.ma.masked_equal(hb.T, 0), origin="lower", extent=ext, cmap="viridis", aspect=ASPECT, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Official stops per cell (about 500 x 500 m)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    out_n = int((~(stops.lon.between(ext[0], ext[1]) & stops.lat.between(ext[2], ext[3]))).sum())
    ax.set_title(f"Official stop density (GTFS v32; {out_n} stops outside this view)")
    fig.savefig(os.path.join(cdir, "04_official_stop_density.png")); plt.close(fig)

    def panel(ax, centre_lat, centre_lon, title, half=120, show_proposed=None):
        cx, cy = centre_lon, centre_lat
        kx, ky = 111320 * np.cos(np.radians(LAT0)), 110540
        def rel(d):
            return (d.lon - cx) * kx, (d.lat - cy) * ky
        cn = cand[((cand.lon - cx) * kx).abs().lt(half) & ((cand.lat - cy) * ky).abs().lt(half)]
        for sel, col in [(~cn["class"].isin(cfg["passenger_classes"]), OTHER), (cn["class"].isin(cfg["passenger_classes"]), PASS)]:
            cc = cn[sel]
            x, y = rel(cc)
            ax.scatter(x, y, s=12 + np.sqrt(cc.n_events), c=col, lw=0, alpha=0.9, zorder=2)
            h = np.radians(cc.approach_heading_deg.fillna(0).to_numpy())
            ok = cc.approach_heading_deg.notna().to_numpy()
            ax.quiver(x[ok], y[ok], np.sin(h[ok]), np.cos(h[ok]), color=col, scale=25, width=0.006, zorder=2)
        so = stops[((stops.lon - cx) * kx).abs().lt(half) & ((stops.lat - cy) * ky).abs().lt(half)]
        x, y = rel(so)
        ax.scatter(x, y, marker="x", s=45, c=OFFICIAL, lw=1.4, zorder=3)
        placed = []
        for xi, yi, hs, nm in zip(x, y, so.served_headings, so.stop_name):
            for hh in [float(v) for v in str(hs).split(";") if v]:
                ax.annotate("", xy=(xi + 22 * np.sin(np.radians(hh)), yi + 22 * np.cos(np.radians(hh))), xytext=(xi, yi),
                            arrowprops=dict(arrowstyle="->", color=OFFICIAL, lw=1), zorder=3)
            key = " ".join(nm.lower().split())
            if any(k == key and np.hypot(xi - px, yi - py) < 60 for px, py, k in placed):
                continue
            ty = yi - 14 - 12 * sum(np.hypot(xi - px, yi - py) < 40 for px, py, _ in placed)
            ax.text(xi + 4, ty, nm[:26], fontsize=6, color=OFFICIAL, zorder=4)
            placed.append((xi, yi, key))
        if show_proposed is not None and np.isfinite(show_proposed[0]):
            px, py = (show_proposed[1] - cx) * kx, (show_proposed[0] - cy) * ky
            ax.scatter([px], [py], marker="*", s=90, c="#9E2A2B", zorder=4)
        ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect(1)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)

    legend = [Line2D([], [], marker="x", ls="", color=OFFICIAL, label="official stop (arrow: timetable direction)"),
              Line2D([], [], marker="o", ls="", color=PASS, label="GPS: possible passenger stop (arrow: bus approach)"),
              Line2D([], [], marker="o", ls="", color=OTHER, label="GPS: other stopping behaviour"),
              Line2D([], [], marker="*", ls="", color="#9E2A2B", label="proposed location (not applied)")]

    # 5. opposite-direction pair examples
    if len(pairs):
        ex = pairs[(pairs.pair_confidence == "high") & pairs.gps_directions_opposite].sort_values("distance_m")
        ex = ex.iloc[np.linspace(0, len(ex) - 1, 4).astype(int)] if len(ex) >= 4 else ex.head(4)
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4), gridspec_kw={"hspace": 0.35, "wspace": 0.3})
        for ax, r in zip(axs.flat, ex.itertuples()):
            s1 = stops[stops.stop_id == r.stop_id_1].iloc[0]
            s2 = stops[stops.stop_id == r.stop_id_2].iloc[0]
            panel(ax, (s1.lat + s2.lat) / 2, (s1.lon + s2.lon) / 2, f"{r.pair_id}: {r.name_1[:28]}\n{r.distance_m} m apart, directions differ {r.heading_difference_deg:.0f} deg")
        for ax in axs[1]:
            ax.set_xlabel("metres east")
        for ax in axs[:, 0]:
            ax.set_ylabel("metres north")
        fig.legend(handles=legend[:3], frameon=False, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
        fig.savefig(os.path.join(cdir, "05_opposite_pair_examples.png")); plt.close(fig)

    # 6. ambiguous / misplaced examples
    mis = stops[stops.potentially_misplaced & stops.proposed_lat.notna()].sort_values("n_static_trips", ascending=False).head(2)
    amb = stops[stops.reconciliation_category.str.startswith("7")].sort_values("n_static_trips", ascending=False).head(2)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4), gridspec_kw={"hspace": 0.35, "wspace": 0.3})
    for ax, (kind, r) in zip(axs.flat, [("possibly misplaced", r) for _, r in mis.iterrows()] + [("ambiguous", r) for _, r in amb.iterrows()]):
        half = 160 if kind == "possibly misplaced" else 100
        panel(ax, r.lat, r.lon, f"{kind}: stop {r.stop_id}, {r.stop_name[:34]}\n{int(r.n_static_trips)} timetable trips", half=half,
              show_proposed=(r.proposed_lat, r.proposed_lon) if kind == "possibly misplaced" else None)
    for ax in axs[1]:
        ax.set_xlabel("metres east")
    for ax in axs[:, 0]:
        ax.set_ylabel("metres north")
    fig.legend(handles=legend, frameon=False, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(os.path.join(cdir, "06_misplaced_and_ambiguous_examples.png")); plt.close(fig)
