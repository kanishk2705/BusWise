"""Phase 1.3C diagnostics and charts (reads the Phase 1.3C outputs only; deterministic).

All statistics are on interval BOUNDS (never on midpoints). Speeds are bounds too: for a positive interval
[lower, upper] over a segment of length L, the travel is consistent with any speed between L/upper and L/lower.
Writes phase_1_3c_diagnostics.json and charts/01..07 to --out.
"""

import argparse
import json
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.titlelocation": "left"})
COLS = ["quality_group", "quality_tier", "travel_time_lower_s", "travel_time_upper_s", "interval_width_s", "non_positive_lower", "segment_length_m",
        "cutoff_hour_ist", "cutoff_weekday", "service_date", "run_class", "route_confidence", "route_id", "pattern_id", "from_scheduled_order",
        "to_scheduled_order", "flag_outlier", "flag_implausibly_fast", "flag_very_slow", "vehicle_id", "midpoint_order_inverted"]
DICT = ["quality_group", "quality_tier", "service_date", "run_class", "route_confidence", "route_id", "pattern_id", "vehicle_id"]


def q(s, p):
    return float(np.percentile(s, p)) if len(s) else None


def desc(s):
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    return {"n": int(len(s)), "p10": q(s, 10), "p25": q(s, 25), "median": q(s, 50), "p75": q(s, 75), "p90": q(s, 90)}


def ecdf(ax, v, label, ls="-", color="black"):
    v = np.sort(np.asarray(v, float))
    if len(v):
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=color, lw=1.2, label=f"{label} (n={len(v):,})")


def inverted_pairs(p13b, out_dir):
    """Phase 1.3B's consecutive EVENT pairs (events only, by scheduled order within a run) whose later stop has an
    earlier representative midpoint: how each one is treated in Phase 1.3C."""
    rows = []
    tgt = {}
    for kind, f in [("arrival_to_arrival", "stop_to_stop_arrival_travel_times.parquet"), ("passage_to_passage", "stop_to_stop_passage_travel_times.parquet")]:
        t = pq.read_table(os.path.join(out_dir, f), columns=["run", "from_scheduled_order", "travel_time_lower_s", "quality_tier", "midpoint_order_inverted"]).to_pandas()
        t = t[t.midpoint_order_inverted]
        for r in t.itertuples():
            tgt[(int(r.run), int(r.from_scheduled_order))] = (kind, r.quality_tier, float(r.travel_time_lower_s))
    for b in range(16):
        E = pd.read_parquet(os.path.join(p13b, "evidence", f"events_b{b:02d}.parquet"), columns=["run", "scheduled_order", "evidence_category", "event_ts_repr"]).sort_values(["run", "scheduled_order"])
        r, o, c, m = E.run.to_numpy(), E.scheduled_order.to_numpy(), E.evidence_category.to_numpy(), E.event_ts_repr.to_numpy()
        same = r[1:] == r[:-1]
        bad = np.flatnonzero(same & (m[1:] < m[:-1]))
        for i in bad:
            k = (int(r[i]), int(o[i]))
            if o[i + 1] - o[i] != 1:
                how = "not consecutive stops (a non-event visit lies between): no target"
            elif k in tgt:
                how = f"{tgt[k][0]} target kept, tier {tgt[k][1]} (lower bound {tgt[k][2]:.0f} s)"
            else:
                how = f"consecutive stops of different event types ({c[i]} -> {c[i + 1]}): endpoint_type_mismatch, no target"
            rows.append({"run": int(r[i]), "from_scheduled_order": int(o[i]), "to_scheduled_order": int(o[i + 1]), "from_category": c[i], "to_category": c[i + 1], "treatment": how})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(out_dir, "evidence", "phase_1_3b_midpoint_inverted_pairs.csv"), index=False)
    return {"pairs": int(len(D)), "treatment_counts": D.treatment.str.split(",").str[0].str.split("(").str[0].str.strip().value_counts().to_dict()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p13b", required=True)
    a = ap.parse_args()
    cd = os.path.join(a.out, "charts")
    os.makedirs(cd, exist_ok=True)
    A = pq.read_table(os.path.join(a.out, "stop_to_stop_arrival_travel_times.parquet"), columns=COLS, read_dictionary=DICT).to_pandas()
    P = pq.read_table(os.path.join(a.out, "stop_to_stop_passage_travel_times.parquet"), columns=COLS, read_dictionary=DICT).to_pandas()
    D = pq.read_table(os.path.join(a.out, "stop_dwell_intervals.parquet"), columns=["quality_group", "dwell_lower_s", "dwell_upper_s", "interval_width_s",
                      "zero_lower_bound", "is_terminal", "flag_outlier"], read_dictionary=["quality_group"]).to_pandas()
    chk = json.load(open(os.path.join(a.out, "phase_1_3c_checks.json")))
    out = {}
    pos = lambda T: T[~T.non_positive_lower & (T.segment_length_m > 0)]
    Ap, Pp = pos(A), pos(P)
    for T in (Ap, Pp):
        T["kmh_slowest"] = T.segment_length_m / T.travel_time_upper_s * 3.6
        T["kmh_fastest"] = T.segment_length_m / T.travel_time_lower_s * 3.6
    # 1. widths and overlap
    out["interval_width_s"] = {"arrival_" + g: desc(A.interval_width_s[A.quality_group == g]) for g in ["strong_strong", "strong_moderate", "moderate_moderate"]}
    out["interval_width_s"]["passage"] = desc(P.interval_width_s)
    out["interval_width_s"]["dwell_strong"] = desc(D.interval_width_s[D.quality_group == "strong"])
    out["interval_width_s"]["dwell_moderate"] = desc(D.interval_width_s[D.quality_group == "moderate"])
    out["non_positive_lower"] = {"arrival": {"rows": int(len(A)), "non_positive": int(A.non_positive_lower.sum())},
                                 "arrival_by_group": {g: {"rows": int((A.quality_group == g).sum()), "non_positive": int(A.non_positive_lower[A.quality_group == g].sum())} for g in ["strong_strong", "strong_moderate", "moderate_moderate"]},
                                 "passage": {"rows": int(len(P)), "non_positive": int(P.non_positive_lower.sum())},
                                 "dwell_zero_lower": {"rows": int(len(D)), "zero_lower": int(D.zero_lower_bound.sum())}}
    # 2. strong vs moderate, arrival vs passage (speed bounds on positive intervals)
    out["speed_bounds_kmh"] = {f"arrival_{g}": {"slowest": desc(Ap.kmh_slowest[Ap.quality_group == g]), "fastest": desc(Ap.kmh_fastest[Ap.quality_group == g])}
                               for g in ["strong_strong", "strong_moderate", "moderate_moderate"]}
    out["speed_bounds_kmh"]["passage"] = {"slowest": desc(Pp.kmh_slowest), "fastest": desc(Pp.kmh_fastest)}
    key = ["pattern_id", "from_scheduled_order"]
    ga = Ap.groupby(key, observed=True).agg(n_a=("travel_time_lower_s", "size"), a_lo=("travel_time_lower_s", "median"), a_hi=("travel_time_upper_s", "median"))
    gp = Pp.groupby(key, observed=True).agg(n_p=("travel_time_lower_s", "size"), p_lo=("travel_time_lower_s", "median"), p_hi=("travel_time_upper_s", "median"),
                                            vehicles=("vehicle_id", "nunique"), days=("service_date", "nunique"))
    both = ga.join(gp, how="inner")
    both = both[(both.n_a >= 5) & (both.n_p >= 20)]
    out["arrival_vs_passage_same_pairs"] = {"pairs": int(len(both)), "median_of_arrival_median_lower_minus_passage_median_lower_s": float((both.a_lo - both.p_lo).median()) if len(both) else None,
                                            "share_pairs_arrival_median_lower_ge_passage_median_lower": float((both.a_lo >= both.p_lo).mean()) if len(both) else None}
    # 3. coverage and repeatability of positive passage targets per stop pair
    out["stop_pair_repeatability_passage"] = {"stop_pairs_with_positive": int(len(gp)), "obs_per_pair": desc(gp.n_p), "vehicles_per_pair": desc(gp.vehicles),
                                              "service_days_per_pair": desc(gp.days), "pairs_ge20_obs_ge5_days": int(((gp.n_p >= 20) & (gp.days >= 5)).sum())}
    gpa = Ap.groupby(key, observed=True).agg(n=("travel_time_lower_s", "size"), days=("service_date", "nunique"))
    out["stop_pair_repeatability_arrival"] = {"stop_pairs_with_positive": int(len(gpa)), "obs_per_pair": desc(gpa.n), "pairs_ge20_obs_ge5_days": int(((gpa.n >= 20) & (gpa.days >= 5)).sum())}
    # 4. time of day, weekday, service date, run class, confidence (positive passage targets, speed bounds)
    out["by_hour_ist_passage"] = {int(h): {"n": int(len(g)), "slowest_kmh_median": float(g.kmh_slowest.median()), "fastest_kmh_median": float(g.kmh_fastest.median())}
                                  for h, g in Pp.groupby("cutoff_hour_ist")}
    out["by_service_date"] = {str(d): {"passage_positive": int(len(g)), "slowest_kmh_median": float(g.kmh_slowest.median())} for d, g in Pp.groupby("service_date", observed=True)}
    out["by_run_class"] = {str(k): {"passage_rows": int((P.run_class == k).sum()), "passage_non_positive": int(P.non_positive_lower[P.run_class == k].sum()),
                                    "passage_positive_slowest_kmh_median": float(Pp.kmh_slowest[Pp.run_class == k].median()),
                                    "arrival_rows": int((A.run_class == k).sum())} for k in ["full_trip", "partial_trip"]}
    out["by_route_confidence"] = {str(k): {"passage_rows": int((P.route_confidence == k).sum()), "passage_positive": int((Pp.route_confidence == k).sum()),
                                           "arrival_rows": int((A.route_confidence == k).sum()), "slowest_kmh_median": float(Pp.kmh_slowest[Pp.route_confidence == k].median()) if (Pp.route_confidence == k).any() else None}
                                  for k in ["high", "medium", "low", "insufficient_evidence"]}
    # 5. flags (never removed)
    out["flags"] = {k: {"rows": int(len(T)), "outlier": int(T.flag_outlier.sum()), "implausibly_fast": int(T.flag_implausibly_fast.sum()), "very_slow": int(T.flag_very_slow.sum())}
                    for k, T in [("arrival", A), ("passage", P)]}
    out["flags"]["dwell"] = {"rows": int(len(D)), "outlier": int(D.flag_outlier.sum())}
    out["midpoint_order_inverted"] = {k: {"rows": int(T.midpoint_order_inverted.sum()), "of_which_non_positive_lower": int((T.midpoint_order_inverted & T.non_positive_lower).sum())} for k, T in [("arrival", A), ("passage", P)]}
    out["dwell_s"] = {f"{g}_{'terminal' if t else 'intermediate'}": {"lower": desc(x.dwell_lower_s), "upper": desc(x.dwell_upper_s)} for (g, t), x in D.groupby(["quality_group", "is_terminal"], observed=True)}
    out["waterfall"] = chk["waterfall"]
    out["pair_status_counts"] = chk["pair_status_counts"]
    # ---- charts
    # 01 widths
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ecdf(ax, A.interval_width_s[A.quality_group == "strong_strong"], "arrival, strong-strong", "-")
    ecdf(ax, A.interval_width_s[A.quality_group != "strong_strong"], "arrival, with moderate", "--")
    ecdf(ax, P.interval_width_s, "passage", ":")
    ecdf(ax, D.interval_width_s, "dwell", "-.", "#6B6B6B")
    ax.set_xlim(0, 400)
    ax.set_xlabel("interval width, upper - lower (s)")
    ax.set_ylabel("cumulative share")
    ax.set_title("Travel-time and dwell labels are intervals")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(cd, "01_interval_widths.png"))
    plt.close(fig)
    # 02 where pairs go
    st = chk["pair_status_counts"]
    tiers = {k.split("|")[1] + (" (arrival)" if k.startswith("arrival") else " (passage)" if k.startswith("passage") else ""): v for k, v in chk["tiers"].items() if not k.startswith("dwell")}
    items = sorted(list(tiers.items()) + [(f"no target: {k.replace('_', ' ')}", v) for k, v in st.items()], key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(items))
    ax.barh(y, [v for _, v in items], color=["#1f77b4" if "passage)" in k else "#2e7d32" if "arrival)" in k else "#9e9e9e" for k, _ in items])
    ax.set_yticks(y, [k.replace("_", " ") for k, _ in items])
    ax.set_xscale("log")
    for yi, (_, v) in zip(y, items):
        ax.text(v * 1.1, yi, f"{v:,}", va="center", fontsize=7)
    ax.set_xlabel(f"stop pairs (log scale); denominator {chk['waterfall']['adjacent_visit_pairs']:,} adjacent visit pairs")
    ax.set_title("Where the consecutive stop pairs of all scanned runs end up")
    fig.savefig(os.path.join(cd, "02_pair_outcomes.png"))
    plt.close(fig)
    # 03 time of day (passage, speed bounds)
    h = pd.DataFrame(out["by_hour_ist_passage"]).T.sort_index()
    h = h[h.n >= 1000]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.fill_between(h.index, h.slowest_kmh_median, h.fastest_kmh_median, color="#bbdefb", label="between median slowest and fastest consistent speed")
    ax.plot(h.index, h.slowest_kmh_median, "-", color="#1f77b4", lw=1.2, label="median slowest consistent speed (L / upper bound)")
    ax.set_xlabel("hour of day at the cutoff (IST)")
    ax.set_ylabel("speed bound (km/h)")
    ax.set_title(f"Passage-to-passage speed bounds by hour (positive intervals; hours with >= 1,000 observations; n={int(h.n.sum()):,})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    fig.savefig(os.path.join(cd, "03_time_of_day_speed_bounds.png"))
    plt.close(fig)
    # 04 arrival vs passage on the same stop pairs
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    if len(both):
        ax.scatter(both.p_lo, both.a_lo, s=4, color="black", alpha=0.4, rasterized=True)
        m = float(np.nanpercentile(np.r_[both.p_lo, both.a_lo], 99))
        ax.plot([0, m], [0, m], color="#9e9e9e", lw=0.8)
        ax.set_xlim(0, m)
        ax.set_ylim(0, m)
    ax.set_xlabel("passage: median lower bound (s)")
    ax.set_ylabel("arrival: median lower bound (s)")
    ax.set_title(f"Same stop pairs ({len(both):,}): arrival-to-arrival\nincludes the dwell at A, so it sits above y = x")
    fig.savefig(os.path.join(cd, "04_arrival_vs_passage_same_pairs.png"))
    plt.close(fig)
    # 05 dwell
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for g, ls in [("strong", "-"), ("moderate", "--")]:
        x = D[(D.quality_group == g) & ~D.is_terminal]
        ecdf(ax, x.dwell_upper_s, f"{g}: upper bound", ls)
        ecdf(ax, x.dwell_lower_s, f"{g}: lower bound", ls, "#9e9e9e")
    ax.set_xlim(0, 300)
    ax.set_xlabel("dwell bound (s), intermediate stops")
    ax.set_ylabel("cumulative share")
    ax.set_title("Dwell intervals: slow points have lower bound 0")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=7)
    fig.savefig(os.path.join(cd, "05_dwell_bounds.png"))
    plt.close(fig)
    # 06 representative route (rule: the high-confidence pattern with the most positive passage targets)
    hp = Pp[Pp.route_confidence == "high"].groupby("pattern_id", observed=True).size().sort_values(ascending=False)
    pid = hp.index[0]
    R = Pp[Pp.pattern_id == pid]
    g = R.groupby("from_scheduled_order").agg(n=("travel_time_lower_s", "size"), lo=("travel_time_lower_s", "median"), hi=("travel_time_upper_s", "median"),
                                              lo25=("travel_time_lower_s", lambda s: s.quantile(0.25)), hi75=("travel_time_upper_s", lambda s: s.quantile(0.75)))
    Ra = Ap[Ap.pattern_id == pid].groupby("from_scheduled_order").agg(n=("travel_time_lower_s", "size"), lo=("travel_time_lower_s", "median"), hi=("travel_time_upper_s", "median"))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.fill_between(g.index, g.lo25, g.hi75, step="mid", color="#e3f2fd", label="passage: 25th pct of lower to 75th pct of upper")
    ax.vlines(g.index, g.lo, g.hi, color="#1f77b4", lw=2.5, label="passage: median lower to median upper bound")
    if len(Ra):
        ax.vlines(Ra.index + 0.3, Ra.lo, Ra.hi, color="#2e7d32", lw=2.5, label="arrival (positive): median lower to median upper")
    ax.set_xlabel("stop pair (scheduled order of the first stop)")
    ax.set_ylabel("travel time bound (s)")
    ax.set_title(f"Representative pattern {pid}: {int(g.n.sum()):,} positive passage and {int(Ra.n.sum()) if len(Ra) else 0:,} positive arrival intervals")
    ax.legend(loc="upper left", fontsize=7)
    fig.savefig(os.path.join(cd, "06_representative_pattern.png"))
    plt.close(fig)
    out["representative_pattern"] = {"pattern_id": str(pid), "stop_pairs": int(len(g)), "passage_positive": int(g.n.sum()), "arrival_positive": int(Ra.n.sum()) if len(Ra) else 0}
    # 07 repeatability
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.35})
    axs[0].hist(np.clip(gp.n_p, 0, 1000), bins=50, color="#1f77b4")
    axs[0].set_xlabel("positive passage intervals per stop pair\n(clipped at 1,000)")
    axs[0].set_ylabel("stop pairs")
    axs[1].hist(gp.days, bins=np.arange(0.5, 26.5, 1), color="#1f77b4")
    axs[1].set_xlabel("service days with a positive\npassage interval")
    axs[0].set_title(f"Repeatability across {len(gp):,} stop pairs")
    fig.savefig(os.path.join(cd, "07_stop_pair_repeatability.png"))
    plt.close(fig)
    out["phase_1_3b_midpoint_inverted_event_pairs"] = inverted_pairs(a.p13b, a.out)
    json.dump(out, open(os.path.join(a.out, "phase_1_3c_diagnostics.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_hour_ist_passage", "by_service_date", "dwell_s")}, indent=1, default=float))


if __name__ == "__main__":
    main()
