"""Phase 2A charts (page width 7.2 in, report use). Reads only the CSV/JSON/parquet outputs of the evaluation."""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABEL = {"historical_average": "Historical average", "kalman": "Kalman filter", "achar_nnkf": "Achar NNKF (faithful)",
         "achar_nnkf_constrained": "Achar NNKF (constrained)", "lightgbm_interval": "LightGBM (interval)",
         "lightgbm_midpoint_l1": "LightGBM (midpoint, secondary)", "historical_average_paper": "HA, paper definition"}
COL = {"historical_average": "#4D4D4D", "kalman": "#8C6D31", "achar_nnkf": "#B2182B", "achar_nnkf_constrained": "#E08A8A",
       "lightgbm_interval": "#2166AC", "lightgbm_midpoint_l1": "#92C5DE", "historical_average_paper": "#9E9E9E"}
MARK = {"historical_average": "o", "kalman": "s", "achar_nnkf": "X", "achar_nnkf_constrained": "P", "lightgbm_interval": "D",
        "lightgbm_midpoint_l1": "d", "historical_average_paper": "^"}


def load_helpers():
    g = {}
    try:
        exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read(), g)
    except (KeyError, OSError):
        print("figure helpers not loaded")
        return None
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    H = load_helpers()
    if H:
        H["apply_figure_style"](sizes=(9, 8, 7))
    cd = os.path.join(a.out, "charts")
    os.makedirs(cd, exist_ok=True)

    def done(fig, name):
        p = os.path.join(cd, name)
        fig.savefig(p)
        if H:
            H["check_figure"](fig, p, final_width_in=7.2, min_pt=7, pictures=True)
        plt.close(fig)

    # 1 split timeline
    import pyarrow.parquet as pq
    R = pq.read_table(os.path.join(a.work, "rows.parquet"), columns=["service_date", "partition"]).to_pandas()
    R["service_date"] = R.service_date.astype(str)
    R["partition"] = R.partition.astype(str)
    c = R.groupby(["service_date", "partition"]).size().reset_index(name="n")
    days = pd.date_range("2026-11-14", "2026-12-17")
    pc = {"train": "#4D4D4D", "validation": "#8C6D31", "test_in_period": "#2166AC", "test_post_gap": "#B2182B"}
    ph = {"train": "", "validation": "//", "test_in_period": "..", "test_post_gap": "xx"}
    fig, ax = plt.subplots(figsize=(7.2, 2.4), layout="constrained")
    for p in pc:
        g = c[c.partition == p]
        x = pd.to_datetime(g.service_date)
        ax.bar(x, g.n / 1e3, color=pc[p], hatch=ph[p], edgecolor="white", width=0.85, label=p.replace("_", " "))
    ax.axvspan(pd.Timestamp("2026-12-06 12:00"), pd.Timestamp("2026-12-15 12:00"), color="#EEEEEE", zorder=0)
    ax.text(pd.Timestamp("2026-12-11"), 300, "collection gap\n7-15 Dec", ha="center", va="center", fontsize=7, color="#6B6B6B")
    ax.set_ylabel("passage targets (thousands)")
    ax.set_xlim(days[0] - pd.Timedelta(days=1), days[-1] + pd.Timedelta(days=1))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.set_title("Chronological split by whole service date (12.8M passage targets)")
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    # Shows: Split timeline: bars of passage targets per service date, coloured by train, validation, in-period test and post-gap test; 7-15 Dec collection gap shaded.
    # Methods:
    # 1. Count Phase 1.3C passage-to-passage targets per service date.
    # 2. Colour each date by its predeclared partition in phase_2a_config.json.
    # 3. Shade the 7-15 Dec collection gap.
    done(fig, "01_dataset_split.png")

    # 2 model comparison
    CMP = pd.read_csv(os.path.join(a.out, "model_comparison.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained", sharey=True)
    for ax, ts in zip(axs, ["test_in_period", "test_post_gap"]):
        S = CMP[(CMP.test_set == ts) & (CMP.evaluation_set == "full_test_set")]
        y = np.arange(len(S))[::-1]
        for yi, (_, r) in zip(y, S.iterrows()):
            ax.errorbar(r.mean_violation_s, yi, xerr=[[r.mean_violation_s - r.mean_violation_ci95_lo], [r.mean_violation_ci95_hi - r.mean_violation_s]],
                        fmt=MARK[r.model], color=COL[r.model], ms=6, capsize=2)
            ax.text(r.mean_violation_ci95_hi + 0.05, yi, f"{r.mean_violation_s:.2f} s, cov {r.coverage * 100:.1f}%", va="center", fontsize=7)
        ax.set_yticks(y, [LABEL[m] for m in S.model])
        ax.set_xlabel("mean distance outside the interval (s)\nlower is better")
        ax.set_title(("In-period test 3-6 Dec" if ts == "test_in_period" else "Post-gap test 16-17 Dec") + f", n={int(S.n.iloc[0]) / 1e6:.2f}M")
        ax.margins(x=0.35)
    # Changed: removed the direction cue that overlapped a label; direction now in the axis label.
    # Shows: Model comparison: mean interval violation with route-cluster bootstrap 95% CI for four models on the in-period and post-gap test sets, coverage printed beside each point.
    # Methods:
    # 1. Predict every passage target of each test set with the selected, refitted models.
    # 2. Violation = distance from the prediction to the [lower, upper] interval (0 inside).
    # 3. 95% CIs from 200 bootstrap resamples of routes (paired across models).
    done(fig, "02_model_comparison.png")

    # 3 by hour
    T = pd.read_csv(os.path.join(a.out, "performance_by_time_of_day.csv"))
    T = T[(T.evaluation_set == "full_test_set") & (T.partition == "test_in_period") & (T.n >= 1000)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for m in ["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]:
        g = T[T.model == m].sort_values("cutoff_hour_ist")
        ax.plot(g.cutoff_hour_ist, g.mean_violation_s, marker=MARK[m], color=COL[m], ms=4, lw=1.2, label=LABEL[m])
    ax.set_xlabel("hour of day at the prediction cutoff (IST)")
    ax.set_ylabel("mean distance outside\nthe interval (s)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_title("Error by time of day, in-period test (hours with at least 1,000 rows)")
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    # Shows: Mean interval violation by hour of day for four models on the in-period test set; hours with fewer than 1,000 rows left out.
    # Methods:
    # 1. Group in-period test rows by the IST hour of their cutoff.
    # 2. Mean violation per model and hour; hours with < 1,000 rows omitted.
    done(fig, "03_error_by_hour.png")

    # 4 by segment frequency
    F = pd.read_csv(os.path.join(a.out, "performance_by_segment_frequency.csv"))
    F = F[(F.evaluation_set == "full_test_set") & (F.partition == "test_in_period")]
    order = ["0 (unseen)", "1-19", "20-99", "100-499", ">=500"]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    ms = ["historical_average", "kalman", "lightgbm_interval", "lightgbm_midpoint_l1"]
    w = 0.2
    for i, m in enumerate(ms):
        g = F[F.model == m].set_index("segment_frequency").reindex(order)
        ax.bar(np.arange(len(order)) + (i - 1.5) * w, g.mean_violation_s, w, color=COL[m], label=LABEL[m], hatch=["", "//", "..", "xx"][i], edgecolor="white")
    n = F[F.model == "historical_average"].set_index("segment_frequency").reindex(order).n
    ax.set_xticks(np.arange(len(order)), [f"{o}\nn={int(v) / 1e3:.0f}k" if v >= 1000 else f"{o}\nn={int(v)}" for o, v in zip(order, n.fillna(0))])
    ax.set_xlabel("history rows of the segment (train + validation)")
    ax.set_ylabel("mean distance outside\nthe interval (s)")
    ax.set_title("Error by how often the segment was seen before (in-period test)")
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    # Shows: Mean interval violation by segment history size (unseen to >=500 rows) for four models, in-period test; row counts under each group.
    # Methods:
    # 1. Count each segment's passage targets in train + validation.
    # 2. Bin test rows by that count; mean violation per model and bin.
    done(fig, "04_error_by_segment_frequency.png")

    # 5 feature importance
    I = pd.read_csv(os.path.join(a.out, "feature_importance.csv"))
    I = I[I.model == "lightgbm_interval"].sort_values("gain", ascending=False).head(15)
    I["share"] = I.gain / pd.read_csv(os.path.join(a.out, "feature_importance.csv")).query("model == 'lightgbm_interval'").gain.sum()
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    ax.barh(np.arange(len(I))[::-1], I.share * 100, color=COL["lightgbm_interval"])
    NICE = {"route_code": "route (categorical)", "h_segh_q50": "segment x hour past median", "h_segh_n": "segment x hour past count",
            "h_seg_q50": "segment past median", "min_of_day": "time of day", "h_seg_q75": "segment past 75th pct", "cutoff_weekday": "weekday",
            "pb3_mid": "last 3 buses, mean", "pb_mid": "previous bus", "h_seg_n": "segment past count", "h_seg_q25": "segment past 25th pct",
            "h_pace_len": "hourly pace x length", "segment_length_m": "segment length", "h_segdh_q50": "segment x day-type x hour median",
            "pb_age_s": "previous bus age", "lag7_segh_q50": "same hour, 7 days earlier", "pb3_age_s": "last 3 buses, age",
            "up_ratio1": "upstream segment ratio", "run_elapsed_s": "trip elapsed time", "from_scheduled_order": "stop order",
            "pb_width": "previous bus interval width", "pb_avail_age_s": "previous bus label age", "up_pace_ratio": "upstream pace ratio",
            "pattern_n_stops": "pattern length (stops)", "rel_position": "relative position", "h_segdh_n": "segment x day-type x hour count",
            "up_gap_stops": "upstream gap (stops)", "up_n_avail": "upstream segments available"}
    ax.set_yticks(np.arange(len(I))[::-1], [f"{NICE.get(f, f)} ({f})" for f in I.feature])
    ax.set_xlabel("share of total split gain (%)")
    ax.set_title("LightGBM (interval objective): 15 most used features")
    # Changed: plain-language feature labels with the code name in brackets; values unchanged.
    # Shows: LightGBM interval-objective feature importance: horizontal bars of each feature's share of total split gain, top 15 features.
    # Methods:
    # 1. Final LightGBM (interval objective) refitted on train + validation.
    # 2. Gain importance at the selected iteration, as a share of the total over all features.
    done(fig, "05_feature_importance.png")

    # 6 NNKF faithful vs constrained (validation)
    V = pd.read_csv(os.path.join(a.out, "achar_validation_results.csv"))
    sel = json.load(open(os.path.join(a.out, "achar_selection.json")))
    rows = []
    for p in sel["patterns"]:
        for v in ("achar_nnkf", "achar_nnkf_constrained"):
            arch = json.dumps(sel["per_pattern"][p][v]["arch"])
            r = V[(V.pattern_id == p) & (V.variant == v) & (V.arch == arch)].iloc[0]
            rows.append({"pattern": p, "variant": v, "viol": r.mean_violation_s})
    D = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    x = np.arange(len(sel["patterns"]))
    for i, v in enumerate(("achar_nnkf", "achar_nnkf_constrained")):
        g = D[D.variant == v].set_index("pattern").reindex(sel["patterns"])
        ax.plot(x + (i - 0.5) * 0.25, g.viol, MARK[v], color=COL[v], ms=7, ls="none", label=LABEL[v] + " (best architecture)")
    for xi, p in zip(x, sel["patterns"]):
        vv = D[D.pattern == p].set_index("variant").viol
        ax.plot([xi - 0.125, xi + 0.125], [vv["achar_nnkf"], vv["achar_nnkf_constrained"]], color="#BBBBBB", lw=0.8, zorder=0)
    ax.set_yscale("log")
    ax.grid(axis="y", color="#EEEEEE", lw=0.6, zorder=0)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([5, 10, 20, 50]))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(x, [p.split("|")[0] for p in sel["patterns"]], rotation=0)
    ax.set_xlabel("pattern (route ID), validation period")
    ax.set_ylabel("mean distance outside\nthe interval (s, log)")
    ax.set_title("Achar NNKF on validation: faithful EKF vs state-constrained EKF")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    # Changed: points instead of bars (log axis).
    # Shows: Validation mean interval violation (log scale) per selected pattern for the faithful and the state-constrained Achar NNKF, each at its best architecture.
    # Methods:
    # 1. Train per-section ANN maps on training dates for the 10 selected patterns.
    # 2. Score NNKF-applicable validation rows; pick each variant's best architecture per pattern.
    # 3. Constrained variant projects the log-time state onto the section's training range.
    done(fig, "06_nnkf_validation.png")


if __name__ == "__main__":
    main()
