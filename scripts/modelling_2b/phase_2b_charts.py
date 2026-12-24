"""Phase 2B charts (plain matplotlib). Reads only Phase 2B tables/results; writes PNGs to <out>/charts."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "legend.fontsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400})


def note(ax, text, loc):
    x, ha = (0.02, "left") if "left" in loc else (0.98, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, color="#6B6B6B", fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/claude/results/modelling_phase2b")
    a = ap.parse_args()
    O = a.out
    CH = os.path.join(O, "charts")
    os.makedirs(CH, exist_ok=True)
    grid = dict(color="#e5e5e5", zorder=0)

    # 01 route variants at three validation periods
    RO = pd.read_csv(f"{O}/tables/phase_2b_rolling_origin.csv")
    labels = {"none": "No route feature", "grouped_regularised": "Grouped route (rare pooled)", "categorical_train_dict": "Categorical route"}
    mk = {"none": "o", "grouped_regularised": "s", "categorical_train_dict": "^"}
    col = {"none": "#1f5fa6", "grouped_regularised": "#8c8c8c", "categorical_train_dict": "#b0b0b0"}
    per = {"RO_A": "Validate 22–25 Nov\n(fit 15–21 Nov)", "RO_B": "Validate 26–28 Nov\n(fit 15–25 Nov)", "MAIN": "Validate 29 Nov–2 Dec\n(fit 15–28 Nov)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, o in enumerate(["RO_A", "RO_B", "MAIN"]):
        for j, v in enumerate(["none", "grouped_regularised", "categorical_train_dict"]):
            y = RO[(RO.origin == o) & (RO.route == v)].val_mean_violation_s.iloc[0]
            ax.scatter(i + (j - 1) * 0.18, y, marker=mk[v], s=60, color=col[v], edgecolor="black" if v == "none" else col[v], zorder=3, label=labels[v] if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([per[o] for o in ["RO_A", "RO_B", "MAIN"]])
    ax.set_ylabel("Validation mean violation (s)"); ax.set_title("No route feature is best in all three validation periods")
    ax.yaxis.grid(True, **grid); ax.margins(x=0.12, y=0.1); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncols=3)
    note(ax, "↓ lower = better", "upper left")
    fig.savefig(f"{CH}/01_route_variants_rolling_origin.png", bbox_inches="tight"); plt.close(fig)

    # 02 training fraction
    T = pd.read_csv(f"{O}/tables/phase_2b_model_comparison.csv").set_index("experiment")
    F = T.loc[["E2_none", "E3_075", "E3_100"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    best = F.val_mean_violation_s.min()
    ax.axhspan(best, best + 0.02, color="#dce8f5", zorder=0, label="Tie band (best + 0.02 s)")
    ax.plot(F.fit_rows / 1e6, F.val_mean_violation_s, "-", color="#9a9a9a", zorder=1)
    for e, r in F.iterrows():
        sel = e == "E3_075"
        ax.scatter(r.fit_rows / 1e6, r.val_mean_violation_s, s=70, color="#1f5fa6" if sel else "#9a9a9a", edgecolor="black", zorder=3)
        off, va = ((0, -14), "top") if sel else ((0, 14), "bottom")
        ax.annotate(f"{int(r.fraction * 100)}% of runs" + (" (selected)" if sel else "") + f"\n{r.val_mean_violation_s:.3f} s, peak {r.peak_rss_gb:.1f} GB",
                    (r.fit_rows / 1e6, r.val_mean_violation_s), xytext=off, textcoords="offset points", ha="center", va=va, fontsize=9)
    ax.set_xlabel("Training rows (millions)"); ax.set_ylabel("Validation mean violation (s)")
    ax.set_title("More training data helps a little; 75% and 100% are tied")
    ax.set_xlim(3.3, 8.5); ax.set_ylim(6.265, 6.345); ax.yaxis.grid(True, **grid); ax.legend(loc="lower left")
    note(ax, "↓ lower = better", "upper right")
    fig.savefig(f"{CH}/02_training_fraction.png", bbox_inches="tight"); plt.close(fig)

    # 03 by hour
    V = pd.read_csv(f"{O}/tables/phase_2b_validation_results.csv")
    H = V[V.stratum == "cutoff_hour_ist"].copy(); H["hour"] = H.value.astype(int)
    P = H.pivot_table(index="hour", columns="experiment", values="mean_violation_s"); N = H[H.experiment == "E3_075"].set_index("hour").n
    d = P["E3_075"] - P["E1"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for h, v in d.items():
        ax.bar(h, v, color="#1f5fa6" if v < 0 else "#c8c8c8", edgecolor="black", linewidth=0.4, hatch="///" if N[h] < 10000 else None, zorder=2)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(range(24))
    ax.set_xlabel("Hour of prediction cutoff (IST); hatched = fewer than 10,000 validation rows")
    ax.set_ylabel("Change in mean violation (s)\nselected − E1"); ax.set_title(f"Selected configuration is lower in {(d < 0).sum()} of 24 hours (validation only)")
    ax.yaxis.grid(True, **grid); note(ax, "↓ lower = better", "lower right")
    fig.savefig(f"{CH}/03_validation_by_hour.png", bbox_inches="tight"); plt.close(fig)

    # 04 validation curves
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sty = {"E2_cat": ("Categorical route, 50%", "#b0b0b0", "-"), "E2_grp": ("Grouped route, 50%", "#7a7a7a", "--"), "E2_none": ("No route, 50%", "#6fa0d8", "-"),
           "E3_075": ("No route, 75% (selected)", "#1f5fa6", "-")}
    for e, (lab, c, ls) in sty.items():
        r = json.load(open(f"{O}/experiments/{e}/result.json")); cv = np.array(r["validation_curve"]); it = r["best_iteration"]
        ax.plot(np.arange(1, len(cv) + 1), cv, ls, color=c, lw=1.6, label=lab); ax.scatter(it, cv[it - 1], color=c, edgecolor="black", zorder=3, s=35)
    ax.set_ylim(6.26, 6.6); ax.set_xlabel("Boosting round"); ax.set_ylabel("Validation mean violation (s)\n(axis cut at 6.6 s)")
    ax.set_title("Route features stop earlier and higher than no route"); ax.yaxis.grid(True, **grid); ax.legend(loc="upper right")
    note(ax, "↓ lower = better", "lower left")
    fig.savefig(f"{CH}/04_validation_curves.png", bbox_inches="tight"); plt.close(fig)

    # 05 historical benchmark
    B = pd.read_csv(f"{O}/tables/phase_2b_historical_benchmark.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    mods = [("phase_2a_historical_average", "Phase 2A historical average", "#c8c8c8", "..."), ("phase_2a_lightgbm_interval", "Phase 2A LightGBM", "#8c8c8c", "//"),
            ("phase_2b_lightgbm_interval", "Phase 2B LightGBM (frozen)", "#1f5fa6", None)]
    parts = [("test_in_period", "In-period 3–6 Dec"), ("test_post_gap", "Post-gap 16–17 Dec")]
    for i, (p, pl) in enumerate(parts):
        for j, (m, ml, c, h) in enumerate(mods):
            y = B[(B.partition == p) & (B.model == m)].mean_violation_s.iloc[0]
            ax.bar(i + (j - 1) * 0.26, y, 0.24, color=c, edgecolor="black", linewidth=0.5, hatch=h, label=ml if i == 0 else None, zorder=2)
            ax.text(i + (j - 1) * 0.26, y + 0.05, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([pl for _, pl in parts]); ax.set_ylabel("Mean violation (s)")
    ax.set_ylim(0, 8.5); ax.set_title("Historical benchmark (already examined, not unseen)")
    ax.yaxis.grid(True, **grid); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3); note(ax, "↓ lower = better", "upper left")
    fig.savefig(f"{CH}/05_historical_benchmark.png", bbox_inches="tight"); plt.close(fig)

    # 06 feature gain of the frozen model
    I = pd.read_csv(f"{O}/final/refit_A/feature_importance.csv").sort_values("gain_share")
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    ax.barh(I.feature, I.gain_share * 100, color="#1f5fa6", edgecolor="black", linewidth=0.3, zorder=2)
    for y, s in enumerate(I.gain_share):
        ax.text(s * 100 + 0.3, y, f"{s * 100:.1f}", va="center", fontsize=9)
    ax.set_xlabel("Share of total split gain (%)"); ax.set_title("Frozen Phase 2B model: feature gain")
    ax.xaxis.grid(True, **grid); ax.set_xlim(0, I.gain_share.max() * 100 * 1.15); ax.margins(y=0.01)
    fig.savefig(f"{CH}/06_feature_importance.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
