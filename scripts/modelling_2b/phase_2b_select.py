"""Phase 2B selection: applies the rule declared in phase_2b_config.json (validation only) and writes the comparison tables.
Reads only result.json / validation_breakdowns.csv / feature_importance.csv of validation experiments."""
import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SIMPLICITY = {"none": 0, "grouped_regularised": 1, "categorical_train_dict": 2, "phase_2a_reference": 3}
TIE = 0.02
COV_GUARD = 0.005


def load(out, name):
    p = os.path.join(out, name, "result.json")
    return json.load(open(p)) if os.path.exists(p) else None


def eligible(cands, ref):
    return [c for c in cands if c["val_coverage"] >= ref["val_coverage"] - COV_GUARD]


def pick(cands, key):
    """Lowest mean violation; candidates within TIE of it are tied and the simplest (by key) wins."""
    best = min(c["val_mean_violation_s"] for c in cands)
    tied = [c for c in cands if c["val_mean_violation_s"] <= best + TIE]
    return sorted(tied, key=key)[0], best, tied


def choose_route(out, cfg):
    ref = load(out, "E1")
    cands = [r for r in (load(out, n) for n in ("E2_none", "E2_cat", "E2_grp")) if r]
    if ref is None or len(cands) < 3:
        raise SystemExit("E1 and all E2 runs are needed before route selection")
    el = eligible(cands, ref)
    sel, best, tied = pick(el, lambda c: SIMPLICITY[c["route"]])
    return {"selected": sel["route"], "best_mean_violation_s": best, "tied": [c["route"] for c in tied], "eligible": [c["route"] for c in el],
            "reference_coverage_E1": ref["val_coverage"]}


def choose_fraction(out, route_choice):
    cands = [r for r in (load(out, n) for n in ("E3_075", "E3_100")) if r]
    base = next(r for r in (load(out, n) for n in ("E2_none", "E2_cat", "E2_grp")) if r and r["route"] == route_choice["selected"])
    ref = load(out, "E1")
    el = eligible([base] + cands, ref)
    sel, best, tied = pick(el, lambda c: c["fraction"])
    return {"selected_fraction": sel["fraction"], "selected_experiment": sel["experiment"], "tied": [c["experiment"] for c in tied]}


def route_stability(out, cfg):
    rows = []
    for o in cfg["rolling_origin"]["origins"]:
        for v in cfg["rolling_origin"]["variants"]:
            name = {"none": "E2_none", "categorical_train_dict": "E2_cat", "grouped_regularised": "E2_grp"}[v] if o["id"] == "MAIN" else f"{o['id']}_{v}"
            r = load(out, name)
            if r:
                rows.append({"origin": o["id"], "route": v, "experiment": name, "fit_dates": "..".join(r["fit_dates"]),
                             "validate_dates": "..".join(r["validate_dates"]), "fit_rows": r["fit_rows"], "validation_rows": r["validation_rows"],
                             "best_iteration": r["best_iteration"], "val_mean_violation_s": r["val_mean_violation_s"], "val_coverage": r["val_coverage"],
                             "route_gain_share": r["route_gain_share"]})
    D = pd.DataFrame(rows)
    if len(D):
        D["delta_vs_best_in_origin_s"] = D.val_mean_violation_s - D.groupby("origin").val_mean_violation_s.transform("min")
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "phase_2b_config.json")))
    os.makedirs(a.tables, exist_ok=True)
    names = [e["id"] for e in cfg["experiments"]]
    R = [load(a.out, n) for n in names]
    keep = ["experiment", "route", "exclude_nonpositive", "fraction", "fit_dates", "validate_dates", "fit_rows", "nonpositive_rows_in_fit_dates_sample",
            "validation_rows", "best_iteration", "rounds_run", "val_mean_violation_s", "val_coverage", "val_median_violation_s",
            "val_mean_violation_outside_s", "val_mae_vs_midpoint_s", "val_mean_violation_positive_upper_s", "val_coverage_positive_upper",
            "route_gain_share", "peak_rss_gb", "seconds", "model_sha256", "prediction_sha256"]
    T = pd.DataFrame([{k: (("..".join(r[k]) if isinstance(r[k], list) else r[k])) for k in keep} for r in R if r])
    T["factor"] = [next(e["factor"] for e in cfg["experiments"] if e["id"] == x) for x in T.experiment]
    T.to_csv(os.path.join(a.tables, "phase_2b_model_comparison.csv"), index=False)
    rc = choose_route(a.out, cfg)
    fc = choose_fraction(a.out, rc) if all(load(a.out, n) for n in ("E3_075", "E3_100")) else None
    S = route_stability(a.out, cfg)
    # route analysis: main-split variants + seen/unseen breakdown + rolling-origin stability
    RA = []
    for n in ("E1", "E2_none", "E2_cat", "E2_grp"):
        r = load(a.out, n)
        if not r:
            continue
        B = pd.read_csv(os.path.join(a.out, n, "validation_breakdowns.csv"))
        seen = B[B.stratum == "route_seen_in_fit"].set_index("value")
        rd = r.get("route_dictionary") or {}
        RA.append({"experiment": n, "route": r["route"], "origin": "MAIN", "val_mean_violation_s": r["val_mean_violation_s"], "val_coverage": r["val_coverage"],
                   "best_iteration": r["best_iteration"], "route_gain_share": r["route_gain_share"], "routes_in_fit": rd.get("n_routes"),
                   "routes_with_own_code": rd.get("n_own_code", rd.get("n_routes")), "rare_threshold_rows": rd.get("rare_threshold_rows"),
                   "unseen_val_rows": int(seen.loc["unseen", "n"]) if "unseen" in seen.index else 0,
                   "unseen_val_mean_violation_s": float(seen.loc["unseen", "mean_violation_s"]) if "unseen" in seen.index else None,
                   "seen_val_mean_violation_s": float(seen.loc["seen", "mean_violation_s"]) if "seen" in seen.index else None})
    for _, s in S[S.origin != "MAIN"].iterrows() if len(S) else []:
        RA.append({"experiment": s.experiment, "route": s.route, "origin": s.origin, "val_mean_violation_s": s.val_mean_violation_s,
                   "val_coverage": s.val_coverage, "best_iteration": s.best_iteration, "route_gain_share": s.route_gain_share})
    pd.DataFrame(RA).to_csv(os.path.join(a.tables, "phase_2b_route_feature_analysis.csv"), index=False)
    S.to_csv(os.path.join(a.tables, "phase_2b_rolling_origin.csv"), index=False)
    # training-data utilisation
    TD = T[T.experiment.isin(["E2_none", "E2_cat", "E2_grp", "E3_075", "E3_100"])]
    TD = TD[TD.route == rc["selected"]][["experiment", "route", "fraction", "fit_rows", "best_iteration", "val_mean_violation_s", "val_coverage", "peak_rss_gb", "seconds"]]
    TD.to_csv(os.path.join(a.tables, "phase_2b_training_data_analysis.csv"), index=False)
    # validation breakdowns, long form
    V = []
    for n in names:
        p = os.path.join(a.out, n, "validation_breakdowns.csv")
        if os.path.exists(p):
            V.append(pd.read_csv(p).assign(experiment=n))
    pd.concat(V).to_csv(os.path.join(a.tables, "phase_2b_validation_results.csv"), index=False)
    stable = None
    if len(S) and S.origin.nunique() == 3:
        stable = {o: S[(S.origin == o) & (S.route == rc["selected"])].delta_vs_best_in_origin_s.iloc[0] for o in S.origin.unique()}
    sel = {"route_choice": rc, "fraction_choice": fc, "route_delta_vs_best_by_origin_s": stable,
           "route_stable": None if stable is None else bool(all(v <= TIE for v in stable.values())), "rule": cfg["selection_rule"]}
    json.dump(sel, open(os.path.join(a.tables, "phase_2b_selection.json"), "w"), indent=1, default=float)
    print(json.dumps(sel, indent=1, default=float))


if __name__ == "__main__":
    main()
