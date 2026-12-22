"""BusWise Phase 1.3B: GPS-observed stop visit events (arrival, departure, passage) with explicit time bounds.

Inputs (read only): Phase 1.3A segmentation files (one run = one vehicle, one live route ID, one trip ID, one day, no gap
> 600 s and no implied jump > 80 km/h), Phase 1.3A run classes (evidence/route_runs.parquet), reconstructed stop
sequences (GTFS stop IDs in timetable order, placed on the route's reference line), route metrics, the approved
Phase 1.2F stop inventory (working_lat/lon) and GTFS v32 shapes.

Stage `extract` (per route bucket) writes work/visits_bXX.parquet (one row per expected stop visit of a scanned run),
work/runs_bXX.parquet (pattern association per run) and work/items_bXX.parquet (stationary episodes and slow points).
Stage `assemble` (phase_1_3b_assemble.py) builds the deliverables.

Nothing here reads scheduled arrival times, trains a model or fills a missing time. Every time bound is a raw
observation timestamp of the same run.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "routes"))
sys.path.insert(0, os.path.join(HERE, "..", "stops"))
import phase_1_3a as P  # noqa: E402  (reference line, projection and shapes exactly as in Phase 1.3A)
from discover_stops import to_xy, heading, angdiff, log  # noqa: E402

CATEGORIES_EVENT = ["strong_arrival", "moderate_arrival", "departure_only", "passage_only"]
CATEGORIES_EXCEPTION = ["ambiguous_stop_or_traffic", "ambiguous_stop_association", "ambiguous_pattern",
                        "insufficient_gps_evidence", "no_observed_passage", "invalid_or_excluded"]


# ----------------------------------------------------------------------------- projection

def fill_heading(run, hd):
    """Movement heading for stationary points: previous moving point of the same run, else the next one."""
    s = pd.Series(hd)
    g = s.groupby(run)
    return g.ffill().fillna(g.bfill()).to_numpy()


def loop_mask(ref, C):
    """Reference points that lie within loop_overlap_radius_m of another part of the reference travelled in the
    same direction at least loop_min_separation_m further along (a same-direction revisit)."""
    amb = np.zeros(len(ref.xy), bool)
    pr = ref.tree.query_pairs(C["loop_overlap_radius_m"], output_type="ndarray")
    if len(pr):
        dm = np.abs(ref.cum[pr[:, 0]] - ref.cum[pr[:, 1]])
        same = angdiff(ref.bear[pr[:, 0]], ref.bear[pr[:, 1]]) < C["loop_heading_tolerance_deg"]
        sel = pr[(dm >= C["loop_min_separation_m"]) & same]
        amb[sel[:, 0]] = True
        amb[sel[:, 1]] = True
    return amb


def project_runs(ref, amb, run, ts, x, y, hd, cfg13a, C):
    """Heading-aware projection (Phase 1.3A `project`), then pass resolution in same-direction loop sections.
    Returns measure m (nan = unprojected), lateral distance, and a flag for points whose pass was resolved."""
    m, lat = P.project(ref, x, y, hd, cfg13a)
    resolved = np.zeros(len(m), bool)
    if not amb.any():
        return m, lat, resolved
    k = np.clip(np.searchsorted(ref.cum, m), 0, len(ref.cum) - 1)
    flag = np.isfinite(m) & amb[k]
    if not flag.any():
        return m, lat, resolved
    ok = np.isfinite(m) & ~flag
    idx = np.arange(len(m))
    fin0 = np.isfinite(m)
    lastfin = np.maximum.accumulate(np.where(fin0, idx, -1))            # last projected point at or before i
    nxt = np.where(ok, idx, len(m))
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]                        # next unflagged projected point at or after i
    back = cfg13a["stops"]["back_tolerance_m"]
    step = 2.5 * float(np.median(np.diff(ref.cum)))
    fi = np.flatnonzero(flag)
    cands = ref.tree.query_ball_point(np.column_stack([x[fi], y[fi]]), C["resolve_radius_m"], workers=2)
    for j, c in zip(fi, cands):                                          # time order: earlier points resolved first
        c = np.asarray(c, int)
        if np.isfinite(hd[j]):
            c = c[angdiff(ref.bear[c], hd[j]) <= cfg13a["projection"]["heading_tolerance_deg"]]
        if len(c) == 0:
            m[j] = np.nan
            continue
        c = c[np.argsort(ref.cum[c])]
        cut = np.flatnonzero(np.diff(ref.cum[c]) > step)
        passes = [p[np.argmin(np.hypot(ref.xy[p, 0] - x[j], ref.xy[p, 1] - y[j]))] for p in np.split(c, cut + 1)]
        pm = np.array([ref.cum[p] for p in passes])
        a = lastfin[j - 1] if j > 0 else -1
        a = a if a >= 0 and run[a] == run[j] and np.isfinite(m[a]) else -1
        b_ = nxt[j + 1] if j + 1 < len(m) else len(m)
        b_ = b_ if b_ < len(m) and run[b_] == run[j] else -1
        if len(passes) == 1:
            k = 0
        elif a >= 0:                         # progress: nearest pass at or ahead of the previous position
            fw = np.flatnonzero(pm >= m[a] - back)
            k = int(fw[np.argmin(pm[fw])]) if len(fw) else int(np.argmin(np.abs(pm - m[a])))
        elif b_ >= 0:                        # run starts here: furthest pass at or before the next unambiguous position
            bw = np.flatnonzero(pm <= m[b_] + back)
            k = int(bw[np.argmax(pm[bw])]) if len(bw) else int(np.argmin(np.abs(pm - m[b_])))
        else:
            m[j] = np.nan                    # nothing in the run to tell the passes apart
            continue
        m[j] = pm[k]
        lat[j] = float(np.hypot(ref.xy[passes[k], 0] - x[j], ref.xy[passes[k], 1] - y[j]))
        resolved[j] = len(passes) > 1
    return m, lat, resolved


# ----------------------------------------------------------------------------- pattern association

def associate(run_idx, n_runs, x, y, finite_m, pat_trees, C):
    """Share of each run's projected points within near_m of each pattern's own shape -> candidate patterns."""
    pids = sorted(pat_trees)
    share = np.zeros((n_runs, len(pids)))
    nproj = np.bincount(run_idx[finite_m], minlength=n_runs).astype(float)
    xy = np.column_stack([x[finite_m], y[finite_m]])
    ri = run_idx[finite_m]
    for j, p in enumerate(pids):
        near = pat_trees[p].query(xy, distance_upper_bound=C["near_m"], workers=2)[0] < np.inf
        share[:, j] = np.bincount(ri[near], minlength=n_runs) / np.maximum(nproj, 1)
    best = share.max(axis=1) if len(pids) else np.zeros(n_runs)
    cand = []
    for r in range(n_runs):
        if nproj[r] == 0 or best[r] < C["min_share"]:
            cand.append(())
        else:
            cand.append(tuple(pids[j] for j in np.flatnonzero(share[r] >= best[r] - C["tie_margin"])))
    return cand, best, nproj


def common_slots(slots_by_pid, cands, C):
    """For tied patterns: slots of the first (sorted) pattern that every other tied pattern also has (same stop ID,
    same visit occurrence, measure within common_stop_tolerance_m). Returns (representative pid, kept slots, others)."""
    rep = cands[0]
    s = slots_by_pid[rep]
    keep = np.ones(len(s), bool)
    for o in cands[1:]:
        so = slots_by_pid[o]
        key = so.groupby(["gtfs_stop_id", "visit_occurrence"]).measure_on_reference_m.agg(list).to_dict()
        keep &= np.array([any(abs(mm - v) <= C["common_stop_tolerance_m"] for v in key.get((sid, occ), []))
                          for sid, occ, mm in zip(s.gtfs_stop_id, s.visit_occurrence, s.measure_on_reference_m)], bool)
    return rep, keep


# ----------------------------------------------------------------------------- per-run evidence

def motion(run, ts, x, y, M):
    """Per point: step and interval from the previous point of the same run, stationary links, items."""
    n = len(ts)
    same_prev = np.r_[False, run[1:] == run[:-1]]
    dt = np.r_[np.nan, np.diff(ts).astype(float)]
    step = np.r_[np.nan, np.hypot(np.diff(x), np.diff(y))]
    dt[~same_prev] = np.nan
    step[~same_prev] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        v = step / dt * 3.6                               # km/h over the interval ending at this point
    link = same_prev & (step <= M["stationary_step_m"])   # stationary link from previous point
    cluster = np.cumsum(~link) - 1
    size = np.bincount(cluster)
    in_ep = size[cluster] >= 2
    same_next = np.r_[run[1:] == run[:-1], False]
    v_next = np.r_[v[1:], np.nan]
    dt_next = np.r_[dt[1:], np.nan]
    step_next = np.r_[step[1:], np.nan]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_v = (step + step_next) / (dt + dt_next) * 3.6
    slow = (~in_ep) & same_prev & same_next & (dt <= M["slow_max_interval_s"]) & (dt_next <= M["slow_max_interval_s"]) & \
           (mean_v <= M["slow_mean_speed_kmh"])
    return dict(dt=dt, step=step, v=v, v_next=v_next, cluster=cluster, in_ep=in_ep, slow=slow, n=n)


def build_items(run_idx, ts, x, y, m, lat, mo):
    """Evidence items: stationary episodes (>= 2 linked points) and single slow points. Measure = median of the
    item's projected measures; an item with no projected point is dropped (no position along the route)."""
    ep = mo["in_ep"]
    rows = []
    if ep.any():
        e = pd.DataFrame({"cl": mo["cluster"][ep], "i": np.flatnonzero(ep), "m": m[ep], "x": x[ep], "y": y[ep],
                          "lat": np.where(np.isfinite(m[ep]), lat[ep], np.nan)})
        g = e.groupby("cl")
        a = g.agg(i0=("i", "min"), i1=("i", "max"), n=("i", "size"), m=("m", "median"), x=("x", "mean"), y=("y", "mean"), lat=("lat", "min"))
        a["ip"] = e[np.isfinite(e.m)].groupby("cl").i.min().reindex(a.index)       # first projected point of the episode
        a["kind"] = "episode"
        rows.append(a.reset_index(drop=True))
    sl = np.flatnonzero(mo["slow"])
    if len(sl):
        rows.append(pd.DataFrame({"i0": sl, "i1": sl, "n": 1, "m": m[sl], "x": x[sl], "y": y[sl], "lat": lat[sl], "ip": sl, "kind": "slow_point"}))
    if not rows:
        return pd.DataFrame(columns=["i0", "i1", "n", "m", "x", "y", "lat", "ip", "kind", "run"])
    it = pd.concat(rows, ignore_index=True)
    it = it[np.isfinite(it.m)].reset_index(drop=True)
    it["ip"] = it.ip.astype(int)
    it["run"] = run_idx[it.i0.to_numpy()]
    return it


def scan_route(rid, pts, ref, amb, slots_by_pid, pat_trees, excluded_by_pid, cfg, cfg13a, stop_xy):
    """All scanned runs of one route. pts: points of eligible runs, sorted by run, ts."""
    C = cfg
    run = pts.run.to_numpy()
    ts = pts.ts.to_numpy().astype(np.int64)
    x, y = pts.x.to_numpy(), pts.y.to_numpy()
    hd = fill_heading(run, pts.hd.to_numpy().astype(float))
    m, lat, resolved = project_runs(ref, amb, run, ts, x, y, hd, cfg13a, C["projection"])
    runs_u, run_idx = np.unique(run, return_inverse=True)
    n_runs = len(runs_u)
    first = np.r_[0, np.flatnonzero(np.diff(run_idx)) + 1]
    last = np.r_[first[1:] - 1, len(run) - 1]
    fin = np.isfinite(m)
    cand, best, nproj = associate(run_idx, n_runs, x, y, fin, pat_trees, C["pattern_association"])
    mo = motion(run, ts, x, y, C["motion"])
    items = build_items(run_idx, ts, x, y, m, lat, mo)
    # per-run measure extent and monotone progress (cummax of projected measures, time order)
    mm = np.where(fin, m, -np.inf)
    cm = pd.Series(mm).groupby(run_idx).cummax().to_numpy()
    m_lo = pd.Series(np.where(fin, m, np.inf)).groupby(run_idx).min().reindex(range(n_runs)).to_numpy()
    m_hi = pd.Series(mm).groupby(run_idx).max().reindex(range(n_runs)).to_numpy()
    # free-flow intervals (interval ending at point i), prefix counts per point index
    ff = (mo["v"] >= C["motion"]["freeflow_speed_kmh"]) & np.isfinite(mo["v"])
    ffc = np.r_[0, np.cumsum(ff)]
    unproj = np.r_[0, np.cumsum(~fin)]
    run_rows = pd.DataFrame({"run": runs_u, "route_id": rid, "n_points": np.bincount(run_idx), "n_projected": nproj.astype(int),
                             "best_pattern_share": np.round(best, 4),
                             "pattern_association": ["no_pattern_match" if not c else ("unique" if len(c) == 1 else "tied") for c in cand],
                             "pattern_candidates": [";".join(c) for c in cand], "m_lo": m_lo, "m_hi": m_hi,
                             "loop_points_resolved": np.bincount(run_idx[resolved], minlength=n_runs)})
    visits = []
    big = 1e9
    keyc = run_idx * big + np.where(np.isfinite(cm), np.maximum(cm, -1e8), -1e8)   # monotone within run
    item_used = np.zeros(len(items), int)
    Z, T, Pz = C["stop_zone"], C["timing"], C["passage"]
    by_cand = pd.Series(range(n_runs)).groupby([";".join(c) for c in cand]).agg(list)
    for ckey, rlist in by_cand.items():
        if ckey == "":
            continue
        cands = ckey.split(";")
        rep, keep = common_slots(slots_by_pid, cands, C["pattern_association"])
        s_all = slots_by_pid[rep]
        rl = np.array(rlist)
        ex = excluded_by_pid.get(rep)
        for part, s in [("ok", s_all[keep]), ("ambig_pattern", s_all[~keep])]:
            if not len(s):
                continue
            ms = s.measure_on_reference_m.to_numpy()
            R = np.repeat(rl, len(s))
            Si = np.tile(np.arange(len(s)), len(rl))
            MS = ms[Si]
            tol = C["extent_tolerance_m"]
            exp = (MS >= m_lo[R] - tol) & (MS <= m_hi[R] + tol)
            R, Si, MS = R[exp], Si[exp], MS[exp]
            if not len(R):
                continue
            v = pd.DataFrame({"ri": R, "si": Si, "ms": MS})
            v["category"] = "ambiguous_pattern" if part == "ambig_pattern" else ""
            v["reason"] = "stop not common to all tied patterns" if part == "ambig_pattern" else ""
            v["pattern_id"] = rep
            v["pattern_candidates"] = ckey
            sx = np.array([stop_xy[k][0] for k in s.gtfs_stop_id])[Si]
            sy = np.array([stop_xy[k][1] for k in s.gtfs_stop_id])[Si]
            v["sx"], v["sy"] = sx, sy
            for col in ["scheduled_order", "stop_sequence", "gtfs_stop_id", "visit_occurrence", "is_terminal"]:
                v[col] = s[col].to_numpy()[Si]
            visits.append(v)
        if ex is not None and len(ex):
            ms = ex.measure_on_reference_m.to_numpy()
            R = np.repeat(rl, len(ex))
            Si = np.tile(np.arange(len(ex)), len(rl))
            MS = ms[Si]
            exp = (MS >= m_lo[R] - C["extent_tolerance_m"]) & (MS <= m_hi[R] + C["extent_tolerance_m"])
            if exp.any():
                v = pd.DataFrame({"ri": R[exp], "si": Si[exp], "ms": MS[exp]})
                v["category"] = "invalid_or_excluded"
                v["reason"] = "stop not placed in order on the reference line (Phase 1.3A " + ex.route_order_status.to_numpy()[Si[exp]] + ")"
                v["pattern_id"] = rep
                v["pattern_candidates"] = ckey
                v["sx"] = [stop_xy[k][0] for k in ex.gtfs_stop_id.to_numpy()[Si[exp]]]
                v["sy"] = [stop_xy[k][1] for k in ex.gtfs_stop_id.to_numpy()[Si[exp]]]
                for col in ["scheduled_order", "stop_sequence", "gtfs_stop_id", "visit_occurrence", "is_terminal"]:
                    v[col] = ex[col].to_numpy()[Si[exp]]
                visits.append(v)
    if not visits:
        return run_rows, pd.DataFrame(), items.assign(route_id=rid, assigned="none")
    V = pd.concat(visits, ignore_index=True)
    V["run"] = runs_u[V.ri.to_numpy()]
    # --- assign evidence items to the nearest scanned slot of their run (one item -> at most one stop)
    scan = V[V.category == ""].copy()
    scan["vi"] = scan.index
    V["item"] = -1
    V["n_other_items"] = 0
    items["assigned"] = "away_from_stops"
    if len(items) and len(scan):
        scan = scan.sort_values(["ri", "ms"])
        key_s = scan.ri.to_numpy() * big + scan.ms.to_numpy()
        key_i = items.run.to_numpy() * big + items.m.to_numpy()
        pos = np.searchsorted(key_s, key_i)
        cand_pos = np.stack([pos - 2, pos - 1, pos, pos + 1], axis=1)
        valid = (cand_pos >= 0) & (cand_pos < len(scan))
        cp = np.where(valid, cand_pos, 0)
        sri = scan.ri.to_numpy()[cp]
        valid &= sri == items.run.to_numpy()[:, None]
        # progress rule: an item lying behind where the run has already been (cummax of projected measures before the
        # item, minus Phase 1.3A's back_tolerance_m) is a later revisit of that place, never evidence for the earlier stop
        i0_ = items.i0.to_numpy()
        prev_prog = np.where(i0_ > first[items.run.to_numpy()], cm[np.maximum(i0_ - 1, 0)], -np.inf)
        behind = items.m.to_numpy() < prev_prog - cfg13a["stops"]["back_tolerance_m"]
        valid &= ~behind[:, None]
        dm = np.where(valid, np.abs(scan.ms.to_numpy()[cp] - items.m.to_numpy()[:, None]), np.inf)
        dd = np.hypot(scan.sx.to_numpy()[cp] - items.x.to_numpy()[:, None], scan.sy.to_numpy()[cp] - items.y.to_numpy()[:, None])
        dd = np.where(valid, dd, np.inf)
        order = np.argsort(dm, axis=1)
        o1, o2 = order[:, 0], order[:, 1]
        ar = np.arange(len(items))
        dm1, dm2 = dm[ar, o1], dm[ar, o2]
        dd1, dd2 = dd[ar, o1], dd[ar, o2]
        vi1, vi2 = scan.vi.to_numpy()[cp[ar, o1]], scan.vi.to_numpy()[cp[ar, o2]]
        inner1 = (dm1 <= Z["inner_along_m"]) & (dd1 <= Z["inner_dist_m"])
        inner2 = (dm2 <= Z["inner_along_m"]) & (dd2 <= Z["inner_dist_m"])
        outer1 = (dm1 <= Z["outer_along_m"]) & (dd1 <= Z["outer_dist_m"])
        with np.errstate(invalid="ignore"):
            amb = inner1 & inner2 & ((dm2 - dm1) < Z["association_margin_m"])
        assigned = np.where(behind, "behind_run_progress", np.where(amb, "ambiguous_association", np.where(inner1, "inner", np.where(outer1, "outer", "away_from_stops"))))
        items["assigned"] = assigned
        items["vi"] = np.where(np.isin(assigned, ["inner", "outer", "ambiguous_association"]), vi1, -1)
        items["vi2"] = np.where(amb, vi2, -1)
        items["dm"] = np.where(np.isfinite(dm1), dm1, np.nan)
        items["dd"] = np.where(np.isfinite(dd1), dd1, np.nan)
        # one best item per slot: inner episode > inner slow point > ambiguous association > outer; then smallest dm
        pri = {"inner": 0, "ambiguous_association": 2, "outer": 3}
        cand_rows = []
        for col in ["vi", "vi2"]:
            sel = items[col] >= 0
            t = pd.DataFrame({"vi": items.loc[sel, col].to_numpy(), "item": np.flatnonzero(sel.to_numpy()),
                              "p": [pri[a] + (1 if (a == "inner" and k == "slow_point") else 0) for a, k in zip(items.assigned[sel], items.kind[sel])],
                              "dm": items.dm[sel].to_numpy()})
            cand_rows.append(t)
        ca = pd.concat(cand_rows).sort_values(["vi", "p", "dm", "item"])
        cnt = ca.groupby("vi").size()
        top = ca.drop_duplicates("vi")
        V.loc[top.vi.to_numpy(), "item"] = top.item.to_numpy()
        V.loc[cnt.index, "n_other_items"] = cnt.to_numpy() - 1
        item_used[top.item.to_numpy()] = 1
    # --- classify
    out = classify(V, items, run_idx, first, last, ts, x, y, m, lat, hd, mo, cm, keyc, ffc, unproj, ref, C, runs_u)
    items["route_id"] = rid
    items["selected_for_a_stop"] = item_used.astype(bool)
    return run_rows, out, items


def classify(V, items, run_idx, first, last, ts, x, y, m, lat, hd, mo, cm, keyc, ffc, unproj, ref, C, runs_u):
    Z, T, Pz, M = C["stop_zone"], C["timing"], C["passage"], C["motion"]
    n = len(V)
    big = 1e9
    ri = V.ri.to_numpy()
    ms = V.ms.to_numpy()
    f0, l0 = first[ri], last[ri]
    # evidence window: first observation reaching ms - W and last observation before passing ms + W (monotone progress)
    Wm = M["context_window_m"]
    w0 = np.searchsorted(keyc, ri * big + (ms - Wm), side="left")
    w1 = np.searchsorted(keyc, ri * big + (ms + Wm), side="right") - 1
    w0 = np.clip(w0, f0, l0)
    w1 = np.clip(w1, f0, l0)
    w1 = np.maximum(w1, w0)
    freeflow = (ffc[w1 + 1] - ffc[w0 + 1]) > 0          # intervals ending at w0+1 .. w1 (both ends inside window)
    out = {k: np.full(n, np.nan) for k in ["arrival_lower_ts", "arrival_upper_ts", "departure_lower_ts", "departure_upper_ts",
                                            "passage_lower_ts", "passage_upper_ts", "evidence_first_ts", "evidence_last_ts",
                                            "along_offset_m", "min_dist_to_stop_m", "lateral_offset_m", "heading_diff_deg", "heading_diff_at_stop_deg",
                                            "speed_in_kmh", "speed_out_kmh", "gap_before_s", "gap_after_s", "dwell_min_s", "dwell_max_s"]}
    nsup = np.zeros(n, int)
    cat = V.category.to_numpy().astype(object)
    reason = V.reason.to_numpy().astype(object)
    arr_c = np.full(n, "", object)
    dep_c = np.full(n, "", object)
    dep_obs = np.zeros(n, bool)
    term = V.is_terminal.to_numpy().astype(bool)
    out["evidence_first_ts"] = ts[w0].astype(float)
    out["evidence_last_ts"] = ts[w1].astype(float)
    k_ref = np.clip(np.searchsorted(ref.cum, ms), 0, len(ref.cum) - 1)
    bear = ref.bear[k_ref]
    it = V.item.to_numpy()
    has = (it >= 0) & (cat == "")
    if has.any():
        I = items.iloc[it[has]]
        i0, i1 = I.i0.to_numpy(), I.i1.to_numpy()
        rows = np.flatnonzero(has)
        a_cens = i0 == f0[rows]
        d_cens = i1 == l0[rows]
        t0, t1 = ts[i0], ts[i1]
        prev_t = np.where(a_cens, np.nan, ts[np.maximum(i0 - 1, 0)])
        next_t = np.where(d_cens, np.nan, ts[np.minimum(i1 + 1, len(ts) - 1)])
        out["arrival_lower_ts"][rows] = prev_t
        out["arrival_upper_ts"][rows] = t0
        out["departure_lower_ts"][rows] = t1
        out["departure_upper_ts"][rows] = next_t
        out["gap_before_s"][rows] = t0 - prev_t
        out["gap_after_s"][rows] = next_t - t1
        out["dwell_min_s"][rows] = t1 - t0
        out["dwell_max_s"][rows] = next_t - prev_t
        out["along_offset_m"][rows] = I.m.to_numpy() - ms[rows]
        out["min_dist_to_stop_m"][rows] = I.dd.to_numpy()
        out["speed_in_kmh"][rows] = np.where(a_cens, np.nan, mo["v"][i0])
        out["speed_out_kmh"][rows] = np.where(d_cens, np.nan, mo["v_next"][i1])
        out["lateral_offset_m"][rows] = I.lat.to_numpy()
        ip = I.ip.to_numpy()
        k_obs = np.clip(np.searchsorted(ref.cum, m[ip]), 0, len(ref.cum) - 1)
        out["heading_diff_deg"][rows] = angdiff(hd[ip], ref.bear[k_obs])            # where the observation lies on the route
        out["heading_diff_at_stop_deg"][rows] = angdiff(hd[ip], bear[rows])         # against the route direction at the stop
        nsup[rows] = I.n.to_numpy()
        out["evidence_first_ts"][rows] = np.fmin(out["evidence_first_ts"][rows], np.where(a_cens, t0, prev_t))
        out["evidence_last_ts"][rows] = np.fmax(out["evidence_last_ts"][rows], np.where(d_cens, t1, next_t))
        arr_c[rows] = np.where(a_cens, "left_censored_run_start", "")
        dep_c[rows] = np.where(d_cens, "right_censored_run_end", "")
        assigned = I.assigned.to_numpy()
        kind = I.kind.to_numpy()
        ff = freeflow[rows]
        tm = term[rows]
        dwell = t1 - t0
        agap = t0 - prev_t
        dgap = next_t - t1
        c = np.full(len(rows), "", object)
        r = np.full(len(rows), "", object)
        c[assigned == "ambiguous_association"] = "ambiguous_stop_association"
        r[assigned == "ambiguous_association"] = "stopping evidence between two pattern stops less than association_margin_m apart in distance"
        c[assigned == "outer"] = "ambiguous_stop_or_traffic"
        r[assigned == "outer"] = "stopped near, not at, the stop (outer zone)"
        inner = assigned == "inner"
        q = inner & ~ff & ~tm
        c[q] = "ambiguous_stop_or_traffic"
        r[q] = "no free-flow movement within the evidence window (queue or congestion)"
        q = inner & (c == "") & (kind == "episode") & (dwell > T["max_intermediate_dwell_s"]) & ~tm
        c[q] = "ambiguous_stop_or_traffic"
        r[q] = "dwell longer than max_intermediate_dwell_s at a non-terminal stop"
        q = inner & (c == "") & a_cens
        c[q] = np.where(d_cens[q], "insufficient_gps_evidence", "departure_only")
        r[q] = np.where(d_cens[q], "run starts and ends inside the stationary episode", "arrival not observable: run starts at the stop")
        q = inner & (c == "") & (kind == "episode") & (agap <= T["max_bound_interval_s"])
        c[q] = "strong_arrival"
        r[q] = "stationary episode at the stop, arrival bounded within max_bound_interval_s"
        q = inner & (c == "") & (kind == "episode")
        c[q] = "moderate_arrival"
        r[q] = "stationary episode at the stop, arrival interval wider than max_bound_interval_s"
        q = inner & (c == "") & (kind == "slow_point")
        c[q] = "moderate_arrival"
        r[q] = "one slow observation at the stop (deceleration evidence)"
        cat[rows] = c
        reason[rows] = r
        dep_obs[rows] = np.isin(c, ["strong_arrival", "moderate_arrival", "departure_only"]) & ~d_cens & (dgap <= T["max_bound_interval_s"])
    # --- passage for scanned visits without an item
    pas = cat == ""
    if pas.any():
        rows = np.flatnonzero(pas)
        rr = ri[rows]
        j = np.searchsorted(keyc, rr * big + ms[rows], side="left")
        jj = np.clip(j, 0, len(keyc) - 1)
        inrun = (j < len(keyc)) & (run_idx[jj] == rr)
        # first projected point of the crossing: cummax reaches ms at jj; previous projected point = last finite before jj
        has_prev = inrun & (jj > first[rr])
        fin = np.isfinite(m)
        lastfin = np.where(fin, np.arange(len(m)), -1)
        lastfin = np.maximum.accumulate(lastfin)
        ip = np.where(has_prev, lastfin[np.maximum(jj - 1, 0)], -1)
        has_prev &= (ip >= first[rr])
        ipc = np.maximum(ip, 0)
        gap = ts[jj] - ts[ipc]
        dist_j = np.hypot(x[jj] - V.sx.to_numpy()[rows], y[jj] - V.sy.to_numpy()[rows])
        dist_i = np.hypot(x[ipc] - V.sx.to_numpy()[rows], y[ipc] - V.sy.to_numpy()[rows])
        al_j = np.abs(m[jj] - ms[rows])
        al_i = np.abs(m[ipc] - ms[rows])
        near = ((al_j <= Pz["near_along_m"]) & (dist_j <= Pz["near_dist_m"])) | ((al_i <= Pz["near_along_m"]) & (dist_i <= Pz["near_dist_m"]))
        offpath = (unproj[jj] - unproj[ipc + 1]) > 0
        c = np.full(len(rows), "", object)
        r = np.full(len(rows), "", object)
        q = ~inrun
        c[q] = "insufficient_gps_evidence"
        r[q] = "run ends before reaching the stop (within extent tolerance)"
        q = inrun & ~has_prev
        c[q] = "insufficient_gps_evidence"
        r[q] = "run starts at or beyond the stop; crossing not bracketed"
        q = inrun & has_prev & offpath
        c[q] = "no_observed_passage"
        r[q] = "bus observed off the reference line between the bracketing observations"
        q = inrun & has_prev & ~offpath & (gap > Pz["max_bracket_gap_s"])
        c[q] = "insufficient_gps_evidence"
        r[q] = "crossing bracketed by observations more than max_bracket_gap_s apart"
        q = inrun & has_prev & ~offpath & (gap <= Pz["max_bracket_gap_s"]) & ~near
        c[q] = "insufficient_gps_evidence"
        r[q] = "no observation near the stop (crossing inferred only between distant observations)"
        q = inrun & has_prev & ~offpath & (gap <= Pz["max_bracket_gap_s"]) & near
        c[q] = "passage_only"
        r[q] = "observed passing the stop without stopping evidence"
        cat[rows] = c
        reason[rows] = r
        ok = inrun & has_prev
        out["passage_lower_ts"][rows] = np.where(ok, ts[ipc], np.nan)
        out["passage_upper_ts"][rows] = np.where(ok, ts[jj], np.nan)
        out["gap_before_s"][rows] = np.where(ok, gap, np.nan)
        out["min_dist_to_stop_m"][rows] = np.where(ok, np.fmin(dist_i, dist_j), np.where(inrun, dist_j, np.nan))
        out["along_offset_m"][rows] = np.where(ok, np.where(al_i < al_j, m[ipc], m[jj]) - ms[rows], np.nan)
        out["lateral_offset_m"][rows] = np.where(inrun, lat[jj], np.nan)
        k_obs = np.clip(np.searchsorted(ref.cum, m[jj]), 0, len(ref.cum) - 1)
        out["heading_diff_deg"][rows] = np.where(inrun, angdiff(hd[jj], ref.bear[k_obs]), np.nan)
        out["heading_diff_at_stop_deg"][rows] = np.where(inrun, angdiff(hd[jj], bear[rows]), np.nan)
        out["speed_in_kmh"][rows] = np.where(ok, mo["v"][jj], np.nan)
        nsup[rows] = np.where(ok, np.where(near, 2, 0), 0)
    W_ = V.copy()
    itm = V.item.to_numpy()
    sel = itm >= 0
    W_["evidence_item_kind"] = ""
    W_["evidence_item_zone"] = ""
    W_.loc[sel, "evidence_item_kind"] = items.kind.to_numpy()[itm[sel]]
    W_.loc[sel, "evidence_item_zone"] = items.assigned.to_numpy()[itm[sel]]
    for k, a in out.items():
        W_[k] = a
    W_["evidence_category"] = cat
    W_["category_reason"] = reason
    W_["n_supporting_obs"] = nsup
    W_["arrival_censored"] = arr_c
    W_["departure_censored"] = dep_c
    W_["departure_observed"] = dep_obs
    W_["freeflow_context"] = freeflow
    W_["stop_measure_m"] = ms
    W_["run"] = runs_u[ri]
    # representative timestamp (convention: midpoint of the bounds of the named event)
    arr_ok = np.isin(cat, ["strong_arrival", "moderate_arrival"]) & np.isfinite(W_.arrival_lower_ts) & np.isfinite(W_.arrival_upper_ts)
    dep_ok = (cat == "departure_only") & np.isfinite(W_.departure_lower_ts) & np.isfinite(W_.departure_upper_ts)
    pas_ok = (cat == "passage_only")
    W_["event_ts_kind"] = np.where(arr_ok, "arrival_interval_midpoint", np.where(dep_ok, "departure_interval_midpoint", np.where(pas_ok, "passage_interval_midpoint", "")))
    W_["event_ts_repr"] = np.where(arr_ok, (W_.arrival_lower_ts + W_.arrival_upper_ts) / 2,
                                   np.where(dep_ok, (W_.departure_lower_ts + W_.departure_upper_ts) / 2,
                                            np.where(pas_ok, (W_.passage_lower_ts + W_.passage_upper_ts) / 2, np.nan)))
    return W_.drop(columns=["ri", "si", "ms", "sx", "sy", "category", "reason"]).rename(columns={})


# ----------------------------------------------------------------------------- stage driver

def load_inputs(a, cfg):
    S = pd.read_csv(os.path.join(a.p13a, "reconstructed_stop_sequences.csv"), dtype={"route_id": str, "gtfs_stop_id": str, "shape_id": str},
                    float_precision="round_trip")
    M = pd.read_csv(os.path.join(a.p13a, "route_reconstruction_metrics.csv"), dtype={"route_id": str})
    inv = pd.read_csv(a.inventory, dtype={"gtfs_stop_id": str}, float_precision="round_trip")
    return S, M, inv


def stage_extract(a, cfg, buckets):
    cfg13a = json.load(open(os.path.join(HERE, "..", "routes", "phase_1_3a_config.json")))
    S, Mx, inv = load_inputs(a, cfg)
    I = inv.set_index("gtfs_stop_id")
    # working coordinates must be the approved inventory's (never a deferred proposal)
    chk = S.set_index("gtfs_stop_id")[["working_lat", "working_lon"]]
    assert (chk.working_lat.to_numpy() == I.loc[chk.index, "working_lat"].to_numpy()).all()
    sxa, sya = to_xy(I.working_lat.to_numpy(), I.working_lon.to_numpy())
    stop_xy = {k: (u, w) for k, u, w in zip(I.index, sxa, sya)}
    routes, trips, pats, shapes = P.load_static(a.gtfs_dir, inv)
    route_shapes = trips.groupby("route_id").shape_id.agg(lambda s: sorted(set(s))).to_dict()
    RR = pd.read_parquet(os.path.join(a.p13a, "evidence", "route_runs.parquet"), columns=["run", "route_id", "run_class"])
    nb = cfg["buckets"]
    rb = {r: P.bucket_of(r, nb) for r in RR.route_id.unique()}
    RR["bucket"] = RR.route_id.map(rb)
    os.makedirs(os.path.join(a.work, "extract"), exist_ok=True)
    for b in buckets:
        done = os.path.join(a.work, "extract", f"visits_b{b:02d}.parquet")
        if os.path.exists(done):
            continue
        t0 = time.time()
        files = sorted(glob.glob(os.path.join(a.p13a_work, "segments", f"b{b:02d}_*.parquet")))
        pts = pd.concat([pd.read_parquet(f, columns=["route_id", "trip_id", "vehicle_id", "run", "ts", "x", "y", "hd", "day"]) for f in files], ignore_index=True)
        rr = RR[RR.bucket == b]
        elig = set(rr.run[rr.run_class.isin(cfg["inputs"]["run_classes"])])
        pts = pts[pts.run.isin(elig) & pts.route_id.isin(route_shapes)].sort_values(["run", "ts"], kind="stable").reset_index(drop=True)
        gidx = pts.groupby("route_id").indices
        all_runs, all_vis, all_items = [], [], []
        for rid in sorted(gidx, key=lambda s: (len(s), s)):
            g = pts.iloc[gidx[rid]]
            shp = max(route_shapes[rid], key=lambda k: np.hypot(*np.diff(shapes[k], axis=0).T).sum())
            ref = P.Ref(shapes[shp], cfg13a["projection"]["densify_m"], f"gtfs_shape:{shp}")
            refL = float(Mx.loc[Mx.route_id == rid, "reference_length_m"].iloc[0])
            assert abs(round(ref.L, 1) - refL) < 0.05, (rid, ref.L, refL)       # same reference line as Phase 1.3A
            amb = loop_mask(ref, cfg["projection"])
            Sr = S[S.route_id == rid]
            slots = {p: q[q.route_order_status == "in_order"].sort_values("scheduled_order").reset_index(drop=True) for p, q in Sr.groupby("pattern_id")}
            excl = {p: q[q.route_order_status != "in_order"].reset_index(drop=True) for p, q in Sr.groupby("pattern_id")}
            pshape = Sr.groupby("pattern_id").shape_id.first().to_dict()
            trees = {p: P.cKDTree(P.densify(shapes[s], 5)) for p, s in pshape.items()}
            rrows, vis, items = scan_route(rid, g, ref, amb, slots, trees, excl, cfg, cfg13a, stop_xy)
            ids = g.drop_duplicates("run").set_index("run")[["vehicle_id", "trip_id", "day"]]
            if len(vis):
                vis = vis.join(ids, on="run")
                vis["route_id"] = rid
                all_vis.append(vis)
            all_runs.append(rrows.join(ids, on="run"))
            if len(items):
                items["run"] = rrows.run.to_numpy()[items.run.to_numpy()]
                all_items.append(items)
        R_ = pd.concat(all_runs, ignore_index=True) if all_runs else pd.DataFrame()
        V_ = pd.concat(all_vis, ignore_index=True) if all_vis else pd.DataFrame()
        I_ = pd.concat(all_items, ignore_index=True) if all_items else pd.DataFrame()
        R_.to_parquet(os.path.join(a.work, "extract", f"runs_b{b:02d}.parquet"), index=False)
        I_.to_parquet(os.path.join(a.work, "extract", f"items_b{b:02d}.parquet"), index=False)
        V_.to_parquet(done, index=False)
        log(f"bucket {b}: {len(R_):,} runs, {len(V_):,} expected visits, {len(pts):,} points ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p13a", required=True, help="Phase 1.3A output folder")
    ap.add_argument("--p13a-work", required=True, help="Phase 1.3A work folder (segments)")
    ap.add_argument("--gtfs-dir", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--buckets", default=None, help="comma-separated bucket numbers (default all)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "phase_1_3b_config.json")))
    b = [int(v) for v in a.buckets.split(",")] if a.buckets else range(cfg["buckets"])
    stage_extract(a, cfg, b)


if __name__ == "__main__":
    main()
