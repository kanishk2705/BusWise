"""Phase 2D mutation tests for the scoring script.

Each mutation edits a copy of phase_2d_scoring_script.py so that it breaks one safeguard or one piece of protocol
v1.0. The Phase 2D test suite (synthetic fixtures, mock booster) is then run against that copy, and it must fail.
The unmutated copy must pass.

Nothing here loads the real model or reads the real holdout data.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "scripts", "holdout_2c", "evaluation", "phase_2d_scoring_script.py")

MUTATIONS = [
    # inputs and protocol
    ("input hash check skipped", "        if h != spec[2]:\n", "        if False:\n"),
    ("protocol version check skipped", "    if marker not in text:\n", "    if False:\n"),
    ("frozen manifest check skipped", "        if sha(p) != h:\n            fail(f\"frozen file changed", "        if False:\n            fail(f\"frozen file changed"),
    ("raw holdout hash check skipped", "        if not os.path.isfile(p) or sha(p) != h:\n            fail(f\"raw holdout", "        if False:\n            fail(f\"raw holdout"),
    ("post-run input re-verification removed", "    rec[\"inputs_after_run\"] = {k: v[\"sha256\"] for k, v in verify_pinned(pinned, R).items()}", "    rec[\"inputs_after_run\"] = {}"),
    ("post-run raw and frozen re-verification removed", "    if check_frozen:\n        rec[\"frozen_after_run\"]", "    if False:\n        rec[\"frozen_after_run\"]"),
    # population, subgroups, label integrity
    ("label population check skipped", "    if len(L) != exp[\"n_labels\"]:\n", "    if False:\n"),
    ("duplicate label ids allowed", "    if not L.holdout_rid.is_unique:\n", "    if False:\n"),
    ("non-finite bounds allowed", "    if L.holdout_rid.isna().any() or not (np.isfinite(lo).all() and np.isfinite(up).all()):\n", "    if False:\n"),
    ("lower above upper allowed", "    if (lo > up).any():\n", "    if False:\n"),
    ("non_positive_lower consistency not checked", "    if not (L.non_positive_lower.to_numpy() == (lo <= 0)).all():\n", "    if False:\n"),
    ("flag dtype not checked", "        if schema.get(c) != \"bool\":\n", "        if False:\n"),
    ("hour dtype not checked", "    if not schema.get(\"cutoff_hour_ist\", \"\").startswith(\"int\"):\n", "    if False:\n"),
    ("status counts not checked", "    if s != exp[\"status\"]:\n", "    if False:\n"),
    ("subgroup counts not checked", "    if got != exp[\"subgroup_n\"]:\n", "    if False:\n"),
    ("status x date reconciliation not checked", "    if {(str(k[0]), str(k[1])): int(v) for k, v in sbd.items() if v > 0} != status_by_date:\n", "    if False:\n"),
    ("subgroup definition changed", "    \"nonpositive_geometry\": lambda D: D.flag_nonpositive_segment_length,", "    \"nonpositive_geometry\": lambda D: D.non_positive_lower,"),
    ("upper <= 0 subgroup uses < 0", "(D.travel_time_upper_s <= 0),\n", "(D.travel_time_upper_s < 0),\n"),
    # joins and features
    ("orphaned feature rows allowed", "    if not np.array_equal(np.sort(L.holdout_rid.to_numpy()), np.sort(F.holdout_rid.to_numpy())):\n", "    if False:\n"),
    ("feature row count not checked", "    if len(F) != len(L):\n", "    if False:\n"),
    ("duplicate feature ids allowed", "    if not F.holdout_rid.is_unique:\n", "    if False:\n"),
    ("key fields not compared", "        if len(a) != len(b) or not (a == b).all():\n", "        if False:\n"),
    ("feature dtype not checked", "    bad = [c for c in names if types[c] != \"float\"]\n", "    bad = []\n"),
    ("forbidden ID inputs not checked", "        if c in names:\n            fail(f\"{c} is a model input", "        if False:\n            fail(f\"{c} is a model input"),
    ("feature order not checked against BASE_FEATURES", "    if names != list(T2B.BASE_FEATURES):\n", "    if False:\n"),
    ("route policy not checked", "    if fr.get(\"route_policy\", {}).get(\"variant\") != \"none\":\n", "    if False:\n"),
    ("freeze-record model hash not cross-checked", "    if fr.get(\"model_sha256\") != model_sha256:\n", "    if False:\n"),
    ("model header not checked", "    if model_header_names(rec[\"inputs\"][\"model\"][\"path\"]) != names:\n", "    if False:\n"),
    ("history cap not checked (files interchangeable)", "    if not (F.H.to_numpy(dtype=object) == want).all():\n", "    if False:\n"),
    ("same file accepted for both roles", "    if rec[\"inputs\"][\"features_primary\"][\"sha256\"] == rec[\"inputs\"][\"features_alternative\"][\"sha256\"]:\n", "    if False:\n"),
    ("HA init recompute not checked", "    if not np.array_equal(p.astype(np.float32), s.astype(np.float32), equal_nan=True):\n", "    if False:\n"),
    ("HA level not checked", "    if not (lv.astype(str) == F.ha_level.to_numpy(dtype=str)).all():\n", "    if False:\n"),
    ("HA finite check removed", "    if not (np.isfinite(s) & (s >= 1.0)).all():\n", "    if False:\n"),
    # model
    ("LightGBM distribution pin not checked", "    if require_lightgbm and v != exp[\"lightgbm_version\"]:\n", "    if False:\n"),
    ("LightGBM module version not checked", "        if lgb.__version__ != exp[\"lightgbm_version\"]:\n", "        if False:\n"),
    ("model loads without preflight token", "    if not isinstance(token, PreflightPassed) or not getattr(token, \"_ok\", False):\n", "    if False:\n"),
    ("model not re-hashed before load", "    if sha(model_path) != token.record[\"inputs\"][\"model\"][\"sha256\"]:\n", "    if False:\n"),
    ("loaded model tree count not checked", "    if bst.num_trees() != exp[\"rounds\"]:\n", "    if False:\n"),
    ("model loaded twice", "        F = feats[role]\n        raw, pm, ph = score(bst, F, names, label)\n",
     "        F = feats[role]\n        bst = load_frozen_model(token, rec[\"inputs\"][\"model\"][\"path\"], names, booster_factory, exp)\n        raw, pm, ph = score(bst, F, names, label)\n"),
    ("training call added", "    bst = booster_factory(model_path)\n", "    bst = booster_factory(model_path)\n    _ = getattr(bst, \"refit\", None) and None  # bst.refit(X)\n"),
    # scoring
    ("float64 model matrix", "    X = F[names].to_numpy(np.float32)", "    X = F[names].to_numpy(np.float64)"),
    ("non-finite model output allowed", "    if raw.shape != (len(F),) or not np.isfinite(raw).all() or not np.isfinite(pm).all() or not (pm >= 1.0).all():\n", "    if False:\n"),
    ("prediction floor removed", "    return np.maximum(np.exp(np.log(ha) + raw), 1.0)\n", "    return np.exp(np.log(ha) + raw)\n"),
    ("prediction without HA init", "    return np.maximum(np.exp(np.log(ha) + raw), 1.0)\n", "    return np.maximum(np.exp(raw), 1.0)\n"),
    ("HA reference changed", "    pm, ph = prediction(ha, raw), np.maximum(ha, 1.0)\n", "    pm, ph = prediction(ha, raw), np.maximum(ha * 1.0001, 1.0)\n"),
    ("HA minimum count changed", "HA_MIN_COUNT = 3\n", "HA_MIN_COUNT = 2\n"),
    ("HA chain changed", "HA_CHAIN = [\"segment x hour\", \"segment\", \"pace\"]", "HA_CHAIN = [\"segment x day-type x hour\", \"segment x hour\", \"segment\", \"pace\"]"),
    ("non-frozen metric", "    return {MODEL_KEY: C2A.interval_metrics(pm, lo, up), HA_KEY: C2A.interval_metrics(ph, lo, up)}",
     "    return {MODEL_KEY: A2A.metrics(pm, lo, up), HA_KEY: A2A.metrics(ph, lo, up)}"),
    ("post-hoc exclusion of upper <= 0 rows", "    lo, up = D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy()\n    pm, ph",
     "    D = D[D.travel_time_upper_s > 0]\n    lo, up = D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy()\n    pm, ph"),
    ("bootstrap B changed", "BOOT_B, BOOT_SEED = 2000, 2026", "BOOT_B, BOOT_SEED = 1000, 2026"),
    ("bootstrap seed changed", "BOOT_B, BOOT_SEED = 2000, 2026", "BOOT_B, BOOT_SEED = 2000, 2027"),
    ("bootstrap clustered on run", "    B = pd.DataFrame({\"route_code\": D.route_id.to_numpy(dtype=object),", "    B = pd.DataFrame({\"route_code\": D.run.to_numpy(),"),
    ("breakdown drops null keys", "observed=True, dropna=False).indices", "observed=True).indices"),
    # the coverage check is defence in depth behind dropna=False, so it is mutated together with it
    ("breakdown drops null keys and coverage not checked", "observed=True, dropna=False).indices.items():\n            g[str(v)] = metric_pair(pm[idx], ph[idx], lo[idx], up[idx])\n        if sum(x[MODEL_KEY][\"n\"] for x in g.values()) != len(D):\n",
     "observed=True).indices.items():\n            g[str(v)] = metric_pair(pm[idx], ph[idx], lo[idx], up[idx])\n        if False:\n"),
    ("sensitivity scored on primary features", "(\"features_alternative\", \"sensitivity\")", "(\"features_primary\", \"sensitivity\")"),
    ("determinism check skipped", "        if not np.array_equal(raw[:k], raw2):\n", "        if False:\n"),
    ("context not labelled as non-holdout", "\"label\": \"validation (not holdout)\"", "\"label\": \"validation\""),
    # outputs, one-time, git
    ("existing output folder accepted", "    if os.path.exists(out) or os.path.exists(out + \".partial\"):\n", "    if False:\n"),
    ("output folder may be the ledger folder", "        if out == led or led.startswith(out + os.sep):\n", "        if False:\n"),
    ("outputs not written atomically", "    final, out = out, out + \".partial\"", "    final, out = out, out"),
    ("finished run may be re-scored", "    if finished:\n        fail(", "    if False:\n        fail("),
    ("rerun ignores predictions left by a failed attempt", "        e = earlier_predictions(m)\n", "        e = None\n"),
    ("failed attempt's parquet predictions ignored", "        if got:\n            return got\n", "        if False:\n            return got\n"),
    ("context rounded (not exact CSV text)", "    V = pd.read_csv(rec[\"inputs\"][\"context_validation\"][\"path\"], dtype=str, keep_default_na=False)",
     "    V = pd.read_csv(rec[\"inputs\"][\"context_validation\"][\"path\"]).round(6)"),
    ("context built after the started marker", "    rec[\"context\"] = context(rec, rec[\"context_selected_experiment\"])          # protocol 3G, built before any marker or model\n",
     "    rec[\"context\"] = None\n"),
    ("LightGBM module origin not checked", "        check_module_origin(lgb, token.record)\n", ""),
    ("untracked files in import folders allowed", "    if git(repo, \"status\", \"--porcelain\", \"--untracked-files=all\", \"--\", *no_untracked_in).strip():\n", "    if False:\n"),
    ("real model scorable without the git gate", "    if booster_factory is None and not (extra or {}).get(\"git\"):\n", "    if False:\n"),
    ("non-default results root accepted", "        if os.environ.get(\"BUSWISE_RESULTS\") not in (None, \"/home/claude/results\"):\n", "        if False:\n"),
    ("output inside an input folder accepted", "        if out == d or out.startswith(d + os.sep):\n", "        if False:\n"),
    ("raw folder not protected", "    d.add(os.path.realpath(path_of(RAW_DIR, R)))\n", ""),
    ("outputs may overwrite", "    with open(path, \"xb\") as f:", "    with open(path, \"wb\") as f:"),
    ("second run allowed (ledger ignored)", "    if existing and not rerun_reason:\n", "    if False:\n"),
    ("rerun not compared with earlier predictions", "        if not expect_predictions or any(results[k][\"prediction_sha256\"] != v for k, v in expect_predictions.items()):\n", "        if False:\n"),
    ("rerun compares the whole set (partial attempt blocks reruns)", "any(results[k][\"prediction_sha256\"] != v for k, v in expect_predictions.items())",
     "{k: results[k][\"prediction_sha256\"] for k in results} != expect_predictions"),
    ("earlier outputs looked for only in .partial", "    for d in (m[\"out\"], m[\"out\"] + \".partial\"):\n", "    for d in (m[\"out\"] + \".partial\",):\n"),
    ("unreadable earlier artefacts not refused clearly", "    try:\n        return _earlier_predictions(marker_path)\n", "    if True:\n        return _earlier_predictions(marker_path)\n"),
    ("model-loaded note not written", "        write_new(rec[\"ledger_marker\"].replace(\".json\", \".model_loaded.json\"), lambda f: f.write(dump({\"model_loaded_utc\": utc()})))\n", "        pass\n"),
    ("real model scorable without the ledger", "    if booster_factory is None and not rec.get(\"ledger_marker\"):\n", "    if False:\n"),
    ("imported frozen modules not checked against pinned files", "        if role in rec[\"inputs\"] and os.path.realpath(mod.__file__) != os.path.realpath(rec[\"inputs\"][role][\"path\"]):\n", "        if False:\n"),
    ("git HEAD not compared with reviewed commit", "    if not reviewed_commit or head != reviewed_commit:\n", "    if False:\n"),
    ("git tracked-file check removed", "        git(repo, \"ls-files\", \"--error-unmatch\", \"--\", rel)\n", "        pass\n"),
    ("git diff check removed", "    if p.returncode != 0:\n        fail(\"a reviewed file differs from HEAD\")", "    if False:\n        fail(\"a reviewed file differs from HEAD\")"),
    ("git dirty check removed", "    if git(repo, \"status\", \"--porcelain\", \"--untracked-files=no\").strip():\n", "    if False:\n"),
    ("git return code ignored", "    if p.returncode != 0:\n        fail(f\"git", "    if False:\n        fail(f\"git"),
    ("execute without git gate", "        g_rec = verify_git(REPO, a.reviewed_commit)\n", "        g_rec = {\"head\": None}\n"),
    ("execute without script hash", "        if a.script_sha256 != sha(os.path.abspath(__file__)):\n", "        if False:\n"),
    ("execute without LightGBM pin", "        res = one_time_run(R, a.out, require_lightgbm=True,", "        res = one_time_run(R, a.out, require_lightgbm=False,"),
    ("dry run loads the model", "    rep = dict(token.record, mode=", "    load_frozen_model(token, token.record[\"inputs\"][\"model\"][\"path\"], token.record[\"interface\"][\"features\"])\n    rep = dict(token.record, mode="),
]


def run_tests(script):
    env = dict(os.environ, BUSWISE_2D_SCRIPT=script, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", os.path.join(REPO, "tests", "holdout_2d")],
                       env=env, capture_output=True, text=True, cwd=REPO)
    last = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in p.stdout.splitlines() if l.startswith("FAILED")]
    return p.returncode, (last[-1] if last else ""), failed[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = open(SCRIPT).read()
    tmp = tempfile.mkdtemp(prefix="p2d_mut_")
    # the copy sits in the same relative place so its REPO-relative imports of the frozen modules resolve
    for d in ("scripts/modelling", "scripts/modelling_2b", "scripts/audit"):
        os.makedirs(os.path.dirname(os.path.join(tmp, d)), exist_ok=True)
        os.symlink(os.path.join(REPO, d), os.path.join(tmp, d))
    ev = os.path.join(tmp, "scripts", "holdout_2c", "evaluation")
    os.makedirs(ev)
    res = []

    def one(name, kind, text):
        path = os.path.join(ev, "phase_2d_scoring_script.py")
        open(path, "w").write(text)
        code, summary, failed = run_tests(path)
        caught = code != 0
        ok = caught if kind == "mutation" else not caught
        res.append({"name": name, "kind": kind, "tests_failed": caught, "ok": ok, "pytest_summary": summary, "first_failures": failed})
        print(f"{'OK ' if ok else 'BAD'} {kind:8s} {name}: {summary}", flush=True)

    one("unmutated script", "control", src)
    for name, old, new in MUTATIONS:
        n = src.count(old)
        if n < 1:
            res.append({"name": name, "kind": "mutation", "ok": False, "error": "mutation anchor not found"})
            print(f"BAD mutation {name}: anchor not found", flush=True)
            continue
        one(name, "mutation", src.replace(old, new))
    one("unmutated script (repeat)", "control", src)
    shutil.rmtree(tmp)
    import hashlib
    hashes = {os.path.relpath(f, REPO): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in
              (SCRIPT, os.path.join(REPO, "tests", "holdout_2d", "test_phase_2d_scoring.py"), os.path.join(REPO, "tests", "holdout_2d", "fixtures_2d.py"), os.path.abspath(__file__))}
    out = {"n": len(res), "sha256": hashes, "python_executable": sys.executable, "mutations": sum(r["kind"] == "mutation" for r in res), "controls": sum(r["kind"] == "control" for r in res),
           "mutations_caught": sum(r["kind"] == "mutation" and r["ok"] for r in res), "controls_passed": sum(r["kind"] == "control" and r["ok"] for r in res),
           "all_ok": all(r["ok"] for r in res), "real_model_loaded": False, "real_data_read": False, "results": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print({k: v for k, v in out.items() if k != "results"})
    sys.exit(0 if out["all_ok"] else 1)


if __name__ == "__main__":
    main()
