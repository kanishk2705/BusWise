# Phase 2D scoring script: independent review, pass 3 (confirmation)

**Verdict: SAFE AFTER LISTED FIXES**

None of the new findings is blocking. A first `--execute` of this script would follow protocol v1.0, and every rerun path I tried either reproduces the earlier predictions or stops. The remaining items are: one rerun edge case that stops when it should succeed (R1); one untested rerun path (R2); and stale companion artefacts that must be refreshed with the commit (R7, with N6). All of these are cheap. They should go into the commit that precedes `--execute`.

Scope: script sha256 `8f6a47c7842c257927af2c2e7b9486aa63beb5540efe9dbe969bf4c5b3cfb489` (still untracked; HEAD `d96f813`). Also the tests (`639c34a7…`), fixtures (`f4c3d1f4…`) and mutation runner (`ff4e6967…`); these hashes are the ones recorded in `phase_2d_scoring_mutation_results.json`.

Limits I kept to:
- I did not run `--execute`, import LightGBM or load the model, and I computed nothing on the real holdout data.
- The only real files I read were the two Phase 2B context CSVs (validation and benchmark tables, not holdout), plus `git status`.
- Every probe ran on the synthetic fixtures with the mock booster, under `/tmp/p2d_rev3`. I modified no existing file.

Results:
- `python -m pytest -q -p no:cacheprovider tests/holdout_2d`:
  - **80 passed** with the interpreter that holds the LightGBM 4.7.0 distribution (`…/compute.envs/gen/4e90f351…/bin/python`, the one recorded in the mutation results).
  - **1 failed, 79 passed** with `/usr/local/bin/python`, which has no LightGBM distribution (see R6).
- Mutation runner, re-run independently with the same interpreter into `/tmp/p2d_rev3/mut_rerun.json`: **83/83 caught, 2/2 controls pass**. The script and test hashes are identical to the committed results file.
- My 8 extra mutations (`/tmp/p2d_rev3/mut3.py`): 7 were caught. One survived (see R2).

## N1–N10

| Item | Status | Evidence |
|---|---|---|
| N1 rerun compared only if the operator chooses | **RESOLVED** | `--previous-run-record` has been removed from the CLI (L760–771). `check_ledger` (L684–703) finds the started markers and finished records in the ledger folder itself. It refuses any run once a `phase_2d_scoring_finished_*.record.json` exists, even with `--rerun-after-technical-failure` (L693–694), and the refusal does not depend on the started marker still being there. Earlier predictions are found automatically from every marker's `out` (L696–702). Probe P4: after a finished record exists, a third run is refused with "already finished". Test `test_rerun_refused_after_a_finished_run`; mutations "finished run may be re-scored" and "rerun ignores predictions left by a failed attempt". |
| N2 outputs written but no finished record | **RESOLVED (residual R1, R2)** | `earlier_predictions` (L664–681) reads `out` and then `out.partial`. It takes the hashes from `metrics.json` if that file exists, and otherwise recomputes them from the prediction parquets. `prediction_sha256` is now in the run record (L647). The predictions are compared before anything is written (L625–629), so mismatched predictions are never saved.<br>Probes:<br>• parquets only: a shifted booster is refused and an identical one accepted (test, fail_at=metrics);<br>• everything in `.partial` (fail_at=rename): the same;<br>• complete `out` with no finished record (P4): shifted refused, identical accepted;<br>• two earlier attempts, the first with parquets and the second with nothing (P8): the first attempt's predictions are still enforced. |
| N3 3G context not exact | **RESOLVED** | `context()` now reads both CSVs with `dtype=str, keep_default_na=False` (L552–553). On the real context CSVs, the JSON round trip of `context()` equals `csv.DictReader` text row for row: 44/44 validation rows (the selected experiment) and 6/6 benchmark rows, all values strings. Test `test_context_is_the_exact_csv_text` uses a 17-significant-digit value; mutation "context rounded" is caught. |
| N4 context after the started marker | **RESOLVED (optional part not done → R4)** | The context is built in `preflight` (L426–427) and kept in the token record; `run_scoring` only reads it (L601). Probe P6 recorded the order of events: preflight start (0 markers), context (0), preflight end (0, context present), model load (1 marker). So the marker is written after the full preflight, the 3G context included, and before the model load. The only steps between the two are the record updates and the marker write (L716–726). Test `test_failure_before_model_load_leaves_no_marker`; mutation "context built after the started marker"; my mutations "marker written before preflight" and "model loaded before marker" are both caught. N4 also suggested recording whether the model was loaded before a failure; that was not done (R4). |
| N5 LightGBM shadowing | **RESOLVED (residual R5)** | `check_module_origin` (L453–465) is called after `import lightgbm` (L443). It requires `lgb.__file__` to lie under the distribution root and records the module file and `sys.executable`. `verify_git` refuses untracked files under `scripts/` and `tests/` (L752–753). Tests L481–508 and L720; 2 mutations. `python -B` is still not enforced. |
| N6 dry-run evidence not tied to script or interpreter | **PARTIAL (procedural)** | The code part is done:<br>• the dry run now records `script_sha256`, `python_executable` and the distributions (L787–789);<br>• the mutation results record the script, test, fixture and runner hashes and the interpreter, and these match the current files.<br>But `reports/phase_2d/phase_2d_dryrun_preflight.json` (11:19) is older than the script (11:32). It has `script_sha256: null` and no `context`. The dry run must be re-run on the committed script with the execute interpreter. |
| N7 non-atomic outputs | **RESOLVED** | Everything is written to `<out>.partial`, and the folder is renamed with `os.rename` only after `phase_2d_outputs_sha256.csv` (L637–655). `check_outdir` refuses an existing `out` or `out.partial` (L576). So a partial set (`.partial`) can be told apart from a complete one (`out` present); the test asserts this. Mutation "outputs not written atomically" is caught. |
| N8 `--out` equal to the ledger folder | **RESOLVED** | `check_outdir` refuses `out == ledger` or any ancestor of it (L578–581), even when the ledger folder does not exist yet. The started and finished names are now built from `stamp`, not by `replace` on the path (L722–727). Probe P9. |
| N9 ledger redirect | **RESOLVED (inherent limit stays)** | `--execute` refuses a non-default `BUSWISE_RESULTS` (L779–780). The marker records `BUSWISE_RESULTS` and `CS_WORKDIR` (L725); `CS_WORKDIR` only moves inputs, which are hash-pinned. Deliberate bypass is still possible (probe P5: moving the earlier `.partial` away lets a shifted rerun through). This is the documented limit: the ledger guards against accidental re-scoring, not deliberate re-scoring. Test `test_execute_refuses_non_default_results_root`; mutation. |
| N10 git gate only in `main()` | **RESOLVED** | `one_time_run` refuses `booster_factory is None` without `extra["git"]` (L710–711). Test L488; mutation. `run_scoring` can still be called directly from Python (R8). |

## Specific questions

- **Can a technical rerun after a failed attempt give different predictions without failing?**
  - **Not when the earlier attempt left any prediction artefact.** That covers metrics in `out` or `.partial`, parquets only, and a complete `out` without a finished record.
  - **Yes, in two cases:**
    1. The earlier attempt left no prediction file. This means it failed anywhere from the model load through the post-run re-verification. Probe P3: a shifted rerun is accepted with `rerun_expected_predictions: null`. Nothing was saved or printed in that case (the CLI prints only after `one_time_run` returns), so there is nothing to reproduce. This is consistent with the protocol, but see R4.
    2. The earlier artefacts or markers were moved or deleted on purpose (N9 limit).
  - **The opposite failure also exists:** an attempt that left only the primary parquet blocks every future rerun (R1).
- **Can a finished run be re-scored?** No. A finished ledger record refuses every later run, with or without a rerun reason (L693–694). A complete output set without a finished record allows only a byte-identical rerun (P4).
- **Is the started marker written only after the full preflight (3G included) and before the model load?** Yes (P6, and the two extra mutations are caught).
- **Is 3G exact CSV text?** Yes (checked on the real context CSVs).
- **Can a partial output set be told apart from a complete one?** Yes. `<out>.partial` means incomplete. `<out>` exists only after the atomic rename, which follows `outputs_sha256.csv`. The finished ledger record then marks the run as recorded.

## Protocol behaviour unchanged

There is no copy of the pass-2 script (it was never committed), so I checked the current code against protocol v1.0 directly:
- Prediction: `max(exp(log(ha_init)+raw),1)` (L469–471), on a float32 matrix (L475). Test `test_prediction_formula_is_phase_2b_predict`.
- HA reference: `max(ha_init,1)` (L478).
- HA chain and min count unchanged (L113–114).
- Metric: `C2A.interval_metrics` (L484–485).
- Bootstrap: `A2A.route_bootstrap(B, [HA, model], 2000, 2026)`, with `route_code` = label `route_id` (L492–495) and a reproducibility check (L616). The test asserts 4 calls of `(…, 2000, 2026, n)` and row-aligned route clusters.
- `SUBGROUPS` and `BREAKDOWNS` are unchanged (L118–127), as are the counts checked at scoring time (L497–500) and `dropna=False` with the coverage check (L505–508).
- Sensitivity runs on the alternative features with the same booster and is labelled (L605, L622–623).
- The only behavioural changes are in the ledger, the output folder, and the context (now strings in place of floats). None of them touches the primary or sensitivity metrics, subgroups, bootstrap or predictions.

## New findings

**R1. [should-fix] An attempt that left only one role's predictions blocks every rerun.**
Probe P1: a failure while writing `phase_2d_predictions_sensitivity.parquet` leaves only the primary parquet in `.partial`. `earlier_predictions` then returns `{"primary": …}`, and `run_scoring` compares the whole dict (L626–627). Every rerun is refused, including one with identical predictions. This fails closed, so it is not a safety problem, but recovering would need a protocol amendment.
*Fix:* compare each role that is present: `if not set(expect) <= set(got) or any(got[k] != expect[k] for k in expect): fail(...)`. Add a test that fails at the sensitivity parquet, and a matching mutation.

**R2. [should-fix] The "complete out, no finished record" rerun path is not tested.**
My mutation "earlier_predictions ignores final out" (L668 → only `.partial`) **survives**: 80 passed. The code is correct (probe P4), but nothing guards it.
*Fix:* add `fail_at="finished_record"` to `test_rerun_must_reproduce_predictions_left_by_a_failed_attempt` (make the `*.record.json` write raise), and add this mutation to `MUTATIONS`.

**R3. [note] Unreadable earlier artefacts crash with a non-`PreflightError`.**
- A truncated parquet raises `ArrowInvalid` (P2).
- An empty or corrupt marker raises `JSONDecodeError` (P7).

Both fail closed (no model is loaded), but the operator gets a traceback and every rerun is blocked. *Fix:* catch these errors in `earlier_predictions` / `check_ledger` and raise `PreflightError("earlier attempt left unreadable artefact …; protocol amendment needed")`.

**R4. [note] When an earlier attempt left no predictions, the rerun record cannot say why.**
This was N4's optional part. The run record of a failed attempt is never written, and the marker is not updated. So a later rerun cannot show whether the earlier attempt had loaded the model. *Fix (optional):* write a second small ledger file just after `load_frozen_model` returns (`phase_2d_scoring_model_loaded_<stamp>.json`). Then copy into the rerun record which earlier attempts reached the model load.

**R5. [note] Ignored files can still shadow imported modules.**
`git status --untracked-files=all` does not list gitignored files, and `.gitignore` has `*.pyc` and `__pycache__/`. Python imports a sourceless `phase_2a_common.pyc` placed directly in `scripts/audit/`, which is first on `sys.path`. That file would shadow the hash-pinned `scripts/modelling/phase_2a_common.py`, and the untracked check would not see it. LightGBM is covered by the origin check. No such file exists today (the only ignored entries are `__pycache__/` folders). *Fix (cheap):* in preflight, require `os.path.realpath(C2A.__file__)` (and the same for M2A, T2B and A2A) to equal its pinned path. Optionally, run `git status --ignored` on these folders while excluding `__pycache__`, and run with `python -B`.

**R6. [note] One test depends on the interpreter.**
`test_lightgbm_module_version_checked_at_load` fails under an interpreter without the LightGBM distribution: it gets "LightGBM distribution not installed" where the test expects "not the installed distribution". *Fix:* pass `dist_root` through, or monkeypatch `importlib.metadata.distribution`. Otherwise, state that tests and mutations must run with the execute interpreter.

**R7. [note] Companion artefacts are stale.**
- `phase_2d_scoring_output_schema.json` (11:08) predates the fixes. Its `output_folder` and `ledger` text says nothing about `<out>.partial` or the refusal after a finished record. Its run-record keys do not list `prediction_sha256`, `context` or `rerun_expected_predictions`.
- The dry-run record is stale (N6).

Refresh both in the commit.

**R8. [note] `run_scoring` can be called directly.**
A Python caller with a preflight token and a booster factory can skip the ledger. This is outside the `--execute` contract and is acceptable.

## Required before `--execute`

1. Fix R1 and R2, each with a test and a mutation; optionally fix R3–R6 too. Re-run the test suite and the mutation runner with the execute interpreter.
2. Refresh the output schema (R7). Commit the script, tests, fixtures, mutation runner, schema and mutation results.
3. Re-run the dry run on the committed script with the execute interpreter. Check that `script_sha256` equals the committed blob and that `python_executable` is that interpreter (N6).
4. Confirm the ledger folder `/home/claude/results/holdout_phase2d` is absent or empty.
5. Run `--execute` with the full HEAD hash as `--reviewed-commit`, using the default `BUSWISE_RESULTS`.
