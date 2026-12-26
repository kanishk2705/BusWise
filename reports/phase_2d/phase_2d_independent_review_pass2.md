# Phase 2D scoring script: independent review, pass 2

**Verdict: SAFE AFTER LISTED FIXES**

None of the new findings is blocking. A first `--execute` of the script as written would follow protocol v1.0. The git gate now fails closed, and every pass-1 finding is fixed in code and tests except finding 7, which is only partly fixed. What remains is the rerun path of the one-time ledger (findings N1 and N2), the "copied unchanged" claim for the 3G context (N3), and a few cheap hardening items. Fix N1–N3 before the commit the author is about to make. Everything else can go in the same commit or be recorded as a limitation.

Scope: script sha256 `7d5ca225…3dfab8638906c8ed9e29307cf0d4b38f58d4561ac28dff53912` (untracked; HEAD `d96f813`), tests, fixtures, mutation runner, schema, input manifest and the v2 dry-run record. I did not run `--execute`, did not import LightGBM, did not load the model and did not compute anything on real holdout data. On real roots I ran only `protected_dirs` / `check_outdir` (path logic) and `ledger_markers`, which read manifest CSVs and directory listings. All other probes ran on synthetic fixtures with the mock booster, under `/tmp/p2d_rev2`.

- Test suite: **73 passed**.
- Mutation runner, re-run independently into `/tmp/p2d_rev2/mut_rerun.json`: **72/72 mutations caught, 2/2 controls pass**. This matches `reports/phase_2d/phase_2d_scoring_mutation_results.json`, which is newer than the script (11:17 vs 11:13).

## Pass-1 findings and notes

| Pass-1 item | Status | Evidence |
|---|---|---|
| F1 git gate fails open | **RESOLVED** | `git()` fails on any non-zero return code (L682–686). `verify_git` (L689–703) checks:<br>• HEAD == `--reviewed-commit`, and a missing value fails (L691);<br>• `ls-files --error-unmatch` for all 13 `TRACKED_FOR_EXECUTE` (L95–99, L693–694);<br>• `git diff --quiet HEAD --` those paths, so staged and unstaged changes both fail and rc 128 also fails (L695–697);<br>• the whole tracked worktree is clean (L698);<br>• script == blob at HEAD (L700–702).<br>`main` compares `--script-sha256` with the file (L724) and calls `verify_git` before `one_time_run` (L726–727). The result is recorded in `rec["git"]` and `git_head`. At `d96f813` the script is untracked, so `ls-files` fails. Tests: `test_git_gate`, `test_git_gate_other_tracked_changes`, `test_execute_path_wiring`. Mutations: 7 git/execute mutations caught. There is no code path in `--execute` that skips the gate. |
| F2 finiteness | **RESOLVED** | `score` fails unless the shape is right, raw and pred are finite and pred ≥ 1 (L462–463). Bounds are finite and `lo ≤ up` (L263–266). HA is finite and ≥ 1 (L364). `dump(allow_nan=False)` (L572–573). Tests: `test_non_finite_model_output_stops`, `test_label_column_integrity_stops`, `test_nan_ha_value_stops`. |
| F3 nulls/dtypes/breakdowns | **RESOLVED** | Flags must be parquet `bool` and `cutoff_hour_ist` an int type (L245–249). No nulls (L267–269). `non_positive_lower == (lo ≤ 0)` (L270–271). `dropna=False`, and the breakdown must cover every row (L488–491). Tests and two mutations cover these. |
| F4 LightGBM pin | **RESOLVED** | Preflight reads the distribution metadata without importing it (L181–186, L412–415). It is required in execute mode (`require_lightgbm=True`, L727) and recorded (`rec["lightgbm_distribution"]`). The module `__version__` is checked again at load (L440–441). `environment` records numpy, pandas, pyarrow, lightgbm, python and peak RSS (L624–626). Dry run v2 shows `lightgbm_distribution: 4.7.0` (see N6 on which interpreter that was). |
| F5 surviving mutations | **RESOLVED** | All 13 that survived pass 1 are now in `MUTATIONS` and caught: bootstrap on `run`, post-run verify, git dirty, raw hash, status×date, `ha_level`, HA finite, LightGBM pin, model re-hash, `< 0`, `route_policy`, forbidden ID, HA reference. The fixture `subgroup_n` is hard-coded from the construction (fixtures_2d.py L190–193). The bootstrap `route_code` is checked against label `route_id` (test L317–318). `pred_ha == max(ha_init, 1)` is checked against the feature file (test L501–510). |
| F6 protocol 3G context | **RESOLVED (see N3)** | The two files are pinned by sha256 (L87–89). `context()` (L532–542) is labelled "CONTEXT ONLY - not holdout results", "validation (not holdout)" and "historical benchmark (already-examined test dates; not holdout)". The selected experiment comes from the pinned freeze record. The schema requires `context.*`, and the input manifest lists both roles. |
| F7 one-time across folders / rerun reproduction | **PARTIAL** | The ledger in `RESULTS/holdout_phase2d` blocks a second run without `--rerun-after-technical-failure` (L639–653), and the started marker is written after preflight and before the model loads (L663–671). But a comparison happens only if the operator passes `--previous-run-record`, and it fails whenever the earlier run wrote outputs but no finished ledger record. See N1 and N2. |
| Note 1 `check_ha` is internal consistency only | Documented | Docstring L351–357. This is a limitation, as intended. |
| Note 2 HA ref = stored `ha_init` floored | Documented | Docstring L351–357; test L501–510. The report should say this. |
| Note 3 protect raw/manifest/repo dirs | **RESOLVED** | `protected_dirs` (L545–553) protects 26 directories on the real roots. The default `--out` `/home/claude/results/holdout_phase2d/scoring` passes. Mutation "raw folder not protected" is caught. |
| Note 4 post-run re-hash script/raw/manifests; keep both times | **RESOLVED** | Post-run checks cover `verify_pinned`, `verify_manifest`, `verify_raw` and the script hash (L609–614). `phase_2d_outputs_sha256.csv` is written last and includes the run record (L629–630). `preflight_finished_utc` and `finished_utc` are separate keys. |
| Note 5 freeze-record model hash | **RESOLVED** | L384–385; test and mutation exist. |
| Note 6 frozen code hashed after import; `python -B` | OPEN (acceptable) | This is unchanged. `-B` is not enforced. See N5 for a related shadowing risk. |
| Note 7 memory | **RESOLVED (re-measured)** | Peak RSS is recorded. My full-scale synthetic run (3,302,800 rows, mock booster, full determinism re-predict, both frames held) peaked at **4.2 GB RSS** and took 56 s. Pass 1 measured about 2.5 GB, and this is higher. It still fits 8 GB, but leave headroom for LightGBM. |
| Note 8 NaN in JSON | **RESOLVED** | `allow_nan=False`. `interval_metrics` can return NaN only for empty groups, and fixed counts plus groups that are non-empty by construction prevent this. |
| Note 9 full determinism re-predict | **RESOLVED** | `determinism_rows=None` means every row (L586); the CLI uses the default. |
| Notes 10, 11 | No change needed | — |

## Protocol sections

| § | Result | Evidence |
|---|---|---|
| 1 Inputs and hashes | PASS | `PINNED` model, labels and feature hashes equal protocol §1 (test L85–90). Preflight checks the protocol, raw files and frozen manifests before the model loads (L401–405). The model is re-hashed at load (L436). |
| 2.1 Primary cutoff / sensitivity only | PASS | `check_history_cap` (L325–331) and the same-file check (L406) stop the two feature files being swapped. The sensitivity run is always computed and labelled (L583, L600–601). Only the primary result is printed (L729). Nothing selects between the runs. |
| 2.2 Full population, flags kept | PASS | No row filter. Population is re-checked after scoring (L591). Flags and identifiers stay in the prediction frame. The "post-hoc exclusion" mutation is caught. |
| 2.3 Unseen segments | PASS | Kept and reported as the `unseen_segment_history` subgroup. The fallback level is implied by `check_ha`; the pace-level fallback is not asserted separately (optional: assert `ha_level == "pace"` on unseen rows). |
| 2.4 Metric | PASS | `C2A.interval_metrics` / `C2A.violation`, hash-pinned. |
| 3A Primary | PASS | `analysis(..., "primary")["overall"]`. |
| 3B Reference | PASS | `max(stored ha_init, 1)`, equal to `ha_predict` with the frozen chain at float32 (L358–367, L461). |
| 3C Bootstrap | PASS | `A2A.route_bootstrap(B, [HA, model], 2000, 2026)`. `route_code` is the label `route_id` (L475–478). Reproducibility is re-checked (L594). |
| 3D Subgroups | PASS | `SUBGROUPS` (L118–126) matches the protocol. Counts are checked in preflight and again at scoring (L482). `n` is reported for both model and HA. |
| 3E Breakdowns | PASS | All six; hour = `cutoff_hour_ist`, as in the 2B validation strata. Every row is covered. |
| 3F Sensitivity | PASS | Same `bst` and same `analysis()` on the alternative features, labelled "sensitivity" with a note. A–E are repeated. |
| 3G Context | CONCERN | Implemented and labelled, but values are rounded by `to_json` (N3), and the step runs after the started marker (N4). |
| 4 One-time run rules | CONCERN | The commit/review gate passes. The first run is protected. The rerun path does not enforce byte-identical predictions (N1, N2). Outputs are not written atomically (N7). |

## New findings

**N1. [should-fix] A rerun is compared with the earlier run only if the operator chooses to.**
`check_ledger` makes `--previous-run-record` optional even when a finished record exists (L648). I probed this on the fixtures:
1. A full successful run.
2. `one_time_run(..., rerun_reason="any reason")` with a booster shifted by +0.5.

The second run scored and wrote a complete second output set, with no comparison. Protocol §4 allows a rerun "only for that reason" and requires "byte-identical predictions". Also, `previous_record` can be any JSON file that has a `metrics_prediction_sha256` key; it is not tied to the ledger.

*Fix:*
- In `check_ledger`, find every `phase_2d_scoring_finished_*.record.json` in `ledger_dir` yourself.
- If any exists, require the rerun's predictions to equal each of them. Drop the free-path argument, or require that it lie in `ledger_dir` and match a marker.
- Optionally, refuse a rerun outright when a finished record exists. A finished run had no technical failure, so a re-score would need a protocol amendment.
- Add a test, and a mutation that drops the automatic lookup.

**N2. [should-fix] A failure after outputs are written but before the finished ledger record leaves no comparison point.**
I simulated an OSError when writing `*.record.json`. All six output files were present, including `metrics.json`, so the result had been seen. A rerun with `--previous-run-record <out>/phase_2d_run_record.json` was refused ("not a finished-run ledger record"): the run record does not hold the prediction hashes, which are only in `metrics.json`. A rerun without the flag that produced different predictions was accepted.

*Fix:* on a rerun, read the `out` path from every earlier started marker (it is already recorded). For each such folder that holds `phase_2d_holdout_metrics.json` or prediction parquets:
- take the expected hashes from `metrics.json` `primary/sensitivity.prediction_sha256`;
- if only parquets exist, recompute `arr_sha` of `pred_model`, `pred_ha` and `raw_score` from the parquets;
- require equality.

Also copy `prediction_sha256` into the run record.

**N3. [should-fix] The 3G context is not "copied unchanged".**
`records()` uses `DataFrame.to_json`, which rounds floats to 10 decimal places by default. In the real context CSVs, 615 values (validation) and 46 values (benchmark) differ from the CSV text after the round trip. The size of the change is immaterial, but the docstring and label say the figures are unchanged.

*Fix:* read both CSVs with `dtype=str, keep_default_na=False` and copy the strings. Or use `json.loads(df.to_json(orient="records", double_precision=15))` and state that this is the precision. The source sha256 is already recorded.

**N4. [should-fix] The context step runs after the started marker.**
`context()` is the first step of `run_scoring` (L579). It is pure file reading of pinned inputs, but a failure there (for example, the selected experiment missing) happens after the marker is written. The next attempt then needs `--rerun-after-technical-failure` although no model was loaded. I confirmed this on the fixtures: after an injected context failure, a plain retry fails with "already started once".

*Fix:* build `ctx` in `preflight` and keep it in the token record. Then the only step between the marker and scoring is the model load. In the run record, also record whether the model was loaded before the failure, so a later rerun reason can say "failed before model load".

**N5. [note / cheap hardening] An untracked `lightgbm.py` could shadow the real package.**
The script puts `scripts/audit`, `scripts/modelling_2b` and `scripts/modelling` at the front of `sys.path` (L54–55). `git status --untracked-files=no` would not see an untracked `lightgbm.py` or `lightgbm/` in one of those folders (or in the script folder). `import lightgbm` would load it, and both version checks pass if it sets `__version__ = "4.7.0"`, because metadata comes from the installed distribution. No such file exists now, so this is not exploitable today.

*Fix:*
- After `import lightgbm`, require `os.path.realpath(lgb.__file__)` to lie under `importlib.metadata.distribution("lightgbm").locate_file("")`.
- Record `lgb.__file__` and `sys.executable`.
- Optionally run `git status --porcelain -- scripts/` with untracked files shown and require it to be empty.
- Run with `python -B`.

**N6. [note] The dry-run evidence is not tied to the script or the interpreter.**
`holdout_phase2d_dryrun_preflight_v2.json` (11:09:54) is older than the current script (11:13:19). Neither it nor the mutation results record a script hash. It reports LightGBM 4.7.0, but `lightgbm` is not installed for the default `python` in this shell, so another interpreter was used, and the record does not say which.

*Fix:*
- Add `script_sha256`, `sys.executable` and the dist versions to the dry-run record.
- Add the script and test hashes to the mutation results.
- Re-run the dry run on the committed script with the same interpreter that will run `--execute`.

**N7. [note] Outputs are not written atomically.**
If a write fails part way, the out folder holds a partial set: with a simulated failure on `metrics.json`, only the two prediction parquets were present. Predictions without metrics are unlikely to be taken for the result, and the protocol-required rerun covers it.

*Fix (optional):* write into `<out>.partial` and `os.rename` it to `out` after `outputs_sha256.csv`. The run is then complete exactly when `out` exists.

**N8. [note] `--out` equal to the ledger folder fails after scoring.**
If `RESULTS/holdout_phase2d` does not exist and `--out` is set to it, `check_outdir` passes. The ledger then creates the folder, scoring runs, and `os.makedirs(out)` raises `FileExistsError` (not `PreflightError`) with nothing written. The default `--out` (`…/holdout_phase2d/scoring`) is fine.

*Fix:* in `check_outdir`, refuse `out == ledger_dir` or any ancestor of it. Relatedly, `marker.replace("_started_", …)` acts on the whole path; apply it to the basename only.

**N9. [note] The ledger can be redirected or deleted.**
The ledger location follows `BUSWISE_RESULTS` / `CS_WORKDIR`, and the marker files are not under git. A copied results tree or deleted markers would bypass the ledger. This is inherent; the commit of the outputs is the lasting record.

*Fix:* in `--execute`, refuse non-default values of these environment variables (or record them in the marker). State in the report that the ledger guards against accidental re-scoring, not deliberate re-scoring.

**N10. [note] The git gate is enforced in `main()`, not in `one_time_run`.**
A Python caller could run `one_time_run(roots(), out)` with the real LightGBM and no git check. The ledger would still record it, with `git_head: null`. This is outside the CLI `--execute` contract.

*Fix (optional):* in `one_time_run`, require `extra["git"]` when `booster_factory is None`.

## Required before `--execute`

1. Fix N1–N4, and add a test and a mutation for each.
2. Commit the script, tests, fixtures, mutation runner, schema and refreshed mutation results.
3. Re-run the dry run on the committed script with the execute interpreter, recording the script hash and interpreter (N6).
4. Confirm the ledger folder `/home/claude/results/holdout_phase2d` is still absent or empty. It is absent at review time, so a first run is not blocked.
5. Run `--execute` with the full HEAD hash as `--reviewed-commit`.
