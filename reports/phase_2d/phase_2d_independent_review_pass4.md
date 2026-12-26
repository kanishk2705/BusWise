# Phase 2D scoring script: independent review, pass 4 (final fixes R1–R8)

**Verdict: SAFE TO EXECUTE ONCE**

The reviewed code is commit `453d2a2ff5c2bc35cbed4ab55684ab3ffd6c3f19`, a detached read-only checkout at `/tmp/p2d_review_453d2a2`.

- **Script hash.** `scripts/holdout_2c/evaluation/phase_2d_scoring_script.py` has SHA-256 `cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674`. I computed this myself and it matches the expected value.
- **What I relied on.** All evidence below comes from reading the source and tests and from my own probes. I did not use any implementation report as evidence. I read pass 3 only to learn what R1–R8 mean.
- **What I did not do.** I did not run `--execute`. I did not import LightGBM: every LightGBM stand-in was a fake module, and the probes ran under `/usr/local/bin/python`, which has no LightGBM installed. I did not touch the real model, labels or features.
- **Probe outputs.** They are under `/tmp/p2d_rev4/`: `probes.py` with `probes_result.json`, `r5probe.py`, `r1c.py`, `mymut.py`, and `mutations_rev4.json` with `mutations_rev4.log`.

## Test and mutation runs (at 453d2a2)

| Run | Result |
|---|---|
| `python -m pytest -q -p no:cacheprovider tests/holdout_2d`, `/usr/local/bin/python` (3.13.18, no LightGBM distribution) | **85 passed**, 0 failed, 0 skipped, 0 warnings |
| Same, execution interpreter `/root/.claude-science/.../4e90f351.../bin/python` (3.13.18, LightGBM 4.7.0 metadata) | **85 passed**, 0 failed, 0 skipped, 0 warnings |
| `scripts/audit/phase_2d_scoring_mutations.py` (execution interpreter) | 89/89 mutations caught; both controls passed (85 passed each); `all_ok: true` |
| My own extra mutations (8) | 4 caught. 4 survived: 2 are redundant, layered except-clauses, 1 is my proposed relaxation, and 1 is a test gap (finding 3) |

## R1–R8

| Item | Verdict | Evidence (file:line) and independent probe |
|---|---|---|
| **R1** Partial prediction-role rerun | **PASS** | **Code.** Script L632–635: `if not expect_predictions or any(results[k]["prediction_sha256"] != v for k, v in expect_predictions.items())` compares only the roles present. An empty dict is refused. `_earlier_predictions` L690–697 collects each role's parquet on its own.<br>**Test.** `test_rerun_after_partial_or_unrecorded_attempt[...sensitivity.parquet]` (test L661–682) runs both an identical rerun and a shifted one.<br>**Mutation.** "rerun compares the whole set" is caught.<br>**Probe P-R1a.** Only the sensitivity parquet was left: expected roles = `['sensitivity']`; shifted rerun refused ("rerun predictions differ"); identical rerun completed.<br>**Probe r1c.** Both parquets were left and the rerun differed only in the sensitivity predictions: refused. |
| **R2** Complete `<out>`, no finished ledger record | **PASS** | **Code.** Script L685 looks in `m["out"]` first, then `m["out"] + ".partial"`.<br>**Test.** `test_rerun_after_partial_or_unrecorded_attempt[.record.json]` (L661–682) checks that `<out>` exists and `.partial` does not, then that a shifted rerun is refused. If the code looked only in `.partial`, `expect` would be None and the shifted rerun would pass, so the test would fail.<br>**Mutation.** "earlier outputs looked for only in .partial" is caught (1 failed).<br>**Probe P-R2.** State `{out: True, partial: False}`; shifted rerun refused; identical rerun completed. |
| **R3** Unreadable earlier artefacts | **PASS** | **Code.** Script L670–680 wraps `_earlier_predictions` and turns `OSError`/`ValueError`/`KeyError`/`TypeError`, and any other `Exception`, into `PreflightError("cannot read what the earlier attempt left …")`. This runs inside `check_ledger` (L714), before preflight and before any marker is written.<br>**Probes.** Each of these gave a clean `PreflightError`, not a traceback: truncated parquet (`ArrowInvalid`), parquet without the prediction columns, empty marker, malformed marker JSON, marker that is a JSON list, marker without `out`, `out: null`, corrupt metrics JSON, metrics without `prediction_sha256`, and a marker path that is a directory.<br>**Test.** `test_unreadable_earlier_artefacts_refuse_clearly` covers the truncated parquet only (finding 4). |
| **R4** Model-loaded provenance note | **PASS** (the optional part is not done: finding 5) | **Code.** Script L607–609 writes `<marker>.model_loaded.json` right after `load_frozen_model` returns (hash, version, origin, names and trees all checked). `ledger_markers` (L666–667) excludes `*.model_loaded.json`, even though `LEDGER_GLOB` would match it.<br>**Probe P-R4.** Scoring failed after the load (non-deterministic booster). The ledger then held the marker plus `.model_loaded.json`, and `ledger_markers` returned only the marker. A rerun with `--rerun` was allowed and completed.<br>**Probe P-R4b.** After a tree-count refusal, no note was written.<br>**Mutations.** "model-loaded note not written" is caught. My mutation "ledger counts the note as a marker" is caught (5 tests fail), and so is "note written before load". |
| **R5** Frozen modules resolve to their pinned files | **PASS** (residual: finding 1) | **Code.** Script L408–410, inside `preflight`, before the interface check and long before the model load: `os.path.realpath(mod.__file__) != os.path.realpath(pinned path)` → fail, for C2A, M2A, T2B and A2A.<br>**Test.** `test_imported_frozen_modules_are_the_pinned_files` uses `expect_stop`, so it also asserts that the model was not loaded.<br>**Mutations.** The runner's mutation is caught, and so are my two narrower ones (only C2A checked; check disabled).<br>**Probe r5 / mirror_a.** I placed a sourceless `phase_2a_common.pyc` in `scripts/audit/` of a mirror. It shadowed the real module (`__file__=…/audit/phase_2a_common.pyc`) and the script refused it with "is not the pinned file". |
| **R6** Interpreter-independent LightGBM-origin test | **PASS** | **Test.** Test L494 matches `"not the installed distribution\|distribution not installed"`. The unit test `test_module_origin_check` (L500–509) passes `dist_root` explicitly.<br>**Runs.** 85/85 under `/usr/local/bin/python` (no LightGBM), 85/85 under the execution interpreter (LightGBM 4.7.0 metadata, never imported). |
| **R7** Output schema and dry-run evidence | **PASS** | **Schema.** `phase_2d_scoring_output_schema.json` (v 2d.2) covers the following:<br>• `output_folder`: the `<out>.partial` folder renamed to `<out>` after `phase_2d_outputs_sha256.csv`, and refusal if either exists.<br>• `ledger`: the started marker, the `model_loaded_note`, the finished record, and the three rules, including roles-present and unreadable-artefact refusal.<br>• run-record `required_keys`: `prediction_sha256`, `context`, `rerun_expected_predictions`, `earlier_markers`, `rerun_reason`, `ledger_marker`.<br>• `execute_only_keys`: `lightgbm_module_file`, `python_executable`.<br>`test_output_schema` checks the schema against a real fixture run.<br>**Dry run.** `phase_2d_dryrun_preflight.json` records `script_sha256 = cb713e69…2674`, equal to the committed script hash. It also records `python_executable` = the execution interpreter, `lightgbm_imported: false`, `all_preflight_checks_pass: true`, and 18 inputs. The input manifest records the same script hash and interpreter. |
| **R8** Real model cannot bypass the ledger | **PASS** | **Code.** Script L605–606: `run_scoring` with `booster_factory=None` and no `ledger_marker` fails before `load_frozen_model`, so before `import lightgbm`. `one_time_run` L727–728 requires the git-gate record.<br>**Test.** `test_model_loaded_note_and_ledger_required_for_real_model` and `test_lightgbm_module_version_checked_at_load`.<br>**Mutations.** "real model scorable without the ledger" and "without the git gate" are both caught.<br>**Probe P-R8.** Calling `run_scoring` directly and `one_time_run` without git were both refused, and `lightgbm` was not in `sys.modules` afterwards. A deliberately forged `token.record["ledger_marker"]` does reach the import (finding 6). This is outside the CLI contract. |

## Protocol v1.0 behaviour (unchanged)

| Protocol item | Status | Evidence |
|---|---|---|
| Prediction = max(exp(log(ha_init)+raw), 1) | Unchanged | Script L472–474 and L477–484 (float32 matrix, `raw_score=True`). Test L292–298 checks it against the `T2B.predict` source. |
| HA reference = stored ha_init floored at 1; chain segment×hour → segment → pace, min count 3 | Unchanged | L113–114. `check_ha` L350–367 recomputes with `M2A.ha_predict(F, HA_CHAIN, 3)` (frozen `ha_predict` L80–93 already floors at 1) and requires equality at float32, identical levels, and finite values ≥ 1. The reference is `np.maximum(ha, 1.0)` at L481. `M2A.ha_init` L263–265 uses the same chain and count. |
| Metric `phase_2a_common.interval_metrics` | Unchanged | L487–488. Violation uses `C2A.violation`. |
| Bootstrap `phase_2a_final_audit.route_bootstrap`, B=2000, seed 2026, clusters = label route_id | Unchanged | L115 and L495–498 (`route_code` = `D.route_id`). Test L301–323 checks the call arguments and that clusters are row-aligned with the label routes. |
| Full population 3,302,804, no row removed | Unchanged | EXPECTED L103. `check_population` L257–278. Scoring-time re-check L620–621. `analysis` uses all rows, and breakdowns must cover every row (L510). |
| Subgroups and counts | Unchanged | L106–109 and L118–126 (`upper <= 0` uses `<=`). Re-checked at scoring L501–503. Dry-run counts match. |
| Six breakdowns | Unchanged | L127: service_date, quality_tier, route_confidence, ha_level, cutoff_hour_ist, non_positive_lower; `dropna=False`. |
| Sensitivity on 2026-12-03 features, labelled | Unchanged | L612 (`features_alternative` → "sensitivity"), L629–630 note, history-cap check L325–331. Dry run: primary cap 2026-12-18, alternative cap 2026-12-03. |
| Context labelled not holdout | Unchanged | L552–563 ("CONTEXT ONLY - not holdout results"; validation "(not holdout)"; benchmark "…not holdout"). Built in preflight, before any marker. |
| Pinned repo inputs at HEAD | Unchanged | I hashed all 9 repo-rooted pinned files at 453d2a2 and all match PINNED. The merge 453d2a2 versus e294493 changes only `STATUS.md` and `data/daily/2026-12-25.json`. |

## New findings

1. **[note] A stale-but-valid `__pycache__` .pyc escapes the R5 check, and `python -B` does not stop it.**
   - **What it is.** The R5 check compares `__file__`. Python sets that to the `.py` path even when it executes `__pycache__/<mod>.cpython-313.pyc`, provided the cached header's source mtime and size match.
   - **Probe (mirror_b).** I compiled a changed `phase_2a_common` (same byte length) into `scripts/modelling/__pycache__`, then restored the original source with its original mtime. The `.py` hash still matched the pin, and the fixture run completed using the changed bytecode (`interval_metrics.__doc__` showed the edit).
   - **Why `-B` is not enough.** The execution instructions use `python -B` (instructions L25 and L69), but `-B` only stops writing `.pyc` files; reading them still happens.
   - **What fixes it.** Running with `-X pycache_prefix=<new empty dir>` fixed it (verified: the real source was used). Deleting `scripts/{modelling,modelling_2b,audit}/__pycache__` just before `--execute` would also work.
   - **Risk.** Exploiting this needs deliberate tampering with header fields. The `.pyc` files in the live repo's `__pycache__` are gitignored and are not suspicious. Adding the flag is a cheap operational step, recommended but not blocking.
2. **[note] Two failed attempts that left different role subsets block every later rerun.**
   - **What happens.** Attempt 1 left only the primary parquet. Attempt 2 reproduced it and then left both parquets. Attempt 3 is then refused with "earlier attempts left different predictions" (script L717–718; probe P-R1b).
   - **Why it is acceptable.** This fails closed and needs two failures in a row.
   - **Optional fix.** Merge subsets that agree on their shared roles.
3. **[note] Test gap: the per-role parquet scan.** If `_earlier_predictions` reads only the primary parquet (L691), all 85 tests still pass. Every rerun test uses a booster that shifts both roles. The code itself is correct: probe r1c, a rerun differing only in sensitivity, is refused. To close the gap, add a test whose rerun booster changes only the sensitivity predictions.
4. **[note] R3 tests cover only the truncated parquet.** Empty, malformed, list-shaped or `out`-less markers and corrupt metrics JSON are untested, but my probes show they all produce a clean `PreflightError`.
5. **[note] The optional part of R4 is not implemented.** The rerun's run record does not list which earlier attempts reached the model load. That evidence exists only as `*.model_loaded.json` files in the ledger folder, so the ledger folder must be preserved and committed or archived with the results. The note is also written only after the loaded booster passes the name and tree checks: a booster that was built but then refused leaves no note.
6. **[note] Deliberate Python-level bypasses remain.** A caller can forge `token.record["ledger_marker"]` before calling `run_scoring`, or pass `extra={"git": …}` to `one_time_run`. Either way the code reaches the LightGBM import without a real ledger marker or git gate. These need deliberate in-process code and do not affect the `--execute` CLI path, where `main` L792–801 always runs `verify_git` and `one_time_run`. Acceptable.
7. **[note] The R6 test in the no-LightGBM interpreter exercises only "distribution not installed".** The origin comparison itself is covered by `test_module_origin_check` with an explicit `dist_root`, so there is no loss of coverage.

No blocking or should-fix findings. Protocol v1.0 behaviour is unchanged.

**Operator recommendation (non-blocking).** Before `--execute`:
- add `-X pycache_prefix=$(mktemp -d)`, or delete the three `__pycache__` folders (finding 1);
- confirm that `/home/claude/results/holdout_phase2d` is absent or empty;
- keep the ledger folder with the results (finding 5).

Housekeeping: my probes ran with `-I`, which ignores `PYTHONDONTWRITEBYTECODE`, and this wrote `__pycache__` folders into the review checkout. I deleted them, and `git status --porcelain --ignored` is empty again. No tracked file was touched; HEAD and the script hash are unchanged.
