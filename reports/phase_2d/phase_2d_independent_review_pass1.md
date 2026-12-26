# Phase 2D scoring script: independent review, pass 1

**Verdict: SAFE AFTER LISTED FIXES**

The scoring logic matches protocol v1.0: inputs, hashes, model interface, prediction, HA reference, metric, bootstrap, subgroups and sensitivity. One precondition does not fail closed. The protocol requires the script to be committed and reviewed before it runs (§4), and the script's "reviewed version" gate does not enforce that (finding 1). That gate must be fixed before `--execute`. Findings 2–7 are cheap and should be fixed in the same commit.

Scope: the script at sha256 `8a687dde…5010` (untracked; HEAD = `d96f813`). I did not run `--execute`, import LightGBM, load the model or read real data values. I read only parquet schemas and the model text header. I ran the test suite (44 passed). I also ran 16 extra throwaway mutations against copies of the script in /tmp (synthetic fixtures, mock booster) and a 3.3M-row synthetic scale test with a mock booster.

## Item-by-item

| # | Item | Result | Evidence |
|---|---|---|---|
| 1 | Inputs, hashes, fail closed | **CONCERN** | `PINNED` model/labels/primary/alternative hashes (script L63–66) equal protocol §1 character for character. The protocol hash `c93f5561…` equals the file and `phase_2c_manifest_sha256.csv`. `preflight()` calls `verify_pinned` first (L354), and the model loads only in `run_scoring` (L489). Every data precondition calls `fail()`. **But** `git_state` (L538–541) ignores git return codes, and `--untracked-files=no` lets an untracked script pass. See finding 1. |
| 2 | Protocol version and hash | PASS | Marker `**Protocol version 1.0 (frozen).**` (L54, L174). `--protocol-sha256` is compared with the pin (L557), and the file hash is checked in `verify_pinned`. |
| 3 | Model: frozen, once, after preflight, 4.7.0, same for both, no training | PASS (env caveat) | Token-gated `load_frozen_model` (L381–396), called once (L489). The version pin is at L386. The same `bst` is used in the loop at L492. No train/refit/Dataset calls (static test plus my reading). The header shows `[num_iterations: 790]`, 790 `Tree=` blocks and `pandas_categorical:null`. **LightGBM is not installed in this environment** (`find_spec('lightgbm') is None`). See finding 4. |
| 4 | 27 features, frozen order, float32, no IDs | PASS | `interface_names` checks freeze record == `T2B.BASE_FEATURES`, 27 distinct names, no seg/route/rid (L325–339). The model header equals the names (L362). The float32 schema check is at L269. `F[names].to_numpy(np.float32)` is at L406. Loaded `bst.feature_name()` is checked (L392). |
| 5 | Prediction = `phase_2b_train.predict`; same ha as 2B | PASS | L402 `np.maximum(np.exp(np.log(ha) + raw), 1.0)` is identical to `phase_2b_train.py` predict. `bst.predict(X, raw_score=True)` has no `num_iteration`, as in 2B. The ha is the stored float64 `ha_init` (L408), as 2B uses `R.ha_init` float64 (build_rows). The `check_ha` docstring reasoning is **sound**: `phase_2c_holdout.py` L473–479 computes `R["ha_init"] = M2A.ha_init(R)` on float64 `attach_hist` columns, then casts `BASE_FEATURES` to float32. `ha_init` is stored as `double` (schema checked). A recompute from the float32 columns therefore equals the stored value after float32 rounding: round-to-nearest is monotone, counts are exact, and the 1 s floor commutes with it. The dry run corroborates this. Non-bitwise rows are 3,560 (primary) and 7,751 (alternative), against 3,562 and 7,753 pace-level rows: only the `pace × length` product differs. |
| 6 | HA reference chain | PASS | `HA_CHAIN = ["segment x hour","segment","pace"]`, `HA_MIN_COUNT = 3` (L96–97), equal to `M2A.ha_init`. The reference is `max(stored ha_init, 1)` (L409). It is the model's own init score on the same rows and the same role-specific history. |
| 7 | Metric, violation, full population, flags kept | PASS | `C2A.interval_metrics` (L413) and `C2A.violation` (L420, L445), with frozen code hash-pinned. No row filter anywhere; population re-checked after scoring (L500). Flags, `upper_le_0`, `ha_level`, `ha_init` and identifiers are kept in the prediction frame (L437–447). |
| 8 | Bootstrap | PASS (untested cluster key) | `A2A.route_bootstrap(B, [HA_KEY, MODEL_KEY], 2000, 2026)` with `route_code = D.route_id` (L420–421). The function resamples whole routes and evaluates paired against `historical_average`, with 2.5/97.5 % quantiles. `np.unique` on route strings gives sorted order, the same as 2A's sorted category codes. A mutation that clusters on `run` **survives** the tests (finding 5). |
| 9 | Subgroups and breakdowns | PASS | `SUBGROUPS` (L101–109) match protocol §3D. Counts are hard-coded to 1,582,097 / 729,732 / 649,981 / 340,994 / 3,350 / 16 / 1,452, equal to the reconciliation CSV `status` rows and protocol §2. Status × date is checked against the reconciliation (L257–259). The dry run confirms all of them on real data. `BREAKDOWNS` (L110) cover all six of §3E. |
| 10 | Sensitivity | PASS | The same `bst` and the same `analysis()` run on `features_alternative`, labelled `"sensitivity"` with a note (L509–510). The swap is blocked by the per-role history-cap check (L280–286), the per-role hash and the same-file check (L359). Only `primary_overall` is printed (L565). Nothing selects between the runs. |
| 11 | Outputs, determinism, re-verification | **CONCERN** | New folder, created only after scoring (L514), with exclusive create (L481). Input folders are refused (L469–477). There is a determinism re-predict (L496), a bootstrap reproducibility check (L503) and post-run `verify_pinned` (L513). But one-time-ness is not enforced across output folders (finding 7). Raw and frozen-manifest folders are not protected, and the post-run check does not re-hash the script or the raw/manifest files (notes 3–4). |
| 12 | Gaps, edge cases, tests | **CONCERN** | §3G context is not implemented (finding 6). There is no finiteness check on predictions (finding 2). Breakdown groupby silently drops null keys (finding 3). 13 of 16 extra mutations survive (finding 5). Memory is fine (note 7). |

## Findings

1. **[blocking] The commit/review gate fails open.** The script, the tests, the mutation runner and the schema are all untracked (`git status`: `?? scripts/holdout_2c/evaluation/`, `?? tests/holdout_2d/`, `?? reports/phase_2d/`, `?? scripts/audit/phase_2d_scoring_mutations.py`). `git_state` runs `git status --porcelain --untracked-files=no`, so today it returns `dirty=''` and `--execute` would pass with an uncommitted script. `git_state` also ignores return codes: `S.git_state('/tmp')` returns `('', '')`, so a missing repo or a missing git binary passes. `--script-sha256` is compared with the file itself (L559), which proves nothing about review.
   *Fix:*
   - Check `returncode == 0` on every git call.
   - Require `git ls-files --error-unmatch` for the script, the frozen code, the tests and the schema.
   - Require `git diff --quiet HEAD -- <those paths>`.
   - Require `sha(script) == sha256(git show HEAD:<script path>)`.
   - Add a required `--reviewed-commit` that must equal HEAD.
   - Fail if HEAD is `d96f813` (the script is not in it).
   - Record all of this in the run record.
   - Add a test and a mutation for each part.

2. **[should-fix] No finiteness or range check on model output.** If `raw` holds NaN or inf, `interval_metrics` silently counts NaN as "not covered" and returns `mean_violation_s = NaN`. I checked this directly: pred `[nan, 5]` gave coverage 0.5 and mean violation NaN. *Fix:* in `score()`, `fail` unless `np.isfinite(raw).all()`, `np.isfinite(pm).all()` and `(pm >= 1).all()`. Also `fail` unless `lower <= upper` and both are finite in `check_population`. Dump JSON with `allow_nan=False` so any NaN that gets through stops the run.

3. **[should-fix] Breakdowns can silently lose rows.** `D.groupby(col, observed=True)` has `dropna=True` by default. A null in `non_positive_lower`, `cutoff_hour_ist` or `ha_level` would drop rows from the breakdown with no error. All these columns are nullable in the parquet schema. String columns are safe because `astype(str)` turns nulls into `"nan"`. *Fix:* in preflight, check that the bool flags are dtype `bool` with no nulls, that `cutoff_hour_ist` is an integer type, and that `non_positive_lower == (lower <= 0)`. In `analysis()`, `fail` unless `sum(n)` per breakdown equals `n_labels`. Use `dropna=False`.

4. **[should-fix] LightGBM is unavailable and the pin is checked late.** In this environment `lightgbm` is not installed. `--execute` would run the full preflight and then raise `ImportError`, outside `PreflightError`. That still fails closed, but it costs a run attempt. *Fix:* add `importlib.metadata.version("lightgbm") == "4.7.0"` to preflight. This reads distribution metadata only and imports nothing, so it is safe for the dry run too. Record `lightgbm` and `pyarrow` versions in `rec["environment"]`. Install 4.7.0 before the run, matching the freeze-record environment: numpy 2.5.3, pandas 3.0.5, pyarrow 26.0.1.

5. **[should-fix] Safeguards no test or mutation exercises.** The fixture derives `exp["subgroup_n"]` from the script's own `SUBGROUPS`, which makes it tautological. `test_metrics_equal_direct_frozen_computation` recomputes HA metrics from the script's own `pred_ha` column. I ran extra mutations against copies of the script, and each of these **survived** (44 passed):
   - bootstrap clustered on `run` instead of `route_id`;
   - post-run `verify_pinned` removed;
   - git dirty check removed;
   - raw holdout hash check removed;
   - status × date reconciliation check removed;
   - `check_ha` level check removed;
   - `check_ha` finite / ≥ 1 check removed;
   - LightGBM version pin removed;
   - model re-hash in `load_frozen_model` removed;
   - `upper <= 0` changed to `< 0` in the subgroup;
   - `route_policy` check removed;
   - forbidden-ID-feature check removed;
   - `pred_ha` replaced by a different prediction.

   *Fix:* add tests that:
   - assert the bootstrap frame's `route_code` equals `route_id`;
   - corrupt an input between preflight and the post-run check;
   - corrupt a raw file;
   - break status × date;
   - break `ha_level`;
   - set an `ha_init` below 1 or NaN;
   - inject a fake `lightgbm` module with the wrong `__version__` via `sys.modules`;
   - change the model file after preflight;
   - hard-code fixture subgroup expectations independent of `SUBGROUPS`;
   - assert `pred_ha == max(stored ha_init, 1)`;
   - set `route_policy.variant != "none"`;
   - put `seg` in the freeze-record features.

   Add each as a mutation to `phase_2d_scoring_mutations.py`.

6. **[should-fix] Protocol §3G (context) is not implemented.** Section 3 says all results are computed in one run and all are reported, and G lists the Phase 2B validation figures and the historical-benchmark figures, labelled as validation/historical. The script outputs nothing for G. *Fix:* pin the Phase 2B validation and benchmark result files by SHA-256. Copy their figures, unchanged, into `metrics.json` under `"context"`, labelled `"validation (not holdout)"` and `"historical benchmark (already-examined test dates; not holdout)"`, and add the key to the output schema. If the report step is to supply them instead, state that in the protocol-compliance note.

7. **[should-fix] "Runs once" (§4) is enforced only per output folder.** A second `--execute` with a different `--out` scores again. A rerun after a technical failure is not compared with anything. *Fix:* refuse `--execute` if any `phase_2d_run_record.json` exists under `RESULTS/holdout_phase2d/`, unless `--rerun-after-technical-failure <reason>` and `--previous-run-record <path>` are given. On such a rerun, require `prediction_sha256` to equal the previous one, when there is one.

### Notes

1. `check_ha` proves only internal consistency: stored `ha_init` against the stored float32 history columns. It does not prove the history tables are correct. That evidence is Phase 2C's (history purity). The docstring reasoning is correct (item 5).
2. The HA reference is `max(stored ha_init, 1)`, not a fresh `ha_predict` call. It equals `ha_predict` at float32, and it is the float64 value 2B used. Say this in the report.
3. `check_outdir` protects only the dirname of each `PINNED` entry. Also refuse `RAW_DIR`, the folders listed in the frozen manifests (`routes_phase1_3a`, `arrivals_phase1_3b`, the results root entries) and the repo.
4. Post-run re-verification covers `PINNED` only. Re-hash the script and re-run `verify_raw` and `verify_manifest` too. Record the run-record hash, for example in a small `phase_2d_outputs_sha256.csv` written last. `rec["finished_utc"]` overwrites the preflight finish time, so keep both.
5. Cross-check `freeze_record["model_sha256"]` against the pinned model hash. They are equal now (`7369136956eb…`), but nothing checks it.
6. The frozen-code hashes are verified after the modules are imported. Module-level code runs before its hash is checked, but it fails before any model load, so this is acceptable. Run with `python -B` to rule out stale `.pyc`.
7. Memory and time look fine. In a synthetic 3.3M-row run with a mock booster, `score + prediction_frame + analysis ×2` per role peaked at about 2.5 GB RSS and took about 32 s per role. Each prediction parquet is about 225 MB. The real dry-run preflight took 24 s. The 8 GB machine is adequate. Record peak RSS in the run record.
8. An empty subgroup gives NaN metrics, which `json.dumps` writes as non-standard `NaN`. Fixed counts make this unreachable, but use `allow_nan=False` (finding 2).
9. The determinism check re-predicts only the first 200,000 rows. A full re-predict is cheap (about 1 min) and gives a stronger byte-identity claim.
10. `verify_manifest` skips `repo:` entries, as in Phase 2C. Those repo files are covered by git only once finding 1 is fixed.
11. The bootstrap reproducibility check re-runs the whole `analysis()`, not just the bootstrap. This is correct but doubles the analysis time, which is negligible.
