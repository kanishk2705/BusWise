# Phase 2D: one-time holdout scoring script, review package

**Status: prepared and reviewed. Not executed.** No model was loaded, no LightGBM module was imported, and no holdout prediction or metric exists.

The script is `scripts/holdout_2c/evaluation/phase_2d_scoring_script.py`. It implements Phase 2C evaluation protocol v1.0, which is frozen (SHA-256 `c93f5561…bdb480`, committed in a81decf).

Three independent review passes were run by separate review agents that did not write the code:

| Pass | Verdict | Report |
|---|---|---|
| 1 | Safe after listed fixes. One blocking finding: the commit/review gate failed open. | `phase_2d_independent_review_pass1.md` |
| 2 | Safe after listed fixes. No blocking finding; rerun-path and context items remained. | `phase_2d_independent_review_pass2.md` |
| 3 | Safe after listed fixes. N1–N10 confirmed; R1–R8 were small rerun, provenance and staleness items. | `phase_2d_independent_review_pass3.md` |

Every finding from passes 1, 2 and 3 was fixed in code. Each fix has a test and a mutation, apart from three: N9 (ledger) is documented as a limitation, the `python -B` note is handled in the execution instructions, and the dry run was re-run as N6 asked (§10).

## 1. Protocol-to-code traceability

| Protocol v1.0 | Requirement | Implementation | Tests / mutations |
|---|---|---|---|
| §1 | Frozen model, labels and primary/alternative features, with the hashes written in the protocol | `PINNED` (model, labels, features_primary, features_alternative); `verify_pinned` | `test_script_pins_the_protocol_hash_and_paths_recorded_in_the_protocol`, `test_every_pinned_role_is_checked`; mutation "input hash check skipped" |
| §1 | 27 features in frozen order, as a float32 matrix, with no segment or route ID | `interface_names` (freeze record == `BASE_FEATURES`, 27 distinct, forbidden IDs, route policy `none`, model hash); `model_header_names`; parquet float32 check in `load_features`; `score` (`F[names].to_numpy(np.float32)`) | `test_feature_order_mismatch_stops`, `test_model_header_mismatch_stops`, `test_feature_dtype_mismatch_stops`, `test_freeze_record_fields_checked`; seven mutations |
| §1 | Prediction `max(exp(log(ha_init) + raw), 1)`, exactly as `phase_2b_train.predict` | `prediction`; `score` | `test_prediction_formula_is_phase_2b_predict` (static and numeric), `test_ha_reference_is_stored_ha_init_floored`; mutations "prediction floor removed" and "prediction without HA init" |
| §1 | Re-verify all hashes, the raw holdout files and the frozen Phase 1.3 manifests before the model loads; stop on any mismatch | `preflight`: `verify_pinned`, `verify_protocol`, `verify_manifest` ×3, `verify_raw`; re-verified after scoring | `test_hash_mismatch_stops_before_model_load`, `test_frozen_manifest_and_raw_changes_stop`, `test_raw_file_change_stops`, `test_post_run_reverification_*` |
| §2.1 | Primary cap 2026-12-18; the 2026-12-03 file is for sensitivity only and is never used to choose a result | `check_history_cap` (H = min(date, cap) for each role); same-file check; both analyses always computed; only the primary result printed | `test_primary_and_alternative_cannot_be_interchanged`, `test_same_file_for_both_roles_stops`, `test_results_carry_their_own_inputs`; mutation "sensitivity scored on primary features" |
| §2.2 | All 3,302,804 labels, flags kept, no removal | `check_population`, population re-checked after scoring, no filter anywhere, flags in the prediction frame | `test_changed_label_population_stops`, `test_metrics_equal_direct_frozen_computation`; mutation "post-hoc exclusion of upper <= 0 rows" |
| §2.3 | Unseen segments kept with the frozen fallback and reported separately | `unseen_segment_history` subgroup; `check_ha` confirms the stored HA level equals the frozen chain | subgroup count tests |
| §2.4 | Metric `phase_2a_common.interval_metrics`; violation unchanged | `metric_pair` → `C2A.interval_metrics`; `C2A.violation`; frozen code hash-pinned | `test_frozen_metric_and_bootstrap_are_called_with_protocol_settings`; mutation "non-frozen metric" |
| §3A | Model on the full population | `analysis(...)["overall"]` | as above |
| §3B | HA reference: segment × hour → segment → pace, minimum count 3, same rows and history | `HA_CHAIN`, `HA_MIN_COUNT`; reference = stored `ha_init` floored at 1, which `check_ha` verifies against `M2A.ha_predict` | `test_ha_init_must_equal_frozen_chain`, `test_ha_level_checked`, `test_nan_ha_value_stops`; mutations on chain, count, level and finiteness |
| §3C | Paired route-cluster bootstrap with `phase_2a_final_audit.route_bootstrap`, B = 2,000, seed 2026, routes resampled with all their rows, 95 % intervals and differences against HA | `analysis` → `A2A.route_bootstrap(B, [HA, model], 2000, 2026)`, cluster = label `route_id`; reproducibility re-check | bootstrap spy test (B, seed, n and cluster equal to the label `route_id`); mutations "B", "seed" and "clustered on run" |
| §3D | Subgroups: strong, caution, partial, ambiguous, non-positive geometry (and its 16 upper ≤ 0 rows), unseen history | `SUBGROUPS`; counts checked in preflight against `EXPECTED` and the frozen reconciliation, and again at scoring | `test_incorrect_subgroup_counts_stop`, `test_status_relabel_stops`, `test_status_by_date_reconciliation_checked`, `test_expected_counts_are_the_frozen_reconciliation`, `test_upper_le_0_subgroup_uses_le` |
| §3E | Breakdowns by date, quality tier, route confidence, HA level, hour and non-positive lower | `BREAKDOWNS`; `dropna=False`; each breakdown must cover every row | `test_breakdowns_cover_every_row`; two mutations |
| §3F | Sensitivity: A–D repeated with the alternative features and labelled as such | the same `analysis` with the same model on `features_alternative`, with a note | `test_results_carry_their_own_inputs` |
| §3G | Context: Phase 2B validation and historical-benchmark figures, labelled and never presented as holdout results | `context`: pinned files copied as exact CSV text, labelled "not holdout", built in preflight | `test_context_copied_and_labelled`, `test_context_is_the_exact_csv_text`; mutations "context rounded" and "context not labelled" |
| §4 | Script committed and reviewed before it runs | `verify_git`: HEAD == `--reviewed-commit`; 13 files tracked and unchanged; tracked worktree clean; no untracked files under scripts/ or tests/; script equals its blob at HEAD; `--script-sha256`, `--protocol-sha256` | `test_git_gate*`, `test_execute_*`; eight mutations |
| §4 | Runs once | ledger in `results/holdout_phase2d`: a started marker is written after preflight and before the model load, and a finished record at the end; a second run is refused; a re-score after a finished run is refused | `test_runs_once_across_output_folders`, `test_rerun_refused_after_a_finished_run`, `test_failure_before_model_load_leaves_no_marker` |
| §4 | No change after any output is seen | everything is fixed by constants and pinned inputs; there are no tunable options | static test `test_script_cannot_train_refit_or_tune` |
| §4 | A technical rerun must give byte-identical predictions | the rerun needs a reason; predictions are compared automatically with any predictions an earlier attempt left (metrics file, or prediction parquets in `<out>` or `<out>.partial`) | `test_rerun_must_reproduce_predictions_left_by_a_failed_attempt` (two failure points), `test_rerun_after_partial_or_unrecorded_attempt` (primary parquet only; complete output without a finished record), `test_unreadable_earlier_artefacts_refuse_clearly`; six mutations |
| §4 | Outputs hashed and committed unchanged | `phase_2d_outputs_sha256.csv` written last; outputs written to `<out>.partial` and renamed only when complete | `test_output_schema`, rerun test (asserts no final folder after a failure); mutation "outputs not written atomically" |

## 2. Inputs (exact paths and hashes)

The full list is in `phase_2d_scoring_input_manifest.json`: 18 pinned files, 117 files through the frozen Phase 1.3 manifests, and 12 raw holdout files. The main ones:

| Role | Path | SHA-256 |
|---|---|---|
| protocol v1.0 | reports/phase_2c/phase_2c_evaluation_protocol.md | c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480 |
| model | results/modelling_phase2b/final/refit_A/model.txt | 7369136956eb8e02f72aba6977dd0b7be3735107bc46e4498bdd9355415d208d |
| labels | results/holdout_phase2c/tables/phase_2c_holdout_labels.parquet | 41c77fb0568c5464e637c755efc1157ad9abacc150fc73260b9c7bd268a00b1b |
| primary features (cap 2026-12-18) | work/p2c/holdout_feature_rows_primary.parquet | 3fcea8a6971b9dc963147e4f87a4c84a8a357f1dc1928823e9bf6c2f47a7e5bf |
| sensitivity features (cap 2026-12-03) | work/p2c/holdout_feature_rows_alternative.parquet | f48a3875093f90428ee2207904dff2410553984b4de7839f8915273d259d04c8 |
| freeze record | reports/phase_2b/freeze/phase_2b_freeze_record.json | 4cacc43ee2b4568b458830f5c7693263afc38889c501255d81854fb034dace4e |
| reconciliation | reports/phase_2c/review/phase_2c_status_reconciliation.csv | 646a3fb023edb4c37baba4d6183ef51fed58e2d68be8938f41b06e9c5b659009 |

The frozen code is also pinned: `phase_2a_common.py`, `phase_2a_models.py`, `phase_2b_train.py` and `phase_2a_final_audit.py`. So are the Phase 2B config, the raw hash list, the three Phase 1.3 manifests and the two context tables.

## 3. Model loading order and safeguards

1. **Execute gate** (in `main`):
   - the protocol hash argument;
   - the script hash argument;
   - the default results root;
   - `verify_git`.
2. **`one_time_run`**:
   - the real booster is refused without a git record;
   - the ledger is checked (no earlier marker, or a documented technical rerun, and never after a finished run);
   - the output folder is checked: it must be new (as must `<out>.partial`), lie outside every input, raw, frozen-manifest and repo folder, and not be the ledger folder.
3. **`preflight`** runs every check above, including the 3G context and the LightGBM 4.7.0 distribution check, which reads metadata without importing the package. Only `preflight` can create the `PreflightPassed` token.
4. **Started marker** is written to the ledger.
5. **`load_frozen_model(token, …)`**, called once:
   - the token is required;
   - the model file is re-hashed;
   - `import lightgbm`, `__version__ == 4.7.0`, and the module file must lie in the installed distribution (no shadowing);
   - `Booster(model_file=…)`;
   - the imported frozen modules must be the pinned files (checked in preflight);
   - feature names equal the frozen 27;
   - 790 trees.
   - a `.model_loaded.json` note goes to the ledger right after the load; the real model can be scored only through `one_time_run` (ledger marker required).
6. **Scoring** of primary then sensitivity with the same booster, each followed by a full re-predict determinism check.
7. **Post-run re-verification** of all pinned inputs, the frozen manifests, the raw files and the script itself.
8. **Writes** go to `<out>.partial`, which is then renamed to `<out>`. A finished record is written to the ledger last.

The script contains no training, refit, update or cv call. A static test forbids these, and `import lightgbm` appears exactly once, inside `load_frozen_model`. The dry run never reaches the model loader.

## 4. Feature construction and prediction

Features are read from the pinned Phase 2C feature file. The script does not rebuild them. Rows are sorted by `holdout_rid` and joined one-to-one to the labels, with 12 key fields compared. The model matrix is `F[BASE_FEATURES].to_numpy(np.float32)`, as in `phase_2b_train.build_rows`.

- `raw = Booster.predict(X, raw_score=True)`. As in Phase 2B, no `num_iteration` is passed.
- `pred = max(exp(log(ha_init) + raw), 1)`.

`ha_init` is the stored float64 value. Phase 2C computed it with `M.ha_init` on the float64 history columns before the float32 cast, which is exactly what Phase 2B did. A recompute from the stored float32 columns agrees at float32 precision, and the HA level agrees exactly. On the real data, the rows that are not bitwise equal (3,560 primary and 7,751 sensitivity) are a subset of the 3,562 and 7,753 pace-level rows. The HA reference is `max(ha_init, 1)`, the model's own init score.

This check shows internal consistency only. The evidence that the history tables are correct is Phase 2C's history-purity audit.

## 5. Metric and bootstrap

- **Metric:** `phase_2a_common.interval_metrics(pred, lower, upper)` for every row set, using the frozen violation `max(lower − pred, 0, pred − upper)`. Mean violation and coverage are reported separately. The other fields are secondary.
- **Bootstrap:** `phase_2a_final_audit.route_bootstrap(D, ["historical_average", "lightgbm_interval_phase2b"], 2000, 2026)`. Clusters are the label `route_id`, and resampled routes keep all their rows. The paired 95 % intervals cover mean violation, coverage and the differences against HA. The bootstrap is run twice and must match exactly.
- **JSON:** written strictly (`allow_nan=False`). Non-finite model output stops the run.

## 6. Subgroups and expected counts

Every count is checked in preflight and again at scoring.

| Subgroup | Definition | Expected |
|---|---|---:|
| strong | attachment_status == strong_attachment | 1,582,097 |
| caution | == acceptable_with_caution | 729,732 |
| partial | == partial_run | 649,981 |
| ambiguous | == ambiguous_attachment | 340,994 |
| non-positive geometry | flag_nonpositive_segment_length | 3,350 |
| of which upper ≤ 0 | and travel_time_upper_s ≤ 0 | 16 |
| unseen history | segment_unseen_in_frozen_rows | 1,452 |
| all | — | 3,302,804 |

Status × date counts must also equal the 24 non-zero rows of the frozen reconciliation, and date totals must equal the six frozen daily counts. The breakdowns (date, quality tier, route confidence, HA level, hour, non-positive lower) are descriptive.

## 7. Primary/sensitivity separation

- Each role has its own pinned hash.
- The files must differ.
- Each file's `H` column must equal min(service_date, role cap): 2026-12-18 for primary, 2026-12-03 for sensitivity. Swapping the files stops the run.
- Results carry their own feature hash, cap and prediction hashes.
- The sensitivity block carries "SENSITIVITY ANALYSIS … never used to choose or replace it".
- The console prints only the primary overall result.

## 8. Output schema and reproducibility controls

The schema is in `phase_2d_scoring_output_schema.json`. The output folder holds:
- two prediction parquets, each with 3,302,804 rows, identifiers, flags, bounds, `ha_init`, raw score, predictions and violations;
- `phase_2d_holdout_metrics.json` (primary, sensitivity, context);
- `phase_2d_holdout_metrics_long.csv`;
- `phase_2d_run_record.json`, with every check result, both preflight times, the git record, the module file, the interpreter, versions, peak RSS and the prediction hashes;
- `phase_2d_outputs_sha256.csv`, written last.

The reproducibility controls are:
- a full re-predict must be identical;
- the bootstrap is run twice and must match;
- inputs are re-verified after scoring;
- a technical rerun must reproduce any predictions an earlier attempt left;
- on fixtures, two independent builds give byte-identical metrics files.

## 9. Tests and mutations

The tests use synthetic fixtures, a mock booster and static inspection. They never load the model, never import LightGBM and never read the real data.

- `tests/holdout_2d`: **85 passed**.
- Mutation runner: **89 of 89 mutations caught, and 2 of 2 unmutated controls pass**. Each mutation edits a copy of the script to break one safeguard or protocol rule, and the test suite must fail against it. Results are in `phase_2d_scoring_mutation_results.json`, together with the script and test hashes.
- **Clean-worktree suite**, all phases, at commit dd10a07 (`phase_2d_scoring_preflight_tests.log`). The model was never loaded. The suite finished with **241 passed, 1 skipped, 0 failed**:

  | Suite | Result |
  |---|---|
  | holdout_2d | 85 |
  | holdout_2c | 32 |
  | modelling_2b | 17 (1 warning) |
  | modelling (2A) | 29 (3 warnings) |
  | traveltimes | 14 |
  | arrivals | 23 |
  | routes | 24, 1 skipped |
  | stops | 17 |

  The skip is the existing opt-in slow test (`BUSWISE_SLOW=1`). The 4 warnings are the known `RuntimeWarning` in the frozen AFT gradient test (`phase_2a_models.py:166`) and an sklearn convergence warning; none is new. All mutation runs passed: Phase 2C 28/28 (14/14 controls), Phase 2C review 25/25 (11/11 controls), and Phase 2D 89/89 (2/2 controls).

## 10. Real-data dry run (model not loaded)

`--dry-run` was run on the real inputs with the execute interpreter, and every preflight check passed. The run checked:
- 18 pinned inputs;
- 117 frozen-manifest files;
- 12 raw files;
- population, status, date and subgroup counts;
- both joins one-to-one;
- both history caps;
- the HA chain for both files;
- the context;
- the LightGBM 4.7.0 distribution present.

It recorded `lightgbm_imported: false`, took about 25 s and peaked at about 2.9 GB. The record, with the script hash and interpreter, is in `phase_2d_dryrun_preflight.json`.

## 11. Unresolved concerns and limitations

1. **The ledger guards against accidental re-scoring, not deliberate re-scoring** (pass-2 N9). The marker files live in the results folder and are not tracked by git, so someone who deletes them can run again. The lasting record is the committed output hashes and the journal. `--execute` refuses a non-default `BUSWISE_RESULTS`.
2. `check_ha` proves the stored HA values are consistent, not that the history tables are correct. The latter is Phase 2C's evidence.
3. The frozen modules are imported before their hashes are verified. This still happens before any model load, so it is acceptable. Run with `python -B` to avoid stale bytecode.
4. **Memory:** pass 2 measured about 4.2 GB peak on a full-size synthetic run with a mock model, and the real preflight peaks at about 2.9 GB. Booster prediction on 3.3 M rows × 790 trees adds roughly the matrix size. This should fit the 8 GB machine, with peak RSS recorded. If the run dies from lack of memory, that is a technical failure and the documented rerun path applies.
5. Pass 3's R1–R8 were fixed as follows:
   - **R1:** a rerun compares every role an earlier attempt left, so an attempt that wrote only the primary parquet no longer blocks an identical rerun.
   - **R2:** a test now covers a complete output folder whose finished ledger record is missing.
   - **R3:** unreadable earlier artefacts stop the run with a clear refusal.
   - **R4:** the model-loaded note.
   - **R5:** imported frozen modules must be the pinned files.
   - **R6:** the LightGBM-origin test no longer depends on which interpreter runs it.
   - **R7:** the schema was refreshed to 2d.2, and the dry run was re-run on the committed script.
   - **R8:** `run_scoring` with the real model requires a ledger marker.
6. A failure after the started marker but before any prediction (for example, during model load) needs `--rerun-after-technical-failure`. That rerun has nothing to compare against, which is correct because no prediction was produced.
