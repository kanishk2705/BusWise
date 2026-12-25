# Phase 2C — Evaluation readiness report

This report covers the evaluation readiness gate, 25 Dec 2026. The model has not been loaded or scored.

Details and evidence are in `phase_2c_review_corrections.md`. The frozen protocol is in `phase_2c_evaluation_protocol.md` (v1.0).

## Stop-condition answers

| Question | Answer | Evidence |
|---|---|---|
| All six review points resolved? | **Yes** | corrections §1–6 |
| Primary feature file compatible with the frozen model interface? | **Yes.** All 27 features are present, in the frozen order, as float32. No segment or route identifier is an input. Unseen segments use the frozen no-history representation. | `review/phase_2c_feature_schema_audit.json` |
| All joins valid? | **Yes.** 3,302,804 ↔ 3,302,804 rows join one-to-one on `holdout_rid`, for both feature files, with 0 orphans and 13 key fields equal. The history tables are identical to a recompute from frozen labels only. All real-time sources were available by their cutoff. | `review/phase_2c_feature_join_audit.json` |
| Statuses and counts reconcile? | **Yes.** 11 rules give 7 statuses. 672,744 / 672,744 runs re-derive to their recorded status and reason. Status counts sum to 672,744. Label counts by status match the label file (3,302,804). Non-label runs have 0 labels. | `review/phase_2c_status_reconciliation.csv` |
| Replay residual bounded and reproducible? | **Yes.** The rerun matches byte for byte (146/146 files). Out of 733,743 matched frozen labels there are 68 bound differences (0.0093 %, \|Δ\| ≤ 120 s), 2 availability-time-only differences and 2 extra labels, all enumerated. | `review/phase_2c_replay_residual_audit.*` |
| All tests and mutations pass? | **Yes.** In a clean worktree at a81decf: **156 passed, 1 skipped, 0 failed** across all Phase 1.2–2C test folders. Mutations: Phase 2C 28/28 caught with 14/14 controls passing; review 25/25 caught with 11/11 controls passing. The first attempt of the 2C mutation step stopped with a usage error, because the runner omitted `--out`. The runner was fixed (256d95b) and both mutation steps were rerun in a clean worktree. This is documented in the log. | `review/phase_2c_review_test_execution.log`, `review/phase_2c_review_mutation_results.json` |
| Protocol frozen? | **Yes.** v1.0 was committed in a81decf before any model load. Its SHA-256 is in the manifest. | `phase_2c_evaluation_protocol.md` |

## Test suite (clean worktree, commit a81decf)

| Folder | Result |
|---|---|
| tests/holdout_2c (18 Phase 2C + 14 review) | 32 passed |
| tests/modelling_2b | 17 passed |
| tests/modelling (2A) | 29 passed |
| tests/traveltimes (1.3C) | 14 passed |
| tests/arrivals (1.3B) | 23 passed |
| tests/routes (1.3A) | 24 passed, 1 skipped (as before) |
| tests/stops (1.2) | 17 passed |
| phase_2c_mutations.py | 28/28 mutations caught, 14/14 controls passed |
| phase_2c_review_mutations.py | 25/25 mutations caught, 11/11 controls passed |

The review mutations cover:
- status priority errors, including a caution run promoted to strong;
- a non-label run that produces labels, a dropped run, and a duplicated run;
- ambiguous labels turned into strong;
- partial labels turned into full trips or into strong;
- a bucket batched by a single date, a re-extracted bucket, and a label file that does not match the extraction;
- a changed frozen length, a positive substitute for a non-positive length, and a missing non-positive flag;
- `seg` passed as a model feature, a renamed column, and a float64 dtype;
- invented history for an unseen segment;
- missing, duplicated, or wrongly joined feature rows;
- holdout labels in the pooled history;
- a future upstream source;
- a protocol cutoff that was changed.

## Corrections to earlier Phase 2C statements

1. **Replay residual.** The earlier report said "68 differences + 2 extra labels". The full residual is 68 bound differences, 2 availability-time-only differences and 2 extra labels.
2. **Non-positive segments.** The earlier report implied that only 2 negative-length segments were known in the frozen data. In fact all 62 non-positive segments have frozen-period labels: 14,265 labels, 45 of them with upper ≤ 0.
3. **Config wording.** The config text said "seven explicit statuses" and listed eight entries. There are 7 statuses produced by 11 rules. This is now documented in config v2c.2, with no behaviour change.

## Problems found while doing this work

- **Batch-sensitivity comparison.** It first compared values as text, which counted 44,832 identical label times as different (an integer column against a float column in one bucket-day file). It was fixed to compare numerically and rerun. The extractions were reused. Real result: 44 bound differences and 1 label lost, out of 3,302,804.
- **Replay residual categories.** The residual script first counted the 2 availability-time-only rows as "bounds differ". It was fixed and rerun.

## What was not changed

These were not changed:
- the Phase 2B model;
- the frozen Phase 1.3 and 2A artefacts;
- the raw holdout files;
- the holdout labels and feature files, which keep their manifest hashes;
- every earlier Phase 2C output.

No row was deleted.

## Next step (after ChatGPT's approval only)

1. Write the one-time scoring script as protocol §4 requires.
2. Have it reviewed.
3. Run it once.
