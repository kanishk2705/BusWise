# Phase 2C — Independent review corrections

This document answers the six points of the Phase 2C independent review, 25 Dec 2026.

Scope and constraints:
- Nothing frozen was changed. The Phase 2B model was **not loaded, scored, refitted or retrained**.
- The holdout labels and feature files were **not regenerated**. Every number below comes from audit scripts that only read the delivered outputs and the frozen artefacts:
  - `scripts/holdout_2c/phase_2c_review_audit.py`
  - `phase_2c_replay_audit.py`
  - `phase_2c_batch_sensitivity.py`
- The review outputs are in `reports/phase_2c/review/`.

One documentation amendment was made: config `2c.1 → 2c.2`, described in §1. No behaviour changed.

Two statements in the earlier Phase 2C reports are corrected here: the replay residual count in §2, and the frozen history of the non-positive segments in §4.

## 1. Attachment statuses: 7 statuses, 11 rules

**What the reviewer found.** The config text said "seven explicit statuses", but its `order` list had eight entries.

**Why the counts differ.** There are **7 final statuses**. They are produced by **11 ordered decision rules** in `phase_2c_holdout.attachment_status`, and the first rule that matches wins. Two statuses come from more than one rule:

- `rejected_data_quality`: R01 (route missing, or all points invalid) and R05 (mixed direction).
- `unmatched_run`: R02 (no frozen reference), R03 (reverse), R04 (off path) and R07 (no pattern match).

**How the 2c.1 list relates to the code.** The list condensed R02–R04 and R07 into one "unmatched" entry, placed before R05 and R06. The code instead evaluates R07 after R05 and R06. Both orders give identical statuses, because the conditions cannot overlap:

- the 1.3B pattern association exists only for full and partial runs;
- R05 and R06 concern mixed and short runs.

The audit confirms there is no overlap: **association present for mixed or short runs = 0**.

**Amendment (config v2c.2).** The config now lists the exact 11-rule table (`decision_rules_canonical`), with a change-log entry marked `behaviour_changed: false`. The 2c.1 list is kept as written.

**Re-derivation check** (`phase_2c_status_reconciliation.csv`). Each run's status was re-derived from its recorded evidence using the canonical rules:

- 672,744 candidate runs, all with unique IDs;
- every run has exactly one status and one reason, and matches at least one rule;
- the re-derived status equals the recorded status for **672,744 / 672,744** runs;
- the reason text is that of the first matching rule for **672,744 / 672,744** runs.

**Rule competition.** The only rule whose condition was true but lost to an earlier rule is R11: 121,178 runs that R10 took first. That is the intended strong-versus-caution split.

**Count reconciliation.**

| Status | Runs | Passage labels | Rule(s) |
|---|---:|---:|---|
| strong_attachment | 121,178 | 1,582,097 | R10 |
| acceptable_with_caution | 62,886 | 729,732 | R11 |
| partial_run | 101,708 | 649,981 | R09 |
| ambiguous_attachment | 38,601 | 340,994 | R08 |
| unmatched_run | 84,734 | 0 | R02 29,494; R03 5,196; R04 42,480; R07 7,564 |
| insufficient_gps_evidence | 263,497 | 0 | R06 |
| rejected_data_quality | 140 | 0 | R01 0; R05 140 |
| **Total** | **672,744** | **3,302,804** | |

- Label-producing runs: 324,373. Of these, 300,134 actually yielded at least one passage label.
- Ambiguous runs: 38,601, of which 35,725 have labels. Ambiguous labels: 340,994.
- Unmatched, insufficient and rejected runs with any label: **0**. None of these runs appears in the label file.
- Per-status label counts in the label file equal the per-run counts.
- Daily counts by status are in the same CSV.

**Tests.** Exclusivity, priority and reconciliation are tested in `test_phase_2c_review.py`. The priority test runs synthetic edge cases (for example, R01 beating R02 and R05, and a tied partial run becoming ambiguous) through **both** the pipeline's own `attachment_status` and the canonical rule table.

## 2. Replay residual and batch processing

### Frozen code

The 1.3A, 1.3B and 1.3C scripts and configs, and `discover_stops.py`, are unchanged since the Phase 2B final commit 250c5e4. The 1.3C files also match their 1.3C manifest hashes. No Phase 2C commit touches them (`phase_2c_replay_residual_audit.json`).

### Replay reproducibility

The 16–17 Dec replay was rerun from scratch into a second, independent folder:
- **146 of 146** output files are byte-identical;
- the comparison summary and the differences file are identical.

So the residual below is deterministic, not run-to-run noise.

### Residual, enumerated in `phase_2c_replay_residual_audit.csv`

Denominator: the **733,743 frozen 1.3C passage labels of 16–17 Dec**. All of them are matched in the replay; none is missing.

| Category | Labels | Share |
|---|---:|---:|
| identical bounds | 733,675 | 99.9907 % |
| bounds differ | **68** | 0.0093 % of the 733,743 |
| bounds identical, only `label_available_ts` differs | **2** | |
| labels only in the replay | **2** | 0.0003 % of the 733,745 replay labels |

**Correction to the earlier report.** It reported "68 differences plus 2 extra labels". The complete enumeration is **68 bound differences + 2 availability-time-only differences + 2 extra labels**. The two availability-only rows have identical travel-time bounds.

Size of the 68 bound differences:
- |Δ lower| has median 33 s and maximum 66 s.
- |Δ upper| has median 33 s and maximum 120 s.
- They involve 51 runs on 27 patterns.

They come from the frozen 1.3B association choosing a different GPS point at one stop when the input batch differs (see below). No defect was found, so nothing was regenerated.

### Batch composition (`phase_2c_batch_audit.json`)

- All 16 route buckets were processed with **all six holdout days in one batch**: `days_in_batch = [0..5]` for every bucket.
- Each bucket appears **exactly once** in the extract log, so no day-specific rerun overwrote labels.
- The extract outputs hold 3,302,804 passage rows, equal to the label file.

### Batch sensitivity (diagnostic only; the delivered labels are not replaced)

The extraction stage was rerun with each holdout day **alone** in its batch, using the code unchanged, in temporary folders. Each result was compared with the delivered six-day-batch labels (`phase_2c_batch_sensitivity*.csv/json`).

Comparison against the delivered labels (denominator 3,302,804):

| Result | Labels |
|---|---:|
| Identical | 3,302,759 |
| Bounds differ | 44 (32 runs, 9 patterns) |
| Present only in the six-day batch | 1 (on 20 Dec) |
| Present only in a single-day batch | 0 |

- By day, the differences are: 18 Dec 0, 19 Dec 5, 20 Dec 7, 21 Dec 7, 22 Dec 8, 23 Dec 17.
- |Δ| has median 33 s and maximum 77 s, the same size as the replay residual.

So batch composition moves about **1 label in 73,000**. The delivered labels used one consistent composition: all six days per bucket.

**An error in the comparison itself was found and fixed.** The first comparison matched values as text. One bucket-day file stored the label-available time as float, so 44,832 identical values were counted as different. The comparison now matches values numerically. Only the comparison was rerun; the extractions were reused.

## 3. Ambiguous and partial labels (`phase_2c_ambiguous_partial_audit.csv`)

**Statuses retained.**
- Every label carries its run's status: 3,302,804 / 3,302,804.
- All 340,994 ambiguous labels are flagged `tied`, have ≥ 2 candidate patterns, and are labelled on the first candidate only.
- No tied label carries another status.
- All 649,981 partial labels come from `partial_trip` runs.
- No full-trip label is partial, and no strong or caution label comes from a run that is not a unique full trip. So nothing was silently resolved.

**Common-stop evidence only.** Each endpoint of each ambiguous label was checked against every tied candidate pattern: same GTFS stop, same visit occurrence, measure within 30 m. **1,640,972 checks; 0 endpoints are not common to all tied patterns.**

**No new segments, no bridged stops.**
- Every label sits on a frozen segment, with consecutive orders: 0 non-consecutive pairs.
- The earlier gap-bridging and frozen-segment tests still pass.

**Population kept.** Counts by status × route confidence × date × quality tier are in the CSV (168 count rows plus totals and subgroup summaries). No label was removed.

## 4. Non-positive geometry (`phase_2c_nonpositive_geometry_audit.csv`)

**62 segments carrying 3,350 holdout labels:**
- 60 zero-length segments, where the same GTFS stop ID repeats at consecutive orders (for example stop 1320 → 1320);
- 2 negative-length segments, where the frozen measures decrease (for example 1417|shp_3_178, orders 12→13, stops 5001→4742, −9.9 m).

One row per segment records:
- pattern, route, and from/to orders;
- stop IDs;
- frozen measures and order status;
- frozen length and the label's length;
- label, run and date counts;
- status mix;
- lower and upper bound ranges.

**Checks.**
- Every label length equals the frozen length, and every stop equals the frozen stop.
- No absolute value or positive substitute was used.
- `flag_nonpositive_segment_length` is correct on every label.

**The 16 labels with upper ≤ 0** are listed one per row (`record = label_upper_le_0`). All 16 are on flagged segments.

**Handling.**
- In evaluation the rows stay in the population and are scored like any other, with the frozen violation definition. This matches the Phase 2A and 2B test definitions.
- The Phase 2B exclusion of upper ≤ 0 rows applied to the training likelihood only.
- They are reported as their own subgroup. Nothing was deleted.

**Correction to the earlier validation report.** It implied that only 2 negative segments existed in the frozen data. In fact **all 62 segments had frozen-period labels too**: 14,265, of which 45 had upper ≤ 0. These are therefore not holdout-specific segments.

## 5. Unseen-segment feature compatibility

There are 682 unseen segments with 1,452 labels.

### Schema (`phase_2c_feature_schema_audit.json`)

Three sources of the model interface are **identical and in the same order** (27 features):
- the freeze record;
- `phase_2b_train.BASE_FEATURES`;
- the frozen model file's `feature_names=` header, read as text, with LightGBM never imported.

Both feature files contain all 27 columns, as float32. No feature was added. The segment code `seg` and any route identifier are **not** model inputs. The holdout-only segment codes, which lie above the frozen maximum, therefore never reach the model.

### Fallback

The 1,452 rows are represented exactly as the frozen builder represents a segment without history:
- segment, segment × hour and segment × daytype × hour quantiles are NaN;
- their counts are 0 (`attach_hist` fillna);
- `ha_level = pace` for all 1,452;
- `ha_init` is finite and positive.

The same representation occurs in 31,961 frozen training rows of 15 Nov that had no segment history.

All 1,452 rows trace to the frozen stop sequence: pattern, orders, stops and length.

### Joins (`phase_2c_feature_join_audit.json`)

For both feature files:
- 3,302,804 labels ↔ 3,302,804 feature rows, **one-to-one on `holdout_rid`**;
- 0 orphans on either side;
- 13 key fields are equal after the join, including pair_id, run, segment orders, cutoff and label-available time, status and flags.

### No labels in the pooled history

Every history table at H = 2026-12-18 (seg, segh, segdh, pace) is **identical** to a recompute from frozen labels dated before 18 Dec.

### Real-time sources

- **Previous traversal** (3,302,117 rows): the source is found, on the same segment, with a matching label time, available by the cutoff, and never from the same run.
- **Upstream** (2,794,274 rows): the source is found, available by the cutoff, and from the same run.

## 6. Evaluation protocol

`phase_2c_evaluation_protocol.md` **v1.0** fixes the following before any model load:

- **History:** primary = cap 2026-12-18; the 2026-12-03 alternative is sensitivity only.
- **Population:** primary = all passage labels, with flags kept and no post-hoc removal.
- **Subgroups:** strong, caution, partial, ambiguous, non-positive geometry, unseen history.
- **Metric:** exactly `phase_2a_common.interval_metrics`, with the frozen violation.
- **Uncertainty:** a route-cluster bootstrap that is pre-declared.

The protocol is committed and hashed before scoring.

## Tests and mutations

See `phase_2c_readiness_report.md`.
