# Phase 2B — Evaluation boundary

Written and committed before any Phase 2B experiment was run. The plan is in `scripts/modelling_2b/phase_2b_config.json` (version 2b.1). Any later change is logged there with its reason.

## 1. Which data does what

| Role in Phase 2B | Service dates (IST) | Status |
|---|---|---|
| Fitting (model training) | 2026-11-15 … 2026-11-28 | Phase 2A training partition. 14 Nov has no past history, so it is not used for fitting (same as Phase 2A). |
| Selection (early stopping, route variant, exclusion policy, training fraction) | 2026-11-29 … 2026-12-02 | Phase 2A validation partition. This is the only data that makes Phase 2B decisions. |
| Rolling-origin stability check | fit 15–21 Nov / check 22–25 Nov; fit 15–25 Nov / check 26–28 Nov | Inside the training period. Used only to see whether the route decision holds across periods. |
| Historical benchmark (already examined) | 2026-12-03 … 06 (in-period); 2026-12-16 … 17 (post-gap) | Scored and discussed in Phase 2A and in the Phase 2A audit. **Not unseen.** Scored once, after the freeze, so results can be compared with Phase 2A. Never used for any Phase 2B choice. |
| Untouched final holdout (pre-registered) | 2026-12-18 … 2026-12-23 | Raw files only. Downloaded and hashed at preflight; never opened. Not scored in Phase 2B (section 3). |

## 2. Why the Phase 2A test dates are no longer a clean test

The Phase 2A test results were seen and discussed: the model comparison, the bootstrap, route dominance and per-date effects. The Phase 2A audit then used test data to diagnose the 45 non-positive-upper rows, which are spread across partitions. The route-feature diagnostic itself used validation data only. Even so, that knowledge of test outcomes cannot be undone.

Any Phase 2B choice judged on those dates would mean selecting on the test set. Phase 2B therefore:

- never reads the Phase 2A test predictions or test metrics in any script that makes a choice. The fit stage does not even load test partitions;
- scores the 2A test dates only after the freeze record is written and hashed;
- labels those results everywhere as "historical benchmark — already examined, not unseen".

## 3. The untouched holdout: 18–23 December

**Availability.** The collector kept running after the Phase 2A data cut. GitHub releases `raw-2026-12-18` … `raw-2026-12-23` hold complete daily positions and health files.

| Release | Status |
|---|---|
| `raw-2026-12-07` … `raw-2026-12-15` | Health files only (the known collection gap) |
| `raw-2026-12-24` | Partial day |

The six complete days were downloaded with the REST API on 24 Dec. Their SHA-256 hashes are recorded in `preflight/phase_2b_preflight.json` and `holdout_raw_sha256.txt`. The files have not been opened; not even their row counts are known.

**Why they are not scored in Phase 2B.** Labels for these dates need the Phase 1.3A → 1.3B → 1.3C pipeline. That means GPS cleaning, run segmentation, matching new runs to the frozen route patterns, passage intervals and quality tiers. The Phase 1.3A stage rebuilds route patterns from whatever data it is given, so running it unchanged on the new days would create new patterns and segment IDs that the frozen features cannot use. Attaching new runs to the frozen patterns is new label-generation code. Under the project rules it needs its own review before its labels can serve as a final test.

The brief says that when a change risks invalidating the evaluation design, the safer alternative is to stop. So Phase 2B:

1. pre-registers 18–23 Dec as the untouched final holdout;
2. freezes the Phase 2B model, predictions code and fingerprints on train and validation evidence alone;
3. leaves two separately reviewed steps for later: building the holdout labels, and scoring them once with the frozen model.

The hashes recorded at preflight let that later step show that the holdout files were not changed or swapped.

## 4. Rules that apply to every Phase 2B experiment

- **Fit on training rows only.** Every mapping fitted from data comes from that fit's own training rows: the route dictionary, rare-route grouping and training-row counts. No mapping uses validation, test or holdout route IDs. This replaces Phase 2A's all-partition route dictionary.
- **History features stay past-only.** A row on date d uses historical tables built from dates before min(d, cap). The cap is the first date being evaluated. Real-time features use only labels available by the cutoff time. These are Phase 2A's frozen rules and feature files, reused read-only.
- **Selection uses validation mean violation**, with a coverage guard declared in advance (config `selection_rule`). Coverage and violation are reported separately and never merged into one score.
- **One factor changes at a time:** exclusion policy (E0→E1), route representation (E2), then training fraction (E3).
- **Non-positive-upper rows** are removed from the training likelihood only. They stay in every dataset and evaluation table, and they get an audit CSV.

## 5. What this design does not guarantee

- Validation spans four days, 29 Nov–2 Dec, which is a single Sunday–Wednesday stretch. Weekday effects past those four days are only weakly checked, and the rolling-origin check adds two more short periods.
- Validation has been used for early stopping since Phase 2A. Its numbers are optimistic for the selected configuration and are no estimate of future error. Only the pre-registered holdout can give that.
- The historical benchmark cannot confirm a Phase 2B improvement. It can only show agreement or disagreement with the 2A results already seen.

## 6. Traceability clarification (added 25 Dec 2026, Phase 2C)

This section was added after Phase 2B finished. Sections 1–5 above are unchanged and still read as they did at commit `9f933f9`.

The experiment plan was first recorded as **config 2b.1**, committed in `9f933f9` (2026-12-24 13:41:05 +0530) together with this document. One pre-experiment amendment then produced **config 2b.2**, committed in `68659c4` (2026-12-24 13:42:56 +0530).

- **The change.** The rare-route threshold of the `grouped_regularised` route variant went from 5,000 to 1,000 training rows.
- **The evidence.** A profile of route row counts in the MAIN fit sample, using training rows only. The reason is logged in the config's `change_log` with `validation_seen: false`.
- **What ran in between.** Only a smoke test of the training script and that profile.
  - The smoke test fitted on 22–25 Nov and evaluated on 26 Nov. All of these are training-partition dates.
  - No validation, test or holdout outcome was computed or inspected.
  - The first validation experiment (E0) wrote its result at 13:55.
- **What ran under which version.** Every Phase 2B experiment, the selection and the freeze ran under 2b.2. Config 2b.1 was never used for any experiment.

The history above is kept as it happened. 2b.2 is an amendment of 2b.1, not the original plan. Where this document or the Phase 2B report says "the config committed before any experiment", read: 2b.1 as committed in `9f933f9`, amended once to 2b.2 in `68659c4` before the first validation experiment.
