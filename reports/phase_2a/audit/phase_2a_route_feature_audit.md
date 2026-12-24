# Phase 2A audit — the LightGBM route feature

`route_code` holds about 27% of the interval model's total split gain (`feature_importance.csv`). This audit checks how it is encoded, mapped and used.

**Sources:**
- `scripts/modelling/phase_2a_common.py` (encoding)
- `scripts/modelling/phase_2a_models.py` (`CATEGORICAL`, `fit_lgb`)
- the frozen model files `artifacts/lightgbm_interval.txt` and `artifacts/lightgbm_midpoint_l1.txt`
- `audit/phase_2a_route_audit.json`, `audit/phase_2a_route_coverage_frozen_test.csv`, `audit/phase_2a_route_representation_validation.csv`

**Command:** `python scripts/audit/phase_2a_route_audit.py --work <p2a work> --results results/modelling_phase2a --data <p2a_det>/data.npz --audit results/modelling_phase2a/audit`

## 1. Encoding and declaration (verified)

**Encoding.** `route_code = route_id.cat.codes`, after the categories are set to the sorted list of route IDs. It is one integer per route ID:
- 2,310 IDs in total;
- exactly one code per ID;
- the code equals the rank of the sorted ID.

The integers are cast to float32 for LightGBM; that is exact up to 2^24.

**Declaration.** `fit_lgb` passes `categorical_feature=["route_code"]` to every `lgb.Dataset`. The saved models record `[categorical_feature: 4]`, which is the index of `route_code`.

**Use in the frozen models.** Every split on `route_code` is categorical (decision_type bit 0):

| Model | Categorical splits on `route_code` |
|---|---|
| Interval | 15,086 of 15,086 |
| L1 | 22,594 of 22,594 |

LightGBM never treated the route code as an ordered number.

**Categorical settings:** LightGBM defaults, never tuned. `max_cat_to_onehot` 4, `max_cat_threshold` 32, `cat_smooth` 10, `cat_l2` 10, `min_data_per_group` 100.

## 2. Mapping consistency and future information

- **Consistency.** The mapping is built once from the full Phase 1.3C row table, so train, validation and both test sets share the same mapping.
- **Built using test-period route IDs.** The ID dictionary includes routes that occur in every partition: 9 route IDs appear only in the test partitions and 9 only in validation. Only the list of ID strings is used; no labels, counts or statistics.
- **No effect on the model.** LightGBM treats the feature as nominal, so the integer value carries no meaning. A route that never appears in training gets an unused code and is handled like any unseen category. The model cannot learn anything from the existence of those codes.

**Recommendation for Phase 2B:** build the dictionary from the training period only and give every unseen ID a reserved "unseen" code. This is cleaner, but would change no prediction of the frozen models.

## 3. Unseen and rare routes

**What the frozen model knows.** It holds 1,714 route categories plus LightGBM's internal "other/missing" bin (`-1`). The refit sample contained 2,284 routes, so 570 routes had too few rows: LightGBM's categorical bin mapper treats them as "other", the same as unseen routes. At every categorical split, a route outside the split's category set goes down the "not in set" branch.

**Frozen test predictions by route status** (no re-scoring):

| Test set | Route status | Rows | Routes | HA mean violation | LightGBM interval |
|---|---|---|---|---|---|
| In-period | has its own category | 1,617,859 | 1,713 | 6.93 s | 6.50 s |
| In-period | seen in training but pooled as rare | 21,260 | 524 | 11.44 s | 10.90 s |
| In-period | not in the training sample at all | 214 | 8 | 13.13 s | 12.16 s |
| Post-gap | has its own category | 722,998 | 1,699 | 7.60 s | 7.09 s |
| Post-gap | pooled as rare | 10,370 | 481 | 13.72 s | 12.84 s |
| Post-gap | not in the training sample | 375 | 8 | 26.65 s | 22.13 s |

Rare and unseen routes are much harder for every model, mainly because their segments have little history. LightGBM does not fail on them: it stays slightly better than HA. That is 589 test rows on 8 unseen routes, far too few to claim generalisation to new routes.

## 4. Validation-only representation diagnostic

This diagnostic compares three ways of giving LightGBM the route. Data: the determinism probe's 1,956,491-row training sample; interval objective with the frozen settings plus `force_col_wise`; 300 fixed rounds; scored on all 2,208,681 validation rows. The test set was not touched.

| Route representation | Validation mean violation (100 / 200 / 300 rounds) | Coverage at 300 | Route share of gain |
|---|---|---|---|
| Categorical (as frozen) | 6.461 / 6.423 / **6.428 s** | 80.5% | 33.7% |
| Numeric code (deliberately wrong, ordinal) | 6.405 / 6.352 / **6.339 s** | 80.7% | 0.5% |
| No route feature | 6.386 / 6.342 / **6.332 s** | 80.7% | 0 |

Only on the 380 validation rows whose route is absent from this training sample does the categorical version do slightly better (9.20 s vs 9.43 s without the route feature): there it falls into LightGBM's pooled "other" group.

On these rows the categorical route feature **hurts** validation mean violation by about 0.09–0.10 s compared with dropping it. It takes a third of the split gain without improving prediction. This is the typical pattern of overfitting a high-cardinality categorical (2,300 levels) with the default categorical regularisation. The segment- and hour-level history features already carry the route-specific information.

**Caveats:**
- This is one validation-only diagnostic on half of the training sample, with fixed rounds and no early stopping.
- The frozen model was trained differently: 3.9 M rows, early stopping at 458 rounds, 6.366 s on validation.
- The size of the effect for the frozen model is therefore not established, but its direction is clear on this sample.

## 5. Consequences

**Encoding is correct.** The route feature is genuinely categorical, consistently mapped and leak-free; its integer order carries no meaning.

**Reported results stand.** The frozen Phase 2A test results are unchanged and are not re-tuned. LightGBM's reported gain over HA was obtained *with* a route representation that the validation diagnostic suggests is suboptimal.

**The 27% gain share** shows the route is used heavily, not that it is useful. It must not be read as evidence that route identity drives travel time, or that the model generalises across routes.

**Recommendations for Phase 2B, decided on validation only:**
- drop `route_code`, or regularise it (`min_data_per_group`, `cat_smooth`, `max_cat_threshold`);
- build the route dictionary from the training period;
- add an explicit unseen-route test slice.
