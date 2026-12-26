# BusWise Phase 2D: final holdout results and interpretation

**Status: final.** This report rests only on the committed Phase 2D execution evidence. Nothing was re-run, re-scored, refitted or changed to prepare it.

The **primary analysis is the definitive holdout result.** The 3 December history-cutoff analysis is sensitivity analysis only. The Phase 2B validation and benchmark figures appear in §8 as context only and are never holdout results.

## 0. Source artefacts

| Artefact | Location | SHA-256 |
|---|---|---|
| Metrics (all figures below) | `reports/phase_2d/execution/phase_2d_holdout_metrics.json` | `849977af6716052023b80784bc0f27156b42e19a7ec858f90c7ec5db350fab9c` |
| Metrics, long form | `reports/phase_2d/execution/phase_2d_holdout_metrics_long.csv` | `b24201c49caa72f76a29bd516d98065a9bc9775120954067ef1ff0b6aa4c60fd` |
| Run record | `reports/phase_2d/execution/phase_2d_run_record.json` | `584e6f69e3e9723aaae9e95d7814122cb82b3ab04abfefe56e82e72d2a7b0337` |
| Outputs hash list | `reports/phase_2d/execution/phase_2d_outputs_sha256.csv` | `9295160b0ea6760c6d8cf075850567bebbf02c8c0411a1de438af19920086944` |
| Post-run integrity check (54/54 pass) | `reports/phase_2d/execution/phase_2d_postrun_verification.json` | `1a63d73be48fb76f203ddc7298b4ceb7697f58749e893587b97116a5396505c0` |
| Primary predictions (kept in results/) | `results/holdout_phase2d/scoring/phase_2d_predictions_primary.parquet` | `cdfdb839859925fa503444ad640178e294514153923b991571e5918b5e78b879` |
| Sensitivity predictions (kept in results/) | `results/holdout_phase2d/scoring/phase_2d_predictions_sensitivity.parquet` | `fc0e7137c2f06446ef600d642b045a9bb874b24b329ad4b5c527c102e25dbd05` |
| Evaluation protocol v1.0 | `reports/phase_2c/phase_2c_evaluation_protocol.md` | `c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480` |
| Scoring script | `scripts/holdout_2c/evaluation/phase_2d_scoring_script.py` | `cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674` |

Some facts about the population come from committed Phase 2C documents rather than from the metrics file:
- the 228 live-only route IDs and the 1,452 labels without segment history: `reports/phase_2c/phase_2c_validation_report.md`;
- the origin of the non-positive geometry: `reports/phase_2c/phase_2c_attachment_method.md` §3 (step 6) and `reports/phase_2c/phase_2c_review_corrections.md` §4;
- the feature names: `phase_2d_run_record.json` → `interface.features`.

The run was executed once at the approved commit `9f0bfb47f9c46288a0e3afc4af056c3b51ccda3f`, and the evidence is committed in `1a135c2`.

`phase_2d_results_tables.csv` accompanies this report. It reshapes the long CSV into one row per analysis × grouping × group, with model and reference side by side. Its only additions are two columns of point differences (model minus reference), which are plain arithmetic on the reported values. They have no intervals and are not tests.

Rounding: seconds to 3 decimals, coverage and shares to 4 decimals, differences in coverage to 5 decimals where needed. No rounding changes a sign or an ordering that the text relies on.

## 1. Evaluation design

**Frozen model.** The Phase 2B LightGBM interval model (`refit_A`), with:
- 790 trees;
- 27 features in a fixed order;
- no route feature;
- model file SHA-256 `7369136…d208d`.

It predicts a passage-to-passage travel time as `max(exp(log(ha_init) + raw_score), 1)` seconds. Here `ha_init` is the historical-average value used as its init score. The model was loaded once, only after all preflight checks had passed. It was not trained, refitted, tuned or selected on any holdout data.

**Historical-average (HA) reference.** The model's own init score, floored at 1 s. It is built with the frozen fallback chain: segment × hour, then segment, then a pace-per-length level, with a minimum count of 3. It uses the same rows and the same history as the model. It is a reference point, not a model choice.

**Population.** All **3,302,804** passage-to-passage travel-time labels from the six holdout days, 18–23 Dec 2026, built by the frozen Phase 1.3 pipeline in Phase 2C. Each label is an interval [lower, upper] in seconds, not a point. The population includes, with their flags kept:
- strong, caution, partial and ambiguous attachments;
- labels whose lower bound is ≤ 0;
- labels on non-positive-length segments;
- labels on segments that have no frozen history.

**Feature history cutoffs.**
- Primary: history built from labels dated before 18 Dec 2026, so history runs through 17 Dec.
- Sensitivity: the older cap of 3 Dec 2026.

The two feature files differ only in this cap. The run verified that each analysis used its own file.

**Metrics.** These are computed by the frozen `phase_2a_common.interval_metrics`.
- *Violation* for one label is the distance from the prediction to the interval: `max(lower − pred, 0, pred − upper)`, which is 0 inside the interval.
- *Mean violation* (seconds) and *coverage* (the share of labels whose interval contains the prediction) are the two primary metrics. They are reported separately and never combined.
- The other fields of `interval_metrics` are secondary.

**Uncertainty.** A paired route-cluster bootstrap with `phase_2a_final_audit.route_bootstrap`:
- B = 2,000 resamples, seed 2026;
- 2,247 route clusters, each resampled with all of its rows;
- 95 % percentile intervals for each method's mean violation and coverage, and for the paired difference against the reference.

The protocol specifies intervals only for the overall results (§3C). Subgroups are reported with their row counts (§3D), and breakdowns are descriptive (§3E).

## 2. Primary result (definitive), all 3,302,804 labels, history cap 2026-12-18

### 2.1 Primary metrics with 95 % route-cluster intervals

| | Mean violation (s) | 95 % CI | Coverage | 95 % CI |
|---|---:|---|---:|---|
| Frozen Phase 2B model | **6.626** | 6.458 – 6.795 | **0.8022** | 0.79998 – 0.80444 |
| HA reference | 7.261 | 7.079 – 7.443 | 0.8130 | 0.8105 – 0.8155 |
| Paired difference, model − HA | **−0.635** | −0.664 – −0.606 | **−0.01078** | −0.01146 – −0.01006 |

The model's mean violation was below the reference's in **100 %** of the 2,000 resamples (`share_resamples_diff_violation_below_0` = 1.0). Both paired intervals lie entirely below 0, but they favour different methods:
- mean violation is **lower** for the model, by about 0.63 s (−8.7 % of the reference's 7.261 s);
- coverage is **lower** for the model, by about 1.1 percentage points.

### 2.2 Secondary fields (no intervals were pre-declared)

| | Model | HA |
|---|---:|---:|
| Labels outside the interval | 653,192 | 617,599 |
| Mean violation when outside (s) | 33.504 | 38.828 |
| Median violation (s) | 0.000 | 0.000 |
| 90th-percentile violation (s) | 12.691 | 15.000 |
| Share below lower bound | 0.1056 | 0.0951 |
| Share above upper bound | 0.0922 | 0.0919 |
| MAE vs interval midpoint (s) | 27.368 | 28.420 |
| RMSE vs interval midpoint (s) | 62.565 | 64.371 |

## 3. The mean-violation and coverage trade-off

The two primary metrics point in different directions, so the model is **not unconditionally better** than the reference.

- **The model misses more often but by less.** It falls outside the label interval on 35,593 more labels than the reference (653,192 against 617,599). When it does miss, the miss is shorter on average (33.504 s against 38.828 s). Its 90th-percentile violation is also lower (12.691 s against 15.000 s).
- **Mean violation combines how often and how far.** Here the shorter misses outweigh the extra misses, so the model's mean violation is lower. Coverage counts only how often, so it favours the reference.
- **Where the extra misses come from.** Nearly all of the model's extra misses are predictions *below the lower bound*, meaning too fast: 0.1056 against 0.0951. The share above the upper bound is almost the same (0.0922 against 0.0919).
- **What this means in practice.** Which method is preferable depends on the use. If the cost of an error is proportional to its size, the model is better on this holdout, because that is what mean violation measures. For a cost that grows faster than size, only the 90th-percentile violation and the mean violation when outside are indicative here. If what matters is how often an error occurs, regardless of size, the reference is slightly better.

The protocol fixed both metrics and the reporting of both before scoring. This report does not rank them.

## 4. Pre-declared subgroups (primary)

The figures are point estimates. "Diff" is the model's mean violation minus the reference's, as plain arithmetic: no interval and no test.

| Subgroup | n | Model MV (s) | Model cov. | HA MV (s) | HA cov. | Diff MV (s) |
|---|---:|---:|---:|---:|---:|---:|
| strong_attachment | 1,582,097 | 6.451 | 0.8060 | 7.047 | 0.8179 | −0.595 |
| acceptable_with_caution | 729,732 | 6.032 | 0.8050 | 6.622 | 0.8149 | −0.590 |
| partial_run | 649,981 | 7.354 | 0.7960 | 7.991 | 0.8087 | −0.637 |
| ambiguous_attachment | 340,994 | 7.321 | 0.7907 | 8.227 | 0.7942 | −0.906 |
| non-positive geometry | 3,350 | 0.021 | 0.9952 | 0.005 | 0.9952 | +0.016 |
| of which upper ≤ 0 | 16 | 4.336 | 0.0000 | 1.000 | 0.0000 | +3.336 |
| unseen segment history | 1,452 | 45.065 | 0.6453 | 52.583 | 0.6632 | −7.518 |

The four attachment statuses partition the population: 1,582,097 + 729,732 + 649,981 + 340,994 = 3,302,804. The other three subgroups are flags that overlap these statuses.

**Attachment status.** In all four groups the model has lower mean violation and lower coverage, which is the overall pattern.
- The two full-trip groups (strong and caution) have the lowest mean violation for both methods. Caution is slightly below strong (6.032 against 6.451 for the model).
- Model coverage is close across the four groups (0.7907–0.8060).

**Partial and ambiguous runs.** These are harder for both methods: mean violation 7.354 and 7.321 for the model, against 6.0–6.5 for full trips. Within them:
- **Partial runs:** the model's advantage in mean violation is about the size of the overall one (−0.637 s), and its coverage gap remains (0.7960 against 0.8087).
- **Ambiguous runs:** these have the largest advantage among the status groups (−0.906 s), and the smallest coverage gap (0.7907 against 0.7942, a difference of −0.0035).

These labels were kept with their flags, as the protocol required. Removing them would have changed the population after seeing the results.

**Non-positive geometry (3,350 labels).** These lie on segments whose frozen length is zero or negative.
- Both methods cover 99.52 % of them.
- All 16 misses, for either method, are the 16 labels whose upper bound is ≤ 0. The other 3,334 are all covered.
- The tiny mean violations (0.021 s against 0.005 s) come entirely from those 16 rows.

**Upper bound ≤ 0 (16 labels).** Coverage is 0 for both methods, **by construction**: every prediction is at least 1 s, so it can never fall inside an interval that ends at or below 0 s.
- The reference sits exactly at its 1 s floor, so its violation is 1.000 s.
- The model's mean violation is 4.336 s.

These rows tell us nothing about predictive skill. They record label-construction artefacts, which the protocol required to be kept and reported.

**Unseen segment history (1,452 labels).** These segments had no labels in the frozen history. Both methods therefore fall back to the pace-per-length level, and the model sees no segment-history features. This is by far the weakest subgroup:
- mean violation 45.065 s (model) against 52.583 s (reference), about 6.8 times the overall model figure;
- coverage 0.6453 against 0.6632.

The model is less often below the lower bound (0.1832 against 0.2534) but more often above the upper bound (0.1715 against 0.0833). The subgroup is small (0.044 % of labels), so it barely moves the overall figures. It is the clearest weakness on segments the model has not seen.

## 5. Pre-declared breakdowns (primary)

Each breakdown's counts sum to 3,302,804; this was checked for all six.

### 5.1 Service date

| Date (2026) | Day | n | Model MV | Model cov. | HA MV | HA cov. | Diff MV |
|---|---|---:|---:|---:|---:|---:|---:|
| 18 Dec | Fri | 539,236 | 6.837 | 0.8008 | 7.271 | 0.8180 | −0.434 |
| 19 Dec | Sat | 549,708 | 6.970 | 0.8007 | 7.507 | 0.8157 | −0.537 |
| 20 Dec | Sun | 594,687 | 5.696 | 0.8094 | 6.913 | 0.7968 | −1.217 |
| 21 Dec | Mon | 550,009 | 6.388 | 0.8022 | 6.850 | 0.8181 | −0.462 |
| 22 Dec | Tue | 554,213 | 6.850 | 0.8041 | 7.346 | 0.8190 | −0.496 |
| 23 Dec | Wed | 514,951 | 7.125 | 0.7951 | 7.735 | 0.8117 | −0.609 |

Observed:
- The model's mean violation is lower than the reference's on every day, with differences from −0.434 to −1.217 s.
- Its coverage is lower on five of the six days.
- **20 Dec (Sunday) stands apart.** It has the lowest model mean violation (5.696 s), the largest advantage (−1.217 s), and it is the only day on which the model's coverage is *higher* (0.8094 against 0.7968). The reference's coverage drops that day, while the model's does not.
- The model's mean violation on the other days lies between 6.388 and 7.125 s.

No cause is claimed. One hypothesis, not tested here, is a day-type effect that the hour-level reference captures poorly. Saturday 19 Dec, however, shows the ordinary pattern (−0.537 s; coverage 0.8007 against 0.8157), so any such effect would have to be specific to Sunday.

### 5.2 Quality tier and non-positive lower bound

| Tier | n | Model MV | Model cov. | HA MV | HA cov. | Diff MV |
|---|---:|---:|---:|---:|---:|---:|
| passage_interval (lower > 0) | 2,452,739 | 8.421 | 0.7786 | 9.139 | 0.7904 | −0.719 |
| overlapping_or_non_positive_bounds (lower ≤ 0) | 850,065 | 1.447 | 0.8703 | 1.839 | 0.8784 | −0.392 |

These two breakdowns are **the same partition**. `non_positive_lower` = True has exactly the same 850,065 labels and the same metrics as the `overlapping_or_non_positive_bounds` tier. So they are shown once.

A quarter of the labels (25.7 %) have a lower bound ≤ 0. Their intervals start at or below 0 s, so a prediction can only miss them on the high side, and both methods score much better on them.

On the 2,452,739 labels with a strictly positive lower bound, which are the more demanding part:
- mean violation is 8.421 s (model) against 9.139 s (reference);
- coverage is 0.7786 against 0.7904.

This reading matters: the overall figures are an average of an easier quarter and a harder three-quarters.

### 5.3 Route confidence (frozen Phase 1.3A rating)

| Confidence | n | Model MV | Model cov. | HA MV | HA cov. | Diff MV |
|---|---:|---:|---:|---:|---:|---:|
| high | 2,722,306 | 6.494 | 0.8029 | 7.126 | 0.8140 | −0.632 |
| medium | 449,332 | 7.392 | 0.7963 | 8.087 | 0.8058 | −0.695 |
| low | 124,782 | 6.586 | 0.8119 | 7.032 | 0.8217 | −0.445 |
| insufficient_evidence | 6,384 | 9.790 | 0.7597 | 11.146 | 0.7434 | −1.356 |

Route confidence does not order the results monotonically: low-confidence routes score about as well as high-confidence ones. The small insufficient-evidence group (6,384 labels) is the hardest. It is one of the few groups where the model's coverage is higher (0.7597 against 0.7434).

### 5.4 HA history level

| Level used | n | Model MV | Model cov. | HA MV | HA cov. | Diff MV |
|---|---:|---:|---:|---:|---:|---:|
| segment × hour | 3,153,669 | 6.258 | 0.8050 | 6.818 | 0.8162 | −0.560 |
| segment | 145,573 | 13.874 | 0.7457 | 15.960 | 0.7490 | −2.086 |
| pace (segment history below minimum count) | 3,562 | 36.096 | 0.6423 | 43.693 | 0.6199 | −7.597 |

This is the clearest gradient in the results. The less specific the available history, the worse both methods do, and the larger the model's absolute advantage in mean violation:
- 95.5 % of labels have segment × hour history;
- at the pace level (3,562 labels: the 1,452 unseen-segment labels plus 2,110 whose segment history falls below the minimum count of 3), mean violation is several times the overall figure. For the model, 36.096 against 6.626 s overall is 5.4×; for the reference, 43.693 against 7.261 s is 6.0×. The model's coverage is higher than the reference's here (0.6423 against 0.6199);
- at the segment level, model coverage is only slightly below the reference (0.7457 against 0.7490).

### 5.5 Prediction cutoff hour (IST)

The full 24-row table is in `phase_2d_results_tables.csv`. Observed pattern:
- **Morning:** both methods are best in the early morning. Model mean violation is 3.129 s at 05:00 and 3.301 s at 06:00, with coverage of about 0.86–0.87.
- **Daytime:** mean violation rises through the day, with a small dip from 14:00 to 15:00 (8.531 → 8.243 s).
- **Evening peak:** it peaks at 18:00 (11.047 s model, 12.309 s reference; model coverage 0.7494), with 19:00 close behind (10.660 s). It then falls again to 4.675 s at 23:00.
- **Model against reference:** the model's mean violation is lower in every one of the 24 hours (−0.273 to −1.262 s). Its coverage is lower at 01:00 and from 05:00 to 22:00. It is higher at 00:00, 02:00–04:00 and 23:00, which are sparse hours: 2,614 to 8,775 labels each at 00:00 and 02:00–04:00, and 41,276 at 23:00.

No cause is claimed.

## 6. Sensitivity analysis: history cap 2026-12-03 (not the primary result)

| | Mean violation (s) | 95 % CI | Coverage | 95 % CI |
|---|---:|---|---:|---|
| Model | 6.711 | 6.540 – 6.882 | 0.8014 | 0.7991 – 0.8036 |
| HA reference | 7.461 | 7.273 – 7.650 | 0.8082 | 0.8057 – 0.8107 |
| Paired difference, model − HA | −0.750 | −0.783 – −0.719 | −0.00679 | −0.00749 – −0.00606 |

With history 15 days older, both methods degrade, but by different amounts:

| | Mean violation | Coverage |
|---|---|---|
| Reference | +0.200 s (7.261 → 7.461) | −0.0048 (0.8130 → 0.8082) |
| Model | +0.085 s (6.626 → 6.711) | −0.0008 (0.8022 → 0.8014) |

As a result, the model's advantage in mean violation widens (−0.635 → −0.750 s), and its coverage gap narrows (−0.01078 → −0.00679).

Protocol §3F pre-declares only rows A–D for the sensitivity analysis: overall, reference, uncertainty and the seven subgroups. The frozen script also computed the §3E breakdowns for it. These are reported here as **supplementary**. The HA-level groups contain different rows under the two cutoffs (pace: 3,562 against 7,753; segment: 145,573 against 192,326; segment × hour: 3,153,669 against 3,102,725), so that comparison is not like-for-like.

Across the subgroups and the supplementary breakdowns:
- **Mean violation:** the direction of the model-versus-reference difference is the same in every subgroup and breakdown as in the primary analysis. The model is lower everywhere except the two non-positive-geometry subgroups, as in the primary analysis.
- **Coverage:** the direction is the same everywhere except two cells, where the model's coverage becomes marginally *higher* than the reference's:
  - ambiguous attachment (0.7894 against 0.7891), a pre-declared subgroup;
  - hour 05:00 (0.8694 against 0.8641), a supplementary breakdown.
- **Other cells:** on 20 Dec the model's coverage is again higher (0.8091 against 0.7944). The unseen-segment results are almost unchanged (45.035 s against 52.638 s).

**The sensitivity analysis does not change the main conclusion.** The model has a lower mean violation and lower coverage under both cutoffs, and every interval keeps its sign. The mean-violation difference is of similar size (−0.635 against −0.750 s). The coverage difference is about 37 % smaller under the older cutoff (−0.01078 against −0.00679). This analysis was not used to choose anything.

## 7. Observed findings, hypotheses and future work

**Observed (from the frozen outputs)**
1. On the full holdout population, the frozen model's mean violation (6.626 s) is lower than the HA reference's (7.261 s). The paired difference is −0.635 s (95 % CI −0.664 to −0.606).
2. Its coverage (0.8022) is lower than the reference's (0.8130). The paired difference is −0.01078 (95 % CI −0.01146 to −0.01006).
3. The model misses more often but by less, and mostly by predicting too fast.
4. The pattern holds in every attachment-status group, on every day, in every route-confidence level and in every hour, for mean violation. Coverage reverses in a few groups: 20 Dec, insufficient-evidence routes, pace-level history and several night hours.
5. Error grows sharply as history becomes less specific. Unseen segments (45.065 s, coverage 0.6453) and pace-level rows are the weakest.
6. Labels whose lower bound is ≤ 0 are much easier for both methods. The 16 labels with upper bound ≤ 0 cannot be covered by any prediction of at least 1 s.
7. Older history (3 Dec cap) degrades the reference more than the model.

**Hypotheses (not tested here)**
- The model's tendency to fall below the lower bound might reflect systematic optimism on congested trips. This would need a residual analysis by hour and segment.
- The Sunday result might reflect day-type effects that the hour-level reference captures poorly.
- The model's smaller loss under older history might mean its real-time features (previous traversal, upstream pace) carry information that the reference lacks.

**Future research (would need a new, pre-registered protocol)**
- Calibration aimed at coverage, for example interval-aware objectives or post-hoc widening, judged on new data.
- Better fallbacks for unseen segments, such as similar-segment pooling or geometry-based priors.
- Separate evaluation of the label-construction artefacts: non-positive geometry and upper ≤ 0.
- Evaluation on longer and seasonally different periods, and on other cities' GTFS-RT feeds.

## 8. Context only (not holdout results)

These figures are copied unchanged into the metrics file under `context`, as required by protocol §3G. They are not holdout results and are not compared statistically with them.
- **Phase 2B historical benchmark** (already-examined test dates). Model mean violation 6.495 s with coverage 0.8074 on the in-period test, and 7.126 s with coverage 0.7907 on the post-gap test.
- **Phase 2B validation, unseen-segment stratum.** 856 labels: mean violation 31.202 s, coverage 0.625.

The historical benchmark also lists the reference: 6.990 s with coverage 0.8213 in-period, and 7.700 s with coverage 0.8050 post-gap. It shows the same direction as the holdout: lower mean violation with somewhat lower coverage. The validation context holds model values only, so no direction against the reference can be read from it. Its unseen-segment stratum shows the same unseen-segment weakness as the holdout.

## 9. Limitations

1. **Lower coverage.** On this holdout the model is not better on every metric. Any claim must name the metric.
2. **Unseen segments.** Performance on segments with no history is poor for both methods, and much worse than overall. The subgroup is small, so the overall figures hide it.
3. **Non-positive geometry and upper ≤ 0 labels.** These are artefacts of the frozen stop sequences and the label construction. They were kept, flagged and reported, not repaired. The 16 upper ≤ 0 labels cannot be covered by any prediction of at least 1 s.
4. **Label and data quality.** Labels are intervals reconstructed from GPS passage evidence, so their width varies from label to label. A quarter of the labels have lower bound ≤ 0, which makes them easy. Partial and ambiguous attachments carry extra attachment uncertainty. Runs on the 228 live-only route IDs that have no frozen reference (Phase 2C) could not be attached, so they are not in the population.
5. **Scope.** The holdout covers six consecutive days in late December 2026 on the Delhi network, and only the runs the frozen pipeline could attach. Results may not generalise to other seasons, to festival or disruption periods, or to other cities.
6. **Inference.** Intervals exist only for the overall primary and sensitivity results. Subgroup and breakdown differences are descriptive. No post-hoc tests were run, and none should be read into these tables.
7. **The reference is strong and specific.** It is the frozen segment × hour historical average, which is also the model's own starting point. Gains are measured relative to it, not to a naive baseline.

## 10. Conclusion (for the dissertation or defence)

The frozen Phase 2B LightGBM interval model was evaluated once, under a pre-registered protocol, on 3,302,804 previously unexamined passage-to-passage travel-time labels from 18–23 December 2026. It reduced mean interval violation from 7.261 s for the historical-average reference to 6.626 s. The paired difference is −0.635 s (95 % route-cluster CI −0.664 to −0.606).

It did so at a small cost in coverage: 0.8022 against 0.8130, a paired difference of −0.0108 (95 % CI −0.0115 to −0.0101). The model misses slightly more often but by markedly less.

The lower mean violation holds on every day, in every attachment-status group, at every route-confidence level and in every hour, and it survives an older history cutoff. The coverage deficit holds in most groups but not all. It reverses on 20 Dec, for insufficient-evidence routes, at the pace history level and in the night hours 00:00, 02:00–04:00 and 23:00. Both methods remain weak on segments with no history.

The result supports the model as a modest improvement in error magnitude over a strong historical baseline. This improvement holds in all four attachment-status groups and in the unseen-segment subgroup, under both cutoffs. The exceptions are the two label-artefact subgroups, where the model's mean violation is higher: non-positive geometry (+0.016 s) and upper ≤ 0 (+3.336 s). It does not support a claim of unconditional superiority.
