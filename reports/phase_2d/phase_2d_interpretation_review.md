# Phase 2D: independent review of the results interpretation report

**Verdict: ACCURATE AFTER LISTED CORRECTIONS**

Report under review: `reports/phase_2d/phase_2d_final_results_interpretation.md`, with `reports/phase_2d/phase_2d_results_tables.csv`.

The reviewer did not write the report. Every figure was checked against the frozen files by script (`/tmp/p2d_interp_review/chk.py`, `chk2.py`). The review was read-only. Nothing was re-run, no model was loaded, and the prediction parquets and labels were not read.

Authoritative sources:
- `phase_2d_holdout_metrics.json`, sha256 `849977af…0fab9c` (verified);
- `phase_2d_holdout_metrics_long.csv`, sha256 `b24201c4…4c60fd` (verified);
- run record, outputs list, post-run verification and execution report;
- protocol v1.0, sha256 `c93f5561…bdb480` (verified).

The long CSV agrees exactly with the JSON: 196 rows, 0 mismatches.

## Summary of checks

| # | Check | Result |
|---|---|---|
| 1 | Every number against the JSON and long CSV, including derived values and CI rounding | **PASS with corrections.** About 400 displayed values were checked. One last-digit error (item 3). One CI bound is rounded correctly but is misleading (item 6). One ratio is loose (item 12). |
| 2 | Counts sum to 3,302,804; partition and overlap described correctly | **PASS.** The 4 status groups sum to 3,302,804, and so does each of the 6 breakdowns, in both analyses. The report correctly calls geometry, upper ≤ 0 and unseen overlapping flags. Upper ≤ 0 is nested in geometry: it has the same 16 misses and the same total violation, and Phase 2C review corrections §4 confirms it. |
| 3 | Cited hashes match the files | **PASS.** All 7 hashed files in the source table match, and so does the scoring script (`cb713e69…`). The two parquet hashes match `phase_2d_outputs_sha256.csv` and the run record. The commits `9f0bfb4` and `1a135c2` exist in git log. |
| 4 | The tables CSV reproduces the long CSV, and the difference columns are correct | **PASS with correction (item 8).** It has all 98 analysis × grouping × group cells, with none missing and none extra. All 98 × 2 point differences are correct. But 477 values are not bit-identical to the long CSV. They differ by at most 1.6e-14 relative, which are parse artefacts. |
| 5 | Interpretation: no superiority claim, trade-off, every/all claims, hypotheses kept apart, no causal claims, no new metrics or tests, sensitivity kept separate, context kept separate | **PASS with corrections.** There is no unconditional superiority claim, and the trade-off is correctly described. All "every", "all" and "same direction" claims in §§4–7 are literally true. Three statements overreach: items 1, 2 and 4. One context statement is unsupported (item 1). No new metric or test is introduced, and the point differences are labelled descriptive. |
| 6 | Protocol compliance | **PASS with correction (item 5).** The primary analysis covers all labels with the 18 Dec cap. The 7 subgroups match §3D and the 6 breakdowns match §3E. The bootstrap matches the metrics file: B = 2000, seed 2026, 2,247 route_id clusters, percentile 2.5 % and 97.5 % (`np.quantile` in `phase_2a_final_audit.py`). But sensitivity breakdowns are called "pre-declared" when §3F pre-declares only rows A–D. |
| 7 | Statements not supported by committed evidence | **FAIL as written (items 1, 4).** Two unsupported statements. Other pipeline facts are supported by committed Phase 2C documents (items 13–14). |

## Discrepancies and concerns

**1. §8 context comparison: no reference values for validation. Must-fix.**
- Report: "In both, the direction (lower mean violation with somewhat lower coverage than the reference) and the unseen-segment weakness are consistent with the holdout."
- Source: `context.phase_2b_validation.rows` holds only `stratum, value, n, coverage, mean_violation_s, experiment` for the model. It has no reference row, so the direction relative to the reference cannot be stated for validation.
- The historical benchmark does show the direction:
  - in-period: 6.495 vs 6.990 s, coverage 0.8074 vs 0.8213;
  - post-gap: 7.126 vs 7.700 s, coverage 0.7907 vs 0.8050.
- The benchmark has no unseen-segment stratum.
- Fix: say that the benchmark shows the direction, and that the validation unseen stratum (856 labels, 31.202 s, coverage 0.625) shows the unseen-segment weakness.

**2. §10 conclusion overgeneralises. Must-fix.**
- Report: "The pattern holds across days, attachment-quality groups, route-confidence levels and hours, and it survives an older history cutoff."
- The "pattern" defined in §§2–4 is lower mean violation *and* lower coverage. Coverage reverses in:
  - 20 Dec (+0.01252);
  - insufficient_evidence routes (+0.01629);
  - hours 00, 02, 03, 04 and 23;
  - the pace HA level.
- Only the mean-violation advantage holds in every day, status group, confidence level and hour. §7 item 4 states this correctly.
- Fix: "The lower mean violation holds across every day, …; the coverage deficit holds in most but not all groups."

**3. §4 table, ambiguous_attachment Diff MV is off in the last digit. Should-fix.**
- Report: "−0.907".
- Source: 7.320740932 − 8.227185275 = **−0.906444**, which is −0.906.
- The §4 prose "(−0.907 s)" has the same error.
- The interpretation does not change: it is still the largest status-group advantage.

**4. §5.5 asserts a fact that is not in the evidence. Should-fix.**
- Report: "The evening peak coincides with the hours in which travel times vary most, but this report does not test that."
- No travel-time variability measure appears in the metrics file or the execution evidence. The clause states an untested fact as observed.
- Fix: remove it, or move it to the hypotheses.

**5. §6: sensitivity breakdowns are not pre-declared. Should-fix.**
- Report: "the direction … is the same in every pre-declared subgroup and breakdown as in the primary analysis."
- Protocol §3F: "Rows A–D repeated with the alternative (2026-12-03) features". The §3E breakdowns are not pre-declared for sensitivity. They were computed by the frozen script and are in the JSON, but they are supplementary.
- One of the two coverage reversals cited, hour 05:00, comes from a breakdown.
- The HA-level groups are not the same rows across the two analyses:
  - pace: 3,562 (primary) vs 7,753 (sensitivity);
  - segment: 145,573 vs 192,326;
  - segment × hour: 3,153,669 vs 3,102,725.
- So the HA-level direction comparison is not like-for-like. The numbers themselves are correct: there are no mean-violation sign changes, and the only coverage sign changes are ambiguous (0.7894 vs 0.7891) and hour 05 (0.8694 vs 0.8641).
- Fix: label the sensitivity breakdowns as supplementary to §3F, and note that the HA-level membership changes with the cap.

**6. §2.1 model coverage CI lower bound. Should-fix.**
- Report: "0.8000 – 0.8044".
- Source: 0.7999800643. Rounding to 4 decimals gives 0.8000, which is arithmetically correct. But it suggests the bound is at or above 0.80 when it is below. The execution report shows the same bound as "0.7999".
- Fix: show 0.79998, which also reconciles the report with the execution report.
- All other CI bounds round correctly:
  - primary HA: 7.079–7.443 and 0.8105–0.8155;
  - primary differences: −0.664 to −0.606 and −0.01146 to −0.01006;
  - sensitivity: 6.540–6.882, 0.7991–0.8036, 7.273–7.650, 0.8057–0.8107, −0.783 to −0.719, −0.00749 to −0.00606;
  - §10: −0.0115 to −0.0101.

**7. §2.1 wording. Should-fix.**
- Report: "Both paired intervals exclude 0, in opposite directions".
- Numerically, both intervals lie *below* 0: (−0.664, −0.606) and (−0.01146, −0.01006). They are opposite only in which method each favours.
- Fix: "both exclude 0; one favours the model (violation), the other the reference (coverage)."

**8. `phase_2d_results_tables.csv` is not a bit-exact reshape. Should-fix.**
- 477 numeric values differ from the long CSV in the last float digit. Examples:
  - `share_below_lower` 0.10558816084757074 in the source, 0.1055881608475707 in the table;
  - HA `mae_vs_midpoint_s` 28.419787099154473 in the source, 28.419787099154476 in the table.
- The largest relative difference is 1.6e-14. This is the pandas default (non-round-trip) CSV float parser; reproduced by the reviewer.
- No displayed value is affected. But the file is presented as a reshape of the frozen long CSV.
- Fix: regenerate with `float_precision="round_trip"` or copy the strings unchanged, or state the tolerance.
- The point-difference columns are correct for all 98 rows.
- HA `n` is not given as a column. It equals `model_n` in every row (checked).

**9. §3 practical reading. Note.**
- Report: "If the cost of an error grows with its size, the model is better on this holdout."
- Mean violation supports this only for a cost proportional to size. For a superlinear cost, only p90 (12.691 vs 15.000 s) and mean-when-outside are indicative, and no squared-violation metric exists.
- Suggest "proportional to its size".

**10. §5.1 Sunday hypothesis. Note.**
- It is labelled as a hypothesis, which is correct.
- But it frames 20 Dec as "a weekend day", and Saturday 19 Dec shows the ordinary pattern: diff −0.537 s, coverage 0.8007 vs 0.8157.
- It would be fairer to say so. The weekdays (Fri–Wed) are correct.

**11. §5.5 "rises steadily through the day". Note.**
- Model mean violation dips from 14:00 to 15:00 (8.531 → 8.243 s) before rising to the 18:00 peak.
- "Rises, with a small dip at 15:00, to …" would be literally accurate.

**12. §5.4 "about six times higher". Note.**
- The base is unstated. The pace-level ratios are:
  - model: 5.45× overall, 5.77× segment × hour;
  - reference: 6.02× overall, 6.41× segment × hour.
- Suggest "5–6 times (model 36.096 vs 6.626 s overall)".

**13. §5.4 row label "pace (no segment history)". Should-fix.**
- The pace level holds 3,562 labels, but only 1,452 have no segment history (run record: HA levels; Phase 2C validation report, "Labels without segment history 1,452").
- Under min count 3, the other 2,110 have some segment history but too little.
- Fix: label it "pace (segment history below minimum count)".
- The claim that the pace level includes the 1,452 unseen labels is supported by protocol §2.3: "HA init on the pace level".

**14. Statements resting on committed evidence outside the Phase 2D execution folder. Note.**
- The source table says "Metrics (all figures below)". But some facts come from Phase 2C documents:
  - "228 live-only route IDs": Phase 2C validation report, lines 87 and 259;
  - the geometry defects come from out-of-order stop measures: Phase 2C attachment method §6 and review corrections §4;
  - the feature names behind "previous traversal, upstream pace": run record `interface.features`;
  - "15 days older": the caps.
- All of these are supported. Suggest citing the Phase 2C documents in §0.

**15. §6 "The differences are of similar size". Note.**
- Mean violation: −0.635 vs −0.750 s.
- Coverage: −0.01078 vs −0.00679, which is 37 % smaller.
- Reasonable for mean violation but loose for coverage. The values are already given, so this is minor.

**16. §10 "3,302,804 unseen … labels" and "robust". Note.**
- "Unseen" can be confused with the unseen-segment subgroup. Suggest "previously unexamined".
- "Robust" is interpretive. It is defensible given the sensitivity results and the subgroup consistency in mean violation.

**17. §1 "Subgroups and breakdowns were pre-declared as point estimates." Note.**
- The protocol does not say this. Its wording is:
  - §3C: intervals only for overall;
  - §3D: "model and baseline, each row count stated";
  - §3E: "descriptive".
- Suggest: "The protocol specifies intervals only for the overall results; subgroups and breakdowns are descriptive."

## Values confirmed (selection)

- **Overall:** 6.626, 7.261, 0.8022, 0.8130, −0.635, −0.01078.
- **Shares and ratios:** 1.0 share of resamples; −8.7 % (−8.74 %); 35,593 extra misses; 25.7 % (25.74 %); 95.5 % (95.48 %); 0.044 % (0.0440 %); 6.8× (6.80).
- **Sensitivity deltas:** +0.200 s, −0.0048, +0.085 s, −0.0008.
- **Secondary fields:** all match.
- **Tables:** every subgroup, date, tier, confidence and HA-level cell matches, except item 3.
- **Hours:** 05:00 3.129, 06:00 3.301, 18:00 11.047 / 12.309 / 0.7494, 19:00 10.660, 23:00 4.675. The hourly difference range is −0.273 to −1.262. The hours with higher model coverage are 00, 02–04 and 23. Their counts are 2,614–8,775 and 41,276.
- **Sensitivity cells:** ambiguous 0.7894 / 0.7891, hour 05 0.8694 / 0.8641, 20 Dec 0.8091 / 0.7944, unseen 45.035 / 52.638.
- **Context:** 6.495 / 0.8074, 7.126 / 0.7907, 856 / 31.202 / 0.625.
- **Identity:** `quality_tier` and `non_positive_lower` are identical on every field.

## Re-review after corrections

**Verdict: ACCURATE AFTER LISTED CORRECTIONS**

Two small issues remain: R1 is must-fix and R2 is should-fix. Both are one-line wording changes. Once they are applied, the report is accurate and compliant. Every other item is fixed.

The re-check was read-only, under the same rules as before. The frozen source hashes are unchanged:
- `phase_2d_holdout_metrics.json`: `849977af…`;
- `phase_2d_holdout_metrics_long.csv`: `b24201c4…`;
- run record: `584e6f69…`;
- outputs list: `9295160b…`;
- post-run verification: `1a63d73b…`.

### Items 1–17

| # | Status | Revised text / evidence |
|---|---|---|
| 1 | CONFIRMED FIXED | §8 now says: "The historical benchmark also lists the reference: 6.990 s with coverage 0.8213 in-period, and 7.700 s with coverage 0.8050 post-gap … The validation context holds model values only, so no direction against the reference can be read from it." The values match `context.phase_2b_historical_benchmark` (`phase_2a_historical_average` rows). |
| 2 | PARTIAL | The day, group and hour paragraph of §10 is now correct: "The lower mean violation holds on every day … The coverage deficit holds in most groups but not all. It reverses on 20 Dec, for insufficient-evidence routes, at the pace history level and in the sparse hours 00:00, 02:00–04:00 and 23:00." This matches the source exactly. The final sentence of §10 adds a new overclaim; see **R1**. |
| 3 | CONFIRMED FIXED | Table and prose now read −0.906. The exact value is −0.906444. |
| 4 | CONFIRMED FIXED | The travel-time-variability clause is removed. §5.5 now ends "No cause is claimed." |
| 5 | CONFIRMED FIXED | §6 now cites §3F rows A–D, labels the breakdowns "supplementary", and tags each coverage reversal. It states the HA-level counts under each cutoff (3,562 / 7,753; 145,573 / 192,326; 3,153,669 / 3,102,725), and all of them match. |
| 6 | CONFIRMED FIXED | The CI now reads "0.79998 – 0.80444". The source is 0.7999801 – 0.8044394. The frozen execution report still shows "0.7999" (truncated). It is a committed frozen file outside this task's edit scope, and this is recorded only. |
| 7 | CONFIRMED FIXED | "Both paired intervals lie entirely below 0, but they favour different methods". |
| 8 | CONFIRMED FIXED | The tables CSV has 98 rows, covering every analysis × grouping × group, with none missing or extra. All 2 × 11 metric columns are **string-identical** to the long CSV: 0 mismatches. An explicit `ha_n` column has been added. Both point-difference columns equal float(model) − float(HA) bit-exactly in all 98 rows. |
| 9 | CONFIRMED FIXED | "If the cost of an error is proportional to its size … For a cost that grows faster than size, only the 90th-percentile violation and the mean violation when outside are indicative here." |
| 10 | CONFIRMED FIXED | "Saturday 19 Dec, however, shows the ordinary pattern (−0.537 s; coverage 0.8007 against 0.8157)". The values match. |
| 11 | CONFIRMED FIXED | "rises through the day, with a small dip from 14:00 to 15:00 (8.531 → 8.243 s)". The source values are 8.5307 and 8.2426. |
| 12 | CONFIRMED FIXED | "5.4×" (36.096 / 6.626 = 5.448) and "6.0×" (43.693 / 7.261 = 6.018). Both are correct. |
| 13 | CONFIRMED FIXED | The label is now "pace (segment history below minimum count)". The split "1,452 … plus 2,110" holds: 3,562 − 1,452 = 2,110. It is supported by protocol §2.3, which puts unseen segments on the pace level. It is also supported by the Phase 2C validation report, which gives 1,452 labels without segment history under the primary cap. |
| 14 | PARTIAL | §0 now cites the Phase 2C documents. Three of the four citations check out: see the list below the table. The attachment-method citation points to the wrong section; see **R2**. |
| 15 | CONFIRMED FIXED | "The coverage difference is about 37 % smaller under the older cutoff (−0.01078 against −0.00679)." Check: 1 − 0.0067926 / 0.0107766 = 0.370. |
| 16 | CONFIRMED FIXED | "previously unexamined … labels", and "robust" is removed. |
| 17 | CONFIRMED FIXED | "The protocol specifies intervals only for the overall results (§3C). Subgroups are reported with their row counts (§3D), and breakdowns are descriptive (§3E)." |

The §0 citations checked under item 14:
- `phase_2c_validation_report.md` exists. It supports the 228 live-only route IDs (lines 87 and 259) and the 1,452 labels without segment history (line 188).
- `phase_2c_review_corrections.md` §4 "Non-positive geometry" exists. It supports the claim: 60 zero-length segments with a repeated stop ID, 2 with decreasing frozen measures, and all 16 upper ≤ 0 labels on flagged segments.
- `run_record.interface.features` exists and holds the 27 feature names (`pb_*` and `up_*` among them).

### Whole-report numeric re-check

- I re-read the whole revised report and re-checked it against the JSON and long CSV.
- All table cells, prose figures and CIs match the source to the stated rounding.
- The new figures are correct: 2,110; 5.4×; 6.0×; 37 %; 0.79998 – 0.80444; 6.990 / 0.8213; 7.700 / 0.8050; −0.906.
- No figure changes sign or ordering.
- The partition sums are unchanged and correct.

### Remaining issues

**R1. §10 final sentence overclaims for two subgroups. Must-fix.**
- Report: "The result supports the model as a modest improvement in error magnitude over a strong historical baseline, consistent across the pre-declared subgroups and under the older cutoff."
- Source: the model has the *higher* mean violation in 2 of the 7 pre-declared subgroups, under both cutoffs:
  - non-positive geometry: +0.016 s primary, +0.016 s sensitivity;
  - upper ≤ 0: +3.336 s primary, +3.365 s sensitivity.
- §4 and §6 of the report state this correctly.
- Fix: "consistent across the attachment-status groups, the unseen-segment subgroup, every day, route-confidence level and hour, and under the older cutoff, except the two non-positive-geometry subgroups (label-construction artefacts)". A shorter version would also do, as long as it is not unqualified.

**R2. §0 points to the wrong section of the attachment-method document. Should-fix.**
- Report: "`reports/phase_2c/phase_2c_attachment_method.md` §6".
- In that file, §6 is "Replay check on frozen dates (method validation)". The geometry-defect statement is step 6 of the numbered list in **§3, "Processing a holdout day"** (line 74).
- Fix: cite "§3, step 6".

**Note.** §10 calls 23:00 one of the "sparse hours". It has 41,276 labels, while 01:00, which did not reverse, has 3,216. The counts are stated in §5.5, so this is a wording note only.

## Final confirmation

**Verdict: ACCURATE AND COMPLIANT**

I checked the three remaining edits read-only. The frozen metrics hashes are unchanged (`849977af…`, `b24201c4…`).

**R1: CONFIRMED FIXED.**
- §10 now reads: "This improvement holds in all four attachment-status groups and in the unseen-segment subgroup, under both cutoffs. The exceptions are the two label-artefact subgroups, where the model's mean violation is slightly higher: non-positive geometry (+0.016 s) and upper ≤ 0 (+3.336 s)."
- The source supports every part of it:
  - All four status groups and the unseen-segment subgroup are lower for the model under both cutoffs. Sensitivity unseen-segment difference: −7.604 s.
  - Primary differences: +0.01593 s for non-positive geometry and +3.33607 s for upper ≤ 0.
- Optional nit: for upper ≤ 0, "slightly" understates the gap, which is 4.336 s against 1.000 s. "Higher" alone would be more exact. The values are printed, so this is not a correctness issue.

**R2: CONFIRMED FIXED.**
- §0 now cites `phase_2c_attachment_method.md` §3 (step 6). That step is at line 74 of the file, inside "## 3. Processing a holdout day".

**Note: CONFIRMED.**
- §10 now says "the night hours 00:00, 02:00–04:00 and 23:00".
- §5.5 still says "sparse hours", but it gives the label counts alongside, so this is acceptable.

**No other change detected.**
- Unchanged since the re-review: the earlier fixes (CI 0.79998 – 0.80444, −0.906, 2,110, 5.4×, 37 %) and the §10 day, group and hour paragraph.
- `phase_2d_results_tables.csv` is still string-identical to the long CSV across 98 rows, with 0 mismatches. Its point differences are still bit-exact.
- I kept no byte copy of the earlier revision, so I confirmed this by re-reading the changed regions and spot-checking.

**Recorded only.** The frozen execution report shows the model coverage lower bound as "0.7999", a truncation of 0.79998. It is outside the edit scope of this task.

## Post-confirmation edit (author)

After the final confirmation, one word was changed as the reviewer suggested: "slightly higher" became "higher" in the last paragraph of §10. No number changed.
