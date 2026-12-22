# Phase 1.3B checkpoint (22 Dec 2026, 16:31 IST) — work in progress, NOT for review yet

Done
- Thresholds predeclared and committed before any output: commit 0958639 (config text later clarified for the loop rule; no threshold changed).
- Detector (scripts/arrivals/phase_1_3b.py), assembly (phase_1_3b_assemble.py), charts script, 15 synthetic core tests (all pass),
  independent checks (tests/arrivals/checks_1_3b.py), output tests, mutation script, raw-GPS audit script — committed here.
- Full run done from the working tree: extract 596 s, assemble 1,186 s (peak 2.5 GB). Outputs in results/arrivals_phase1_3b
  (not in git; 2.0 GB + 1.3 GB gz CSV, parquet by bucket). checks: 35,724,245 expected visits = 21,437,850 event rows
  + 14,286,395 visit exceptions; sources unchanged = true.

Still to do (next session)
1. Look at the charts (charts/), fix if needed.
2. Run tests/arrivals (core + outputs) with full log; run scripts/audit/phase_1_3b_mutations.py and phase_1_3b_audit.py.
3. Clean-checkout reproducibility re-run (extract + assemble) and SHA-256 comparison; manifest.
4. Quantify limitations (reason breakdowns, sampling, partial trips, live-only, close/opposite stops, terminal dwell, confidence).
5. Write phase_1_3b_report.md; commit; journal; deliver; stop for ChatGPT review.
