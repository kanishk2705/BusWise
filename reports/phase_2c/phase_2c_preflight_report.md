# Phase 2C — Preflight report

Run before any holdout positions file was parsed. The machine-readable record is `phase_2c_preflight.json`. The final run was at commit `8566e18`; the only uncommitted path was the new `scripts/holdout_2c/` folder.

## 1. Holdout raw files against the pre-registration

Every file was hashed, not parsed. Each hash was compared with **two independent Phase 2B records**: `reports/phase_2b/holdout_raw_sha256.txt`, and the `holdout_raw_files_sha256_not_read` block of `phase_2b_preflight.json`. Both were written on 24 Dec, before the files were ever opened.

| File | Bytes | SHA-256 (verified now = pre-registered) | Match |
|---|---|---|---|
| positions_2026-12-18.parquet | 64,197,302 | `5353f454bbee1a687748e972f4960a8258aaba959a6c3691aba0445e8dff16eb` | yes |
| positions_2026-12-19.parquet | 64,282,814 | `46537214877be8398ea9deb235a5e0d491f8d5e31e8851be84fc0b82afec322b` | yes |
| positions_2026-12-20.parquet | 61,164,356 | `df4196746793f011cd98440ef1f5d057fc57c05448e3ea7bc9f2674cee79f543` | yes |
| positions_2026-12-21.parquet | 63,360,626 | `44dac17d2d0db0a494ee55ada725e46b63fe61e78cd1487a45ca0fed44316bf4` | yes |
| positions_2026-12-22.parquet | 64,752,855 | `5a66a0b53933faa6adc3e395e50ce44394d427e5992de5f722f58fd68efbe81a` | yes |
| positions_2026-12-23.parquet | 63,840,095 | `6d9b2a5c9abde17ee4421ca393e04728013484dd8e1f279d14267eb5ff71d07e` | yes |
| health_2026-12-18 … 23.parquet (6) | 70,364–71,458 | as pre-registered (see JSON) | yes |

The holdout folder contains no unexpected files. The raw files are hashed again by the test suite after processing (`test_raw_hashes_match_preregistration`). They are unchanged.

## 2. Frozen artefacts

| Artefact | Manifest | Files checked | Result |
|---|---|---|---|
| Phase 1.3A deliverables (patterns, stop sequences, metrics, reconciliation, evidence) | `routes_phase1_3a_corrections/phase_1_3a_deliverable_manifest.csv` | 17 | all match |
| Phase 1.3B deliverables | `arrivals_phase1_3b_validation/phase_1_3b_manifest.csv` | 50 | all match |
| Phase 1.3C deliverables | `traveltimes_phase1_3c_validation/phase_1_3c_manifest_sha256.csv` | 50 | all match |
| Phase 2B deliverables and repository files | `modelling_phase2b/phase_2b_manifest_sha256.csv` | 166 | all match, with one accepted amendment (below) |
| GTFS v32 (reference shapes, trips, stop times) | Phase 1.3A source fingerprints | 8 | all match |
| Phase 1.2F approved stop inventory | Phase 1.3A source fingerprints | 6 | all match |

**Frozen Phase 2B model.** `model.txt` SHA-256 is `7369136956eb8e02f72aba6977dd0b7be3735107bc46e4498bdd9355415d208d`. It matches the freeze record, the fingerprint file and the repository copy. The freeze record's own hash, `4cacc43e…ce4e`, also matches the registered value. The model is not loaded at any point in Phase 2C.

## 3. Phase 2B evaluation-boundary amendment

The Phase 2C brief requires a traceability clarification in the Phase 2B evaluation-boundary document. It was added as a new section 6, committed in `8566e18`. Sections 1–5 are unchanged.

The section records that:

- the plan was first committed as config 2b.1 in `9f933f9`, at 2026-12-24 13:41:05 +0530;
- one pre-experiment amendment, the rare-route threshold change from 5,000 to 1,000 training rows, produced config 2b.2 in `68659c4`, at 13:42:56;
- only a training-date smoke test and a training-row profile ran in between;
- the first validation experiment wrote its result at 13:55.

The history is kept as it happened; 2b.2 is not presented as the original plan.

The first preflight run (`all_checks_pass: false`) correctly flagged this file as changed. The preflight now accepts exactly this change, and only if both conditions hold:

- the version at the Phase 2B final commit `250c5e4` still matches the Phase 2B manifest;
- the current file is that version with text appended (1,546 bytes) and nothing else changed.

The re-run passed: `all_checks_pass: true`.

## 4. Repository and environment

| Item | Value |
|---|---|
| Commit at final preflight | `8566e18` |
| Python | 3.13.18 |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| pyarrow | 26.0.1 |
| scipy | 1.18.1 |
| lightgbm | 4.7.0 (not used) |
| matplotlib | 3.11.2 |
| Machine | Linux x86_64, 2 CPUs, 8 GB RAM |

Phase 2C keeps its files in separate places:

- code in `scripts/holdout_2c/`;
- tests in `tests/holdout_2c/`;
- outputs in `results/holdout_phase2c/`;
- work files in the work folder's `.cache/p2c` (holdout) and `.cache/p2c_replay` (method check).

No frozen folder is written to.

## 5. Order of operations (from the git history)

| Commit | What |
|---|---|
| `8566e18` | Boundary-document traceability amendment |
| `1c5240c` | Preflight passed; attachment method, config 2c.1 and pipeline code committed. **No holdout positions file had been parsed.** |
| `09689a1` | Replay check on frozen dates 16–17 Dec. The method reproduces the frozen labels. |
| after `09689a1` | First parse of the holdout positions files (pipeline log `results/holdout_phase2c/logs/pipeline_segment.log`) |
