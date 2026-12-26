# Phase 2D: final execution-gate verification

Date: 26 Dec 2026.

**Nothing has been executed.** The model was never loaded and LightGBM was never imported. No holdout prediction or metric exists.

## 1. Final commit

**Tested code commit: `453d2a2ff5c2bc35cbed4ab55684ab3ffd6c3f19`.** Everything in sections 3 to 6 was run against exactly this commit:
- the fresh independent review;
- the full clean-worktree suite;
- all mutation suites;
- the real-data dry run.

This report, the new dry-run record and the updated test log, input manifest and execution instructions are added in one evidence-only commit on top of 453d2a2. A file cannot contain the hash of the commit that adds it, so that commit's hash is reported in the journal entry and the hand-over message.

That commit changes only these files:
- `reports/phase_2d/phase_2d_final_execution_gate.md`
- `reports/phase_2d/phase_2d_independent_review_pass4.md`
- `reports/phase_2d/phase_2d_dryrun_preflight_453d2a2.json`
- `reports/phase_2d/phase_2d_final_gate_tests.log`
- `reports/phase_2d/phase_2d_scoring_input_manifest.json`
- `reports/phase_2d/phase_2d_scoring_execution_instructions.md`

None of these is among the 13 files the script's git gate requires to be unchanged, and none is a pinned input. The code that runs is therefore byte-identical to what was tested. The approved commit for `--reviewed-commit` should be that evidence commit, which is the HEAD after this report is pushed. Its diff from 453d2a2 can be checked with `git diff --name-only 453d2a2ff5c2bc35cbed4ab55684ab3ffd6c3f19 <HEAD>`.

## 2. Script

| Item | Value | Check |
|---|---|---|
| Script | `scripts/holdout_2c/evaluation/phase_2d_scoring_script.py` | the file in the worktree and its blob at HEAD give the same SHA-256 |
| SHA-256 | `cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674` | equals the required value |
| Protocol | `reports/phase_2c/phase_2c_evaluation_protocol.md`, still **v1.0** (marker present), SHA-256 `c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480` | last changed in a81decf, as frozen |

## 3. Independent review of R1–R8 (pass 4)

A fresh reviewer that did not write the code inspected a read-only detached checkout of 453d2a2. It worked from the source and tests and from probes of its own. It computed the script hash itself, did not rely on the implementation report, never imported LightGBM and never read the real model or holdout data.

Report: `phase_2d_independent_review_pass4.md`. **Verdict: SAFE TO EXECUTE ONCE.**

| Item | Verdict | How the reviewer verified it |
|---|---|---|
| R1 partial-role rerun comparison | PASS | Only the roles an earlier attempt left are compared, and an empty set is refused. Probes: identical reruns pass, and reruns that differ in primary or only in sensitivity are refused. |
| R2 complete output without a finished record | PASS | The code looks in the final folder before `.partial`. The test fails if the code looks only in `.partial` (mutation caught). |
| R3 unreadable earlier artefacts | PASS | Ten corruption probes, from a truncated parquet to a marker that is a directory, all stop with a clear `PreflightError`. |
| R4 model-loaded note | PASS | The note is written right after the checked load, and the ledger does not mistake it for a started marker. |
| R5 frozen modules are the pinned files | PASS | Checked in preflight, before the model loads. A planted `.pyc` is refused. |
| R6 interpreter-independent origin test | PASS | 85/85 tests pass under `/usr/local/bin/python` (no LightGBM) and 85/85 under the execution interpreter. |
| R7 schema and dry-run evidence | PASS | Schema 2d.2 covers `.partial`, the ledger and the new keys. The dry-run record holds the committed script hash and the execution interpreter. |
| R8 ledger cannot be bypassed | PASS | Both `run_scoring` called directly with the real model and `one_time_run` without the git record are refused before any LightGBM import. |

**Protocol v1.0 behaviour is unchanged** on every point checked:
- prediction formula;
- HA reference and chain;
- `interval_metrics`;
- `route_bootstrap` with B = 2,000, seed 2026, clusters = `route_id`;
- full population, no row removed;
- subgroups and their counts;
- six breakdowns;
- labelled sensitivity;
- context labelled not holdout.

The reviewer also confirmed that the 9 repository-side pinned files match their hashes at HEAD.

New findings were all notes, none blocking. How each was handled:
1. Cached bytecode with a matching header could stand in for a pinned `.py`. *Handled in the execution instructions:* run from a fresh detached worktree, check that `find scripts tests -name __pycache__` prints nothing, and add `-X pycache_prefix=<new empty folder>`, which the reviewer verified prevents it.
2. Two failed attempts that left different role subsets would block every later rerun. This fails closed and needs two failures; left as a limitation.
3. A test gap: no test reruns with only the sensitivity predictions changed. The code was verified correct by probe; left as a limitation.
4. R3 tests cover only the truncated-parquet case. The other cases were verified by probe; limitation.
5. A rerun's record does not list which earlier attempts loaded the model; that is in the ledger's `*.model_loaded.json` notes. *Handled:* the execution instructions say to keep the ledger folder with the results.
6. Deliberate in-process forgery (a fake ledger marker or git record) is still possible. The `--execute` command-line path is unaffected; limitation.
7. Under the interpreter without LightGBM, the R6 test exercises only the "not installed" branch. The origin comparison has its own test, so no coverage is lost.

## 4. Test suite at 453d2a2

The suite ran in a clean detached worktree at `453d2a2ff5c2bc35cbed4ab55684ab3ffd6c3f19`, with 0 uncommitted changes. The interpreter was the execution interpreter, `/root/.claude-science/cc/042486f3ed904967/compute.envs/gen/4e90f351…/bin/python` (Python 3.13.18). The log is `phase_2d_final_gate_tests.log`. All exit codes were 0.

| Suite | Result |
|---|---|
| tests/holdout_2d (Phase 2D, synthetic) | 85 passed |
| tests/holdout_2c | 32 passed |
| tests/modelling_2b | 17 passed, 1 warning |
| tests/modelling (2A) | 29 passed, 3 warnings |
| tests/traveltimes (1.3C) | 14 passed |
| tests/arrivals (1.3B) | 23 passed |
| tests/routes (1.3A) | 24 passed, 1 skipped |
| tests/stops (1.2) | 17 passed |
| **Total** | **241 passed, 1 skipped, 0 failed** |

- **Skip:** `test_reconstruction_bucket_reproducible`, an opt-in slow test (`BUSWISE_SLOW=1`). The same test is skipped in every earlier phase's log.
- **Warnings:** all are known and none is new.
  - `RuntimeWarning: invalid value encountered in multiply` at the frozen `phase_2a_models.py:166`, in the AFT-gradient tests (once in modelling_2b, once in modelling).
  - An sklearn `ConvergenceWarning` (lbfgs) in the Phase 2A suite.

## 5. Mutation results at 453d2a2 (same run)

| Mutation suite | Mutations caught | Controls passed |
|---|---|---|
| Phase 2C (`phase_2c_mutations.py`) | 28 / 28 | 14 / 14 |
| Phase 2C review (`phase_2c_review_mutations.py`) | 25 / 25 | 11 / 11 |
| Phase 2D scoring script (`phase_2d_scoring_mutations.py`) | 89 / 89 | 2 / 2 |

The Phase 2D run records the hashes of the files it ran against:
- script `cb713e69…`;
- tests `d84d81d4…`;
- fixtures `f4c3d1f4…`;
- runner `e7709900…`.

It also records `real_model_loaded: false` and `real_data_read: false`. The reviewer independently re-ran the Phase 2D mutations and also got 89/89 with 2/2 controls.

## 6. Real-data dry run (preflight only)

The dry run used the committed script at 453d2a2 with the execution interpreter (`python -B … --dry-run`).

Evidence: `phase_2d_dryrun_preflight_453d2a2.json`.

| Check | Result |
|---|---|
| `lightgbm_imported` | **false** (distribution 4.7.0 present, read from metadata only) |
| Pinned inputs | 18 / 18 pass |
| Frozen manifests | 1.3A 17, 1.3B 50, 1.3C 50 files, all pass |
| Raw holdout hashes | 12 / 12 pass |
| Population | 3,302,804; all six date counts and four status counts equal the frozen values |
| Subgroups | 1,582,097 / 729,732 / 649,981 / 340,994 / 3,350 / 16 / 1,452, all equal |
| Feature joins | primary and alternative both 3,302,804 rows, one-to-one, 12 key fields equal |
| History caps | primary 2026-12-18, alternative 2026-12-03 |
| HA chain | both files equal the frozen chain at float32, with identical levels |
| 3G context | built, labelled "CONTEXT ONLY – not holdout results"; 44 validation rows (E3_075) and 6 benchmark rows |
| Recorded script SHA-256 | `cb713e69…3cfb489`, equal to the committed script |
| Recorded interpreter | the execution interpreter, with numpy 2.5.3, pandas 3.0.5, pyarrow 26.0.1, LightGBM 4.7.0 |
| Time / peak memory | 23 s / about 3.0 GB |

The input manifest `phase_2d_scoring_input_manifest.json` now points to this record. All 18 pinned hashes and byte sizes equal the record's.

## 7. Worktree and committed files

- HEAD equals origin/main, `453d2a2ff5c2bc35cbed4ab55684ab3ffd6c3f19`, before the evidence commit.
- `git status --porcelain --untracked-files=all` was empty, including scripts/ and tests/.
- The script's worktree hash equals its blob at HEAD.
- These are all tracked:
  - execution instructions;
  - output schema;
  - input manifest;
  - tests and fixtures;
  - mutation runner;
  - suite runner;
  - review reports, passes 1–3, with pass 4 in the evidence commit;
  - dry-run record.
- The collector merge, 453d2a2 against its first parent, changed only `STATUS.md` and `data/daily/2026-12-25.json`. No pinned input or frozen artefact was touched.
- Since d96f813, the only changes outside the Phase 2D paths are those two collector files.
- Every results/ and work/ input was re-hashed in the dry run, and all match their pins.

## 8. Nothing executed

- The model was never loaded and LightGBM was never imported, by the dry run or by any test. Tests use a mock booster and fake modules.
- The ledger folder `/home/claude/results/holdout_phase2d` does not exist.
- A search of results/ and the work cache found 0 files named `phase_2d_predictions_*`, `phase_2d_holdout_metrics*` or `phase_2d_scoring_started_*`.

## 9. Remaining limitations

1. **The ledger guards against accidental re-scoring, not deliberate re-scoring.** Its markers are not tracked by git, and in-process forgery is possible outside the command-line path.
2. Two failed attempts that left different role subsets would block every later rerun. This fails closed.
3. Two test gaps: no test changes only the sensitivity predictions, and the R3 tests cover only the truncated-parquet case. Both behaviours were verified by independent probes.
4. The HA check proves that the stored values agree with the frozen chain. Whether the history tables themselves are correct rests on Phase 2C's evidence.
5. **Memory for the real run is estimated, not measured.** Preflight peaks at about 3 GB and a full-size mock run at about 4.2 GB. The run should fit in 8 GB. If it runs out of memory, that is a technical failure, and the documented rerun applies.
6. The run must follow the bytecode guard in the execution instructions: a fresh worktree, no `__pycache__`, and `-X pycache_prefix`.

## 10. Final statement

**The Phase 2D scoring script (SHA-256 `cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674`, tested at commit `453d2a2ff5c2bc35cbed4ab55684ab3ffd6c3f19`) is safe to execute once under protocol v1.0.** This holds only when it is run exactly as `phase_2d_scoring_execution_instructions.md` describes: from a fresh detached worktree at the evidence-only commit that adds this report, with the bytecode guard.

It has not been executed. It waits for ChatGPT's explicit approval of that commit.
