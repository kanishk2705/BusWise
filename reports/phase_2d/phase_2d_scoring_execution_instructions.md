# Phase 2D: execution instructions for the one-time holdout scoring run

**Do not run this until ChatGPT has explicitly approved it.** This document only describes the run. Preparing it loaded no model and scored nothing.

The run must happen exactly once, under protocol v1.0 (`reports/phase_2c/phase_2c_evaluation_protocol.md`, SHA-256 `c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480`).

## 1. Preconditions

1. **Approval.** ChatGPT has approved a specific commit of `kanishk2705/BusWise`. Call it `APPROVED`; it is the full 40-character hash.
2. **Repository state.** The repository is checked out at `APPROVED`:
   - `git rev-parse HEAD` equals `APPROVED`;
   - `git status --porcelain --untracked-files=no` is empty;
   - nothing untracked is under `scripts/` or `tests/`.

   If collector commits have landed on `main` since approval, run from a clean worktree at `APPROVED`: `git worktree add --detach /tmp/p2d_run APPROVED`. The script finds its inputs by absolute path, and the gate compares the worktree against `APPROVED`.
3. **Script hash.** The script's SHA-256 equals the reviewed value, `cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674`. Check with `sha256sum scripts/holdout_2c/evaluation/phase_2d_scoring_script.py`. If the hash differs, stop: the script is not the reviewed one.
4. **Interpreter.** Use the same interpreter as the dry run (`phase_2d_dryrun_preflight.json`): Python 3.13.18 with LightGBM 4.7.0, numpy 2.5.3, pandas 3.0.5 and pyarrow 26.0.1. In this workspace that is the Claude Science project environment. Do not set `BUSWISE_RESULTS`.
5. **Ledger.** The ledger folder `/home/claude/results/holdout_phase2d` does not exist, or holds no `phase_2d_scoring_*` file. It was absent at review time.
6. **Memory.** No other heavy job is running. The preflight peaks at about 3 GB, and the run as a whole needs an estimated 4–6 GB.

## 2. The command (run once)

Run from a fresh detached worktree at `APPROVED`. A fresh worktree has no `__pycache__` folders. Pass `-X pycache_prefix=<new empty folder>` as well, so that no cached bytecode can stand in for the hash-pinned source files (pass-4 review, finding 1). `-B` only stops bytecode from being written.

```bash
git -C /home/claude/buswise worktree add --detach /tmp/p2d_run APPROVED
cd /tmp/p2d_run
find scripts tests -name __pycache__ -prune -print     # must print nothing
PYC=$(mktemp -d)
python -B -X pycache_prefix="$PYC" scripts/holdout_2c/evaluation/phase_2d_scoring_script.py --execute \
  --protocol-sha256 c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480 \
  --script-sha256 cb713e698de0e3d3387717b7e1e841b57f01bdb8cda6586e77634e936cbf2674 \
  --reviewed-commit APPROVED \
  --out /home/claude/results/holdout_phase2d/scoring
```

The run then goes through these steps, and stops with `STOPPED: <reason>` (exit code 2) at the first check that fails:

1. The execute gate:
   - protocol hash;
   - script hash;
   - default results root;
   - git (HEAD, 13 tracked files unchanged, clean worktree, no untracked files under scripts/ or tests/, script blob).
2. The ledger and output-folder checks.
3. The full preflight: 18 pinned inputs, the frozen Phase 1.3 manifests, the raw holdout files, the population and subgroup counts, the joins, the history caps, the HA chain, the 3G context and the LightGBM distribution.
4. A started marker is written to the ledger.
5. The model loads once. The script checks the model file hash, the module version and origin, the 27 feature names and the 790 trees, then writes a `model_loaded` note.
6. Scoring of the primary features (cap 2026-12-18), then the sensitivity features (cap 2026-12-03):
   - full determinism re-predict;
   - metrics;
   - route bootstrap (B = 2,000, seed 2026), run twice and checked to match;
   - subgroups and breakdowns.
7. Re-verification of every input, the frozen manifests, the raw files and the script.
8. Outputs are written into `scoring.partial`, which is then renamed to `scoring`. A finished record is written to the ledger last.

## 3. After the run

- **Outputs**, in `/home/claude/results/holdout_phase2d/scoring/` (schema: `phase_2d_scoring_output_schema.json`):
  - `phase_2d_predictions_primary.parquet`
  - `phase_2d_predictions_sensitivity.parquet`
  - `phase_2d_holdout_metrics.json`
  - `phase_2d_holdout_metrics_long.csv`
  - `phase_2d_run_record.json`
  - `phase_2d_outputs_sha256.csv`
- **Recording:** commit the metrics JSON and CSV, the run record and the outputs hash list unchanged. The prediction parquets stay in results/, with their hashes in the outputs list and in the ledger record. Add the journal entry.
- **Reporting:** primary results come from `metrics["primary"]`. Sensitivity results are labelled as sensitivity. Context figures are labelled as validation or historical, never as holdout results. No threshold, subset, model or metric changes after the results have been seen.

## 4. If the run fails

- **`STOPPED` before the started marker** (gate, ledger, output folder or preflight). Nothing was scored. Fix the cause only if it is environmental, such as a missing package or a busy machine. Then run the same command again: no marker exists, so it counts as the first run. A changed input or count is not environmental. Stop and report it.
- **Failure after the started marker** (for example, out of memory, or a crash during scoring or writing). Report it first, then run the documented technical rerun:

  ```bash
  python -B -X pycache_prefix="$(mktemp -d)" scripts/holdout_2c/evaluation/phase_2d_scoring_script.py --execute <same hashes and commit> \
    --rerun-after-technical-failure "<what failed>" --out /home/claude/results/holdout_phase2d/scoring_rerun1
  ```

  The script finds every earlier attempt in the ledger. If an attempt left any predictions (in `scoring` or `scoring.partial`), the rerun must reproduce them byte for byte for every role present, or it stops. If earlier artefacts are unreadable, it stops with a clear refusal.
- **Once a finished record exists, no further run is possible.** A re-score would not be a technical rerun, and it would need a protocol amendment.
- **Keep the ledger folder** (`/home/claude/results/holdout_phase2d`, including any `*.model_loaded.json` notes) with the results. It is the record of which attempts loaded the model.
- **Never delete or move ledger markers or earlier outputs to get a run through.** The ledger guards against accidental re-scoring. It cannot stop a deliberate one.
