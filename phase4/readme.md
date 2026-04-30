# Phase 4 — Neural Cellular Automata (NCA)

This folder is split into two subprojects so each sub-phase keeps its own code and (by default) its own results.

| Subfolder | Role |
|-----------|------|
| [`phase4/phase4_1/`](phase4_1/) | **Phase 4.1** — 2D NCA CartPole baseline (Variengien et al. via `SelfOrgControl`) |
| [`phase4/phase4_2/`](phase4_2/) | **Phase 4.2** — 1D NCA, Eulerian K4 layout, gymnasium env |

Shared at the `phase4/` level:

- [`requirements_phase4.txt`](requirements_phase4.txt) — install once for all Phase 4 work
- [`61dbe07843445f19a7b6fc7c_IMI_2021_01.pdf`](61dbe07843445f19a7b6fc7c_IMI_2021_01.pdf) — IMI 2021 paper (reference)
- `__init__.py` — makes `phase4` a proper Python package

## Environment (one-time)

```bash
conda create -n phase4_nca python=3.12 -y
conda activate phase4_nca
pip install -r phase4/requirements_phase4.txt
```

## Run Phase 4.1 (from repo root)

```bash
conda activate phase4_nca
python phase4/phase4_1/run_phase4_1.py
```

Results are written under `phase4/phase4_1/results/phase4_1/<run_name>/`.

**Helpers:** `phase4/phase4_1/analyze_phase4_1.py`, `phase4/phase4_1/visualize_phase4_1.py` — see docstrings in those files for CLI options.

## Run Phase 4.2 (1D NCA, from repo root)

Default training length and test size match Phase 4.1 (`--episodes 700`, `--test-episodes 100` after a shared `train_start` of 200). Use lower counts for a quicker dev run (for example `--episodes 300`).

```bash
conda activate phase4_nca
python phase4/phase4_2/run_phase4_2.py
```

Phase 4.2 now includes a curriculum quality gate before DQN starts:

- it evaluates curriculum fit (`R2`, `MAE`) and head symmetry (`|Q_left - Q_right|`)
- defaults are strict (`--curriculum-min-r2 0.95`, `--curriculum-max-mae 0.20`, `--curriculum-max-head-gap 0.20`)
- use `--curriculum-batches` to train longer curriculum upfront
- for long curriculum runs, prefer a safer optimizer setup (default now): `--curriculum-learning-rate 1e-3` and chunking via `--curriculum-chunk-batches`
- choose curriculum objective with `--curriculum-mode`:
  - `global` (original): both heads fit one global scalar target
  - `local` (stage 1): each output cell fits the mean of its two neighboring inputs
- use `--allow-weak-curriculum` only if you intentionally want to bypass the gate

### Reusing existing curriculum weights

Curriculum pre-training is expensive (~30 min). If you already have a good set of weights from a previous run, reuse them directly with `--curriculum-weights-path`:

```bash
python phase4/phase4_2/run_phase4_2.py \
  --curriculum-weights-path phase4/phase4_2/results/phase4_2/<old_run>/weights/curriculum_weights.weights.h5 \
  --curriculum-mode local \
  --episodes 700
```

What happens:
- The file is copied into the new run's `weights/` folder.
- Curriculum training is skipped entirely.
- The quality gate (`R2`, `MAE`, head-gap) still runs on the reused weights to confirm they are valid.
- `phase4_2_run_params.json` records `curriculum_source.mode = "reused"` and the original path for traceability.
- Incompatible with `--force-curriculum` (raises an error if both are given).

You can combine it with any DQN flags as normal:

```bash
python phase4/phase4_2/run_phase4_2.py \
  --run-name dqn_rerun_01 \
  --curriculum-weights-path phase4/phase4_2/results/phase4_2/run_20260425_052441/weights/curriculum_weights.weights.h5 \
  --curriculum-mode local \
  --episodes 1000 \
  --train-start 200
```

### Checkpoint selection quality (`--checkpoint-eval-episodes`)

By default, each candidate checkpoint is scored over **5 episodes** (`--checkpoint-eval-episodes 5`) before deciding whether to save it. The mean duration across those 5 episodes is used as the new high-score criterion, making checkpoint selection much less sensitive to a single lucky or unlucky rollout.

| Value | Behaviour |
|-------|-----------|
| `1` | Original single-episode behaviour (noisiest) |
| `5` | Default — good balance of noise reduction vs. evaluation overhead |
| `10`+ | Slower training loop; use for longer runs where you want maximum checkpoint quality |

```bash
python phase4/phase4_2/run_phase4_2.py \
  --curriculum-weights-path <path> \
  --episodes 700 \
  --checkpoint-eval-episodes 5
```

Each saved checkpoint (`*.weights.h5`) is accompanied by a `*.agg.npz` file containing the learned output-cell aggregation weights.

Results are written under `phase4/phase4_2/results/phase4_2/<run_name>/`.

**Modules:** `nca_1d.py`, `cartpole_env_1d.py`, `dqn_1d.py` live in `phase4/phase4_2/`. They are imported as `phase4.phase4_2.*`.

**Helpers:** `phase4/phase4_2/analyze_phase4_2.py`, `phase4/phase4_2/visualize_phase4_2.py` — see docstrings in those files for CLI options.

## Outputs (typical)

- **4.1:** per-run `weights/`, `checkpoints/`, `metrics/phase4_1_results.json`, `metrics/phase4_1_training_diagnostics.json`, `metrics/phase4_1_run_params.json`, `plots/`, `reports/`
- **4.2:** per-run `weights/`, `checkpoints/`, `metrics/phase4_2_results.json`, `metrics/phase4_2_training_diagnostics.json`, `metrics/phase4_2_run_params.json`, `plots/`, `reports/`

## New runs (do not overwrite old ones)

- **4.1:** Omit `--run-name` to get a timestamped folder, or use `--run-name my_exp` (fails if that name already exists). If the default name collides, the script picks `…_01`, `…_02`, …
- **4.2:** Same: default is a unique timestamped (or `…_01` suffix) run folder; explicit `--run-name` must not already exist, so a second run with the same name raises an error instead of clobbering artifacts.
