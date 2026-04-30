# ITI42622 — Complex Systems Modelling: CartPole Controllers

A term project that implements and compares multiple controllers for the **CartPole-v1** pole-balancing problem, progressing from simple classical baselines to Neural Cellular Automata. Each phase uses a different paradigm from complex systems / evolutionary computing — no standard deep RL (DQN, PPO, etc.) except where explicitly noted.

---

## Project Overview

| Phase | Approach | Key idea |
|-------|----------|----------|
| **1** | Linear Policy + BOXES | Random-search linear controller & reinforcement learning table |
| **2** | Random Boolean Network (RBN) | Network-based controller |
| **3** | Cellular Learning Automaton (CLA) | Learning Classifier System via Tsetlin automata |
| **4** | Neural Cellular Automata (NCA) | 2D then 1D NCA grid trained with DQN (Variengien et al. 2021) |

All phases are evaluated on the same environment (`CartPole-v1`, Gymnasium) and the same evaluation harness (`env_utils.py`).

---

## Environment Setup

### Phase 1–3 (`.venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Smoke-test the environment:

```bash
python scripts/environment_test.py   # runs one random CartPole episode
python scripts/run_wolframCA.py      # checks cakit (CLA dependency) is importable
```

### Phase 4 (conda)

Phase 4 requires TensorFlow, which needs a native ARM64 Python on Apple Silicon. It uses a separate conda environment to avoid conflicting with the Phase 1–3 venv.

```bash
conda create -n phase4_nca python=3.12 -y
conda activate phase4_nca
pip install -r phase4/requirements_phase4.txt
```

---

## Phase 1 — Linear Policy & BOXES

**What it does:**

- **Random baseline** — acts uniformly at random; sets a performance floor (~9 steps mean).
- **Linear Policy** — random search over 4-dimensional weight vectors (`w·obs > 0 → push right`); up to 2 000 trials, 5 episodes each, stops early on solve.
- **BOXES** — a tabular reinforcement learner; discretises the 4D observation into boxes and flips action entries on failure.

**Run (from project root):**

```bash
source .venv/bin/activate
python phase1/run_phase1.py
```

**Outputs** — written to `phase1/results/`:

| File | Description |
|------|-------------|
| `phase1_results.json` | All metrics (scores, weights, learning history) |
| `phase1_comparison.png` | Bar chart comparing mean episode length across all three methods |
| `linear_policy_convergence.png` | Raw trial scores + best-so-far curve for the random search |
| `boxes_learning_curve.png` | Rolling-mean learning curve over the 500 BOXES training episodes |

**Sample results:**

![Phase 1 comparison](phase1/results/phase1_comparison.png)

---

## Phase 2 — Random Boolean Network

> Not yet implemented. Placeholder directory at `phase2/`.

---

## Phase 3 — Cellular Learning Automaton (CLA)

> Not yet implemented. Placeholder directory at `phase3/`. The CLA dependency (`cakit`) is already installed via `requirements.txt` — see `docs/phase3-ca-kit_manual.md` for the API reference.

---

## Phase 4 — Neural Cellular Automata

Based on [Variengien et al. 2021](https://arxiv.org/abs/2106.15240). The NCA grid processes the CartPole observation through local cell-to-cell communication and produces a binary action. Weights are trained with experience-replay DQN.

**Activate the environment once:**

```bash
conda activate phase4_nca
```

### Phase 4.1 — 2D NCA (paper baseline)

Reproduces the original Variengien 2D grid architecture.

```bash
python phase4/phase4_1/run_phase4_1.py
```

Optional flags:

```bash
python phase4/phase4_1/run_phase4_1.py --run-name my_exp --episodes 700
```

Results → `phase4/phase4_1/results/phase4_1/<run_name>/`

| Output | Description |
|--------|-------------|
| `metrics/phase4_1_results.json` | Test scores, training diagnostics |
| `checkpoints/` | Best weight snapshots during training |
| `weights/curriculum_weights.weights.h5` | Final curriculum-pretrained weights |
| `plots/phase4_1_test_summary.png` | Test episode distribution |
| `plots/phase4_1_checkpoint_trajectory.png` | Score trajectory across saved checkpoints |
| `plots/curriculum_accuracy.png` | Curriculum pre-training fit |
| `plots/curriculum_grid_evolution.png` | How the NCA grid evolves over time |

**Sample plots:**

![Phase 4.1 test summary](phase4/phase4_1/results/phase4_1/test_run/plots/phase4_1_test_summary.png)
![Phase 4.1 checkpoint trajectory](phase4/phase4_1/results/phase4_1/test_run/plots/phase4_1_checkpoint_trajectory.png)
![Curriculum accuracy](phase4/phase4_1/results/phase4_1/test_run/plots/curriculum_accuracy.png)

Analysis helpers:

```bash
python phase4/phase4_1/analyze_phase4_1.py --run-dir phase4/phase4_1/results/phase4_1/<run_name>
python phase4/phase4_1/visualize_phase4_1.py --run-dir phase4/phase4_1/results/phase4_1/<run_name>
```

---

### Phase 4.2 — 1D NCA (Eulerian K4 layout)

A novel 1D adaptation with a Eulerian K4 cell layout. Each output cell aggregates its neighbourhood via learned weights before the Q-value head.

```bash
python phase4/phase4_2/run_phase4_2.py
```

Common options:

| Flag | Default | Purpose |
|------|---------|---------|
| `--run-name` | timestamped | Name for the output folder |
| `--episodes` | 700 | DQN training episodes |
| `--train-start` | 200 | Replay buffer warm-up |
| `--curriculum-mode` | `local` | `local` (neighbour targets) or `global` (scalar target) |
| `--curriculum-batches` | — | Extra curriculum training before DQN |
| `--checkpoint-eval-episodes` | 5 | Episodes used to score each checkpoint candidate |
| `--curriculum-weights-path` | — | Reuse weights from a previous run (skips pre-training) |

**Reusing curriculum weights** (saves ~30 min):

```bash
python phase4/phase4_2/run_phase4_2.py \
  --curriculum-weights-path phase4/phase4_2/results/phase4_2/<old_run>/weights/curriculum_weights.weights.h5 \
  --curriculum-mode local \
  --episodes 700
```

Results → `phase4/phase4_2/results/phase4_2/<run_name>/`

| Output | Description |
|--------|-------------|
| `metrics/phase4_2_results.json` | Test scores, training diagnostics |
| `checkpoints/` | Best `.weights.h5` + `.agg.npz` snapshots |
| `weights/curriculum_weights.weights.h5` | Curriculum-pretrained weights |
| `plots/phase4_2_test_summary.png` | Test episode distribution |
| `plots/phase4_2_checkpoint_trajectory.png` | Score trajectory |
| `plots/phase4_2_training_quality.png` | DQN training quality metrics |
| `plots/curriculum_accuracy.png` | Curriculum pre-training fit |
| `plots/curriculum_grid_evolution.png` | 1D grid cell evolution |
| `plots/curriculum_io_dynamics.png` | Input/output cell dynamics |

**Sample plots:**

![Phase 4.2 test summary](phase4/phase4_2/results/phase4_2/run_20260425_052441/plots/phase4_2_test_summary.png)
![Phase 4.2 checkpoint trajectory](phase4/phase4_2/results/phase4_2/run_20260425_052441/plots/phase4_2_checkpoint_trajectory.png)
![Curriculum accuracy](phase4/phase4_2/results/phase4_2/run_20260425_052441/plots/curriculum_accuracy.png)

Analysis helper:

```bash
python phase4/phase4_2/analyze_phase4_2.py --run-dir phase4/phase4_2/results/phase4_2/<run_name>
```

> **Extended Phase 4 docs** — `phase4/readme.md` has the full list of CLI flags for both subphases, curriculum gate options, checkpoint quality settings, and the output file reference.

---

## Documentation

| Document | Covers |
|----------|--------|
| [`docs/phase1-description.md`](docs/phase1-description.md) | Phase 1 algorithms in detail — environment setup, random baseline, linear policy search, BOXES learning loop |
| [`docs/phase3-ca-kit_manual.md`](docs/phase3-ca-kit_manual.md) | Phase 3 tooling — `cakit` API reference, dependency strategy, extension contracts |
| [`docs/phase4_0.md`](docs/phase4_0.md) | Phase 4 overview — motivation and subphase breakdown |
| [`docs/phase4_1-algorithm.md`](docs/phase4_1-algorithm.md) | Phase 4.1 full algorithm — initialization, exploration loop, DQN training loop, inference |
| [`docs/phase4_2-description.md`](docs/phase4_2-description.md) | Phase 4.2 full design spec — 1D NCA architecture, Eulerian K₄ layout, grid/channel spec, training config |
| [`docs/phase4_1-IMI 2021 paper.pdf`](docs/phase4_1-IMI%202021%20paper.pdf) | Reference paper — Variengien et al. 2021 (IMI) |

---

## Repository Structure

```
ITI42622-Project/
├── phase1/                      # Linear Policy & BOXES
│   ├── run_phase1.py
│   ├── linear_policy.py
│   ├── boxes.py
│   └── results/
├── phase2/                      # Random Boolean Network (not yet implemented)
├── phase3/                      # Cellular Learning Automaton (not yet implemented)
├── phase4/                      # Neural Cellular Automata
│   ├── readme.md                # Extended Phase 4 CLI reference
│   ├── requirements_phase4.txt  # Phase 4 conda env dependencies
│   ├── phase4_1/                # 2D NCA (Variengien et al.)
│   │   ├── run_phase4_1.py
│   │   ├── analyze_phase4_1.py
│   │   └── visualize_phase4_1.py
│   └── phase4_2/                # 1D NCA (Eulerian K4)
│       ├── run_phase4_2.py
│       ├── nca_1d.py
│       ├── cartpole_env_1d.py
│       ├── dqn_1d.py
│       ├── analyze_phase4_2.py
│       └── visualize_phase4_2.py
├── env_utils.py                 # Shared evaluation harness
├── scripts/
│   ├── environment_test.py      # Smoke-test: runs one random CartPole episode
│   └── run_wolframCA.py         # Smoke-test: checks cakit import works
├── docs/                        # Phase design documents and algorithm references
├── requirements.txt             # Phase 1–3 dependencies (.venv)
└── README.md                    # ← you are here
```

---

## Notes

- Phase 1–3 use the `.venv` virtual environment; Phase 4 uses the `phase4_nca` conda environment. Do not mix them.
- CLA core changes belong in the external [`Distributed-Tsetlin-Machines`](https://github.com/amrandil/Distributed-Tsetlin-Machines) repo; update the pinned commit hash in `requirements.txt` after any changes there.
- Each Phase 4 run writes to a new timestamped folder — old results are never overwritten.
- All commands in this README assume you run them from the **project root** (`ITI42622-Project/`).
