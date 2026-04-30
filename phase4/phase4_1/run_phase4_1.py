"""
Phase 4.1 — Original 2D Neural Cellular Automata CartPole Controller
=====================================================================
Runs the Variengien et al. (2021) NCA controller verbatim on CartPole.
Goal: understand the architecture and training loop before implementing
the 1D adaptation in Phase 4.2.

Reference:
    Variengien et al., "Towards Self-organized Control: Using Neural
    Cellular Automata to Robustly Control a Cart-pole Agent", IMI 2021.
    https://github.com/aVariengien/self-organized-control

Sections
--------
1. Curriculum pre-training  — NCA learns to compute the mean of its inputs.
                               This warm-up prevents vanishing gradients.
2. DQN training             — NCA replaces the Q-network in Deep Q-Learning.
3. Testing                  — Evaluate the best checkpoint found during training.

Usage
-----
    # Activate the phase4_nca conda environment first (ARM64 Python required):
    conda activate phase4_nca
    python phase4/phase4_1/run_phase4_1.py                      # full run (700 episodes)
    python phase4/phase4_1/run_phase4_1.py --curriculum-only  # just warm-up
    python phase4/phase4_1/run_phase4_1.py --episodes 300        # shorter run
    python phase4/phase4_1/run_phase4_1.py --test-episodes 50    # custom eval size
    python phase4/phase4_1/run_phase4_1.py --run-name exp_lr_schedule_b  # custom run folder

Environment
-----------
    The project's .venv is x86_64 (Rosetta 2) which cannot run TensorFlow
    due to missing AVX support on Apple Silicon.  A dedicated conda environment
    is required.  One-time setup:

        conda create -n phase4_nca python=3.12 -y
        conda activate phase4_nca
        pip install -r phase4/requirements_phase4.txt

Notes on compatibility
----------------------
- This script uses old `gym` (Variengien's env), NOT `gymnasium`.
- Rendering is disabled throughout (no display required).
- Training is CPU-only; TF 2.21 + tensorflow-metal 1.2.0 are incompatible.

Run outputs
-----------
- Each execution writes to a dedicated folder:
    phase4/phase4_1/results/phase4_1/<run_name>/
- If --run-name is omitted, a timestamped folder is created automatically.
"""

import argparse
import os
import json
import re
import shutil
from datetime import datetime
import numpy as np
import tensorflow as tf

# SelfOrgControl is installed via requirements.txt from:
# git+https://github.com/aVariengien/self-organized-control.git#subdirectory=code
import SelfOrgControl.NeuralCA as NCA
from SelfOrgControl.NCA_DQN import DQNAgent

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT_DIR = os.path.join(_HERE, "results", "phase4_1")
os.makedirs(RESULTS_ROOT_DIR, exist_ok=True)

RUN_DIR = ""
WEIGHTS_DIR = ""
CHECKPOINTS_DIR = ""
METRICS_DIR = ""
CURRICULUM_WEIGHTS = ""
RESULTS_JSON = ""
TRAINING_DIAGNOSTICS_JSON = ""
RUN_PARAMS_JSON = ""

CHECKPOINT_RE = re.compile(
    r"dqn_checkpoint_replay_(?P<replay>\d+)_score_(?P<score>[-+0-9.eE]+)_(?P<it>[-+0-9.eE]+)_it\.weights\.h5$"
)


def _default_run_name() -> str:
    return datetime.now().strftime("run_%Y%m%d_%H%M%S")


def _make_unique_default_run_name(base_name: str) -> str:
    candidate = base_name
    idx = 1
    while os.path.exists(os.path.join(RESULTS_ROOT_DIR, candidate)):
        candidate = f"{base_name}_{idx:02d}"
        idx += 1
    return candidate


def configure_run_paths(run_name: str) -> None:
    global RUN_DIR, WEIGHTS_DIR, CHECKPOINTS_DIR, METRICS_DIR, CURRICULUM_WEIGHTS, RESULTS_JSON, TRAINING_DIAGNOSTICS_JSON, RUN_PARAMS_JSON

    RUN_DIR = os.path.join(RESULTS_ROOT_DIR, run_name)
    WEIGHTS_DIR = os.path.join(RUN_DIR, "weights")
    CHECKPOINTS_DIR = os.path.join(RUN_DIR, "checkpoints")
    METRICS_DIR = os.path.join(RUN_DIR, "metrics")

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    CURRICULUM_WEIGHTS = os.path.join(WEIGHTS_DIR, "curriculum_weights.weights.h5")
    RESULTS_JSON = os.path.join(METRICS_DIR, "phase4_1_results.json")
    TRAINING_DIAGNOSTICS_JSON = os.path.join(METRICS_DIR, "phase4_1_training_diagnostics.json")
    RUN_PARAMS_JSON = os.path.join(METRICS_DIR, "phase4_1_run_params.json")


def write_run_params(args: argparse.Namespace) -> None:
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_dir": RUN_DIR,
        "cli_args": vars(args),
        "fixed_hyperparameters": {
            "curriculum": {
                "learning_rate": 5e-3,
                "batch_size": 16,
                "grid_size": 32,
                "channel_n": 6,
                "ca_steps_per_sample": [50, 60],
                "replace_proba": 0.01,
                "task_loss_w": 0.5,
                "grid_pool_size": 100,
                "repeat_input": 1,
                "torus_boundaries": False,
                "penalize_overflow": True,
                "overflow_w": 1e2,
                "use_hidden_inputs": True,
                "perturb_io_pos": True,
                "add_noise": False,
                "damage": True,
            },
            "dqn": {
                "learning_rate_base": 5e-3,
                "learning_rate_schedule_boundaries": [1000, 10000],
                "learning_rate_schedule_values": [5e-3, 5e-4, 5e-6],
                "epsilon_start": 1.0,
                "epsilon_decay": 0.999,
                "batch_size": 128,
                "train_start": args.train_start,
                "repeat_input": 2,
            },
            "test": {
                "batch_size": 1,
                "damage": False,
            },
        },
        "model_layout": {
            "input_cells": INP_CELL_POS,
            "output_cells": OUT_CELL_POS,
            "input_scale_factors": IN_FACTORS.tolist(),
            "output_scale_factor": OUT_FACTOR,
        },
    }
    with open(RUN_PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[metrics] Run params saved -> {RUN_PARAMS_JSON}")


def _collect_checkpoint_tags() -> list[dict]:
    rows = []
    if not os.path.isdir(CHECKPOINTS_DIR):
        return rows
    for name in os.listdir(CHECKPOINTS_DIR):
        m = CHECKPOINT_RE.match(name)
        if not m:
            continue
        rows.append(
            {
                "file": os.path.join(CHECKPOINTS_DIR, name),
                "replay": int(m.group("replay")),
                "score_tag": float(m.group("score")),
                "it_tag": float(m.group("it")),
            }
        )
    rows.sort(key=lambda x: x["replay"])
    return rows


def write_training_diagnostics(agent: DQNAgent) -> None:
    checkpoints = _collect_checkpoint_tags()
    best_so_far = []
    running_best = float("-inf")
    for row in checkpoints:
        running_best = max(running_best, float(row["score_tag"]))
        best_so_far.append(running_best)

    loss_history = []
    if hasattr(agent, "model") and hasattr(agent.model, "neuralCA"):
        loss_history = [float(v) for v in getattr(agent.model.neuralCA, "loss_history", [])]

    stride = max(1, int(np.ceil(len(loss_history) / 4000))) if loss_history else 1
    sampled = loss_history[::stride] if loss_history else []

    payload = {
        "run_dir": RUN_DIR,
        "checkpoint_history": checkpoints,
        "checkpoint_best_so_far": best_so_far,
        "loss_history_full_count": len(loss_history),
        "loss_history_sampling_stride": stride,
        "loss_history_sampled": sampled,
    }

    with open(TRAINING_DIAGNOSTICS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[metrics] Training diagnostics saved -> {TRAINING_DIAGNOSTICS_JSON}")

# ── Architecture constants (Variengien paper, Section 3) ──────────────────────
#
# The 8 input cells are arranged in an octagon on a 32×32 grid.
# Each observation (x, ẋ, θ, θ̇) is mapped to 2 input cells (redundancy=2).
# The 2 output cells are offset by 2 cells from the octagon's center.
#
#   Observation      | Input cell positions (row, col)
#   -----------------+--------------------------------
#   Cart position    | (11,26)  (25,20)
#   Cart velocity    | (5,20)   (19,6)
#   Pole angle       | (19,26)  (5,12)
#   Pole ang. vel.   | (25,12)  (11,6)
#
#   Q-left output    | (13,16)
#   Q-right output   | (17,16)

INP_CELL_POS = [
    (11, 26), (25, 20),   # cart position  (x)
    (5,  20), (19,  6),   # cart velocity  (ẋ)
    (19, 26), (5,  12),   # pole angle     (θ)
    (25, 12), (11,  6),   # pole ang. vel. (θ̇)
]
OUT_CELL_POS = [
    (13, 16),             # Q-left
    (17, 16),             # Q-right
]

# Observation scaling factors from DQNAgent (keep identical to Variengien)
IN_FACTORS  = np.array([2., 0.25, 4., 0.15])
OUT_FACTOR  = 0.01


# ── 1. Curriculum pre-training ─────────────────────────────────────────────────
def run_curriculum(force_retrain: bool = False, reuse_path: str = "") -> None:
    """
    Train the NCA to output the mean of its 8 input values.

    This gives the network a warm start: it learns to propagate information
    from input cells to output cells and stabilize intermediate cell states.
    Without this, the Q-value outputs collapse to a constant (vanishing
    gradients through the deep unrolled CA steps).

    Stopping criterion: Variengien uses visual inspection of the loss curve
    (log10 loss ≈ -1.0). We run for 4000 batches which replicates the
    notebook's default.
    """
    if reuse_path:
        src = os.path.abspath(os.path.expanduser(reuse_path))
        if not os.path.isfile(src):
            raise FileNotFoundError(f"--curriculum-weights-path not found: {src}")
        shutil.copy2(src, CURRICULUM_WEIGHTS)
        print(f"[curriculum] Reused weights from {src}")
        print(f"[curriculum] Copied to -> {CURRICULUM_WEIGHTS}")
        print("[curriculum] Skipping training.")
        return

    if os.path.exists(CURRICULUM_WEIGHTS) and not force_retrain:
        print(f"[curriculum] Weights found at {CURRICULUM_WEIGHTS}, skipping.")
        return

    print("=" * 60)
    print("Phase 4.1 — Step 1: Curriculum pre-training")
    print("  Task : NCA computes mean of 8 inputs → propagates to 2 outputs")
    print("  Grid : 32×32, 6 channels, stochastic update (p=0.5)")
    print("=" * 60)

    lr = 5e-3
    nca = NCA.TrainableNeuralCA(
        input_electrodes=INP_CELL_POS,
        output_electrodes=OUT_CELL_POS,
        grid_size=32,
        batch_size=16,
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=100,
        learning_rate=lr,
        repeat_input=1,           # no redundancy during curriculum
        torus_boundaries=False,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=True,
        add_noise=False,
        damage=True,
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )

    print("\nModel summary:")
    nca.neuralCA.dmodel.summary()

    # 4000 batches × 16 samples — same as the notebook default
    inputs_b  = (np.random.random((4000, 16, 8)) - 0.5) * 2
    # target = mean of 8 inputs, repeated for both output cells, scaled ×4
    targets_b = np.repeat(
        np.expand_dims(np.mean(inputs_b, axis=-1), -1), 2, axis=-1
    ) * 4

    nca.fit(inputs_b, targets_b, verbose=True, use_batch=True)
    nca.neuralCA.dmodel.save_weights(CURRICULUM_WEIGHTS)
    print(f"\n[curriculum] Weights saved → {CURRICULUM_WEIGHTS}")


# ── 2. DQN training ────────────────────────────────────────────────────────────
def run_dqn(episodes: int = 700, train_start: int = 1000) -> DQNAgent:
    """
    Replace the standard Q-network with the NCA and train via Deep Q-Learning.

    Key design points carried from Variengien:
    - Pool-based experience replay: cart-pole states AND grid states are stored
      in separate pools and sampled independently (simulates long-term dynamics).
    - The NCA runs 50–60 micro-steps between each environment step.
    - Half the grids in the pool are randomly damaged each iteration.
    - Training starts only after `train_start` experiences are in memory.

    The paper trains for ~700 replays / ~15k gradient steps.  Set `episodes`
    lower for a quick sanity check; score >100 already means something learned
    (random policy averages ~21, P(score>100 | random) < 0.0005).
    """
    print("\n" + "=" * 60)
    print(f"Phase 4.1 — Step 2: DQN training ({episodes} episodes)")
    print("  Loads curriculum weights, then trains with DQN.")
    print("  Best checkpoint is auto-saved when a new high score is reached.")
    print("=" * 60)

    lr = 5e-3
    lr_sched = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
        [1000, 10000], [lr, lr * 0.1, lr * 0.001]
    )

    agent = DQNAgent()
    agent.epsilon       = 1.0
    agent.epsilon_decay = 0.999
    agent.batch_size    = 128
    agent.EPISODES      = episodes
    # Save checkpoints in structured results subfolder
    agent.file_name = os.path.join(CHECKPOINTS_DIR, "dqn_checkpoint_replay_")
    # Lower train_start so gradient updates begin within our episode budget.
    # Variengien default is 1000; with max_env_it=2 that needs 500 replays to
    # warm up.  We reduce it so training is visible within a shorter run.
    agent.train_start   = train_start

    agent.model = NCA.TrainableNeuralCA(
        input_electrodes=INP_CELL_POS,
        output_electrodes=OUT_CELL_POS,
        grid_size=32,
        batch_size=16,
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=100,
        learning_rate=lr_sched,
        repeat_input=2,           # redundancy=2: each obs → 2 input cells
        torus_boundaries=False,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=True,
        add_noise=False,
        damage=True,
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )

    # Load the curriculum warm-start
    agent.model.neuralCA.dmodel.load_weights(CURRICULUM_WEIGHTS)
    print("[dqn] Curriculum weights loaded. Starting training...\n")

    # Keras >=3 requires `.weights.h5`, but upstream SelfOrgControl builds
    # checkpoint names without that suffix. Patch locally for compatibility.
    raw_save_weights = agent.model.neuralCA.dmodel.save_weights

    def _save_weights_compat(filepath, *args, **kwargs):
        fixed_path = filepath
        if isinstance(filepath, str) and not filepath.endswith(".weights.h5"):
            fixed_path = f"{filepath}.weights.h5"
            # Keep upstream tracker aligned with the actual file on disk.
            if getattr(agent, "best_model_name", None) == filepath:
                agent.best_model_name = fixed_path
        return raw_save_weights(fixed_path, *args, **kwargs)

    agent.model.neuralCA.dmodel.save_weights = _save_weights_compat

    agent.run()
    return agent


# ── 3. Testing ─────────────────────────────────────────────────────────────────
def test_agent(agent: DQNAgent, nb_episodes: int = 100) -> dict:
    """
    Evaluate the best checkpoint found during DQN training.
    Uses batch_size=1 and no damage for clean evaluation.
    """
    print("\n" + "=" * 60)
    print(f"Phase 4.1 — Step 3: Testing ({nb_episodes} episodes)")
    print("=" * 60)

    lr = 5e-3
    agent_test = DQNAgent()
    agent_test.model = NCA.TrainableNeuralCA(
        input_electrodes=INP_CELL_POS,
        output_electrodes=OUT_CELL_POS,
        grid_size=32,
        batch_size=1,             # batch_size=1 speeds up single-episode eval
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=1,
        learning_rate=lr,
        repeat_input=2,
        torus_boundaries=False,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=True,
        add_noise=False,
        damage=False,             # no damage at test time
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )
    agent_test.model.neuralCA.dmodel.load_weights(agent.best_model_name)

    mean_s, std_s, mean_t, std_t = agent_test.test(
        nb_episode=nb_episodes, verbose=1, render=False
    )
    print(f"\n{'─'*40}")
    print(f"  Mean score    : {mean_s:.2f} ± {std_s:.2f}")
    print(f"  Mean duration : {mean_t:.1f} ± {std_t:.1f} steps")
    print(f"  Best model    : {agent.best_model_name}")
    print(f"{'─'*40}")

    results = {
        "mean_score": float(mean_s),
        "std_score": float(std_s),
        "mean_duration": float(mean_t),
        "std_duration": float(std_t),
        "best_model": agent.best_model_name,
        "nb_test_episodes": nb_episodes,
        "run_dir": RUN_DIR,
    }

    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved → {RESULTS_JSON}")

    return results


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4.1 — original 2D NCA CartPole")
    p.add_argument(
        "--curriculum-only", action="store_true",
        help="Run only the curriculum pre-training step and exit."
    )
    p.add_argument(
        "--episodes", type=int, default=700,
        help="Number of DQN replay episodes (default: 700, paper uses ~700+)."
    )
    p.add_argument(
        "--force-curriculum", action="store_true",
        help="Re-run curriculum pre-training even if weights already exist."
    )
    p.add_argument(
        "--test-episodes", type=int, default=100,
        help="Number of test episodes after training (default: 100)."
    )
    p.add_argument(
        "--run-name", type=str, default=None,
        help="Optional run folder name under phase4/phase4_1/results/phase4_1/."
    )
    p.add_argument(
        "--train-start", type=int, default=1000,
        help=(
            "Replay buffer size before DQN weight updates begin (default: 1000, "
            "matching the original Variengien paper). Use 200 to match earlier "
            "phase4_1 runs, or lower for quick dev runs."
        ),
    )
    p.add_argument(
        "--curriculum-weights-path", type=str, default="",
        help=(
            "Path to an existing curriculum .weights.h5 file to reuse. "
            "Skips curriculum training entirely. The file is copied into the "
            "new run's weights/ folder."
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.run_name:
        if os.path.exists(os.path.join(RESULTS_ROOT_DIR, args.run_name)):
            raise FileExistsError(
                f"Run folder already exists: {os.path.join(RESULTS_ROOT_DIR, args.run_name)}\n"
                "Use a different --run-name or omit it for an auto-generated run folder."
            )
        run_name = args.run_name
    else:
        run_name = _make_unique_default_run_name(_default_run_name())

    configure_run_paths(run_name)
    print(f"[paths] Run output folder: {RUN_DIR}")
    write_run_params(args)

    run_curriculum(
        force_retrain=args.force_curriculum,
        reuse_path=args.curriculum_weights_path,
    )

    if args.curriculum_only:
        print("\n[done] Curriculum-only mode. Exiting.")
    else:
        agent = run_dqn(episodes=args.episodes, train_start=args.train_start)
        write_training_diagnostics(agent)
        if agent.best_model_name:
            test_agent(agent, nb_episodes=args.test_episodes)
        else:
            print("\n[warning] No best model was saved (training may need more episodes).")
            print("  Try: python phase4/phase4_1/run_phase4_1.py --episodes 1000")
