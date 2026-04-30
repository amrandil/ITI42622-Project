"""
Phase 4.2 — 1D Neural Cellular Automata CartPole (Eulerian K4 layout)
======================================================================
1. Curriculum: NCA learns to predict a shared target (mean of 4 input obs × 4) on Q_L and Q_R.
2. DQN: same loop as Variengien with DQNAgent1D + toroidal 1D NCA.
3. Test: load best weights, run episodes.

Run from project root (conda env `phase4_nca` recommended):
    python phase4/phase4_2/run_phase4_2.py
    python phase4/phase4_2/run_phase4_2.py --episodes 300        # shorter dev run
    python phase4/phase4_2/run_phase4_2.py --curriculum-only

Each run writes to its own folder under results/phase4_2/ (default: timestamp, or
--run-name; existing name raises FileExistsError). Default names get _01, _02, …
if a collision occurs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from dataclasses import dataclass
import time

import numpy as np
import tensorflow as tf

# Project root on sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from phase4.phase4_2.dqn_1d import DQNAgent1D
from phase4.phase4_2.nca_1d import (  # noqa: E402
    EULERIAN_PATH_ARR,
    GRID_LEN,
    INPUT_CELL_POSITIONS,
    OUTPUT_CELL_POSITIONS,
    TrainableNeuralCA,
)

RESULTS_ROOT = os.path.join(_HERE, "results", "phase4_2")
os.makedirs(RESULTS_ROOT, exist_ok=True)
RUN_NAME = ""

CHECKPOINT_RE = re.compile(
    r"dqn1d_replay_(?P<replay>\d+)_score_(?P<score>[-+0-9.eE]+)_(?P<it>[-+0-9.eE]+)_it\.weights\.h5$"
)


@dataclass
class CurriculumGateConfig:
    mode: str = "global"
    eval_samples: int = 200
    eval_steps: int = 55
    min_r2: float = 0.95
    max_mae: float = 0.20
    max_head_gap: float = 0.20
    local_min_r2: float = 0.95
    local_max_mae: float = 0.20
    allow_weak: bool = False


def _all_finite(arr: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(arr)))


def _local_targets_from_raw_inputs(raw_inputs: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """
    Build per-output local targets from neighboring inputs on the Eulerian ring.
    raw_inputs shape: (..., 4), return shape: (..., 12)
    """
    mapped = np.asarray(raw_inputs, dtype=np.float32)[..., EULERIAN_PATH_ARR]
    neigh = np.roll(mapped, shift=-1, axis=-1)
    return 0.5 * (mapped + neigh) * float(scale)


def _train_one_local_flow_sample(nca: TrainableNeuralCA, raw_input_batch: np.ndarray, local_scale: float) -> float:
    """
    One curriculum optimization sample with local-flow targets:
    each output cell learns mean(left_neighbor_input, right_neighbor_input).
    """
    assert raw_input_batch.shape == (nca.batch_size, 4)
    ca_in = nca.change_to_ca_shape(raw_input_batch, batch=True, is_input=True)  # (B, 12)
    target_12 = _local_targets_from_raw_inputs(raw_input_batch, scale=local_scale)  # (B, 12)

    if nca.perturb_io_pos:
        if np.random.random() < 0.1:
            grids, out_pos, in_pos, hid = nca.grid_pool.reinit_and_sample()
        else:
            grids, out_pos, in_pos, hid = nca.grid_pool.sample()
        nca.neuralCA.build_io_tensors(
            input_electrodes=in_pos,
            output_electrodes=out_pos,
            hidden_inputs=hid,
            custom_input_signal=True,
        )
    else:
        grids, _, _, _ = nca.grid_pool.sample()

    ca_in_tf = tf.cast(ca_in, tf.float32)
    target_tf = tf.cast(target_12, tf.float32)
    grids_tf = tf.cast(grids, tf.float32)

    nb_ca_steps = tf.random.uniform(
        [],
        int(nca.ca_steps_per_sample[0]),
        int(nca.ca_steps_per_sample[1]) + 1,
        tf.int32,
    )
    with tf.GradientTape() as tape:
        final_grids = nca.run_ca(ca_in_tf, grids_tf, nb_ca_steps)
        out_states = nca.neuralCA.get_output_cell_states(final_grids)[:, :, 0]  # (B, 12)
        task_loss = tf.reduce_mean(tf.square(out_states - target_tf), axis=1)
        if nca.penalize_overflow:
            overflow = tf.reduce_mean(
                tf.square(tf.clip_by_value(final_grids, -5.0, 5.0) - final_grids), axis=[1, 2]
            )
            batch_losses = nca.task_loss_w * task_loss + nca.overflow_w * overflow
        else:
            batch_losses = nca.task_loss_w * task_loss
        loss = tf.reduce_sum(batch_losses)

    grads = tape.gradient(loss, nca.neuralCA.dmodel.weights)
    safe_pairs = []
    for g, w in zip(grads, nca.neuralCA.dmodel.weights):
        if g is None:
            continue
        safe_pairs.append((g / (tf.norm(g) + 1e-8), w))
    nca.optimizer.apply_gradients(safe_pairs)

    final_np = final_grids.numpy()
    if np.random.random() < nca.replace_proba:
        worst_idx = int(np.argmax(batch_losses.numpy()))
        final_np[worst_idx] = np.zeros((nca.grid_size, nca.ca_nb_channel), dtype=np.float32)
    nca.grid_pool.commit(final_np)

    return float(loss.numpy())


def _default_run() -> str:
    return datetime.now().strftime("run_%Y%m%d_%H%M%S")


def _make_unique_default_run_name(base: str) -> str:
    """If `base` already exists under results, append _01, _02, ... (same as Phase 4.1)."""
    candidate = base
    idx = 1
    while os.path.exists(os.path.join(RESULTS_ROOT, candidate)):
        candidate = f"{base}_{idx:02d}"
        idx += 1
    return candidate


def set_paths(run_name: str) -> None:
    global RUN_NAME
    RUN_NAME = run_name
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    d = os.path.join(RESULTS_ROOT, run_name)
    os.makedirs(d, exist_ok=True)
    for sub in ("weights", "checkpoints", "metrics"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)


def paths() -> dict:
    base = os.path.join(RESULTS_ROOT, RUN_NAME)
    return {
        "weights": os.path.join(base, "weights"),
        "checkpoints": os.path.join(base, "checkpoints"),
        "metrics": os.path.join(base, "metrics"),
        "curriculum": os.path.join(base, "weights", "curriculum_weights.weights.h5"),
        "results_json": os.path.join(base, "metrics", "phase4_2_results.json"),
        "training_diag_json": os.path.join(base, "metrics", "phase4_2_training_diagnostics.json"),
        "curriculum_diag_json": os.path.join(base, "metrics", "phase4_2_curriculum_diagnostics.json"),
        "run_params_json": os.path.join(base, "metrics", "phase4_2_run_params.json"),
    }


def _collect_checkpoint_tags() -> list[dict]:
    ckpt_dir = paths()["checkpoints"]
    rows = []
    if not os.path.isdir(ckpt_dir):
        return rows
    for name in os.listdir(ckpt_dir):
        m = CHECKPOINT_RE.match(name)
        if not m:
            continue
        rows.append(
            {
                "file": os.path.join(ckpt_dir, name),
                "replay": int(m.group("replay")),
                "score_tag": float(m.group("score")),
                "it_tag": float(m.group("it")),
            }
        )
    rows.sort(key=lambda x: x["replay"])
    return rows


def write_training_diagnostics(ag: DQNAgent1D) -> dict:
    checkpoints = _collect_checkpoint_tags()
    best_so_far = []
    running_best = float("-inf")
    for row in checkpoints:
        running_best = max(running_best, float(row["score_tag"]))
        best_so_far.append(running_best)

    loss_history = []
    if hasattr(ag, "model") and hasattr(ag.model, "neuralCA"):
        loss_history = [float(v) for v in getattr(ag.model.neuralCA, "loss_history", [])]
    stride = max(1, int(np.ceil(len(loss_history) / 4000))) if loss_history else 1
    sampled = loss_history[::stride] if loss_history else []

    out = {
        "run_name": RUN_NAME,
        "checkpoint_history": checkpoints,
        "checkpoint_best_so_far": best_so_far,
        "loss_history_full_count": len(loss_history),
        "loss_history_sampling_stride": stride,
        "loss_history_sampled": sampled,
    }
    with open(paths()["training_diag_json"], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Training diagnostics ->", paths()["training_diag_json"])
    return out


def write_run_params(args: argparse.Namespace) -> None:
    p = paths()
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": RUN_NAME,
        "run_dir": os.path.join(RESULTS_ROOT, RUN_NAME),
        "cli_args": vars(args),
        "fixed_hyperparameters": {
            "curriculum": {
                "batch_size": 16,
                "grid_size": GRID_LEN,
                "channel_n": 6,
                "ca_steps_per_sample": [50, 60],
                "replace_proba": 0.01,
                "task_loss_w": 0.5,
                "grid_pool_size": 100,
                "repeat_input": 1,
                "torus_boundaries": True,
                "penalize_overflow": True,
                "overflow_w": 1e2,
                "use_hidden_inputs": True,
                "perturb_io_pos": False,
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
                "repeat_input": 1,
            },
            "test": {
                "batch_size": 1,
                "damage": False,
                "auto_reset": False,
                "cyclic_boundary": False,
            },
        },
        "model_layout": {
            "input_cells": INPUT_CELL_POSITIONS,
            "output_cells": OUTPUT_CELL_POSITIONS,
            "eulerian_path_len": len(EULERIAN_PATH_ARR),
        },
        "curriculum_source": {
            "mode": "reused" if bool(getattr(args, "curriculum_weights_path", "")) else "trained_or_cached",
            "provided_path": getattr(args, "curriculum_weights_path", "") or None,
        },
    }
    with open(p["run_params_json"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("[metrics] Run params ->", p["run_params_json"])


def _resolve_curriculum_weights_path(path_value: str) -> str:
    resolved = os.path.abspath(os.path.expanduser(path_value))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"--curriculum-weights-path file not found: {resolved}")
    if not resolved.endswith(".weights.h5"):
        raise ValueError(
            "--curriculum-weights-path must point to a Keras weights file ending with '.weights.h5'"
        )
    return resolved


def _prepare_reused_curriculum_weights(source_path: str) -> None:
    target = paths()["curriculum"]
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source_path, target)
    print(f"[curriculum] Reused weights copied from {source_path}")
    print(f"[curriculum] Reused weights target -> {target}")


# ── Curriculum (mean of 4 input channels → same target for Q_L, Q_R) ─────────
def run_curriculum(
    force: bool = False,
    curriculum_batches: int = 4000,
    curriculum_lr: float = 1e-3,
    curriculum_chunk_batches: int = 1000,
    curriculum_mode: str = "global",
    curriculum_local_scale: float = 1.0,
) -> None:
    p = paths()["curriculum"]
    curriculum_batches = int(curriculum_batches)
    if curriculum_batches <= 0:
        raise ValueError("--curriculum-batches must be > 0")
    curriculum_chunk_batches = int(curriculum_chunk_batches)
    if curriculum_chunk_batches <= 0:
        raise ValueError("--curriculum-chunk-batches must be > 0")
    if float(curriculum_lr) <= 0.0:
        raise ValueError("--curriculum-learning-rate must be > 0")
    if curriculum_mode not in ("global", "local"):
        raise ValueError("--curriculum-mode must be one of: global, local")

    if os.path.isfile(p) and not force:
        print(f"[curriculum] Found {p}, skip (use --force-curriculum).")
        return
    print("=" * 60)
    if curriculum_mode == "global":
        print("Phase 4.2 — curriculum (GLOBAL mean objective)")
    else:
        print("Phase 4.2 — curriculum (LOCAL flow objective)")
    print("=" * 60)
    lr = float(curriculum_lr)
    nca = TrainableNeuralCA(
        input_electrodes=INPUT_CELL_POSITIONS,
        output_electrodes=OUTPUT_CELL_POSITIONS,
        grid_size=GRID_LEN,
        batch_size=16,
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=100,
        learning_rate=lr,
        repeat_input=1,
        torus_boundaries=True,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=False,
        add_noise=False,
        damage=True,
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )
    nca.neuralCA.dmodel.summary()

    remaining = curriculum_batches
    chunk_idx = 0
    while remaining > 0:
        cur = min(curriculum_chunk_batches, remaining)
        chunk_idx += 1
        print(f"[curriculum] chunk {chunk_idx}: {cur} batches (remaining after this: {remaining-cur})")
        inputs_b = (np.random.random((cur, 16, 4)).astype(np.float32) - 0.5) * 2.0
        if curriculum_mode == "global":
            m = np.mean(inputs_b, axis=-1)
            targets_b = np.repeat(m[..., None], 2, axis=-1) * 4.0
            nca.fit(inputs_b, targets_b, verbose=True, use_batch=True)
        else:
            t0 = time.process_time()
            losses = []
            for i in range(cur):
                loss_i = _train_one_local_flow_sample(nca, inputs_b[i], curriculum_local_scale)
                losses.append(loss_i)
                if i % 10 == 0:
                    pct = 100.0 * i / cur
                    log_loss = float(np.log10(max(loss_i, 1e-30)))
                    print(f"\r Training: {pct:.2f} % | log10 of loss: {log_loss:.3f}   ", end="")
            t1 = time.process_time()
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            print(
                f"Training end in {t1 - t0:.3f}s. Mean log 10 loss: {np.log10(max(mean_loss, 1e-30)):.3f}"
            )
            nca.neuralCA.loss_history.extend(losses)

        # Fail fast if optimization diverges, instead of writing poisoned weights.
        recent = np.array(nca.neuralCA.loss_history[-cur:], dtype=np.float64)
        if recent.size and not _all_finite(recent):
            raise RuntimeError(
                "Curriculum training diverged to non-finite losses. "
                "Try reducing --curriculum-learning-rate (e.g. 5e-4), "
                "or use fewer --curriculum-batches."
            )
        remaining -= cur

    os.makedirs(os.path.dirname(p), exist_ok=True)
    nca.neuralCA.dmodel.save_weights(p)
    print(f"[curriculum] saved → {p}")


def evaluate_curriculum_quality(
    mode: str = "global",
    eval_samples: int = 200,
    eval_steps: int = 55,
    seed: int = 42,
    local_scale: float = 1.0,
) -> dict:
    p = paths()
    w = p["curriculum"]
    if not os.path.isfile(w):
        raise FileNotFoundError(f"Missing curriculum weights: {w}")

    nca = TrainableNeuralCA(
        input_electrodes=INPUT_CELL_POSITIONS,
        output_electrodes=OUTPUT_CELL_POSITIONS,
        grid_size=GRID_LEN,
        batch_size=1,
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=10,
        learning_rate=1e-3,
        repeat_input=1,
        torus_boundaries=True,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=False,
        add_noise=False,
        damage=False,
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )
    _ = nca.predict(np.zeros((1, 4), dtype=np.float32), use_batch=False)
    nca.neuralCA.dmodel.load_weights(w)

    rng = np.random.default_rng(seed)
    xs = (rng.random((int(eval_samples), 4), dtype=np.float32) - 0.5) * 2.0
    targets = np.mean(xs, axis=1) * 4.0
    q_preds, final_grids = nca.predict(
        xs,
        use_batch=False,
        nb_ca_steps=int(eval_steps),
        return_final_grids=True,
        sample_from_pool=False,
    )
    q_preds = np.array(q_preds)
    if not _all_finite(q_preds):
        metrics = {
            "mode": mode,
            "eval_samples": int(eval_samples),
            "eval_steps": int(eval_steps),
            "mean_mae": float("nan"),
            "mean_rmse": float("nan"),
            "mean_r2": float("nan"),
            "mean_error_bias": float("nan"),
            "head_gap_mean_abs": float("nan"),
            "q_left_mae": float("nan"),
            "q_right_mae": float("nan"),
            "non_finite_predictions": True,
        }
        with open(p["curriculum_diag_json"], "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print("[curriculum] quality check detected non-finite predictions.")
        print(f"[curriculum] diagnostics -> {p['curriculum_diag_json']}")
        return metrics

    q_left = q_preds[:, 0]
    q_right = q_preds[:, 1]
    q_mean = np.mean(q_preds, axis=1)
    err = q_mean - targets
    var = float(np.sum((targets - targets.mean()) ** 2))
    r2 = float(1.0 - np.sum(err**2) / var) if var > 0 else float("nan")

    local_preds = []
    for g in final_grids:
        out_info = nca.neuralCA.get_output_cell_states(tf.cast(g, tf.float32)).numpy()[0, :, 0]
        local_preds.append(out_info)
    local_preds = np.array(local_preds, dtype=np.float32)
    local_targets = _local_targets_from_raw_inputs(xs, scale=local_scale)
    if not _all_finite(local_preds):
        local_mae = float("nan")
        local_rmse = float("nan")
        local_r2 = float("nan")
    else:
        local_err = local_preds - local_targets
        local_mae = float(np.mean(np.abs(local_err)))
        local_rmse = float(np.sqrt(np.mean(local_err**2)))
        local_var = float(np.sum((local_targets - local_targets.mean()) ** 2))
        local_r2 = float(1.0 - np.sum(local_err**2) / local_var) if local_var > 0 else float("nan")

    metrics = {
        "mode": mode,
        "eval_samples": int(eval_samples),
        "eval_steps": int(eval_steps),
        "mean_mae": float(np.mean(np.abs(err))),
        "mean_rmse": float(np.sqrt(np.mean(err**2))),
        "mean_r2": r2,
        "mean_error_bias": float(np.mean(err)),
        "head_gap_mean_abs": float(np.mean(np.abs(q_left - q_right))),
        "q_left_mae": float(np.mean(np.abs(q_left - targets))),
        "q_right_mae": float(np.mean(np.abs(q_right - targets))),
        "local_output_mae": local_mae,
        "local_output_rmse": local_rmse,
        "local_output_r2": local_r2,
        "non_finite_predictions": False,
    }
    with open(p["curriculum_diag_json"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("[curriculum] quality check:")
    if mode == "local":
        print(
            f"  local_r2={metrics['local_output_r2']:.4f} | "
            f"local_mae={metrics['local_output_mae']:.4f} | "
            f"head_gap={metrics['head_gap_mean_abs']:.4f}"
        )
    else:
        print(
            f"  mean_r2={metrics['mean_r2']:.4f} | "
            f"mean_mae={metrics['mean_mae']:.4f} | "
            f"head_gap={metrics['head_gap_mean_abs']:.4f}"
        )
    print(f"[curriculum] diagnostics -> {p['curriculum_diag_json']}")
    return metrics


def enforce_curriculum_gate(metrics: dict, gate: CurriculumGateConfig) -> None:
    fail_reasons = []
    if gate.mode == "local":
        if (
            bool(metrics.get("non_finite_predictions", False))
            or (not np.isfinite(metrics["local_output_r2"]))
            or metrics["local_output_r2"] < gate.local_min_r2
        ):
            fail_reasons.append(
                f"local_output_r2={metrics['local_output_r2']:.4f} < {gate.local_min_r2:.4f}"
            )
        if (not np.isfinite(metrics["local_output_mae"])) or metrics["local_output_mae"] > gate.local_max_mae:
            fail_reasons.append(
                f"local_output_mae={metrics['local_output_mae']:.4f} > {gate.local_max_mae:.4f}"
            )
    else:
        if (
            bool(metrics.get("non_finite_predictions", False))
            or (not np.isfinite(metrics["mean_r2"]))
            or metrics["mean_r2"] < gate.min_r2
        ):
            fail_reasons.append(f"mean_r2={metrics['mean_r2']:.4f} < {gate.min_r2:.4f}")
        if (not np.isfinite(metrics["mean_mae"])) or metrics["mean_mae"] > gate.max_mae:
            fail_reasons.append(f"mean_mae={metrics['mean_mae']:.4f} > {gate.max_mae:.4f}")
        if (not np.isfinite(metrics["head_gap_mean_abs"])) or metrics["head_gap_mean_abs"] > gate.max_head_gap:
            fail_reasons.append(
                f"head_gap_mean_abs={metrics['head_gap_mean_abs']:.4f} > {gate.max_head_gap:.4f}"
            )

    if not fail_reasons:
        print("[curriculum] gate PASSED. Proceeding to DQN.")
        return

    print("[curriculum] gate FAILED:")
    for reason in fail_reasons:
        print("  -", reason)

    if gate.allow_weak:
        print("[curriculum] continuing anyway because --allow-weak-curriculum is set.")
        return

    raise RuntimeError(
        "Curriculum quality gate failed. "
        "Re-run with stronger curriculum settings (e.g. higher --curriculum-batches), "
        "or bypass explicitly with --allow-weak-curriculum."
    )


# ── DQN ─────────────────────────────────────────────────────────────────────
def run_dqn(episodes: int, train_start: int = 1000, checkpoint_eval_episodes: int = 5) -> DQNAgent1D:
    p = paths()
    lr = 5e-3
    lr_sched = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
        [1000, 10_000], [lr, lr * 0.1, lr * 0.001]
    )
    ag = DQNAgent1D(checkpoint_dir=p["checkpoints"], checkpoint_eval_episodes=checkpoint_eval_episodes)
    ag.epsilon = 1.0
    ag.epsilon_decay = 0.999
    ag.batch_size = 128
    ag.EPISODES = episodes
    ag.train_start = int(train_start)
    ag.file_name = os.path.join(p["checkpoints"], "dqn1d_replay_")
    ag.model = TrainableNeuralCA(
        input_electrodes=INPUT_CELL_POSITIONS,
        output_electrodes=OUTPUT_CELL_POSITIONS,
        grid_size=GRID_LEN,
        batch_size=16,
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=100,
        learning_rate=lr_sched,
        repeat_input=1,
        torus_boundaries=True,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=False,
        add_noise=False,
        damage=True,
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )
    ag.model.neuralCA.dmodel.load_weights(p["curriculum"])
    print("[dqn] loaded curriculum weights; training…")
    ag.run()
    return ag


# ── Test ─────────────────────────────────────────────────────────────────────
def test_agent(ag: DQNAgent1D, nb: int) -> dict:
    p = paths()
    ag_t = DQNAgent1D(checkpoint_dir=p["checkpoints"], auto_reset=False, cyclic_boundary=False)
    ag_t.model = TrainableNeuralCA(
        input_electrodes=INPUT_CELL_POSITIONS,
        output_electrodes=OUTPUT_CELL_POSITIONS,
        grid_size=GRID_LEN,
        batch_size=1,
        channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01,
        task_loss_w=0.5,
        grid_pool_size=1,
        learning_rate=1e-3,
        repeat_input=1,
        torus_boundaries=True,
        penalize_overflow=True,
        overflow_w=1e2,
        use_hidden_inputs=True,
        perturb_io_pos=False,
        add_noise=False,
        damage=False,
        nb_hid_range=(0, 0),
        move_rad=0,
        proba_move=0.0,
    )
    w = ag.best_model_name
    if not w or not os.path.isfile(w):
        print("No best_model_name or missing file; skip test.")
        return {}
    ag_t.model.neuralCA.dmodel.load_weights(w)
    ag_t.model.load_agg_weights(w)
    m, sd, md, sdt = ag_t.test(render=False, nb_episode=nb, verbose=1)
    out = {
        "mean_score": m,
        "std_score": sd,
        "mean_duration": md,
        "std_duration": sdt,
        "best_weights": w,
    }
    with open(paths()["results_json"], "w") as f:
        json.dump(out, f, indent=2)
    print("Results →", paths()["results_json"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-name",
        default="",
        help="Folder name under results/phase4_2/ (default: timestamped, unique; fails if this name already exists).",
    )
    ap.add_argument(
        "--episodes",
        type=int,
        default=700,
        help="DQN replay episodes (default: 700, same as Phase 4.1 / Variengien).",
    )
    ap.add_argument("--curriculum-only", action="store_true")
    ap.add_argument("--force-curriculum", action="store_true")
    ap.add_argument(
        "--curriculum-batches",
        type=int,
        default=4000,
        help="Number of curriculum training batches (default: 4000).",
    )
    ap.add_argument(
        "--curriculum-mode",
        type=str,
        choices=("global", "local"),
        default="global",
        help="Curriculum objective mode: global (original) or local (neighbor-flow).",
    )
    ap.add_argument(
        "--curriculum-learning-rate",
        type=float,
        default=1e-3,
        help="Curriculum optimizer learning rate (default: 1e-3; safer than 5e-3 for long runs).",
    )
    ap.add_argument(
        "--curriculum-chunk-batches",
        type=int,
        default=1000,
        help="Train curriculum in chunks and check finiteness after each chunk (default: 1000).",
    )
    ap.add_argument(
        "--curriculum-local-scale",
        type=float,
        default=1.0,
        help="Scale factor for local-flow curriculum targets (default: 1.0).",
    )
    ap.add_argument(
        "--curriculum-gate-samples",
        type=int,
        default=200,
        help="Number of random samples used for curriculum quality gate (default: 200).",
    )
    ap.add_argument(
        "--curriculum-gate-steps",
        type=int,
        default=55,
        help="CA micro-steps used during curriculum quality gate (default: 55).",
    )
    ap.add_argument(
        "--curriculum-min-r2",
        type=float,
        default=0.95,
        help="Minimum acceptable curriculum R2 on mean output (default: 0.95).",
    )
    ap.add_argument(
        "--curriculum-max-mae",
        type=float,
        default=0.20,
        help="Maximum acceptable curriculum MAE on mean output (default: 0.20).",
    )
    ap.add_argument(
        "--curriculum-max-head-gap",
        type=float,
        default=0.20,
        help="Maximum acceptable mean |Q_left - Q_right| in curriculum check (default: 0.20).",
    )
    ap.add_argument(
        "--curriculum-local-min-r2",
        type=float,
        default=0.95,
        help="Minimum acceptable R2 for per-output local objective (used in local mode).",
    )
    ap.add_argument(
        "--curriculum-local-max-mae",
        type=float,
        default=0.20,
        help="Maximum acceptable MAE for per-output local objective (used in local mode).",
    )
    ap.add_argument(
        "--allow-weak-curriculum",
        action="store_true",
        help="If set, proceed to DQN even when the curriculum quality gate fails.",
    )
    ap.add_argument(
        "--curriculum-weights-path",
        type=str,
        default="",
        help=(
            "Reuse existing curriculum weights file (.weights.h5) instead of training curriculum "
            "for this run. The file is copied into this run's weights/ folder."
        ),
    )
    ap.add_argument(
        "--test-episodes",
        type=int,
        default=100,
        help="Test rollouts after training (default: 100, same as Phase 4.1).",
    )
    ap.add_argument(
        "--train-start",
        type=int,
        default=1000,
        help="Replay buffer size before DQN weight updates (default: 1000, matching Variengien paper).",
    )
    ap.add_argument(
        "--checkpoint-eval-episodes",
        type=int,
        default=5,
        help=(
            "Number of episodes used to score each candidate checkpoint (default: 5). "
            "Higher values reduce noise in checkpoint selection at the cost of slower training. "
            "Set to 1 to restore the original single-episode behaviour."
        ),
    )
    a = ap.parse_args()
    if a.run_name and a.run_name.strip():
        if os.path.exists(os.path.join(RESULTS_ROOT, a.run_name.strip())):
            raise FileExistsError(
                f"Run folder already exists: {os.path.join(RESULTS_ROOT, a.run_name.strip())}\n"
                "Use a different --run-name or omit it for an auto-generated run folder."
            )
        run_name = a.run_name.strip()
    else:
        run_name = _make_unique_default_run_name(_default_run())
    set_paths(run_name)
    print(f"[paths] Run output folder: {os.path.join(RESULTS_ROOT, run_name)}")
    if a.force_curriculum and a.curriculum_weights_path.strip():
        raise ValueError(
            "Cannot use --force-curriculum together with --curriculum-weights-path. "
            "Choose one: retrain curriculum, or reuse an existing weights file."
        )
    if a.curriculum_weights_path.strip():
        a.curriculum_weights_path = _resolve_curriculum_weights_path(a.curriculum_weights_path.strip())
        _prepare_reused_curriculum_weights(a.curriculum_weights_path)
    write_run_params(a)
    if a.curriculum_weights_path.strip():
        print("[curriculum] Skipping curriculum training because --curriculum-weights-path is provided.")
    else:
        run_curriculum(
            force=a.force_curriculum,
            curriculum_batches=a.curriculum_batches,
            curriculum_lr=a.curriculum_learning_rate,
            curriculum_chunk_batches=a.curriculum_chunk_batches,
            curriculum_mode=a.curriculum_mode,
            curriculum_local_scale=a.curriculum_local_scale,
        )
    gate_cfg = CurriculumGateConfig(
        mode=a.curriculum_mode,
        eval_samples=a.curriculum_gate_samples,
        eval_steps=a.curriculum_gate_steps,
        min_r2=a.curriculum_min_r2,
        max_mae=a.curriculum_max_mae,
        max_head_gap=a.curriculum_max_head_gap,
        local_min_r2=a.curriculum_local_min_r2,
        local_max_mae=a.curriculum_local_max_mae,
        allow_weak=a.allow_weak_curriculum,
    )
    curriculum_metrics = evaluate_curriculum_quality(
        mode=gate_cfg.mode,
        eval_samples=gate_cfg.eval_samples,
        eval_steps=gate_cfg.eval_steps,
        local_scale=a.curriculum_local_scale,
    )
    enforce_curriculum_gate(curriculum_metrics, gate_cfg)
    if a.curriculum_only:
        return
    ag = run_dqn(a.episodes, train_start=a.train_start, checkpoint_eval_episodes=a.checkpoint_eval_episodes)
    write_training_diagnostics(ag)
    if ag.best_model_name:
        test_agent(ag, a.test_episodes)
    else:
        print("No checkpoint saved; increase --episodes.")


if __name__ == "__main__":
    main()
