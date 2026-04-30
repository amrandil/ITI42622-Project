"""
Phase 4.2 — Curriculum Analysis
================================
Loads the saved Phase 4.2 curriculum weights and produces three analyses:

  1. Accuracy    — per-cell local targets (local mode) or global mean×4 (global mode)
  2. IO dynamics — how do Q_left / Q_right evolve step by step?
  3. Grid viz    — how the 1D ring self-organizes over CA micro-steps

Usage
-----
    conda activate phase4_nca
    python phase4/phase4_2/analyze_phase4_2.py
    python phase4/phase4_2/analyze_phase4_2.py --run-name run_20260425_022504

Outputs (saved to phase4/phase4_2/results/phase4_2/<run_name>/plots/)
----------------------------------------------------------------------
    curriculum_accuracy.png
    curriculum_io_dynamics.png
    curriculum_grid_evolution.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from phase4.phase4_2.nca_1d import (
    EULERIAN_PATH_ARR,
    GRID_LEN,
    INPUT_CELL_POSITIONS,
    OUTPUT_CELL_POSITIONS,
    TrainableNeuralCA,
)

RESULTS_ROOT_DIR = os.path.join(_HERE, "results", "phase4_2")
RUN_DIR = ""
WEIGHTS_DIR = ""
PLOTS_DIR = ""
CURRICULUM_WEIGHTS = ""

NCA_STEPS = 55
N_TEST = 200


def _local_targets_from_raw_inputs(raw_inputs: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Per-cell local target: mean of each cell's two neighboring inputs on the Eulerian ring."""
    mapped = np.asarray(raw_inputs, dtype=np.float32)[..., EULERIAN_PATH_ARR]  # (..., 12)
    neigh = np.roll(mapped, shift=-1, axis=-1)
    return 0.5 * (mapped + neigh) * float(scale)


def _load_curriculum_mode(run_dir: str) -> str:
    """Read curriculum mode from run_params.json; fall back to 'global' if unavailable."""
    params_path = os.path.join(run_dir, "metrics", "phase4_2_run_params.json")
    if os.path.isfile(params_path):
        with open(params_path, encoding="utf-8") as f:
            params = json.load(f)
        mode = params.get("cli_args", {}).get("curriculum_mode", "global")
        return str(mode)
    diag_path = os.path.join(run_dir, "metrics", "phase4_2_curriculum_diagnostics.json")
    if os.path.isfile(diag_path):
        with open(diag_path, encoding="utf-8") as f:
            diag = json.load(f)
        return str(diag.get("mode", "global"))
    return "global"


def _is_run_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "weights", "curriculum_weights.weights.h5"))


def resolve_run_dir(run_name: str | None) -> str:
    if run_name:
        run_dir = os.path.join(RESULTS_ROOT_DIR, run_name)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        if not _is_run_dir(run_dir):
            raise FileNotFoundError(f"Missing curriculum weights in run directory: {run_dir}")
        return run_dir

    if not os.path.isdir(RESULTS_ROOT_DIR):
        raise FileNotFoundError(f"Results root not found: {RESULTS_ROOT_DIR}")

    candidates = []
    for name in os.listdir(RESULTS_ROOT_DIR):
        path = os.path.join(RESULTS_ROOT_DIR, name)
        if os.path.isdir(path) and _is_run_dir(path):
            candidates.append(path)

    if candidates:
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]

    if _is_run_dir(RESULTS_ROOT_DIR):
        return RESULTS_ROOT_DIR

    raise FileNotFoundError(
        "No valid run directory found. Run phase4/phase4_2/run_phase4_2.py first."
    )


def configure_run_paths(run_dir: str) -> None:
    global RUN_DIR, WEIGHTS_DIR, PLOTS_DIR, CURRICULUM_WEIGHTS
    RUN_DIR = run_dir
    WEIGHTS_DIR = os.path.join(RUN_DIR, "weights")
    PLOTS_DIR = os.path.join(RUN_DIR, "plots")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    CURRICULUM_WEIGHTS = os.path.join(WEIGHTS_DIR, "curriculum_weights.weights.h5")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Phase 4.2 curriculum behavior")
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under phase4/phase4_2/results/phase4_2/ (default: latest).",
    )
    return p.parse_args()


def build_nca() -> TrainableNeuralCA:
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

    dummy = np.zeros((1, 4), dtype=np.float32)
    _ = nca.predict(dummy, use_batch=False)
    nca.neuralCA.dmodel.load_weights(CURRICULUM_WEIGHTS)
    print(f"[analyze] Loaded weights -> {CURRICULUM_WEIGHTS}")
    return nca


def plot_accuracy(nca: TrainableNeuralCA, mode: str = "global") -> None:
    print(f"\n[1/3] Accuracy test on {N_TEST} random samples  (curriculum mode: {mode}) ...")

    rng = np.random.default_rng(42)
    xs = (rng.random((N_TEST, 4), dtype=np.float32) - 0.5) * 2.0

    if mode == "local":
        _plot_accuracy_local(nca, xs)
    else:
        _plot_accuracy_global(nca, xs)


def _plot_accuracy_global(nca: TrainableNeuralCA, xs: np.ndarray) -> None:
    targets = np.mean(xs, axis=1) * 4.0

    preds = np.array(nca.predict(xs, use_batch=False, nb_ca_steps=NCA_STEPS))
    pred_mean = preds.mean(axis=1)

    mae = float(np.mean(np.abs(pred_mean - targets)))
    rmse = float(np.sqrt(np.mean((pred_mean - targets) ** 2)))
    var = float(np.sum((targets - targets.mean()) ** 2))
    r2 = float(1.0 - np.sum((pred_mean - targets) ** 2) / var) if var > 0 else float("nan")
    cell_diff = float(np.mean(np.abs(preds[:, 0] - preds[:, 1])))

    print(f"  MAE                       = {mae:.4f}")
    print(f"  RMSE                      = {rmse:.4f}")
    print(f"  R^2                       = {r2:.4f}  (1.0 = perfect)")
    print(f"  Mean |Q_left - Q_right|   = {cell_diff:.4f}  (~0 for curriculum)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Phase 4.2 curriculum accuracy  [global mode]\n"
        "Target = mean of 4 observations x 4, predicted by 1D NCA outputs",
        fontsize=11,
    )

    lim = max(float(np.max(np.abs(targets))), float(np.max(np.abs(pred_mean)))) * 1.1
    if lim <= 0:
        lim = 1.0

    ax = axes[0]
    ax.scatter(targets, pred_mean, alpha=0.4, s=12, color="steelblue", label="NCA pred")
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="perfect")
    ax.set_xlabel("Target  (mean of 4 inputs x 4)")
    ax.set_ylabel("NCA output  (mean of Q_left and Q_right)")
    ax.set_title(f"Scatter  |  R^2 = {r2:.3f}")
    ax.legend(fontsize=9)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.text(
        0.05,
        0.95,
        f"MAE  = {mae:.3f}\nRMSE = {rmse:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8),
    )

    errors = pred_mean - targets
    ax = axes[1]
    ax.hist(errors, bins=35, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0.0, color="red", lw=1.5, ls="--", label="zero error")
    ax.axvline(errors.mean(), color="orange", lw=1.5, label=f"mean error = {errors.mean():.3f}")
    ax.set_xlabel("Prediction error  (pred - target)")
    ax.set_ylabel("Count")
    ax.set_title("Error distribution")
    ax.legend(fontsize=9)

    out = os.path.join(PLOTS_DIR, "curriculum_accuracy.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def _plot_accuracy_local(nca: TrainableNeuralCA, xs: np.ndarray) -> None:
    """Accuracy plot for local-flow curriculum: each of 12 output cells vs its per-cell target."""
    local_targets = _local_targets_from_raw_inputs(xs)  # (N, 12)

    q_preds, final_grids = nca.predict(
        xs, use_batch=False, nb_ca_steps=NCA_STEPS, return_final_grids=True
    )
    local_preds = np.stack(
        [nca.neuralCA.get_output_cell_states(tf.cast(g, tf.float32)).numpy()[0, :, 0]
         for g in final_grids],
        axis=0,
    )  # (N, 12)

    flat_preds = local_preds.ravel()
    flat_tgts = local_targets.ravel()

    mae = float(np.mean(np.abs(flat_preds - flat_tgts)))
    rmse = float(np.sqrt(np.mean((flat_preds - flat_tgts) ** 2)))
    var = float(np.sum((flat_tgts - flat_tgts.mean()) ** 2))
    r2 = float(1.0 - np.sum((flat_preds - flat_tgts) ** 2) / var) if var > 0 else float("nan")
    head_gap = float(np.mean(np.abs(q_preds[:, 0] - q_preds[:, 1])))

    print(f"  local MAE                 = {mae:.4f}")
    print(f"  local RMSE                = {rmse:.4f}")
    print(f"  local R^2                 = {r2:.4f}  (1.0 = perfect)")
    print(f"  Mean |Q_left - Q_right|   = {head_gap:.4f}  (~0 for curriculum)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Phase 4.2 curriculum accuracy  [local mode]\n"
        "Target = mean(left_neighbor_input, right_neighbor_input) per output cell",
        fontsize=11,
    )

    lim = max(float(np.max(np.abs(flat_tgts))), float(np.max(np.abs(flat_preds)))) * 1.1
    if lim <= 0:
        lim = 1.0

    ax = axes[0]
    ax.scatter(flat_tgts, flat_preds, alpha=0.15, s=6, color="steelblue", label="NCA per-cell")
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="perfect")
    ax.set_xlabel("Local target  (mean of two neighboring inputs)")
    ax.set_ylabel("NCA output cell value")
    ax.set_title(f"Scatter  |  R^2 = {r2:.3f}")
    ax.legend(fontsize=9)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.text(
        0.05,
        0.95,
        f"MAE  = {mae:.3f}\nRMSE = {rmse:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8),
    )

    errors = flat_preds - flat_tgts
    ax = axes[1]
    ax.hist(errors, bins=35, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0.0, color="red", lw=1.5, ls="--", label="zero error")
    ax.axvline(errors.mean(), color="orange", lw=1.5, label=f"mean error = {errors.mean():.3f}")
    ax.set_xlabel("Prediction error  (pred - target)")
    ax.set_ylabel("Count")
    ax.set_title("Error distribution  (12 cells × 200 samples)")
    ax.legend(fontsize=9)

    out = os.path.join(PLOTS_DIR, "curriculum_accuracy.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def plot_io_dynamics(nca: TrainableNeuralCA, mode: str = "global") -> None:
    print("\n[2/3] IO dynamics (step-by-step Q trace) ...")

    rng = np.random.default_rng(7)
    n_samples = 5
    xs = (rng.random((n_samples, 4), dtype=np.float32) - 0.5) * 2.0

    if mode == "local":
        # For local mode, the meaningful reference for Q_left/Q_right is the mean
        # of the 6 local targets that feed into each head.
        local_tgts_12 = _local_targets_from_raw_inputs(xs)  # (n_samples, 12)
        from phase4.phase4_2.nca_1d import LEFT_OUT_IDX, RIGHT_OUT_IDX
        tgt_left = local_tgts_12[:, LEFT_OUT_IDX].mean(axis=1)
        tgt_right = local_tgts_12[:, RIGHT_OUT_IDX].mean(axis=1)
        tgt_label_fn = lambda i: (  # noqa: E731
            f"Q_left target={tgt_left[i]:.2f}  Q_right target={tgt_right[i]:.2f}"
        )
        mode_note = "local (per-head mean of 6 local targets shown)"
    else:
        global_tgts = np.mean(xs, axis=1) * 4.0
        tgt_left = global_tgts
        tgt_right = global_tgts
        tgt_label_fn = lambda i: f"global target = {global_tgts[i]:.2f}"  # noqa: E731
        mode_note = "global"

    all_traces = []
    for s_idx in range(n_samples):
        x_raw = xs[s_idx : s_idx + 1]
        x_in = tf.cast(nca.change_to_ca_shape(x_raw, batch=True, is_input=True), tf.float32)
        grids, out_pos, in_pos, hid = nca.grid_pool.reinit_and_sample()
        nca.neuralCA.build_io_tensors(
            input_electrodes=in_pos,
            output_electrodes=out_pos,
            hidden_inputs=hid,
            custom_input_signal=True,
        )

        trace = []
        for step in range(NCA_STEPS + 1):
            q_vals = nca.neuralCA.get_q_values(tf.cast(grids, tf.float32)).numpy()[0]
            trace.append([float(q_vals[0]), float(q_vals[1])])
            if step < NCA_STEPS:
                grids, _ = nca.run_ca_step_by_step(
                    input_val=x_in,
                    grids=tf.cast(grids, tf.float32),
                    nb_ca_steps=1,
                    keep_all_grids=False,
                )
        all_traces.append(np.array(trace, dtype=np.float32))

    steps = np.arange(NCA_STEPS + 1)
    fig, axes = plt.subplots(n_samples, 1, figsize=(11, 3 * n_samples), sharex=True)
    fig.suptitle(
        f"Phase 4.2 IO dynamics: Q_left and Q_right over CA micro-steps  [{mode_note}]\n"
        "(dashed = curriculum target reference, grey dotted = step 20 reference)",
        fontsize=11,
        y=1.01,
    )

    for i, ax in enumerate(axes):
        ax.plot(steps, all_traces[i][:, 0], color="steelblue", lw=1.5, alpha=0.9, label="Q_left")
        ax.plot(steps, all_traces[i][:, 1], color="darkorange", lw=1.5, alpha=0.9, label="Q_right")
        if mode == "local":
            ax.axhline(float(tgt_left[i]), color="steelblue", lw=1.0, ls="--", alpha=0.6,
                       label=f"Q_left ref={tgt_left[i]:.2f}")
            ax.axhline(float(tgt_right[i]), color="darkorange", lw=1.0, ls="--", alpha=0.6,
                       label=f"Q_right ref={tgt_right[i]:.2f}")
        else:
            ax.axhline(float(tgt_left[i]), color="red", lw=1.2, ls="--",
                       label=tgt_label_fn(i))
        ax.axvline(20, color="gray", lw=0.8, ls=":", alpha=0.7)
        ax.set_ylabel("Q value")
        ax.set_title(f"Sample {i + 1}  |  mean(obs) = {np.mean(xs[i]):.3f}", fontsize=9)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("CA micro-step")

    out = os.path.join(PLOTS_DIR, "curriculum_io_dynamics.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def plot_grid_evolution(nca: TrainableNeuralCA) -> None:
    print("\n[3/3] Grid evolution (developmental phase on 1D ring) ...")

    rng = np.random.default_rng(99)
    x_raw = (rng.random((1, 4), dtype=np.float32) - 0.5) * 2.0
    x_in = tf.cast(nca.change_to_ca_shape(x_raw, batch=True, is_input=True), tf.float32)

    grids, out_pos, in_pos, hid = nca.grid_pool.reinit_and_sample()
    nca.neuralCA.build_io_tensors(
        input_electrodes=in_pos,
        output_electrodes=out_pos,
        hidden_inputs=hid,
        custom_input_signal=True,
    )

    snapshots_at = [0, 5, 15, 25, 40, 55]
    snaps = []
    cur = 0

    for t in snapshots_at:
        delta = t - cur
        if delta > 0:
            grids, _ = nca.run_ca_step_by_step(
                input_val=x_in,
                grids=tf.cast(grids, tf.float32),
                nb_ca_steps=delta,
                keep_all_grids=False,
            )
        g = grids[0]
        g_np = g.numpy() if hasattr(g, "numpy") else np.array(g)
        snaps.append(g_np)
        cur = t

    vmax = max(float(np.max(np.abs(s[:, 0]))) for s in snaps)
    if vmax <= 0:
        vmax = 1.0

    seg_len = 22  # 264 ring cells = 12 segments x 22 cells
    n_rows = GRID_LEN // seg_len

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0), constrained_layout=True)
    fig.suptitle(
        "Phase 4.2 grid evolution (1D ring unfolded into 12x22 grid, channel 0)\n"
        "x = input cells, o = output cells",
        fontsize=11,
    )

    axes_flat = axes.ravel()
    cax = None
    for ax, snap, t in zip(axes_flat, snaps, snapshots_at):
        signal = snap[:, 0]
        heat = signal.reshape(n_rows, seg_len)
        cax = ax.imshow(
            heat,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            aspect="equal",
            interpolation="nearest",
        )

        inp = np.array(INPUT_CELL_POSITIONS)
        out = np.array(OUTPUT_CELL_POSITIONS)
        in_rows, in_cols = np.divmod(inp, seg_len)
        out_rows, out_cols = np.divmod(out, seg_len)

        ax.scatter(
            in_cols,
            in_rows,
            marker="x",
            s=48,
            color="limegreen",
            linewidths=1.6,
            label="input cells",
        )
        ax.scatter(
            out_cols,
            out_rows,
            marker="o",
            s=28,
            facecolors="none",
            edgecolors="black",
            linewidths=1.2,
            label="output cells",
        )
        ax.set_title(f"step {t}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Marker legend (input/output)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.02))

    # Color legend for heatmap values
    if cax is not None:
        cb = fig.colorbar(cax, ax=axes.ravel().tolist(), fraction=0.028, pad=0.02)
        cb.set_label("channel 0 value (red=positive, blue=negative)")

    out = os.path.join(PLOTS_DIR, "curriculum_grid_evolution.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    args = parse_args()
    run_dir = resolve_run_dir(args.run_name)
    configure_run_paths(run_dir)

    print("=" * 60)
    print("Phase 4.2 - Curriculum Analysis")
    print("=" * 60)
    print(f"[paths] Using run folder: {RUN_DIR}")

    curriculum_mode = _load_curriculum_mode(RUN_DIR)
    print(f"[analyze] Detected curriculum mode: {curriculum_mode}")

    nca = build_nca()
    plot_accuracy(nca, mode=curriculum_mode)
    plot_io_dynamics(nca, mode=curriculum_mode)
    plot_grid_evolution(nca)

    print(f"\n{'-' * 60}")
    print(f"All plots saved to {PLOTS_DIR}")
    print(f"{'-' * 60}")
