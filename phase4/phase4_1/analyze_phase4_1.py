"""
Phase 4.1 — Curriculum Analysis
================================
Loads the saved curriculum weights and produces three analyses:

  1. Accuracy    — does output ≈ mean(inputs) × 4 after 55 CA steps?
  2. IO dynamics — how do output cell values evolve step by step?
  3. Grid viz    — spatial self-organization of the 32×32 grid over time
                   (the "developmental phase" described in the paper)

Usage
-----
    conda activate phase4_nca
    python phase4/phase4_1/analyze_phase4_1.py
    python phase4/phase4_1/analyze_phase4_1.py --run-name run_20260425_020000

Outputs (saved to phase4/phase4_1/results/phase4_1/<run_name>/plots/)
--------------------------------------
    curriculum_accuracy.png        — predicted vs. target scatter + error histogram
    curriculum_io_dynamics.png     — output cell values over CA steps for 5 samples
    curriculum_grid_evolution.png  — grid info-channel at 6 time snapshots
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tensorflow as tf

import SelfOrgControl.NeuralCA as NCA

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT_DIR = os.path.join(_HERE, "results", "phase4_1")
RUN_DIR = ""
WEIGHTS_DIR = ""
PLOTS_DIR = ""
CURRICULUM_WEIGHTS = ""


def _is_run_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "weights", "curriculum_weights.weights.h5"))


def resolve_run_dir(run_name: str | None) -> str:
    if run_name:
        run_dir = os.path.join(RESULTS_ROOT_DIR, run_name)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        if not _is_run_dir(run_dir):
            raise FileNotFoundError(
                f"Missing curriculum weights in run directory: {run_dir}"
            )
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

    # Backward compatibility: previous non-run layout.
    if _is_run_dir(RESULTS_ROOT_DIR):
        return RESULTS_ROOT_DIR

    raise FileNotFoundError(
        "No valid run directory found. Run phase4/phase4_1/run_phase4_1.py first."
    )


def configure_run_paths(run_dir: str) -> None:
    global RUN_DIR, WEIGHTS_DIR, PLOTS_DIR, CURRICULUM_WEIGHTS
    RUN_DIR = run_dir
    WEIGHTS_DIR = os.path.join(RUN_DIR, "weights")
    PLOTS_DIR = os.path.join(RUN_DIR, "plots")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    CURRICULUM_WEIGHTS = os.path.join(WEIGHTS_DIR, "curriculum_weights.weights.h5")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze Phase 4.1 curriculum behavior")
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under phase4/phase4_1/results/phase4_1/ (default: latest).",
    )
    return p.parse_args()

# ── Architecture constants (must match run_phase4_1.py exactly) ───────────────
INP_CELL_POS = [
    (11, 26), (25, 20),
    (5,  20), (19,  6),
    (19, 26), (5,  12),
    (25, 12), (11,  6),
]
OUT_CELL_POS = [(13, 16), (17, 16)]

NCA_STEPS = 55
N_TEST    = 200   # samples for accuracy test (batch_size=1 → one at a time)


def build_nca() -> NCA.TrainableNeuralCA:
    """
    Reconstruct the NCA with batch_size=1 and load curriculum weights.

    batch_size=1 is used throughout the analysis because:
      - run_ca_step_by_step passes updates directly to neuralCA which expects
        exactly batch_size * n_input_cells elements; batch_size=1 keeps this simple.
      - The notebook itself uses batch_size=1 for the test/eval agent.
      - Trained weights are independent of batch size (shared network).
    """
    nca = NCA.TrainableNeuralCA(
        input_electrodes=INP_CELL_POS,
        output_electrodes=OUT_CELL_POS,
        grid_size=32, batch_size=1, channel_n=6,
        ca_steps_per_sample=(50, 60),
        replace_proba=0.01, task_loss_w=0.5, grid_pool_size=10,
        learning_rate=1e-3, repeat_input=1,
        torus_boundaries=False, penalize_overflow=True, overflow_w=1e2,
        use_hidden_inputs=True, perturb_io_pos=True,
        add_noise=False, damage=False,
        nb_hid_range=(0, 0), move_rad=0, proba_move=0.0,
    )
    # Warm up: one sample of shape (1, 8) so Keras builds all weight tensors
    # predict() with use_batch=False iterates sample-by-sample: Xs[i] → shape (8,)
    dummy = np.zeros((1, 8))
    nca.predict(dummy, use_batch=False)
    nca.neuralCA.dmodel.load_weights(CURRICULUM_WEIGHTS)
    print(f"[analyze] Loaded weights → {CURRICULUM_WEIGHTS}")
    return nca


# ── 1. Accuracy test ──────────────────────────────────────────────────────────
def plot_accuracy(nca: NCA.TrainableNeuralCA) -> None:
    """
    Generate N_TEST random inputs ∈ [-1, 1]^8, run the NCA, compare to target.
    Curriculum target: both output cells ≈ mean(8 inputs) × 4.
    """
    print(f"\n[1/3] Accuracy test on {N_TEST} random samples …")

    rng = np.random.default_rng(42)
    Xs  = (rng.random((N_TEST, 8)) - 0.5) * 2   # (N_TEST, 8) in [-1,1]
    targets = np.mean(Xs, axis=1) * 4            # (N_TEST,)  scalar target

    # predict() with use_batch=False processes each Xs[i] (shape (8,)) separately
    preds = nca.predict(Xs, use_batch=False, nb_ca_steps=NCA_STEPS)
    # preds is a list of arrays (one per sample); stack to (N_TEST, 2)
    preds = np.array(preds)
    pred_mean = preds.mean(axis=1)   # average of both output cells

    mae  = np.mean(np.abs(pred_mean - targets))
    rmse = np.sqrt(np.mean((pred_mean - targets) ** 2))
    var  = np.sum((targets - targets.mean()) ** 2)
    r2   = 1 - np.sum((pred_mean - targets) ** 2) / var if var > 0 else float("nan")
    cell_diff = np.abs(preds[:, 0] - preds[:, 1]).mean()

    print(f"  MAE                       = {mae:.4f}")
    print(f"  RMSE                      = {rmse:.4f}")
    print(f"  R²                        = {r2:.4f}  (1.0 = perfect)")
    print(f"  Mean |Q_left − Q_right|   = {cell_diff:.4f}  (≈0 for curriculum)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Curriculum accuracy — NCA output vs. mean(8 inputs) × 4\n"
        "X-axis: target = mean of 8 random inputs × 4\n"
        "Y-axis: mean of 2 output cells (Q-left, Q-right) — both should match the same target",
        fontsize=11
    )

    lim = max(np.abs(targets).max(), np.abs(pred_mean).max()) * 1.1

    ax = axes[0]
    ax.scatter(targets, pred_mean, alpha=0.4, s=12, color="steelblue", label="NCA pred")
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="perfect")
    ax.set_xlabel("Target  (mean of 8 inputs × 4)")
    ax.set_ylabel("NCA output  (mean of 2 output cells)")
    ax.set_title(f"Scatter  |  R² = {r2:.3f}")
    ax.legend(fontsize=9)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.text(0.05, 0.95, f"MAE  = {mae:.3f}\nRMSE = {rmse:.3f}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))

    errors = pred_mean - targets
    ax = axes[1]
    ax.hist(errors, bins=35, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", lw=1.5, ls="--", label="zero error")
    ax.axvline(errors.mean(), color="orange", lw=1.5,
               label=f"mean error = {errors.mean():.3f}")
    ax.set_xlabel("Prediction error  (pred − target)")
    ax.set_ylabel("Count")
    ax.set_title("Error distribution")
    ax.legend(fontsize=9)

    out = os.path.join(PLOTS_DIR, "curriculum_accuracy.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  → {out}")


# ── 2. IO signal dynamics ─────────────────────────────────────────────────────
def plot_io_dynamics(nca: NCA.TrainableNeuralCA) -> None:
    """
    For 5 inputs, manually step the CA one step at a time and record
    the information-channel value of both output cells at each step.

    Reveals the two phases described in the paper:
      Developmental (~steps 0-20): output chaotic while grid self-organises
      Computing     (~steps 20-55): output stabilises near the target value
    """
    print("\n[2/3] IO dynamics (step-by-step output trace) …")

    rng = np.random.default_rng(7)
    n_samples = 5
    Xs   = (rng.random((n_samples, 8)) - 0.5) * 2
    tgts = np.mean(Xs, axis=1) * 4

    # Output cell (row, col) — channel 0 is the information channel
    out_r = [r for (r, c) in OUT_CELL_POS]
    out_c = [c for (r, c) in OUT_CELL_POS]

    all_traces = []  # list[n_samples] of (NCA_STEPS+1, 2) arrays

    for s_idx in range(n_samples):
        # input_val: shape (1, 8) → reshape to (8,) so neuralCA sees 8 elements
        x_in = tf.cast(Xs[s_idx : s_idx + 1], tf.float32)  # (1, 8)

        # Sample a fresh random grid from the pool (reinitialised)
        grids, out_pos, in_pos, hid = nca.grid_pool.reinit_and_sample()
        nca.neuralCA.build_io_tensors(
            input_electrodes=in_pos, output_electrodes=out_pos,
            hidden_inputs=hid, custom_input_signal=True
        )

        trace = []
        for step in range(NCA_STEPS + 1):
            # Read output cell values from the information channel (index 0)
            vals = [float(grids[0, r, c, 0]) for r, c in OUT_CELL_POS]
            trace.append(vals)
            if step < NCA_STEPS:
                grids, _ = nca.run_ca_step_by_step(
                    input_val=x_in, grids=grids, nb_ca_steps=1, keep_all_grids=False
                )
        all_traces.append(np.array(trace))   # (NCA_STEPS+1, 2)

    steps  = np.arange(NCA_STEPS + 1)
    colors = ["steelblue", "darkorange"]

    fig, axes = plt.subplots(n_samples, 1, figsize=(11, 3 * n_samples), sharex=True)
    fig.suptitle(
        "IO dynamics: output cell values vs. CA micro-step\n"
        "(red dashed = target = mean(inputs)×4 | grey dotted = developmental/computing boundary)",
        fontsize=11, y=1.01
    )
    for i, ax in enumerate(axes):
        for j, color in enumerate(colors):
            ax.plot(steps, all_traces[i][:, j], color=color,
                    lw=1.5, alpha=0.85, label=f"Q-{'left' if j==0 else 'right'} cell")
        ax.axhline(tgts[i], color="red", lw=1.2, ls="--",
                   label=f"target = {tgts[i]:.2f}")
        ax.axvline(20, color="grey", lw=0.8, ls=":", alpha=0.6)
        ax.set_ylabel("Cell value")
        ax.set_title(f"Sample {i+1}  |  8-input mean = {np.mean(Xs[i]):.3f}", fontsize=9)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("CA micro-step")

    out = os.path.join(PLOTS_DIR, "curriculum_io_dynamics.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── 3. Grid evolution (developmental phase) ───────────────────────────────────
def plot_grid_evolution(nca: NCA.TrainableNeuralCA) -> None:
    """
    Snapshot the 32×32 grid's information channel at 6 time points
    for a fixed input, from random initialisation → stable pattern.

    Replicates Figure 8 in the Variengien paper.
    """
    print("\n[3/3] Grid evolution (developmental phase) …")

    rng  = np.random.default_rng(99)
    x_in = tf.cast((rng.random((1, 8)) - 0.5) * 2, tf.float32)

    # Fresh grid from pool
    grids, out_pos, in_pos, hid = nca.grid_pool.reinit_and_sample()
    nca.neuralCA.build_io_tensors(
        input_electrodes=in_pos, output_electrodes=out_pos,
        hidden_inputs=hid, custom_input_signal=True
    )

    snapshots_at = [0, 5, 15, 25, 40, 55]
    snaps = []
    cur = 0

    for t in snapshots_at:
        delta = t - cur
        if delta > 0:
            grids, _ = nca.run_ca_step_by_step(
                input_val=x_in, grids=grids, nb_ca_steps=delta, keep_all_grids=False
            )
        g = grids[0]
        snaps.append(g.numpy() if hasattr(g, "numpy") else np.array(g))
        cur = t

    vmax = max(np.abs(s[:, :, 0]).max() for s in snaps)
    vmax = vmax if vmax > 0 else 1.0

    fig, axes = plt.subplots(1, len(snapshots_at), figsize=(14, 3.2))
    fig.suptitle(
        "Grid developmental phase — information channel (channel 0)\n"
        "× = input cells   ● = output cells   "
        "red=positive / blue=negative",
        fontsize=11
    )

    for ax, snap, t in zip(axes, snaps, snapshots_at):
        im = ax.imshow(snap[:, :, 0], cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, interpolation="nearest")
        for (r, c) in INP_CELL_POS:
            ax.plot(c, r, "rx", ms=7, mew=2, markeredgecolor="lime")
        for (r, c) in OUT_CELL_POS:
            ax.plot(c, r, "k.", ms=9)
        ax.set_title(f"step {t}", fontsize=10)
        ax.axis("off")

    plt.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04, label="channel 0 value")
    legend_handles = [
        mpatches.Patch(color="lime",  label="input cell (×)"),
        mpatches.Patch(color="black", label="output cell (●)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.06))

    out = os.path.join(PLOTS_DIR, "curriculum_grid_evolution.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    run_dir = resolve_run_dir(args.run_name)
    configure_run_paths(run_dir)

    print("=" * 60)
    print("Phase 4.1 — Curriculum Analysis")
    print("=" * 60)
    print(f"[paths] Using run folder: {RUN_DIR}")

    nca = build_nca()
    plot_accuracy(nca)
    plot_io_dynamics(nca)
    plot_grid_evolution(nca)

    print(f"\n{'─'*60}")
    print(f"All plots saved to {PLOTS_DIR}")
    print(f"{'─'*60}")
    print()
    print("What to look for:")
    print()
    print("  curriculum_accuracy.png")
    print("    R² close to 1.0 → NCA learned to compute the mean")
    print("    Error histogram centred on 0 → no systematic bias")
    print()
    print("  curriculum_io_dynamics.png")
    print("    Steps 0-20: chaotic — grid is still self-organising")
    print("    Steps 20-55: both cells converge → target (red dashed)")
    print("    Both cells tracking same value → symmetry preserved")
    print()
    print("  curriculum_grid_evolution.png")
    print("    Step 0: random noise — no structure")
    print("    Step 5-15: local patterns form around input cells")
    print("    Step 40-55: stable global pattern — developmental phase complete")
