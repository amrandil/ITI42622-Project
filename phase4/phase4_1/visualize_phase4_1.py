"""
Phase 4.1 — Visualization Utility
=================================
Builds visual summaries from saved Phase 4.1 artifacts.

What it can visualize:
1) Results summary from phase4_1_results.json
2) Checkpoint trajectory inferred from checkpoint filenames
3) Optional curriculum analysis plots by invoking analyze_phase4_1.py

Usage:
    conda activate phase4_nca
    python phase4/phase4_1/visualize_phase4_1.py
    python phase4/phase4_1/visualize_phase4_1.py --run-name run_20260425_020000
    python phase4/phase4_1/visualize_phase4_1.py --run-curriculum-analysis
"""

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from glob import glob
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class CheckpointInfo:
    path: str
    replay: int
    score_tag: float
    it_tag: float


_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT_DIR = os.path.join(_HERE, "results", "phase4_1")
RUN_DIR = ""
METRICS_DIR = ""
CHECKPOINTS_DIR = ""
PLOTS_DIR = ""
REPORTS_DIR = ""
RESULTS_JSON = ""
TRAINING_DIAGNOSTICS_JSON = ""
CHECKPOINT_GLOB = ""

CHECKPOINT_RE = re.compile(
    r"dqn_checkpoint_replay_(?P<replay>\d+)_score_(?P<score>[-+0-9.eE]+)_(?P<it>[-+0-9.eE]+)_it\.weights\.h5$"
)


def _is_run_dir(path: str) -> bool:
    return (
        os.path.isdir(os.path.join(path, "metrics"))
        or os.path.isdir(os.path.join(path, "checkpoints"))
        or os.path.isdir(os.path.join(path, "weights"))
    )


def resolve_run_dir(run_name: str | None) -> str:
    if run_name:
        run_dir = os.path.join(RESULTS_ROOT_DIR, run_name)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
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
    global RUN_DIR, METRICS_DIR, CHECKPOINTS_DIR, PLOTS_DIR, REPORTS_DIR, RESULTS_JSON, TRAINING_DIAGNOSTICS_JSON, CHECKPOINT_GLOB
    RUN_DIR = run_dir
    METRICS_DIR = os.path.join(RUN_DIR, "metrics")
    CHECKPOINTS_DIR = os.path.join(RUN_DIR, "checkpoints")
    PLOTS_DIR = os.path.join(RUN_DIR, "plots")
    REPORTS_DIR = os.path.join(RUN_DIR, "reports")
    RESULTS_JSON = os.path.join(METRICS_DIR, "phase4_1_results.json")
    TRAINING_DIAGNOSTICS_JSON = os.path.join(METRICS_DIR, "phase4_1_training_diagnostics.json")
    CHECKPOINT_GLOB = os.path.join(CHECKPOINTS_DIR, "dqn_checkpoint_replay_*.weights.h5")


def load_results_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        print(f"[warn] No results json found at: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_checkpoints() -> List[CheckpointInfo]:
    infos: List[CheckpointInfo] = []
    for ckpt in glob(CHECKPOINT_GLOB):
        name = os.path.basename(ckpt)
        m = CHECKPOINT_RE.match(name)
        if not m:
            continue
        infos.append(
            CheckpointInfo(
                path=ckpt,
                replay=int(m.group("replay")),
                score_tag=float(m.group("score")),
                it_tag=float(m.group("it")),
            )
        )
    infos.sort(key=lambda x: x.replay)
    return infos


def plot_results_summary(results: dict, output_dir: str) -> str:
    mean_score = float(results.get("mean_score", np.nan))
    std_score = float(results.get("std_score", 0.0))
    mean_duration = float(results.get("mean_duration", np.nan))
    std_duration = float(results.get("std_duration", 0.0))
    n_eval = int(results.get("nb_test_episodes", 0))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Phase 4.1 test summary", fontsize=12)

    axes[0].bar(["score"], [mean_score], yerr=[std_score], color="steelblue", alpha=0.85, capsize=6)
    axes[0].set_title("CartPole score")
    axes[0].set_ylabel("Episode reward")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].text(
        0,
        mean_score,
        f"{mean_score:.2f} +/- {std_score:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

    axes[1].bar(["duration"], [mean_duration], yerr=[std_duration], color="darkorange", alpha=0.85, capsize=6)
    axes[1].set_title("Episode duration")
    axes[1].set_ylabel("Steps")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].text(
        0,
        mean_duration,
        f"{mean_duration:.1f} +/- {std_duration:.1f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

    fig.text(0.5, -0.02, f"Evaluation episodes: {n_eval}", ha="center", fontsize=9)
    fig.tight_layout()

    out = os.path.join(output_dir, "phase4_1_test_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_checkpoint_trajectory(checkpoints: List[CheckpointInfo], output_dir: str) -> Optional[str]:
    if not checkpoints:
        print("[warn] No checkpoints found. Skipping checkpoint trajectory plot.")
        return None

    replays = np.array([c.replay for c in checkpoints], dtype=float)
    score_tags = np.array([c.score_tag for c in checkpoints], dtype=float)
    best_so_far = np.maximum.accumulate(score_tags)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(replays, score_tags, marker="o", ms=4, lw=1.5, alpha=0.9, label="checkpoint score tag")
    ax.plot(replays, best_so_far, lw=2.0, color="green", alpha=0.9, label="best so far")
    ax.set_title("Phase 4.1 checkpoint trajectory")
    ax.set_xlabel("Replay index")
    ax.set_ylabel("Score (from checkpoint filename)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    best_idx = int(np.argmax(score_tags))
    best_ckpt = checkpoints[best_idx]
    ax.annotate(
        f"best: replay {best_ckpt.replay}\nscore {best_ckpt.score_tag:.2f}",
        xy=(best_ckpt.replay, best_ckpt.score_tag),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85),
    )

    fig.tight_layout()
    out = os.path.join(output_dir, "phase4_1_checkpoint_trajectory.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_quality(checkpoints: List[CheckpointInfo], diagnostics: Optional[dict], output_dir: str) -> Optional[str]:
    has_loss = bool(diagnostics and diagnostics.get("loss_history_sampled"))
    has_ckpt = bool(checkpoints)
    if not has_loss and not has_ckpt:
        print("[warn] No checkpoint or loss diagnostics found. Skipping training quality plot.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.suptitle("Phase 4.1 training quality", fontsize=12)

    # Panel 1: checkpoint trajectory (always useful quality proxy)
    ax = axes[0]
    if has_ckpt:
        replays = np.array([c.replay for c in checkpoints], dtype=float)
        scores = np.array([c.score_tag for c in checkpoints], dtype=float)
        best = np.maximum.accumulate(scores)
        ax.plot(replays, scores, marker="o", ms=4, lw=1.4, alpha=0.9, label="checkpoint score")
        ax.plot(replays, best, lw=2.0, color="green", alpha=0.9, label="best so far")
        ax.set_xlabel("Replay index")
        ax.set_ylabel("Score tag")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No checkpoint history", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Performance trend")
    ax.grid(alpha=0.25)

    # Panel 2: NCA optimizer loss trend
    ax = axes[1]
    if has_loss:
        losses = np.array(diagnostics.get("loss_history_sampled", []), dtype=float)
        stride = int(diagnostics.get("loss_history_sampling_stride", 1))
        x = np.arange(len(losses), dtype=float) * stride
        y = np.log10(np.maximum(losses, 1e-12))
        ax.plot(x, y, alpha=0.35, lw=1.0, label="log10(loss)")
        if len(y) >= 20:
            win = max(10, len(y) // 80)
            kernel = np.ones(win) / win
            y_smooth = np.convolve(y, kernel, mode="valid")
            x_smooth = x[win - 1 :]
            ax.plot(x_smooth, y_smooth, lw=2.0, color="darkorange", label=f"rolling mean ({win})")
        ax.set_xlabel("Training updates (approx)")
        ax.set_ylabel("log10(loss)")
        ax.legend(fontsize=8)
    else:
        ax.text(
            0.5,
            0.5,
            "No loss diagnostics file.\nRe-run training to collect it.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_title("Optimization trend")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out = os.path.join(output_dir, "phase4_1_training_quality.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def write_visualization_report(results: Optional[dict], checkpoints: List[CheckpointInfo], diagnostics: Optional[dict], output_dir: str) -> str:
    report_path = os.path.join(output_dir, "phase4_1_visualization_report.txt")
    lines = []
    lines.append("Phase 4.1 Visualization Report")
    lines.append("=" * 32)
    lines.append("")

    if results:
        lines.append("Test summary (phase4_1_results.json):")
        lines.append(f"- mean_score: {results.get('mean_score')}")
        lines.append(f"- std_score: {results.get('std_score')}")
        lines.append(f"- mean_duration: {results.get('mean_duration')}")
        lines.append(f"- std_duration: {results.get('std_duration')}")
        lines.append(f"- nb_test_episodes: {results.get('nb_test_episodes')}")
        lines.append(f"- best_model: {results.get('best_model')}")
    else:
        lines.append("Test summary: unavailable (results json missing)")

    lines.append("")
    lines.append(f"Checkpoints found: {len(checkpoints)}")
    if checkpoints:
        best_ckpt = max(checkpoints, key=lambda c: c.score_tag)
        lines.append(f"- best checkpoint (score tag): {best_ckpt.path}")
        lines.append(f"- replay: {best_ckpt.replay}, score tag: {best_ckpt.score_tag}, it tag: {best_ckpt.it_tag}")
    else:
        lines.append("- no checkpoint files found")

    lines.append("")
    if diagnostics and diagnostics.get("loss_history_full_count", 0):
        lines.append("Training diagnostics:")
        lines.append(f"- loss samples recorded: {diagnostics.get('loss_history_full_count')}")
        lines.append(f"- sampling stride for plots: {diagnostics.get('loss_history_sampling_stride')}")
    else:
        lines.append("Training diagnostics: unavailable (no diagnostics json found)")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report_path


def maybe_run_curriculum_analysis(run_analysis: bool, run_name: str | None) -> None:
    if not run_analysis:
        return
    script = os.path.join(_HERE, "analyze_phase4_1.py")
    if not os.path.exists(script):
        print(f"[warn] {script} not found; cannot run curriculum analysis.")
        return
    print("\n[info] Running curriculum analysis script...")
    cmd = [sys.executable, script]
    if run_name:
        cmd.extend(["--run-name", run_name])
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize Phase 4.1 saved artifacts")
    p.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run folder name under phase4/phase4_1/results/phase4_1/ (default: latest).",
    )
    p.add_argument(
        "--run-curriculum-analysis",
        action="store_true",
        help="Also run phase4/phase4_1/analyze_phase4_1.py to generate curriculum visuals.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args.run_name)
    configure_run_paths(run_dir)

    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("=" * 60)
    print("Phase 4.1 Visualization Utility")
    print("=" * 60)
    print(f"[info] Run dir: {RUN_DIR}")

    results = load_results_json(RESULTS_JSON)
    diagnostics = load_results_json(TRAINING_DIAGNOSTICS_JSON)
    checkpoints = collect_checkpoints()

    generated = []
    if results:
        generated.append(plot_results_summary(results, PLOTS_DIR))
    ckpt_plot = plot_checkpoint_trajectory(checkpoints, PLOTS_DIR)
    if ckpt_plot:
        generated.append(ckpt_plot)
    quality_plot = plot_training_quality(checkpoints, diagnostics, PLOTS_DIR)
    if quality_plot:
        generated.append(quality_plot)
    generated.append(write_visualization_report(results, checkpoints, diagnostics, REPORTS_DIR))

    maybe_run_curriculum_analysis(args.run_curriculum_analysis, args.run_name)

    print("\nGenerated:")
    for path in generated:
        print(f"- {path}")
    if args.run_curriculum_analysis:
        print("- curriculum_accuracy.png")
        print("- curriculum_io_dynamics.png")
        print("- curriculum_grid_evolution.png")


if __name__ == "__main__":
    main()
