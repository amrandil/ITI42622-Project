"""
Phase 1 runner — executes both controllers and saves results.

Usage (from the project root):
    python -m phase1.run_phase1
or
    python phase1/run_phase1.py
"""

import sys
import os
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env_utils import evaluate, plot_learning_curve, save_results, print_results_table
from phase1.linear_policy import linear_policy, random_search_linear
from phase1.boxes import Boxes

_RUN_ID = datetime.now().strftime("run_%Y%m%d_%H%M%S")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results", _RUN_ID)
os.makedirs(RESULTS_DIR, exist_ok=True)
print(f"Saving results to: phase1/results/{_RUN_ID}/")

results = {}


def plot_linear_search(raw_scores, best_so_far, save_path=None):
    """
    Two-panel plot for the linear policy random search:
      Top:    raw score of every individual trial (noisy scatter)
      Bottom: running best — the convergence curve
    """
    trials = np.arange(len(raw_scores))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # --- top panel: raw noise ---
    ax1.scatter(trials, raw_scores, s=8, alpha=0.5, color="#4C72B0", label="Trial score (5-ep mean)")
    ax1.axhline(500, color="green", linestyle="--", linewidth=1, label="Max (500 steps)")
    ax1.set_ylabel("Steps survived (5-ep mean)")
    ax1.set_title("Linear Policy — Raw Trial Scores (noise)")
    ax1.set_ylim(0, 520)
    ax1.legend(fontsize=8)

    # --- bottom panel: running best ---
    ax2.plot(trials, best_so_far, color="#DD8452", linewidth=2, label="Best score so far")
    ax2.axhline(500, color="green", linestyle="--", linewidth=1, label="Solved (500 steps)")
    ax2.set_xlabel("Trial")
    ax2.set_ylabel("Best steps so far")
    ax2.set_title("Linear Policy — Convergence (running best)")
    ax2.set_ylim(0, 520)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot: {save_path}")
        plt.close()
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------

def run_random_baseline(env):
    print("\n" + "=" * 60)
    print("RANDOM BASELINE")
    print("=" * 60)
    mean, std = evaluate(lambda obs: env.action_space.sample(), env, n_episodes=100)
    print(f"Random baseline (100 episodes): {mean:.1f} ± {std:.1f} steps")
    results["random_baseline"] = {"eval_mean": mean, "eval_std": std}


# ---------------------------------------------------------------------------
# Controller 1: Linear Policy
# ---------------------------------------------------------------------------

def run_linear_policy(env):
    print("\n" + "=" * 60)
    print("CONTROLLER 1: LINEAR POLICY")
    print("=" * 60)

    best_w, best_score, lp_history, lp_raw, lp_improvements = random_search_linear(
        env, n_trials=2000, n_eval_episodes=5, seed=42
    )

    print(f"\nBest weights:              {best_w}")
    print(f"Best mean score (search):  {best_score:.1f}")

    lp_mean, lp_std = evaluate(linear_policy(best_w), env, n_episodes=100)
    print(f"Final eval (100 episodes): {lp_mean:.1f} ± {lp_std:.1f} steps")

    plot_linear_search(
        lp_raw,
        lp_history,
        save_path=os.path.join(RESULTS_DIR, "linear_policy_convergence.png"),
    )

    trials_to_solve = next(
        (i for i, s in enumerate(lp_history) if s >= 500), None
    )

    results["linear_policy"] = {
        "search": {
            "trials_to_solve": trials_to_solve,
            "best_weights": best_w.tolist(),
            "raw_trial_scores": lp_raw,
            "improvements": lp_improvements,
        },
        "evaluation": {
            "eval_mean": float(lp_mean),
            "eval_std": float(lp_std),
        },
    }
    return lp_history


# ---------------------------------------------------------------------------
# Controller 2: BOXES
# ---------------------------------------------------------------------------

def run_boxes(env):
    print("\n" + "=" * 60)
    print("CONTROLLER 2: BOXES (Michie & Chambers, 1968)")
    print("=" * 60)

    boxes = Boxes(decay=0.99, flip_threshold=3.0, min_life=5, seed=0)
    boxes_history = boxes.run_learning(env, n_episodes=500, verbose=True)

    b_mean, b_std = evaluate(boxes.policy_fn(), env, n_episodes=100)
    print(f"\nBOXES final eval (100 episodes): {b_mean:.1f} ± {b_std:.1f} steps")

    plot_learning_curve(
        boxes_history,
        "BOXES — Learning Curve",
        window=20,
        save_path=os.path.join(RESULTS_DIR, "boxes_learning_curve.png"),
    )

    episodes_to_solve = next(
        (i for i, s in enumerate(boxes_history) if s >= 500), None
    )

    results["boxes"] = {
        "eval_mean": float(b_mean),
        "eval_std": float(b_std),
        "episodes_to_solve": episodes_to_solve,
        "episode_history": [int(s) for s in boxes_history],
    }
    return boxes_history


# ---------------------------------------------------------------------------
# Comparison bar chart
# ---------------------------------------------------------------------------

def plot_comparison(results):
    names  = list(results.keys())
    means  = [results[n].get("eval_mean") or results[n]["evaluation"]["eval_mean"] for n in names]
    stds   = [results[n].get("eval_std")  or results[n]["evaluation"]["eval_std"]  for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, means, yerr=stds, capsize=6, color=["#888888", "#4C72B0", "#DD8452"])
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names])
    ax.set_ylabel("Mean steps survived (100 episodes)")
    ax.set_title("Phase 1 — Controller Comparison")
    ax.set_ylim(0, 550)
    ax.axhline(500, color="green", linestyle="--", linewidth=1, label="Solved (500 steps)")
    ax.legend()
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "phase1_comparison.png")
    plt.savefig(save_path, dpi=150)
    print(f"Saved comparison plot: {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    env = gym.make("CartPole-v1")

    run_random_baseline(env)
    run_linear_policy(env)
    run_boxes(env)

    env.close()

    print_results_table(results)
    plot_comparison(results)
    save_results(results, path=os.path.join(RESULTS_DIR, "phase1_results.json"))

    print("\nPhase 1 complete. Plots and results saved to results/")


if __name__ == "__main__":
    main()
