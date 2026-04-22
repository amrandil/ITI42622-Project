"""
Shared utilities for all phases of the Cart Pole project.
Every controller reuses evaluate() and plot_learning_curve().
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — works without a display
import matplotlib.pyplot as plt
import json
import os

# Accumulated results from all phases/controllers
results = {}


def evaluate(policy_fn, env, n_episodes=100):
    """
    Runs n_episodes and returns mean and std of steps survived.

    policy_fn: callable — takes obs (np.array shape (4,)), returns action (0 or 1)
    env:       a gymnasium CartPole-v1 environment
    Returns:   (mean_steps, std_steps)
    """
    steps_list = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        steps_list.append(steps)
    return np.mean(steps_list), np.std(steps_list)


def plot_learning_curve(history, title, window=10, save_path=None):
    """
    Plots a learning curve with a rolling average.

    history:    list of steps-per-episode
    title:      plot title
    window:     rolling average window size
    save_path:  if provided, saves the figure to this path instead of showing it
    """
    rolling = np.convolve(history, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(10, 4))
    plt.plot(history, alpha=0.3, label="Raw")
    plt.plot(rolling, label=f"Rolling mean (n={window})")
    plt.xlabel("Episode")
    plt.ylabel("Steps survived")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot: {save_path}")
        plt.close()
    else:
        plt.show()


def save_results(results_dict, path="results/results.json"):
    """Persists the results dictionary to a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"Results saved to {path}")


def print_results_table(results_dict):
    """Prints a formatted summary table of all controller results."""
    print("\n=== Phase 1 Results ===")
    print(f"{'Controller':<20} {'Mean Steps':>12} {'Std':>8}")
    print("-" * 42)
    for name, res in results_dict.items():
        eval_res = res.get("evaluation", res)
        print(f"{name:<20} {eval_res['eval_mean']:>12.1f} {eval_res['eval_std']:>8.1f}")
