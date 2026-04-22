"""
Controller 1: Linear Policy with random weight search.

The controller computes a weighted sum of the 4 observations and uses its
sign to decide the action:

    score  =  w1·x  +  w2·ẋ  +  w3·θ  +  w4·θ̇
    action = 1 if score > 0  (push right)
    action = 0 otherwise     (push left)
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from env_utils import evaluate


def linear_policy(weights):
    """
    Returns a policy function that uses the given weight vector.

    weights: np.array of shape (4,)
    Returns: callable(obs) -> int
    """
    def policy(obs):
        score = np.dot(weights, obs)
        return 1 if score > 0 else 0
    return policy


def random_search_linear(env, n_trials=2000, n_eval_episodes=5, seed=42):
    """
    Searches for a good weight vector by random sampling.

    Each trial samples a random 4D weight vector uniformly from [-1, 1]^4,
    evaluates it briefly, and keeps the best found so far.

    Returns:
        best_weights:  np.array (4,)
        best_score:    float — mean steps of the best weights
        history:       list of best score at each trial (convergence curve)
    """
    rng = np.random.default_rng(seed)
    best_weights = None
    best_score = -1
    history = []

    raw_history = []       # score of every individual trial
    improvement_log = []  # record every time a new best is found

    for trial in range(n_trials):
        weights = rng.uniform(-1, 1, size=4)
        policy = linear_policy(weights)
        mean_steps, _ = evaluate(policy, env, n_episodes=n_eval_episodes)

        raw_history.append(float(mean_steps))

        if mean_steps > best_score:
            best_score = mean_steps
            best_weights = weights.copy()
            improvement_log.append({
                "trial": trial,
                "score": float(mean_steps),
                "weights": weights.tolist(),
            })
            print(f"Trial {trial:4d}: new best = {best_score:.1f} steps")

        history.append(best_score)

        if best_score >= 500:
            print(f"Solved at trial {trial}!")
            break

    return best_weights, best_score, history, raw_history, improvement_log
