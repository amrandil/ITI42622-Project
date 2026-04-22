# Cart Pole Controller — Phase 1 Implementation Guide
## Linear Policy & BOXES Benchmarks

---

## 0. Project Overview

This is a **Complex Systems Modelling** course term project. The goal is to implement and compare multiple controllers for the Cart Pole (pole balancing) problem, progressing from simple baselines to increasingly complex systems-based approaches.

The full project pipeline (across all phases) is:

1. **Phase 1 — Simple baselines**: Linear Policy, BOXES ← *this document*
2. **Phase 2 — Network models**: Random Boolean Network (RBN)
3. **Phase 3 — Learning Classifier System**: Cellular Learning Automaton (CLA)
4. **Phase 4 — Neural CA**: 1D Neural Cellular Automaton (novel architecture)

All controllers are benchmarked on the same environment and evaluation harness. **Do not use standard deep RL algorithms** (no DQN, PPO, A3C, etc.) — the point is to use complex systems / evolutionary approaches. The only exception is Phase 4 where DQN is used specifically to train the NCA weights (following Variengien et al. 2021).

---

## 1. The Problem: Cart Pole

### Environment
Use **Gymnasium** (the maintained fork of OpenAI Gym):
```bash
pip install gymnasium
```
Environment ID: `"CartPole-v1"`

### Observation space
At every timestep the controller receives a numpy array of shape `(4,)`:

| Index | Variable | Symbol | Meaning | Typical range |
|---|---|---|---|---|
| 0 | Cart position | x | Position along the track | [-4.8, 4.8] |
| 1 | Cart velocity | ẋ | Speed of the cart | [-∞, +∞] (≈ ±3) |
| 2 | Pole angle | θ | Tilt from vertical (radians) | [-0.418, 0.418] |
| 3 | Pole angular velocity | θ̇ | Rotation speed of pole | [-∞, +∞] (≈ ±3) |

### Action space
The controller must return a **single integer**:
- `0` → push cart left
- `1` → push cart right

### Episode mechanics
- `env.reset()` → returns `(obs, info)`, starts a new episode with a random initial state
- `env.step(action)` → returns `(obs, reward, terminated, truncated, info)`
- `terminated` = pole fell over or cart left the track bounds → **failure**
- `truncated` = 500 steps reached without failure → **success**
- `done = terminated or truncated`
- Reward is always `1.0` per step → **total reward = total steps survived**
- Maximum episode length: **500 steps** (solving the environment = consistently reaching 500)

### Minimal environment sanity check
```python
import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")
obs, info = env.reset()

print("Observation shape:", obs.shape)    # should be (4,)
print("Action space:", env.action_space)  # should be Discrete(2)

done = False
steps = 0
while not done:
    action = env.action_space.sample()    # random action
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    steps += 1

print("Random episode lasted:", steps, "steps")  # typically 8-20
env.close()
```

---

## 2. Shared Infrastructure

Build these utilities once. Every controller in every phase reuses them.

### 2.1 Evaluation function

```python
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
```

### 2.2 Results logger

Keep a simple dictionary to accumulate results from all controllers. At the end of Phase 1, both controllers should have entries here:

```python
results = {}
# results["linear_policy"] = {"mean": ..., "std": ..., "trials_to_solve": ...}
# results["boxes"]         = {"mean": ..., "std": ..., "episodes_to_solve": ...}
```

### 2.3 Learning curve plotter

```python
import matplotlib.pyplot as plt

def plot_learning_curve(history, title, window=10):
    """
    history: list of steps-per-episode
    window:  rolling average window size
    """
    rolling = np.convolve(history, np.ones(window)/window, mode='valid')
    plt.figure(figsize=(10, 4))
    plt.plot(history, alpha=0.3, label="Raw")
    plt.plot(rolling, label=f"Rolling mean (n={window})")
    plt.xlabel("Episode")
    plt.ylabel("Steps survived")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()
```

---

## 3. Controller 1: Linear Policy

### 3.1 Concept

The controller computes a **weighted sum** of the 4 observations and uses its sign to decide the action:

```
score  =  w1·x  +  w2·ẋ  +  w3·θ  +  w4·θ̇

action = 1  if score > 0   (push right)
action = 0  otherwise      (push left)
```

There are only **4 parameters** to find: the weight vector `w = [w1, w2, w3, w4]`. This is found by search, not by derivation.

### 3.2 Why this works

Cart pole physics are nearly linear. The dominant signal is pole angle θ — if the pole tilts right, push right. A weight vector that strongly weights θ and θ̇ can balance the pole reliably. Because the search space is only 4-dimensional, even random search finds good solutions quickly.

### 3.3 Implementation

```python
import numpy as np

def linear_policy(weights):
    """
    Returns a policy function that uses the given weight vector.
    weights: np.array of shape (4,)
    """
    def policy(obs):
        score = np.dot(weights, obs)
        return 1 if score > 0 else 0
    return policy
```

### 3.4 Random search to find weights

```python
def random_search_linear(env, n_trials=2000, n_eval_episodes=5, seed=42):
    """
    Searches for a good weight vector by random sampling.

    Returns:
        best_weights:  np.array (4,)
        best_score:    float (mean steps of best weights)
        history:       list of best score at each trial (convergence curve)
    """
    rng = np.random.default_rng(seed)
    best_weights = None
    best_score = -1
    history = []

    for trial in range(n_trials):
        weights = rng.uniform(-1, 1, size=4)
        policy = linear_policy(weights)
        mean_steps, _ = evaluate(policy, env, n_episodes=n_eval_episodes)

        if mean_steps > best_score:
            best_score = mean_steps
            best_weights = weights.copy()
            print(f"Trial {trial:4d}: new best = {best_score:.1f} steps")

        history.append(best_score)

        if best_score >= 500:
            print(f"Solved at trial {trial}!")
            break

    return best_weights, best_score, history
```

### 3.5 Running and recording results

```python
env = gym.make("CartPole-v1")

best_w, best_score, lp_history = random_search_linear(env)
print(f"\nBest weights: {best_w}")
print(f"Best mean score (during search): {best_score:.1f}")

# Final robust evaluation
lp_mean, lp_std = evaluate(linear_policy(best_w), env, n_episodes=100)
print(f"Final evaluation (100 episodes): {lp_mean:.1f} ± {lp_std:.1f} steps")

# Plot convergence
plot_learning_curve(lp_history, "Linear Policy — Random Search Convergence", window=20)

# Save results
results["linear_policy"] = {
    "mean": lp_mean,
    "std": lp_std,
    "best_weights": best_w.tolist(),
    "trials_to_solve": next((i for i, s in enumerate(lp_history) if s >= 500), None)
}
```

### 3.6 What to record

- Best weight vector found
- Number of trials to first reach 500 steps
- Final mean ± std over 100 episodes
- Convergence plot (best score vs. trial)

---

## 4. Controller 2: BOXES

### 4.1 Concept

BOXES (Michie & Chambers, 1968) divides the 4D observation space into **discrete regions (boxes)** and stores one action per box. It learns by trial and error: when the pole falls, the boxes visited during that episode are penalized. Penalized boxes eventually flip their stored action.

This is historically significant — BOXES (1968) is the **original** cart pole controller, predating modern RL.

### 4.2 State space discretization

The 4 continuous observations are each divided into bins:

| Variable | Bins | Boundaries (radians/metres) |
|---|---|---|
| x (position) | 3 | -2.4, +2.4 |
| ẋ (velocity) | 3 | -0.5, +0.5 |
| θ (angle) | 6 | -0.1047, -0.0175, 0, +0.0175, +0.1047 |
| θ̇ (ang. vel.) | 3 | -0.8727, +0.8727 |

Total boxes: 3 × 3 × 6 × 3 = **162 boxes**

The angle gets 6 bins (vs 3 for others) because it is the most informative variable — finer granularity there matters most.

### 4.3 Credit assignment

When the pole falls, blame is distributed backward through the episode using exponential decay:

```
penalty(box visited t steps before failure) = decay^t
```

Boxes visited just before failure receive the highest penalty. A box whose accumulated penalty crosses a threshold gets its action flipped. This is BOXES's solution to the credit assignment problem — figuring out which past decisions caused the eventual failure.

**Important**: only update on `terminated` (pole fell). Do **not** update on `truncated` (time limit reached — that's a success, not a failure).

### 4.4 Implementation

```python
import numpy as np

# --- Discretization ---

X_BINS        = [-2.4, 2.4]
X_DOT_BINS    = [-0.5, 0.5]
THETA_BINS    = [-0.1047, -0.0175, 0.0, 0.0175, 0.1047]
THETA_DOT_BINS = [-0.8727, 0.8727]

N_BOXES = 3 * 3 * 6 * 3  # = 162

def discretize(obs):
    """
    Maps a continuous observation to a box index in [0, 161].
    """
    x, x_dot, theta, theta_dot = obs
    xi  = np.digitize(x,         X_BINS)          # 0, 1, or 2
    xdi = np.digitize(x_dot,     X_DOT_BINS)      # 0, 1, or 2
    ti  = np.digitize(theta,     THETA_BINS)      # 0, 1, 2, 3, 4, or 5
    tdi = np.digitize(theta_dot, THETA_DOT_BINS)  # 0, 1, or 2
    return xi * (3 * 6 * 3) + xdi * (6 * 3) + ti * 3 + tdi


# --- BOXES controller ---

class Boxes:
    def __init__(self, n_boxes=N_BOXES, decay=0.99, flip_threshold=1.0):
        """
        n_boxes:        total number of discrete state boxes (162)
        decay:          exponential decay for backward credit assignment
        flip_threshold: accumulated penalty required to flip a box's action
        """
        self.table           = np.random.randint(0, 2, size=n_boxes)
        self.failure_counts  = np.zeros(n_boxes)
        self.decay           = decay
        self.flip_threshold  = flip_threshold

    def act(self, obs):
        """Returns the stored action for the current observation's box."""
        return int(self.table[discretize(obs)])

    def update_on_failure(self, episode_boxes):
        """
        Distributes failure credit backward through the episode.
        episode_boxes: list of box indices visited during the episode, in order.
        """
        n = len(episode_boxes)
        for t, box in enumerate(episode_boxes):
            steps_from_end = n - t
            self.failure_counts[box] += self.decay ** steps_from_end

        # Flip any box that has crossed the threshold
        for box in set(episode_boxes):
            if self.failure_counts[box] >= self.flip_threshold:
                self.table[box] = 1 - self.table[box]
                self.failure_counts[box] = 0.0

    def run_learning(self, env, n_episodes=500, verbose=True):
        """
        Full learning loop. Returns list of steps-per-episode.
        """
        history = []

        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            visited = []
            steps = 0

            while not done:
                visited.append(discretize(obs))
                action = self.act(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                steps += 1

            # Only learn from failures, not from hitting the time limit
            if terminated:
                self.update_on_failure(visited)

            history.append(steps)

            if verbose and (episode + 1) % 50 == 0:
                recent = np.mean(history[-50:])
                print(f"Episode {episode+1:4d}: last 50 avg = {recent:.1f} steps")

        return history

    def policy_fn(self):
        """Returns a callable policy for use with evaluate()."""
        return lambda obs: self.act(obs)
```

### 4.5 Running and recording results

```python
env = gym.make("CartPole-v1")

boxes = Boxes(decay=0.99, flip_threshold=1.0)
boxes_history = boxes.run_learning(env, n_episodes=500)

# Final robust evaluation
b_mean, b_std = evaluate(boxes.policy_fn(), env, n_episodes=100)
print(f"\nBOXES final evaluation (100 episodes): {b_mean:.1f} ± {b_std:.1f} steps")

# Plot learning curve
plot_learning_curve(boxes_history, "BOXES — Learning Curve", window=20)

# Save results
results["boxes"] = {
    "mean": b_mean,
    "std": b_std,
    "episodes_to_solve": next((i for i, s in enumerate(boxes_history) if s >= 500), None)
}
```

### 4.6 Optional: sensitivity analysis on bin boundaries

BOXES performance depends heavily on how you bin the observations. Worth trying at least two configurations and comparing:

```python
# Coarser angle binning (4 bins instead of 6)
THETA_BINS_COARSE = [-0.1047, 0.0, 0.1047]  # 4 regions
# Then rerun with modified discretize() and compare results
```

Record how much the final performance changes — this is a clean, low-effort addition to your report.

### 4.7 What to record

- Learning curve (steps per episode, rolling average)
- Number of episodes to first reach 500 steps
- Final mean ± std over 100 episodes
- (Optional) Sensitivity to bin boundaries

---

## 5. Final Comparison

After both controllers are working:

```python
print("\n=== Phase 1 Results ===")
print(f"{'Controller':<20} {'Mean Steps':>12} {'Std':>8}")
print("-" * 42)
for name, res in results.items():
    print(f"{name:<20} {res['mean']:>12.1f} {res['std']:>8.1f}")
```

Produce a bar chart or table for the report showing mean ± std for both controllers vs. a random policy baseline (which you can compute trivially using `evaluate(lambda obs: env.action_space.sample(), env, 100)`).

---

## 6. Project Structure Suggestion

```
cartpole_project/
│
├── env_utils.py          # evaluate(), plot_learning_curve(), results dict
├── phase1/
│   ├── linear_policy.py  # linear_policy(), random_search_linear()
│   ├── boxes.py          # discretize(), Boxes class
│   └── run_phase1.py     # runs both, saves results, plots
│
├── phase2/               # RBN (later)
├── phase3/               # CLA (later)
├── phase4/               # 1D NCA (later)
│
└── results/              # saved plots, result JSONs
```

---

## 7. Hints About Later Phases

### Phase 2 — Random Boolean Network (RBN)
A network of N Boolean nodes, each with K random inputs and a truth table. Observations are threshold-encoded into input nodes; output nodes give the action. The network topology and truth tables are evolved with a genetic algorithm. Key hyperparameters: N (network size), K (connectivity), and the GA population/mutation settings.

### Phase 3 — Cellular Learning Automaton (CLA)
A grid of Learning Automata (LA), each maintaining a probability distribution over actions and updating based on reward/penalty signals from the environment. A custom CLA framework is already available (built by the student) and can be adapted here. The observation encoding and grid topology are the main design decisions.

### Phase 4 — 1D Neural Cellular Automaton (NCA)
A 1D line of cells (≈72–96 cells), each running a small shared neural network as its update rule. Input cells are arranged using an Eulerian path on the complete graph K₄ of 4 observations, guaranteeing every pair of observations is spatially adjacent. Output cells sit in buffer regions between input cells. Trained with DQN following Variengien et al. 2021 (arXiv:2106.15240). A separate design document covers this in full detail: `1D_NCA_CartPole_Design.md`.

---

## 8. Key References

- **Gymnasium CartPole-v1**: https://gymnasium.farama.org/environments/classic_control/cart_pole/
- **BOXES (original)**: Michie & Chambers, "BOXES: An experiment in adaptive control," 1968
- **Barto, Sutton & Anderson (1983)**: "Neuronlike adaptive elements that can solve difficult learning control problems" — the actor-critic extension of BOXES
- **Mania, Guy & Recht (2018)**: "Simple random search provides a competitive approach to reinforcement learning" — shows linear policies are surprisingly powerful (arXiv:1803.07055)
- **Variengien et al. (2021)**: "Towards Self-organized Control: Using Neural Cellular Automata to Robustly Control a Cart-pole Agent" (arXiv:2106.15240) — reference for Phase 4