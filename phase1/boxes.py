"""
Controller 2: BOXES (Michie & Chambers, 1968).

Divides the 4D observation space into 162 discrete regions (boxes) and
stores one action per box. Learns by trial and error: when the pole falls,
boxes visited during that episode are penalized with exponential decay.
A box whose accumulated penalty crosses a threshold gets its action flipped.

State space:
    x        (cart position):   3 bins  — boundaries at [-2.4, +2.4]
    ẋ        (cart velocity):   3 bins  — boundaries at [-0.5, +0.5]
    θ        (pole angle):      6 bins  — boundaries at [-0.1047, -0.0175, 0, +0.0175, +0.1047]
    θ̇       (angular velocity): 3 bins  — boundaries at [-0.8727, +0.8727]

    Total: 3 × 3 × 6 × 3 = 162 boxes
"""

import numpy as np

# Bin boundary definitions
X_BINS         = [-2.4,   2.4]
X_DOT_BINS     = [-0.5,   0.5]
THETA_BINS     = [-0.1047, -0.0175, 0.0, 0.0175, 0.1047]
THETA_DOT_BINS = [-0.8727, 0.8727]

N_BOXES = 3 * 3 * 6 * 3  # 162


def discretize(obs):
    """
    Maps a continuous observation to a box index in [0, 161].

    obs: np.array of shape (4,) — [x, x_dot, theta, theta_dot]
    Returns: int in [0, 161]
    """
    x, x_dot, theta, theta_dot = obs
    xi  = np.digitize(x,         X_BINS)          # 0, 1, or 2
    xdi = np.digitize(x_dot,     X_DOT_BINS)      # 0, 1, or 2
    ti  = np.digitize(theta,     THETA_BINS)      # 0–5
    tdi = np.digitize(theta_dot, THETA_DOT_BINS)  # 0, 1, or 2
    return xi * (3 * 6 * 3) + xdi * (6 * 3) + ti * 3 + tdi


class Boxes:
    """
    BOXES controller.

    Each box stores a single binary action. On failure, a backward exponential
    penalty is applied to all visited boxes. When the cumulative penalty for a
    box exceeds flip_threshold its stored action is flipped and the counter
    is reset.
    """

    def __init__(self, n_boxes=N_BOXES, decay=0.99, flip_threshold=1.0, seed=0):
        """
        n_boxes:        total number of discrete state boxes (default 162)
        decay:          exponential decay factor for backward credit assignment
        flip_threshold: accumulated penalty required to flip a box's action
        seed:           random seed for the initial action table
        """
        rng = np.random.default_rng(seed)
        self.table          = rng.integers(0, 2, size=n_boxes)
        self.failure_counts = np.zeros(n_boxes)
        self.decay          = decay
        self.flip_threshold = flip_threshold

    def act(self, obs):
        """Returns the stored action for the current observation's box."""
        return int(self.table[discretize(obs)])

    def update_on_failure(self, episode_boxes):
        """
        Distributes failure credit backward through the episode.

        Boxes visited just before failure receive the highest penalty
        (decay^1), earlier boxes receive smaller penalties (decay^t for
        t steps before the end).

        episode_boxes: list of box indices visited during the episode, in order.
        """
        n = len(episode_boxes)
        for t, box in enumerate(episode_boxes):
            steps_from_end = n - t
            self.failure_counts[box] += self.decay ** steps_from_end

        for box in set(episode_boxes):
            if self.failure_counts[box] >= self.flip_threshold:
                self.table[box] = 1 - self.table[box]
                self.failure_counts[box] = 0.0

    def run_learning(self, env, n_episodes=500, verbose=True):
        """
        Full learning loop.

        Only updates on `terminated` (pole fell / cart left bounds).
        Does NOT update on `truncated` (time limit reached — that's a success).

        Returns: list of steps-per-episode (length n_episodes)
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

            if terminated:
                self.update_on_failure(visited)

            history.append(steps)

            if verbose and (episode + 1) % 50 == 0:
                recent = np.mean(history[-50:])
                print(f"Episode {episode + 1:4d}: last 50 avg = {recent:.1f} steps")

        return history

    def policy_fn(self):
        """Returns a callable policy for use with evaluate()."""
        return lambda obs: self.act(obs)
