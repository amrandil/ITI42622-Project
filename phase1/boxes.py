"""
Controller 2: BOXES (Michie & Chambers, 1968).

Divides the 4D observation space into 162 discrete regions (boxes) and
stores one action per box. Learns by trial and error: when the pole falls,
boxes visited during that episode are penalized with exponential decay.
A box whose failure-rate (blame / lifetime) crosses a threshold gets its
action flipped.

Two counters per box:
  failure_counts — weighted blame accumulated from failed episodes.
                   Incremented on failure using last-visit recency decay.
  life_counts    — total steps the cart has spent in that box (across all
                   episodes). Provides implicit positive reinforcement: boxes
                   visited often in long runs build up high life counts, making
                   their failure rate low and protecting them from being flipped.

Flip criterion:  failure_counts[b] / life_counts[b]  >=  flip_threshold
                 (requires life_counts[b] >= min_life to avoid early noise)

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

    Each box stores a single binary action. Two counters track learning:
      - failure_counts: blame accumulated when the box is near a failure
      - life_counts:    total steps the cart has spent in this box

    A box flips its action when  failure_counts / life_counts >= flip_threshold
    (and life_counts >= min_life, to avoid flipping on very sparse data).
    Both counters reset on flip so the box starts fresh with the new action.
    """

    def __init__(self, n_boxes=N_BOXES, decay=0.99, flip_threshold=5,
                 min_life=5, seed=0):
        """
        n_boxes:        total number of discrete state boxes (default 162)
        decay:          recency weight inside the blame window — the very last
                        box gets decay^1, one before gets decay^2, etc.
        flip_threshold: accumulated blame required to flip a box's action
        min_life:       minimum total steps in a box before it is eligible to flip
        seed:           random seed for the initial action table
        """
        rng = np.random.default_rng(seed)
        self.table          = rng.integers(0, 2, size=n_boxes)
        self.failure_counts = np.zeros(n_boxes)
        self.life_counts    = np.zeros(n_boxes)
        self.decay          = decay
        self.flip_threshold = flip_threshold
        self.min_life       = min_life

    def act(self, obs):
        """Returns the stored action for the current observation's box."""
        return int(self.table[discretize(obs)])

    def update_on_failure(self, episode_boxes, blame_window=5):
        """
        Assigns blame to the last `blame_window` boxes visited before failure.

        Only the final few boxes are penalised — they are the decisions most
        directly responsible for the fall. Boxes visited earlier in the episode
        likely had the right action and simply could not prevent a failure
        caused by those last steps. Blaming all boxes (even with decay) causes
        innocent boxes to slowly accumulate enough blame to flip, degrading a
        good policy over time.

        Each of the last blame_window boxes receives a decay-weighted penalty:
            penalty = decay ^ (steps_from_end)
        so the very last box gets the largest penalty and earlier ones in the
        window get progressively less.

        Flip criterion: accumulated failure_count >= flip_threshold.
        life_counts is NOT reset on flip so the box retains its history and
        is protected from being immediately flipped back.

        episode_boxes: list of box indices visited during the episode, in order.
        blame_window:  how many trailing boxes share blame (default 5).
        """
        tail = episode_boxes[-blame_window:]
        n    = len(tail)

        # Keep only the last visit within the window for each unique box
        last_visit = {}
        for t, box in enumerate(tail):
            last_visit[box] = t

        for box, t in last_visit.items():
            steps_from_end = n - t
            self.failure_counts[box] += self.decay ** steps_from_end

        for box in last_visit:
            if (self.life_counts[box] >= self.min_life
                    and self.failure_counts[box] >= self.flip_threshold):
                self.table[box] = 1 - self.table[box]
                self.failure_counts[box] = 0.0
                # life_counts NOT reset — preserves history, prevents re-flip.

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
                box = discretize(obs)
                visited.append(box)
                self.life_counts[box] += 1   # positive reinforcement: time alive in this box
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
