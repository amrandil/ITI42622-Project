# Phase 1 — Test Setup

## The Environment

Every episode starts from a **randomly sampled initial state** (cart position, cart velocity, pole angle, pole angular velocity — all small random perturbations around upright). The environment never starts with the pole nearly fallen.

An episode ends when one of two things happens:

| Outcome | Condition | `terminated` | `truncated` | Score |
|---|---|---|---|---|
| Failure | Pole falls or cart leaves track | `True` | `False` | steps survived (< 500) |
| Success | 500 steps reached without falling | `False` | `True` | 500 |

The 500-step cap is enforced by `CartPole-v1` itself — it applies identically during search and evaluation.

---


## Random Baseline

The random baseline is an agent that **ignores the observation entirely** and picks left or right with equal probability on every step:

```python
action = env.action_space.sample()   # returns 0 or 1 uniformly at random
```

It is evaluated once for **100 episodes** using the same `evaluate()` function as the real controllers. It serves two purposes:

1. **A floor** — any controller that can't beat ~20 steps isn't doing better than random chance
2. **A sanity check** — it confirms the environment is working and that achieving high scores genuinely requires a policy

The random baseline has no learning or search stage. Its only saved fields are `mean` and `std` over the 100 evaluation episodes.

--

## Linear Policy — Two-Stage Process

### Stage 1: Search (finding good weights)

The Linear Policy has 4 free parameters (weights). We find them by **random search** — no gradient, no derivation.

```
score  =  w1·x  +  w2·ẋ  +  w3·θ  +  w4·θ̇
action = 1 (push right)  if score > 0
action = 0 (push left)   otherwise
```

Each **trial** is one random weight guess:
1. Sample `[w1, w2, w3, w4]` uniformly from `[-1, 1]^4`
2. Run **5 episodes** with those weights and take the mean steps survived
3. If this beats the current best, keep the weights

5 episodes per trial is intentionally small — fast enough to test thousands of candidates. It is noisy (lucky/unlucky starting states matter) but sufficient to distinguish bad weights from good ones.

Up to **2000 trials** are run. Search stops early when the best score reaches 500.

What is saved in the JSON:

- **`raw_trial_scores`** — the score of every individual trial (noisy; most are low, occasional spikes when a good vector is sampled by chance)
- **`improvements`** — one entry per time a new best was found, each recording the trial number, the score, and the exact weight vector responsible; the final entry is the winning weights
- **`best_weights`** — the weight vector from the last improvement (the overall winner)

### Stage 2: Final Evaluation (measuring the winner)

Once the best weights are found, the search table is frozen and those weights are run for **100 episodes** with fresh random starting states. Mean ± std over those 100 episodes is the reported performance.

100 episodes gives a statistically reliable estimate that accounts for starting-state randomness.

| | Stage 1: Search | Stage 2: Evaluation |
|---|---|---|
| Purpose | Find good weights | Measure the winner reliably |
| Weight vectors tested | Up to 2000 | 1 (the best from Stage 1) |
| Episodes per weight vector | 5 (fast / noisy) | 100 (reliable) |
| Saved as | `raw_trial_scores`, `improvements`, `trials_to_solve` | `mean`, `std` |

---

## BOXES — Single Learning Loop

BOXES has no separate search stage. It learns **during** episodes:
- Each episode it acts using its current action table
- If the episode ends in failure (`terminated=True`), it penalises the boxes visited just before failure (exponential decay backward through the episode)
- A box whose accumulated penalty crosses a threshold has its action flipped
- No update happens on success (`truncated=True`) — that is not a failure

500 learning episodes are run in total. After learning is complete, the table is frozen and evaluated for 100 episodes (same procedure as Linear Policy Stage 2).

The `episode_history` saved in the JSON is the raw steps-survived for every one of the 500 learning episodes. The rolling mean shown in the plot smooths this noisy signal with a sliding window of 20 episodes.

---

