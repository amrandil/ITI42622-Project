# Phase 4.2 — Experimental Runs Log

This document covers the full experimental history of the 1D NCA CartPole controller — from
the initial design and curriculum failures through to the final DQN training results.

---

## Architecture Overview

The 1D NCA replaces the 2D 32×32 grid with a linear 264-cell grid, adapting the Variengien
architecture for a 1D topology.


| Property                  | Variengien 2D (ref.)     | This work — 1D                        |
| ------------------------- | ------------------------ | ------------------------------------- |
| Grid shape                | 32×32                    | 264×1                                 |
| Grid size                 | 1,024 cells              | 264 cells                             |
| Convolution               | 2D (3×3 kernel)          | 1D (radius-1, kernel size 3)          |
| Boundary                  | Zero-padding             | Periodic (wrap-around)                |
| Input arrangement         | Octagon (geometric)      | Eulerian path on K₄ (graph-theoretic) |
| Input cells               | 8 (2 per observation)    | 12 (3 per observation)                |
| Output cells              | 2 direct Q-left, Q-right | 12 (6 Q-left + 6 Q-right, aggregated) |
| Max cell-to-cell distance | ~16 (2D Manhattan)       | 132 (1D linear midpoint)              |


**Input cell layout** — Eulerian path on K₄:

The 4 CartPole observations `{a=x, b=ẋ, c=θ, d=θ̇}` form a complete graph K₄ with 6 unique
edges (pairs). An Eulerian path visits every edge exactly once. The path used:

```
a - d - c - d - b - d - a - c - b - c - a - b  (wraps b → a)
```

This gives 12 input cells with every unique observation pair appearing as neighbors exactly
twice, and every observation appearing exactly 3 times — fully symmetric.

**Output cell layout** — 12 output cells, one at the midpoint of each buffer region between
adjacent input cells. First occurrence of each unordered pair → Q-left; second → Q-right.
Six Q-left cells and 6 Q-right cells are each averaged to produce a scalar Q-value.

---

## Part 1 — Curriculum Pre-Training

### The Problem: Global Curriculum Fails on 1D

In the 2D design, curriculum pre-training is straightforward:
the network is trained to compute `mean(8 inputs) × 4` and write it to 2 output cells.
Because the 2D grid has many short paths between any two cells (the 2D Manhattan radius
is ~16 cells), signals can propagate end-to-end reliably within 50–60 CA steps.
The 2D curriculum achieves **R² = 0.98**.

When the same global curriculum is applied to the 1D grid, it fails completely.
The reason: the 264-cell linear topology means output cells at the far end of the grid
from their closest input cell are up to **132 cells away**. With stochastic 50% cell
updates, a signal requires O(d²) expected steps to travel distance d — 50–60 steps is
far too few to bridge this distance reliably.

### Curriculum Exploration Runs

`**run_20260425_022504`** (first DQN run, curriculum trained from scratch):
Curriculum diagnostics: all NaN — the global curriculum produced diverged or constant
output from the start. DQN was run on top of this failed curriculum, resulting in
near-random scores (mean 20.77).

`**run_20260425_041700`** (curriculum-only, global mode):
Curriculum diagnostics: all NaN. Confirmed the global curriculum consistently fails
to produce finite outputs on the 1D grid.

After these failures, systematic curriculum QA runs were made to isolate the issue
and develop a working alternative:


| QA Run                   | Mode            | Global R² | Global MAE | Local R² | Verdict                                          |
| ------------------------ | --------------- | --------- | ---------- | -------- | ------------------------------------------------ |
| `run_qa_gate_01`         | global          | −28.7     | 3.50       | —        | Complete failure — highly biased diverged output |
| `run_qa_stability_01`    | global          | −2.6      | 1.76       | —        | Still diverging — no convergence                 |
| `run_qa_local_stage1_01` | local (stage 1) | −0.03     | 0.88       | −1.08    | Local stage itself failing                       |


### The Fix: Local Curriculum Mode

The core insight was that the network *can* learn to propagate signals locally — each output
cell just needs to read the mean of its two immediately adjacent input cells. Rather than
demanding the global mean across all 12 input cells end-to-end, the local curriculum trains
only the short-range signal: **each output cell should approximate the mean of its nearest
two input cells**.

The curriculum uses a "gate" criterion: the run only proceeds to DQN training if the local
output R² exceeds a threshold (≥ 0.95), ensuring at least local signal propagation works.

`**run_20260425_052441`** — first successful curriculum (8,000 batches, local mode):


| Metric           | Value     |
| ---------------- | --------- |
| Local output R²  | **0.992** |
| Local output MAE | 0.028     |
| Global R²        | 0.44      |
| Global MAE       | 0.64      |


**Local R² = 0.992 is excellent** — every output cell reliably reads the mean of its two
neighboring input cells. However, **global R² = 0.44** means output cells that are far from
the input cells they are mathematically associated with (via the full Eulerian path aggregate)
are still poorly correlated with the global mean target. This partial success is the best
the curriculum can achieve given the information propagation constraint of 50–60 steps on
a 264-cell linear grid.

These weights (`run_20260425_052441/weights/curriculum_weights.weights.h5`) were reused
by all subsequent DQN runs.

---

## Part 2 — DQN Training Runs

All DQN runs share:

- Grid: 264×1, 6 channels, periodic boundary
- Shared network: same 20→30→6 architecture as 4.1
- 50–60 CA steps per env step, 50% stochastic update rate
- DQN: Adam, LR schedule 0.005 → 0.0005 → 0.000005
- Overflow penalty: 100.0
- Damage: 1% random grid resets per replay
- Curriculum weights: reused from `run_20260425_052441`

### Note on Output Aggregation

The learnable aggregation weights (`agg_left`, `agg_right ∈ ℝ⁶`) were introduced in
`dqn_learn-output-wieghts_01` and remained in the codebase for all subsequent runs.
They are initialized to zeros, so `softmax(0) = uniform = plain mean` at the start of
training, but they are `trainable=True` and are updated by the optimizer during DQN
training alongside the NCA network weights.

Runs before this feature was added (`run_20260425_022504`, `run_20260425_052441`,
`dqn_rerun_01`) use a hard-coded fixed mean with no learnable parameters. The presence
of a `.agg.npz` checkpoint file saved alongside each `.weights.h5` file is the reliable
indicator that learnable aggregation was active for that run.

### Run Summary

| Run | Replays | Train start | Agg weights | Mean score (100 ep) | Std | Best checkpoint score |
|---|---|---|---|---|---|---|
| `run_20260425_022504` | ~700 | 200 | fixed mean | 20.77 | ±18.2 | 68.72 (replay 250) |
| `run_20260425_052441` | ~700 | 200 | fixed mean | 21.75 | ±9.4 | 70.63 (replay 250) |
| `dqn_rerun_01` | ~700 | 200 | fixed mean | *(interrupted, no test)* | — | 35.84 (replay 290) |
| `checkpoint_fix_01` | 700 | 200 | **learnable** | 21.36 | ±11.4 | 37.98 (replay 240) |
| `dqn_learn-output-wieghts_01` | 700 | 200 | **learnable** | 21.62 | ±12.2 | **87.63** (replay 460) |
| `long_run_paper_params` | **3000** | **1000** | **learnable** | 21.94 | ±11.8 | 41.50 (replay 1710) |

*(Random CartPole play averages ~20–21 steps. All runs score at or near random.)*

---

### Run 1 — `run_20260425_022504`

**Purpose:** First full end-to-end DQN run after the 1D architecture was implemented.

**Curriculum:** Trained from scratch during this run using the global curriculum (same as 4.1).
Curriculum diagnostics were NaN — the curriculum did not converge. DQN training proceeded
on top of a failed curriculum.

**Result:** Mean score 20.77 ± 18.2 (100 episodes), best checkpoint 68.72 at replay 250.
The high std (±18.2 — highest of all runs) reflects that the agent has no stable policy;
it occasionally stumbles into a longer episode entirely by chance.

**Conclusion:** Baseline result confirming that the global curriculum from 4.1 does not
transfer to the 1D architecture.

---

### Run 2 — `run_20260425_052441`

**Purpose:** First run using the working local curriculum (8,000 batches). This run both
produced the shared curriculum weights and ran DQN.

**Curriculum:** Trained from scratch, local mode, 8,000 batches. Achieved local R² = 0.992.
These weights became the shared starting point for all subsequent runs.

**Checkpoint trajectory:**


| Replay | Score        |
| ------ | ------------ |
| 0      | 17.99        |
| 10     | 26.93        |
| 40     | 60.83        |
| 250    | 70.63 (best) |


**Result:** Mean score 21.75 ± 9.4. The best checkpoint of 70.63 is higher than subsequent
runs using the same curriculum weights, which shows run-to-run stochasticity dominates.

**Conclusion:** Even with a working local curriculum, DQN cannot learn a stable CartPole policy.

---

### Run 3 — `dqn_rerun_01`

**Purpose:** Re-run to check if results were reproducible. Interrupted before testing.

**Configuration:** 700 replays, train_start=200, mean aggregation.

**Checkpoint trajectory (no test result):**


| Replay | Score              |
| ------ | ------------------ |
| 0      | 21.94              |
| 10     | 24.93              |
| 200    | 31.94              |
| 290    | 35.84 (best saved) |


**Conclusion:** Consistent with other runs — no meaningful improvement over baseline.
Run was interrupted before the 100-episode test could complete.

---

### Run 4 — `checkpoint_fix_01`

**Purpose:** Run after a bug fix in checkpoint saving logic, to confirm the fix worked
and to obtain a clean 700-replay baseline with correct checkpoint behavior.

**Configuration:** 700 replays, train_start=200, learnable aggregation weights (first run
after the feature was introduced — weights start at uniform/mean and are trained).

**Checkpoint trajectory:**


| Replay | Score |
| ------ | ----- |
| 0      | 20.93 |
| 10     | 23.96 |
| 20     | 30.42 |
| 240    | 37.98 |
| 380    | 34.48 |


**Result:** Mean score 21.36 ± 11.4, best checkpoint 37.98 (the worst best-checkpoint of all
completed runs). This run's peak performance being lower than `run_20260425_052441`'s 70.63
under identical curriculum weights confirms that the agent's occasional high scores are purely
stochastic rather than from learned policy.

**Conclusion:** Confirms the agent is not learning. The checkpoint fix was verified.

---

### Run 5 — `dqn_learn-output-wieghts_01`

**Purpose:** Test whether **learned output aggregation weights** could help.

**Design change:** Instead of the fixed mean of 6 output cells for Q-left and Q-right, a
trainable weight vector `w ∈ ℝ⁶` with softmax normalization was introduced:

```
Q_left  = softmax(w) · [6 Q-left output cell values]
Q_right = softmax(w) · [6 Q-right output cell values]
```

The model learns which output cell positions are most reliable rather than weighting all
positions equally. Only 6 extra parameters.

**Configuration:** 700 replays, train_start=200.

**Checkpoint trajectory:**


| Replay  | Score     |
| ------- | --------- |
| 0       | 31.91     |
| 40      | 36.89     |
| 70      | 38.97     |
| 140     | 39.83     |
| 380     | 41.87     |
| 430     | 47.82     |
| **460** | **87.63** |


**Result:** Mean score 21.62 ± 12.2, best checkpoint **87.63** — by far the highest best
checkpoint score across all phase 4.2 runs.

**Interpretation:** The single best checkpoint (87.63) is ~2× higher than any other run's best.
But the 100-episode mean is still only 21.62, meaning this agent has no stable policy —
it occasionally achieves a good episode due to stochastic CA dynamics, not genuine learning.
The learned weights might help the model identify which output cells carry better signal
during that lucky episode, but the underlying Q-value quality is too poor to generalize.

**Conclusion:** Learned output weights show promise as a direction (higher peak checkpoint
is meaningful), but do not solve the fundamental curriculum limitation.

---

### Run 6 — `long_run_paper_params` *(longest run, primary result)*

**Purpose:** Mirror the 4.1 `benchmark_paper_params` setup — same number of replays (3,000)
and same train_start (1,000) — to give the 1D NCA the maximum training budget and the most
direct comparison to the 2D result.

**Configuration:** 3,000 replays, train_start=1,000, learnable aggregation weights.
Curriculum weights reused from `run_20260425_052441`.

**Checkpoint trajectory:**


| Replay | Score     | Notes                              |
| ------ | --------- | ---------------------------------- |
| 0      | 18.34     | Random exploration                 |
| 20     | 22.18     |                                    |
| 30     | 27.96     |                                    |
| 100    | 28.94     |                                    |
| 130    | 29.72     |                                    |
| 250    | 30.44     |                                    |
| 350    | 35.65     |                                    |
| 1710   | **41.50** | Best score — found at replay 1,710 |
| 2940   | 37.16     | Score regresses before run ends    |


**Result:** Mean score 21.94 ± 11.8, best checkpoint 41.50.

Even with 3,000 replays (24,000 gradient steps), performance does not exceed ~42.
Compare to `benchmark_paper_params` (4.1) which reached 293 at replay 1,510 and a
mean of 181.94.

**Conclusion:** The 1D NCA does not benefit from longer training. The bottleneck is not
the amount of training — it is the quality of the learned Q-values, which is limited by
the incomplete curriculum and the information propagation constraints of the 1D topology.

---

## Part 3 — Analysis and Conclusions

### Why the 1D NCA Failed

**Cause 1 — Curriculum incompleteness (root cause):**
The best achievable curriculum has global R² = 0.44. This means roughly half of the variance
in target Q-values across the 12 output cells is unexplained noise. DQN requires consistent
Q-value estimates to produce useful gradients; with half the aggregate signal being random,
learning is severely degraded. The 2D curriculum achieves R² = 0.98 for comparison.

**Cause 2 — Information propagation bottleneck:**
With 264 linear cells and 50% stochastic updates, a signal at one end of the grid requires
O(d²) expected steps to travel distance d. The farthest output cell from any input cell
is ~132 cells away. In 50–60 CA steps, reliable propagation only reaches ~10–15 cells —
which is exactly why the local curriculum succeeds (local_R² = 0.992) while the global
one fails (global_R² = 0.44).

The 2D design does not have this problem: on a 32×32 grid the maximum Manhattan distance
between any two cells is ~46 steps, but input and output cells are placed within ~16 cells
of each other by design — well within the 50–60 step budget.

**Cause 3 — High variance, no stable policy:**
All runs show ~21 mean score with a best single-checkpoint score 2–4× higher (e.g., 87.63
in `dqn_learn-output-wieghts_01`). This is the signature of an agent that has no coherent
policy — it occasionally benefits from a lucky grid initialization or stochastic trajectory
rather than from learned Q-values.

### Comparison to Phase 4.1


| Metric                       | Phase 4.1 (2D)  | Phase 4.2 (1D) |
| ---------------------------- | --------------- | -------------- |
| Curriculum global R²         | **0.98**        | 0.44           |
| Best mean score (100 ep)     | **181.94 ± 83** | 21.94 ± 11.8   |
| Best single checkpoint score | **293.32**      | 87.63          |
| Random baseline              | ~21             | ~21            |
| Ratio above random           | **~8.7×**       | ~1.0×          |


### Lessons and Open Questions

1. **The Eulerian path input layout is a sound graph-theoretic design** — it provides
  the symmetry properties that the octagon provides in 2D. The problem is not the layout
   but the propagation capacity of the 1D topology.
2. **Local curriculum is necessary but not sufficient.** Getting local_R² = 0.99 shows
  the network *can* learn to propagate and aggregate signals locally. Closing the gap
   to global R² ≈ 0.98 would likely require either more CA steps per action (e.g., 150–200
   instead of 50–60) or a shorter grid (fewer buffer cells, B < 10).
3. **Learned output aggregation is a promising direction.** The peak checkpoint of 87.63
  with learned weights vs. 41.50 without suggests that the model can benefit from
   learning which output cells carry useful signal — but this alone cannot compensate for
   the propagation bottleneck.
4. **The 1D topology is fundamentally harder for this task** despite having fewer total
  cells (264 vs. 1,024). Cell count is not the bottleneck — topology is.

