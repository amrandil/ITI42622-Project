# 1D Neural Cellular Automata Cart Pole Controller

## Full Implementation Context for Coding Assistant

---

## 1. Project Overview

This project implements a **1D Neural Cellular Automaton (NCA)** controller for the CartPole-v1 Gymnasium environment. It is an adaptation of the 2D NCA controller from:

> Variengien, Pontes-Filho, Glover, Nichele. *"Towards Self-organized Control: Using Neural Cellular Automata to Robustly Control a Cart-pole Agent."* IMI 2021. arXiv:2106.15240.
> Code: [https://github.com/aVariengien/self-organized-control](https://github.com/aVariengien/self-organized-control)

The original Variengien code is the **starting point**. The 1D adaptation modifies the grid geometry and spatial arrangement of input/output cells. Everything else — DQN training loop, experience replay, curriculum pre-training logic, observation normalization, and the Gymnasium interface — follows Variengien exactly.

---

## 2. The Cart Pole Problem

**Observation space** (4 continuous values per timestep):


| Variable              | Symbol | Meaning                        |
| --------------------- | ------ | ------------------------------ |
| Cart position         | x      | Where the cart is on the track |
| Cart velocity         | ẋ      | How fast the cart is moving    |
| Pole angle            | θ      | How tilted the pole is         |
| Pole angular velocity | θ̇     | How fast the pole is rotating  |


**Action space**: 1 binary decision per timestep — `0` (push left) or `1` (push right).

Target benchmark: standard Gymnasium `CartPole-v1` (Markovian — all 4 observations visible).

---

## 3. Original Variengien Architecture (2D Reference)


| Property                 | Value                                                                     |
| ------------------------ | ------------------------------------------------------------------------- |
| Grid shape               | 32×32                                                                     |
| Grid size                | 1024 cells                                                                |
| Channels per cell        | 6                                                                         |
| Shared update network    | 20 learned 3×3×6 conv filters → 30-unit dense → Δstate (1,854 parameters) |
| Micro-steps per env step | 50–60                                                                     |
| Stochastic update rate   | 50% of cells update per micro-step                                        |
| Input cells              | 8 (arranged in an octagon, 2 per observation)                             |
| Output cells             | 2 (one for Q-left, one for Q-right)                                       |
| Action                   | argmax(Q-left, Q-right)                                                   |
| Boundary condition       | Zero-padding                                                              |
| Training algorithm       | Deep Q-Learning (DQN) with backprop through CA rollout                    |
| Optimizer                | Adam, LR schedule: 5e-3 → 5e-5                                            |
| Loss                     | L2 TD-error + penalty for state values leaving [-5, 5]                    |
| Experience replay        | Pool of (grid_state, env_state, action, reward, next_obs) tuples          |
| Pre-training             | Curriculum phase: NCA learns to compute mean of input cells               |


---

## 4. The 1D NCA Design

### 4.1 Core Motivation

The 2D grid is replaced by a **1D line of cells** with periodic (wrap-around) boundary conditions.

### 4.2 Key Insight: Input Cell Placement via Eulerian Path

The CartPole observation has 4 values: `{a, b, c, d}` representing `{x, ẋ, θ, θ̇}`. There are **6 unique pairs** of observations. The design goal is that every pair of observations should appear spatially adjacent somewhere on the grid, so local CA neighborhoods can learn pairwise interactions.

This is solved by finding an **Eulerian path on the complete graph K₄** (4 nodes, all 6 edges). An Eulerian path visits every edge exactly once, guaranteeing every pair appears adjacent.

**The Eulerian path used:**

```
a - d - c - d - b - d - a - c - b - c - a - b
```

With periodic/wrap-around boundary, the last node (`b`) connects back to the first (`a`), forming a cycle.

**Properties of this layout:**

- 12 input cells total (forming a cycle)
- Every unique pair appears **exactly twice** (6 pairs × 2 = 12 adjacencies)
- Every observation appears **exactly 3 times** (4 observations × 3 = 12 input cells)
- Fully symmetric — no observation has more spatial influence than another

### 4.3 Output Cell Placement

Between every adjacent pair of input cells, there is a buffer region containing:

- B buffer cells on each side
- 1 output cell in the middle

With B=10, each buffer region has 21 cells (10 + 1 + 10).

There are **12 output cells** total — one per adjacency in the Eulerian path, i.e. one per edge occurrence.

### 4.4 Left/Right Assignment of Output Cells

Since each unique pair appears twice in the Eulerian path, there are 2 output cells per unique pair. Assignment:

- **First occurrence** of each pair → output cell represents **Q-left**
- **Second occurrence** of each pair → output cell represents **Q-right**

This gives exactly **6 output cells for Q-left** and **6 output cells for Q-right**.

Pairs and their occurrences in the path `a-d-c-d-b-d-a-c-b-c-a-b` (verified by running the scan programmatically):


| Position | Edge (directed) | Unordered pair | Assignment |
| -------- | --------------- | -------------- | ---------- |
| 0-1      | a→d             | {a,d}          | **left**   |
| 1-2      | d→c             | {c,d}          | **left**   |
| 2-3      | c→d             | {c,d}          | right      |
| 3-4      | d→b             | {b,d}          | **left**   |
| 4-5      | b→d             | {b,d}          | right      |
| 5-6      | d→a             | {a,d}          | right      |
| 6-7      | a→c             | {a,c}          | **left**   |
| 7-8      | c→b             | {b,c}          | **left**   |
| 8-9      | b→c             | {b,c}          | right      |
| 9-10     | c→a             | {a,c}          | right      |
| 10-11    | a→b             | {a,b}          | **left**   |
| 11-0     | b→a             | {a,b}          | right      |


**Left output cell indices (by position in path):** 0, 1, 3, 6, 7, 10
**Right output cell indices (by position in path):** 2, 4, 5, 8, 9, 11

### 4.5 Output Aggregation

Two aggregation strategies were explored:

**Attempt 1 — Simple mean (initial design):**

- Mean of the 6 Q-left output cells → scalar `Q_left`
- Mean of the 6 Q-right output cells → scalar `Q_right`
- Action = `argmax(Q_left, Q_right)`

The mean is non-parametric (no new learnable parameters) and fully differentiable, so gradients flow through it back into the shared NCA network weights without any additional design work.

**Attempt 2 — Learned output weights:**

- A trainable weight vector `w ∈ ℝ⁶` (one weight per output cell position, shared across left and right) is introduced.
- `Q_left = softmax(w) · [Q-left output cells]`
- `Q_right = softmax(w) · [Q-right output cells]`
- Action = `argmax(Q_left, Q_right)`

The softmax normalisation keeps the weights positive and summing to 1, so the aggregation remains a convex combination. This adds only 6 extra parameters but allows the model to learn which output cell positions are most reliable, rather than treating all positions equally.

Note: in both attempts, argmax is placed **after** the loss computation and is **never inside the gradient path** — same as Variengien.

---

## 5. Grid Specification

### 5.1 Layout

The full grid sequence (reading left to right, periodic):

```
[input_a] [buf×10] [out_L/R] [buf×10] [input_d] [buf×10] [out_L/R] [buf×10] [input_c] ...
```

Repeats for all 12 input cells in the Eulerian path order.

### 5.2 Dimensions

```
Buffer size B = 10
Each buffer region = B + 1 (output cell) + B = 21 cells
Total = 12 input cells + 12 × 21 buffer regions
      = 12 + 252
      = 264 cells
```

**Grid tensor shape: `(264, 6)`**

This compares to Variengien's `(32, 32, 6)` = 1,024 cells × 6 channels.

### 5.3 Cell Types


| Type                | Count | Role                                                        |
| ------------------- | ----- | ----------------------------------------------------------- |
| Input cell          | 12    | State is overwritten by observation value each env timestep |
| Output cell (left)  | 6     | Output-flag channel averaged → Q-left                       |
| Output cell (right) | 6     | Output-flag channel averaged → Q-right                      |
| Buffer cell         | 240   | Regular CA cell; propagates and transforms information      |


### 5.4 Channels per Cell

Following Variengien exactly:


| Channel index | Purpose                                                               |
| ------------- | --------------------------------------------------------------------- |
| 0             | Information channel (carries observation values at input cells)       |
| 1             | Output flag (read at output cells)                                    |
| 2             | Input flag (fixed binary: 1 if input cell, 0 otherwise — not learned) |
| 3, 4, 5       | Hidden channels (internal computation state)                          |


The input flag channel (channel 2) is **fixed at initialization** and not updated by the network. It tells each cell its role even though all cells run the same shared network.

---

## 6. Shared Network Architecture

**Unchanged from Variengien.** Keep exactly:

- 20 learned 1D convolutional filters (radius-1 kernel, i.e. kernel size 3, covering left neighbor + self + right neighbor)
- Input to conv: neighborhood of 3 cells × 6 channels = 18 values → 20 feature maps
- → 30-unit dense layer (fully connected)
- → Δstate (6 values, added to current cell state)

In Variengien's 2D version this is `tf.nn.conv2d` with a `(3,3,6,20)` kernel. In 1D this becomes `tf.nn.conv1d` with a `(3,6,20)` kernel.

Total parameters: same order of magnitude as Variengien (~1,854).

---

## 7. Changes Required in Variengien's Code


| Component                 | Original (2D)               | 1D Adaptation                                            |
| ------------------------- | --------------------------- | -------------------------------------------------------- |
| Grid tensor shape         | `(32, 32, 6)`               | `(264, 6)`                                               |
| Convolution op            | `tf.nn.conv2d`              | `tf.nn.conv1d`                                           |
| Conv kernel shape         | `(3, 3, 6, 20)`             | `(3, 6, 20)`                                             |
| Boundary padding          | Zero-padding                | Circular/wrap-around padding                             |
| Input cell positions      | List of 2D (row, col) pairs | List of 1D indices per Eulerian path                     |
| Output cell positions     | 2D positions                | 1D indices (midpoints of buffer regions)                 |
| Output aggregation        | argmax of 2 Q-values        | Mean of 6 left cells, mean of 6 right cells, then argmax |
| Observation normalization | As in Variengien            | Identical — follow exactly                               |
| Everything else           | —                           | Unchanged                                                |


**Everything else is unchanged**: DQN training loop, experience replay, Gymnasium interface, stochastic update logic, curriculum pre-training structure.

---

## 8. Training Configuration

Follow Variengien exactly:


| Parameter                | Value                                                       |
| ------------------------ | ----------------------------------------------------------- |
| Algorithm                | Deep Q-Learning (DQN)                                       |
| Micro-steps per env step | 50–60                                                       |
| Stochastic update rate   | 50% of cells per micro-step                                 |
| Optimizer                | Adam                                                        |
| LR schedule              | 5e-3 → 5e-5                                                 |
| Loss                     | L2 TD-error + penalty for cell states outside [-5, 5]       |
| Experience replay        | Pool of (grid_state, env_state, action, reward, next_obs)   |
| Boundary                 | Periodic (wrap-around) — replaces Variengien's zero-padding |


---

## 9. Curriculum Pre-Training

**Must be completed before DQN training.** Without it, gradients vanish and the network outputs a constant.

The task: train the NCA to compute the mean of its input cell values and propagate that signal across the grid. Follow Variengien's curriculum exactly — only the grid geometry differs (1D, 264 cells, input cell positions as defined above).

Stopping criterion: follow Variengien's original criterion.

---

## 10. Concrete Index Lists (to hardcode or generate programmatically)

### Eulerian path sequence (node labels):

```
a, d, c, d, b, d, a, c, b, c, a, b
```

(indices 0–11 in the cyclic grid)

### Input cell positions in grid (1D indices):

Input cells are placed at positions: `0, 22, 44, 66, 88, 110, 132, 154, 176, 198, 220, 242`
(every 22 cells = 1 input + 21 buffer, starting at 0)

### Output cell positions (midpoint of each buffer region):

Output cells are at positions: `11, 33, 55, 77, 99, 121, 143, 165, 187, 209, 231, 253`
(each is input_position + 11, i.e. 10 buffer cells after the input, then the output cell)

### Left/right assignment (scan path for first/second occurrence of each unordered pair):

Scan the sequence `[a,d,c,d,b,d,a,c,b,c,a,b]` cyclically (including wrap b→a). For each adjacent pair:

- If this unordered pair has not been seen before → assign its output cell to **Q-left**
- If this unordered pair has been seen once before → assign its output cell to **Q-right**

Implement this programmatically to avoid manual errors.

---

## 11. Open Questions (Lower Priority, Explore Empirically Later)

1. **Buffer size B**: Started at 10. Tradeoff: larger B gives more processing space but longer grid and more compute. Can sweep later.
2. **Number of micro-steps**: Does 50–60 suffice for a 264-cell 1D grid, or does end-to-end propagation require more steps?
3. **Kernel radius**: Radius-1 (3 neighbors) chosen as starting point. Radius-2 (5 neighbors) speeds information flow but reduces locality.
4. **Non-Markovian generalization**: Not a target for now; interesting future direction.

---

## 12. Summary of 1D NCA vs. Variengien


| Aspect                    | Variengien (2D)           | This work (1D)                            |
| ------------------------- | ------------------------- | ----------------------------------------- |
| Grid shape                | 32×32                     | 264×1                                     |
| Grid size                 | 1,024 cells               | 264 cells                                 |
| Convolution               | 2D (3×3 kernel)           | 1D (radius-1, kernel size 3)              |
| Input arrangement         | Octagon (geometric)       | Eulerian path on K₄ (graph-theoretic)     |
| Input cells               | 8 (2 per observation)     | 12 (3 per observation)                    |
| Output cells              | 2 (Q-left, Q-right)       | 12 (6 Q-left + 6 Q-right)                 |
| Output aggregation        | Direct argmax of 2 values | Mean of 6 left + mean of 6 right → argmax |
| Boundary                  | Zero-padding              | Periodic (wrap-around)                    |
| Spatial symmetry argument | Octagon adjacency         | Eulerian path = equal edge coverage       |


