---
# Full Algorithm
## Before training begins — initialization

Three things are initialized:

**The network** — the small neural network (20→30→6) that serves as the CA update rule. Its weights are randomly initialized, then immediately pre-trained on the mean-of-inputs task (curriculum pre-training) so it can already pass information from inputs to outputs before CartPole training begins.

**The grid pool** — M batches of B grids, each grid being a 32×32×6 array. All initialized with uniform random values. These are the "living substrates" the CA will run on. A small fraction will periodically be reset to random values throughout training, to ensure the network never forgets how to bootstrap from scratch.

**The replay buffer** — empty. A fixed-capacity circular structure that will hold transitions (s, a, r, s'). Nothing in it yet.

**The environment state pool** — a collection of initial CartPole states. This exists for the same reason as the grid pool — so that environment states can also be sampled and reused, simulating long-term dynamics.

---

## The training loop — repeated for ~15,000 iterations

Every iteration has two phases: explore, then train.

---

### Phase 1 — Exploration

The goal here is to **run the controller in the environment and collect transitions into the replay buffer.**

Here is what happens step by step:

**Step 1** — Sample a cart-pole state from the environment state pool. Set the environment to that state and observe the current observation s.

**Step 2** — Sample a grid from the grid pool. This grid already has some developmental history — it's not fresh random noise (except early in training when the pool is still young).

**Step 3** — Inject the current observation s into the input cells of the grid. The 4 observation values get written into the information channels of the 8 input cells (each observation goes into 2 cells).

**Step 4** — Run the CA for N steps, where N is randomly chosen between 50 and 60. At each step, 50% of cells are randomly chosen to update, using the current network weights. The grid evolves.

**Step 5** — Read the output cells. Two cells have their information channel values read out. These are the Q-value estimates: one for "push left", one for "push right".

**Step 6** — Decide on an action:

- With probability ε → pick a random action
- With probability 1-ε → pick the action with the higher Q-value (argmax of the two output cells)

ε starts high (lots of randomness early) and decays throughout training (less randomness later).

**Step 7** — Execute the action in the environment. Receive reward r and new observation s'.

**Step 8** — Store the transition (s, a, r, s') in the replay buffer.

**Step 9** — Put the grid back into the grid pool with its current state. The grid keeps its developmental history — it is not reset.

**Step 10** — If the environment episode ended (pole fell or cart hit wall), reset the environment to a new initial state. Otherwise s' becomes the new s.

**Step 11** — Repeat steps 2–10 for K=2 environment steps total.

**Step 12** — After K steps, commit the final cart-pole state back into the environment state pool.

At the end of exploration, the replay buffer has 2 more transitions than before, and the grid pool grids have evolved 50–60 more steps each.

---

### Phase 2 — Training

The goal here is to **use the transitions in the replay buffer to make the network's Q-value estimates more self-consistent.**

Here is what happens step by step:

**Step 1** — Sample a batch of R transitions (s, a, r, s') from the replay buffer randomly. These transitions may have been collected at any point in training — early or recent.

**Step 2** — For each transition in the batch, sample two grids from the grid pool — one to pair with s, one to pair with s'. These grids are already developed.

**Step 3** — Compute the **target** y for each transition:

- Take the grid paired with s', inject s' into its input cells, run 50–60 CA steps, read the output cells.
- The two output values are Q(s', left) and Q(s', right).
- Compute y = r + γ · max(Q(s', left), Q(s', right))
- If the episode ended at this transition, y = r only — no future term.

**Step 4** — Compute the **prediction** for each transition:

- Take the grid paired with s, inject s into its input cells, run 50–60 CA steps, read the output cells.
- The output cell corresponding to action a gives Q(s, a).

**Step 5** — Compute the loss:

- Task loss = (y - Q(s, a))² for each transition, averaged over the batch.
- Overflow penalty = penalize any cell whose channel values fall outside [-5, 5]. This keeps the grid states numerically stable.
- Total loss = task loss + λ × overflow penalty.

**Step 6** — Backpropagate through all 50–60 CA steps to compute gradients with respect to the network weights. This is called backpropagation through time — the gradient flows backwards through every CA step that was run.

**Step 7** — Update the network weights using the Adam optimizer.

**Step 8** — Put all grids back into the grid pool with their updated states.

At the end of training, the network weights have shifted slightly to make Q-values more self-consistent, and the grids have evolved further.

---

### Then repeat

Go back to exploration. Now exploration uses a slightly better network, so the actions taken are slightly better, so the new transitions added to the buffer are slightly higher quality. Training then uses a mix of old and new transitions from the buffer.

This cycle repeats for ~15,000 iterations. Over time:

- ε decays → exploration becomes less random
- The buffer fills with increasingly high-quality transitions
- The network converges toward correct Q-values
- The grids in the pool develop stable spatial structures that compute meaningful outputs

<aside>

in the code, 1 replay is one iteration of explore and train

So the accounting per replay is:

- **2 env steps** (from K=2 in explore)
- **8 gradient steps** (from 128 sampled transitions÷ 16(batch size ) in train)
</aside>

- 

<aside>

Yes, you're correct. K=2 is exclusively in the exploration phase. Training doesn't touch the environment at all.

The structure of one outer iteration is:

```
one replay
├── EXPLORE  →  K=2 environment steps  →  2 new transitions stored in buffer
└── TRAIN    →  sample 128 from buffer  →  split into 8 batches of 16  →  8 gradient steps
               (no environment interaction here at all)
```

So the accounting per replay is:

- **2 env steps** (from K=2 in explore)
- **8 gradient steps** (from 128÷16 in train)

And the paper's targets:

- 3,000 env steps ÷ 2 per replay = **1,500 replays needed**
- 1,500 replays × 8 gradient steps = **12,000 gradient steps**

That's close to the paper's "~15k" (the gap is because the paper's Colab notebook may have used slightly different batch ratios than what ended up in the library). The key point is you need **~1,500 replays**, not 700.

Your `benchmark_paper_params` run with 3,000 replays was actually overshooting — 3,000 × 2 = 6,000 env steps, which is double the paper. ~1,500 to ~2,000 is the right range to target, with 1,875 being the exact match to 15k gradient steps.

</aside>

---

## What the trained system looks like at the end

After training, you have one thing: **a trained network** (1,854 parameters). The grid pool and replay buffer are discarded.

At inference time you:

1. Initialize a fresh random grid
2. Inject the current observation into input cells
3. Run 50–60 CA steps — the developmental phase, grid self-organizes
4. Read output cells → pick action
5. Step the environment, inject new observation into the same grid
6. Run 50–60 more CA steps — now the computing phase, grid is already developed
7. Read output cells → pick action
8. Repeat indefinitely — same grid, never reset

The grid runs continuously for thousands of environment steps, maintaining its spatial structure while subtly fluctuating near input cells in response to changing observations.

---