# Phase 4: CartPole with a Neural Cellular Automaton Controller

In this phase, we explore solving the CartPole balancing problem using a Neural Cellular Automaton (NCA) as the controller. 

This phase is divided into two subphases:

## Phase 4.1 — Exploring the 2D NCA Design by Variengien et al.

We study and reproduce the NCA-based controller introduced by Variengien et al. in their 2021 paper. Their design uses a 2D grid of cells where each cell runs the same learned update rule, and the grid collectively learns to solve CartPole through a DQN training loop. This subphase serves as our reference point for understanding how a 2D NCA can act as a reinforcement learning agent.

## Phase 4.2 — Our Own Trial: 1D NCA Controller

Building on the architecture from Phase 4.1, we design our own variant that replaces the 2D grid with a 1D grid (a 1D cellular automaton). The same core idea applies — cells communicate with their neighbors and collectively output an action — but operating on a 1D lattice rather than a 2D one. This subphase investigates whether a simpler, lower-dimensional CA can still learn to solve CartPole, and what trade-offs arise compared to the 2D design.
