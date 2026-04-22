# ITI42622 Project Context (Gymnasium CartPole + CLA)



## 1) Project Goal

Build a simple reinforcement learning project on Gymnasium `CartPole` where control is performed by a CLA-based agent, while keeping the CLA framework in a separate repository.

- CLA source repo (external dependency): `Distributed-Tsetlin-Machines`
- Course project repo (this repo): `ITI42622-Project`
- Keep them separate. Do not copy CLA internals into this repository.

## 2) Dependency Strategy (Pinned Commit)

Use the CLA repo as a git dependency pinned to a specific commit hash for reproducibility.

Current known commit hash:

- `375e077084a3400b5d92b765fa0d8d6a23d45d1c`
- Upstream URL: `https://github.com/amrandil/Distributed-Tsetlin-Machines.git`

Recommended requirements entry:

```txt
git+https://github.com/amrandil/Distributed-Tsetlin-Machines.git@375e077084a3400b5d92b765fa0d8d6a23d45d1c
gymnasium[classic-control]
numpy
matplotlib
```

Important:

- Pin to a clean committed version you want to submit with.
- If CLA changes are needed, change them in the CLA repo first, then update the pinned hash here.

## 3) How to Work Day-to-Day

1. In this repo, create and activate a virtual environment.
2. Install dependencies from `requirements.txt`.
3. Import and use `cakit` as a library (`from cakit...`).
4. Keep project-specific logic (CartPole wrappers, feature engineering, training loops, evaluation) in this repo.
5. Only modify CLA core code in CLA repo.
6. When CLA changes are merged/committed, repin hash in this repo and reinstall.

## 4) CLA APIs Available for Extension

From `cakit`:

- Automata:
  - `Automaton` (base)
  - `LearningAutomaton` (base)
  - `TsetlinAutomaton`
  - `WolframAutomaton`
- Grid:
  - `Grid1D`
- Systems:
  - `StateSystem`
  - `RuleSystem`
- Feedback:
  - `FeedbackFunction` (base)
  - `NeighbourhoodAgreementFeedback`
  - `MinorityDisagreementFeedback`
  - `GlobalTargetFeedback`

Key extension contracts:

- Custom learning automaton should implement:
  - `get_output(input=None) -> int`
  - `reward() -> None`
  - `penalize() -> None`
  - `get_state()`
  - `reset() -> None`
- Custom feedback function should implement:
  - `__call__(position, grid_before, grid_after) -> bool` where `True=reward`, `False=penalty`

## 5) What Is Allowed in This Repo

Allowed:

- Instantiate `cakit` classes.
- Build custom wrappers/adapters around `cakit`.
- Build subclasses in this repo using public `cakit` base classes.
- Add new feedback logic and training policies in this repo.

Not allowed (for clean architecture):

- Editing installed package files inside site-packages.
- Copy-pasting CLA core code from external repo into this repo.

## 6) Reproducibility Rules

- Set random seeds for Python, NumPy, and Gym environment.
- Save config used for each run.
- Log the exact CLA dependency commit hash in results metadata.
- Keep a deterministic evaluation script separate from training.



