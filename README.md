# ITI42622 Project - Setup Baseline

This repository is configured to consume the CLA implementation from:

- <https://github.com/amrandil/Distributed-Tsetlin-Machines.git>

The dependency is pinned in `requirements.txt` for reproducibility.

## 1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
```

## 3) Verify CLA integration (`cakit`)

Run the smoke test:

```bash
python scripts/check_dtm_setup.py
```

Expected result:

- `OK: cakit import and basic automaton checks passed.`

## 4) Run a Rule 30 CA sanity check

This is a pure cellular automata smoke test (no CartPole) to confirm the kit executes CA logic correctly.

```bash
python scripts/run_rule30_demo.py --size 61 --steps 30 --boundary fixed
```

Expected behavior:

- You should see a triangular/fractal-like ASCII pattern (Rule 30 signature)
- Script should complete without errors

## 5) CartPole CLA MVP v1 (no exploration)

This is a first minimal controller:

- discretize 4D CartPole observations into bins
- keep one `TsetlinAutomaton` per discretized state
- choose action directly from the state automaton
- update with `reward()` on non-terminating step, `penalize()` on terminating step
- no epsilon/random exploration

Run:

```bash
python scripts/cartpole_cla_mvp_v1.py --train-episodes 200 --eval-episodes 30
```

Output:

- Console summary of train/eval reward
- Metrics JSON at `results/cartpole_cla_mvp_v1_metrics.json`

To show the CartPole visualization window during evaluation:

```bash
python scripts/cartpole_cla_mvp_v1.py --train-episodes 200 --eval-episodes 3 --render
```

## 6) Minimal continuous TA controller (simplest version)

This script is intentionally simple:

- no train/eval split
- continuous online learning only
- very simple sign-bit encoding of observations

Run:

```bash
python scripts/cartpole_ta_continuous_simple.py --episodes 100
```

With visualization:

```bash
python scripts/cartpole_ta_continuous_simple.py --episodes 20 --render
```

## Notes

- Keep CLA core changes in the external `Distributed-Tsetlin-Machines` repo.
- If CLA changes, commit them there first, then update the pinned hash here.
