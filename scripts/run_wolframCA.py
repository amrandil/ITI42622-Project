"""Run a minimal 1D Rule 30 cellular automaton demo using cakit.

Purpose:
- quick sanity check that the Distributed-Tsetlin-Machines dependency works
- no CartPole logic involved
"""

from __future__ import annotations

import argparse
import numpy as np

from cakit.automata import WolframAutomaton
from cakit.grid import Grid1D
from cakit.system import StateSystem


def to_ascii(row: np.ndarray) -> str:
    """Render a binary row as text."""
    return "".join("#" if int(v) == 1 else " " for v in row.tolist())


def main() -> int:
    parser = argparse.ArgumentParser(description="Rule 110 sanity check demo")
    parser.add_argument("--size", type=int, default=61, help="Grid width")
    parser.add_argument("--steps", type=int, default=110,
                        help="Number of CA steps")
    parser.add_argument(
        "--boundary",
        type=str,
        default="periodic",
        choices=["fixed", "periodic"],
        help="Boundary type for Grid1D",
    )
    args = parser.parse_args()

    # Single central 1, all others 0 (classic Rule 110 initial condition).
    initial = np.zeros(args.size, dtype=int)
    initial[args.size // 2] = 1

    grid = Grid1D(
        size=args.size,
        radius=1,
        boundary=args.boundary,
        initial_states=initial,
        k_states=2,
        boundary_value=0,
    )

    system = StateSystem(
        grid=grid,
        automaton_type=WolframAutomaton,
        automaton_params={"rule": 110},
    )

    print("Rule 110 demo")
    print(f"size={args.size}, steps={args.steps}, boundary={args.boundary}")
    print()
    print(to_ascii(grid.get_all_states()))
    for _ in range(args.steps):
        system.step()
        print(to_ascii(grid.get_all_states()))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
