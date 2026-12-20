"""Section 3.4 of the project sheet: find a position where changing ONE weight changes the AI's move.

    python tools/weight_demo.py            # compares walls weight 2.0 (default) vs 0.0 and 8.0
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quoridor.game import Quoridor, MOVE, HWALL, VWALL  # noqa: E402
from quoridor.search import Searcher, Weights  # noqa: E402
from quoridor.experiments import sample_positions  # noqa: E402


def describe(g, mv):
    n = g.n
    if mv[0] == MOVE:
        return f"move pawn to row {mv[1] // n}, col {mv[1] % n}"
    kind = "horizontal" if mv[0] == HWALL else "vertical"
    return f"place {kind} wall at (r={mv[1]}, c={mv[2]})"


def decide(g, w, depth=3):
    s = Searcher(g.turn, w, alpha_beta=True, ordering=True, rng=None)   # rng=None -> deterministic
    return s.root_search(g.copy(), depth)


def main():
    base = Weights()
    variants = {"walls = 0.0": Weights(walls=0.0), "walls = 8.0": Weights(walls=8.0)}
    found = 0
    for g in sample_positions(80, seed=123, min_ply=8, max_ply=30):
        v0, m0 = decide(g, base)
        for name, w in variants.items():
            v1, m1 = decide(g, w)
            if m1 != m0:
                print(g.ascii())
                print(f"\nPlayer {g.turn + 1} to move; shortest paths {g.all_dists()}, walls left {g.walls_left}")
                print(f"  default weights {base.as_dict()} -> {describe(g, m0)}  (value {v0:.1f})")
                print(f"  {name:<12} others default       -> {describe(g, m1)}  (value {v1:.1f})\n")
                found += 1
                break
        if found >= 3:
            break
    if not found:
        print("no differing decision found; increase the sample")


if __name__ == "__main__":
    main()
