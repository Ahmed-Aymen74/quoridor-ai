"""Computer players.

Every AI exposes ``choose_move(state) -> move``.  The state passed in is never
modified (searches work on a private copy).

    RandomAI   random legal move                       (baseline in experiments)
    GreedyAI   walk along the shortest path            -> "Easy"
    MediumAI   plain minimax, fixed depth 3            -> "Medium"
    HardAI     alpha-beta + iterative deepening,       -> "Hard"
               2 s per move, move ordering,
               transposition table, tiny opening book
    MCTSAI     Monte Carlo tree search (bonus, in mcts.py)
"""
from __future__ import annotations

import random
import time

from .game import MOVE, PASS
from .search import Searcher, Timeout, Weights, WIN


class RandomAI:
    name = "Random"

    def __init__(self, wall_prob=0.25, seed=None):
        self.wall_prob = wall_prob
        self.rng = random.Random(seed)

    def choose_move(self, state):
        p = state.turn
        pawn = [(MOVE, j) for j in state.pawn_moves(p)]
        if state.walls_left[p] > 0 and (not pawn or self.rng.random() < self.wall_prob):
            walls = state.legal_walls(p)
            if walls:
                return self.rng.choice(walls)
        return self.rng.choice(pawn) if pawn else (PASS,)


class GreedyAI:
    """Easy: always take the pawn move that gives the shortest remaining path."""
    name = "Easy"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose_move(self, state):
        p = state.turn
        moves = state.pawn_moves(p)
        if not moves:
            walls = state.legal_walls(p) if state.walls_left[p] > 0 else []
            return self.rng.choice(walls) if walls else (PASS,)
        best, best_d = [], 10 ** 9
        for j in moves:
            d = state.dist_from(p, start=j)
            if d < 0:
                continue
            if d < best_d:
                best, best_d = [j], d
            elif d == best_d:
                best.append(j)
        return (MOVE, self.rng.choice(best or moves))


class MediumAI:
    """Plain minimax with a fixed depth (default 3) and the shared evaluation."""
    name = "Medium"

    def __init__(self, depth=3, weights=None, seed=None):
        self.depth = max(3, depth)
        self.weights = weights or Weights()
        self.rng = random.Random(seed)
        self.last_nodes = 0
        self.dcache, self.pcache = {}, {}

    def choose_move(self, state):
        work = state.copy()
        work._dcache, work._pcache = self.dcache, self.pcache
        s = Searcher(state.turn, self.weights, alpha_beta=False, ordering=False, tt=None, rng=self.rng)
        _, mv = s.root_search(work, self.depth)
        self.last_nodes = s.nodes
        return mv


class HardAI:
    """Alpha-beta + iterative deepening under a hard per-move time limit."""
    name = "Hard"

    def __init__(self, time_limit=2.0, weights=None, alpha_beta=True, ordering=True,
                 use_tt=True, use_book=True, max_depth=40, margin=0.1, seed=None):
        self.time_limit = time_limit
        self.margin = margin            # safety margin so we always answer in time
        self.weights = weights or Weights()
        self.alpha_beta, self.ordering = alpha_beta, ordering
        self.use_tt, self.use_book = use_tt, use_book
        self.max_depth = max_depth
        self.rng = random.Random(seed)
        self.tt = {} if use_tt else None
        self._tt_key = None
        self.dcache, self.pcache = {}, {}
        # statistics of the last call (used by the experiments)
        self.last_depth = 0
        self.last_nodes = 0
        self.last_time = 0.0
        self.depth_log = []

    # tiny opening book: advance two squares before any wall exists
    def _book(self, state):
        if state.np != 2 or state.hw or state.vw:
            return None
        p = state.turn
        start_dist = state.n - 1
        d = state.all_dists()[p]
        if d >= start_dist - 1:
            path = state.shortest_path(p)
            if path and len(path) > 1 and path[1] in state.pawn_moves(p):
                return (MOVE, path[1])
        return None

    def choose_move(self, state):
        t0 = time.perf_counter()
        self.last_depth, self.last_nodes = 0, 0
        if self.use_book:
            mv = self._book(state)
            if mv is not None:
                self.last_time = time.perf_counter() - t0
                return mv
        root = state.turn
        key = (root, state.n, state.np, state.init_walls)
        if self.tt is not None and key != self._tt_key:   # TT values depend on the root player
            self.tt.clear()
            self._tt_key = key
        work = state.copy()
        work._dcache, work._pcache = self.dcache, self.pcache
        s = Searcher(root, self.weights, self.alpha_beta, self.ordering, self.tt, self.rng)
        deadline = t0 + self.time_limit - self.margin
        best = None
        for depth in range(1, self.max_depth + 1):
            s.deadline = None if depth == 1 else deadline   # depth 1 always completes
            try:
                val, mv = s.root_search(work, depth)
            except Timeout:
                break
            best, s.prev_best = mv, mv
            self.last_depth = depth
            if val >= WIN - 1000 or time.perf_counter() >= deadline:
                break
        self.last_nodes = s.nodes
        self.last_time = time.perf_counter() - t0
        self.depth_log.append(self.last_depth)
        return best


def make_ai(level, seed=None, **kw):
    """Factory used by the GUI and the experiments."""
    level = level.lower()
    if level == "random":
        return RandomAI(seed=seed, **kw)
    if level in ("easy", "greedy"):
        return GreedyAI(seed=seed)
    if level == "medium":
        return MediumAI(seed=seed, **kw)
    if level == "hard":
        return HardAI(seed=seed, **kw)
    if level == "mcts":
        from .mcts import MCTSAI
        return MCTSAI(seed=seed, **kw)
    raise ValueError(f"unknown AI level {level!r}")
