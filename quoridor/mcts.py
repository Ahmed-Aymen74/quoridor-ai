"""Monte Carlo tree search (bonus: "AI innovation").

UCT selection, expansion in best-first order (same move generator / ordering as
alpha-beta), and *truncated* playouts: a short epsilon-greedy rollout followed by
the hand-made evaluation squashed to [0, 1].  Truncation matters in Python,
where full random playouts of Quoridor are far too slow.
"""
from __future__ import annotations

import math
import random
import time

from .game import MOVE, PASS
from .search import Searcher, Weights, evaluate


class _Node:
    __slots__ = ("move", "parent", "turn", "untried", "children", "n", "w")

    def __init__(self, move, parent, turn, untried):
        self.move, self.parent, self.turn = move, parent, turn
        self.untried, self.children = untried, []
        self.n, self.w = 0, 0.0


class MCTSAI:
    name = "MCTS"

    def __init__(self, time_limit=2.0, weights=None, c=0.9, rollout_plies=6, scale=30.0,
                 margin=0.1, seed=None):
        self.time_limit, self.margin = time_limit, margin
        self.weights = weights or Weights()
        self.c, self.rollout_plies, self.scale = c, rollout_plies, scale
        self.rng = random.Random(seed)
        self.dcache, self.pcache = {}, {}
        self.last_iterations = 0

    # ---------------------------------------------------------------- helpers
    def _make(self, work, gen, move, parent):
        untried = [] if work.winner is not None else list(reversed(gen.gen_moves(work)))
        return _Node(move, parent, work.turn, untried)

    def _select(self, node, root):
        maxi = node.turn == root
        log_n = math.log(node.n)
        best, best_s = None, -1e9
        for ch in node.children:
            q = ch.w / ch.n
            if not maxi:
                q = 1.0 - q
            s = q + self.c * math.sqrt(log_n / ch.n)
            if s > best_s:
                best, best_s = ch, s
        return best

    def _rollout_move(self, work, gen):
        p = work.turn
        rng = self.rng
        if work.walls_left[p] > 0 and rng.random() < 0.25:
            cands = gen.wall_candidates(work, p)
            rng.shuffle(cands)
            for w in cands[:4]:
                if work.wall_legal(*w):
                    return w
        pm = work.pawn_moves(p)
        if not pm:
            return (PASS,)
        if rng.random() < 0.1:
            return (MOVE, rng.choice(pm))
        scored = [(work.dist_from(p, start=j), rng.random(), j) for j in pm]
        return (MOVE, min(scored)[2])

    def _value(self, work, gen, root):
        if work.winner is not None:
            return 1.0 if work.winner == root else 0.0
        pushed = 0
        for _ in range(self.rollout_plies):
            work.push(self._rollout_move(work, gen))
            pushed += 1
            if work.winner is not None:
                break
        if work.winner is not None:
            v = 1.0 if work.winner == root else 0.0
        else:
            x = evaluate(work, root, self.weights) / self.scale
            v = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))
        for _ in range(pushed):
            work.pop()
        return v

    # ------------------------------------------------------------------ main
    def choose_move(self, state):
        t0 = time.perf_counter()
        deadline = t0 + self.time_limit - self.margin
        root = state.turn
        work = state.copy()
        work._dcache, work._pcache = self.dcache, self.pcache
        gen = Searcher(root, self.weights, alpha_beta=True, ordering=True, rng=self.rng)
        top = self._make(work, gen, None, None)
        iters = 0
        while iters == 0 or time.perf_counter() < deadline:
            node, pushed = top, 0
            while not node.untried and node.children and work.winner is None:
                node = self._select(node, root)
                work.push(node.move)
                pushed += 1
            if node.untried and work.winner is None:
                mv = node.untried.pop()
                work.push(mv)
                pushed += 1
                child = self._make(work, gen, mv, node)
                node.children.append(child)
                node = child
            value = self._value(work, gen, root)
            while node is not None:
                node.n += 1
                node.w += value
                node = node.parent
            for _ in range(pushed):
                work.pop()
            iters += 1
            if not top.untried and not top.children:
                break
        self.last_iterations = iters
        if not top.children:
            return (PASS,)
        return max(top.children, key=lambda ch: ch.n).move
