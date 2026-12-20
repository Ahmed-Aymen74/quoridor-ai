"""Evaluation function and the minimax / alpha-beta search engine.

One engine (``Searcher``) implements every classical-search variant that the
project compares:

    plain minimax                alpha_beta=False, ordering=False
    alpha-beta                   alpha_beta=True,  ordering=False
    alpha-beta + move ordering   alpha_beta=True,  ordering=True
    ... + transposition table    tt={}  (dict shared between iterations)

The search is always from the point of view of ``root`` (the player the AI
plays for).  Nodes where it is ``root``'s turn maximise; every other player
minimises ("paranoid" assumption), which for 2 players is ordinary minimax.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

from .game import MOVE, HWALL, VWALL, PASS

WIN = 100000
INF = float("inf")
EXACT, LOWER, UPPER = 0, 1, 2


class Timeout(Exception):
    pass


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
@dataclass
class Weights:
    """Weights of the hand-designed evaluation function (see README / report).

    path      value of one square of shortest-path advantage
    walls     value of one extra wall in hand
    mobility  value of one extra legal pawn move
    """
    path: float = 10.0
    walls: float = 2.0
    mobility: float = 0.5

    def as_dict(self):
        return asdict(self)


def path_advantage(dists, root, np_):
    """(opponents' distance) - (my distance); for 3 opponents a blend of mean and min."""
    me = dists[root]
    if np_ == 2:
        return dists[1 - root] - me
    od = [dists[q] for q in range(np_) if q != root]
    return (sum(od) / len(od) + min(od)) / 2 - me


def evaluate(state, root, w):
    """Heuristic value of ``state`` for player ``root`` (positive = good for root)."""
    d = state.all_dists()
    if d is None:  # cannot happen for legal positions
        return -WIN
    np_ = state.np
    wl = state.walls_left
    if np_ == 2:
        o = 1 - root
        score = w.path * (d[o] - d[root]) + w.walls * (wl[root] - wl[o])
        if w.mobility:
            score += w.mobility * (len(state.pawn_moves(root)) - len(state.pawn_moves(o)))
        return score
    others = [q for q in range(np_) if q != root]
    score = w.path * path_advantage(d, root, np_)
    score += w.walls * (wl[root] - sum(wl[q] for q in others) / len(others))
    if w.mobility:
        score += w.mobility * (len(state.pawn_moves(root))
                               - sum(len(state.pawn_moves(q)) for q in others) / len(others))
    return score


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------
class Searcher:
    def __init__(self, root, weights=None, alpha_beta=True, ordering=True, tt=None, rng=None):
        self.root = root
        self.w = weights or Weights()
        self.ab = alpha_beta
        self.ordering = ordering
        self.tt = tt
        self.rng = rng
        self.deadline = None
        self.nodes = 0
        self.prev_best = None

    # ------------------------------------------------------ move generation
    def wall_candidates(self, state, p):
        """Walls that touch the shortest path of the opponent(s): the only walls
        that can possibly lengthen it.  This keeps the branching factor ~20
        instead of ~130."""
        n = state.n
        opps = [q for q in range(state.np) if q != p]
        if len(opps) > 1:
            d = state.all_dists()
            opps.sort(key=lambda q: d[q])
            opps = opps[:2]
        seen, res = set(), []
        for q in opps:
            path = state.shortest_path(q)
            if not path:
                continue
            for a, b in zip(path, path[1:]):
                ra, ca = divmod(a, n)
                rb, cb = divmod(b, n)
                if ca == cb:  # vertical step -> horizontal walls
                    r = min(ra, rb)
                    cands = ((HWALL, r, ca), (HWALL, r, ca - 1))
                else:         # horizontal step -> vertical walls
                    c = min(ca, cb)
                    cands = ((VWALL, ra, c), (VWALL, ra - 1, c))
                for w in cands:
                    if 0 <= w[1] < n - 1 and 0 <= w[2] < n - 1 and w not in seen:
                        seen.add(w)
                        res.append(w)
        return res

    def gen_moves(self, state, shuffle=False):
        """Legal moves, best-first for the player to move when ``ordering`` is on."""
        p = state.turn
        out = [(MOVE, j) for j in state.pawn_moves(p)]
        if state.walls_left[p] > 0:
            for t, r, c in self.wall_candidates(state, p):
                if state.wall_legal(t, r, c):
                    out.append((t, r, c))
        if not out:
            return [(PASS,)]
        if shuffle and self.rng is not None:
            self.rng.shuffle(out)
        if self.ordering and len(out) > 1:
            root, np_ = self.root, state.np
            keyed = []
            for mv in out:
                state.push(mv)
                d = state.all_dists()           # cached: wall_legal already computed it
                keyed.append((path_advantage(d, root, np_), mv))
                state.pop()
            # root's moves: highest advantage first; opponents': lowest first
            keyed.sort(key=lambda kv: kv[0], reverse=(p == root))
            out = [mv for _, mv in keyed]
        return out

    # ---------------------------------------------------------------- search
    def search(self, state, depth, alpha, beta, ply):
        self.nodes += 1
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise Timeout()
        if state.winner is not None:
            return WIN - ply if state.winner == self.root else -WIN + ply
        if depth == 0:
            return evaluate(state, self.root, self.w)

        alpha0, beta0 = alpha, beta
        tt_move = None
        tt = self.tt
        if tt is not None:
            e = tt.get(state.h)
            if e is not None:
                tt_move = e[3]
                if e[0] >= depth:
                    flag, val = e[1], e[2]
                    if flag == EXACT:
                        return val
                    if flag == LOWER:
                        alpha = max(alpha, val)
                    else:
                        beta = min(beta, val)
                    if alpha >= beta:
                        return val

        moves = self.gen_moves(state)
        if tt_move is not None and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)

        ab = self.ab
        best_move = None
        if state.turn == self.root:
            best = -INF
            for mv in moves:
                state.push(mv)
                v = self.search(state, depth - 1, alpha, beta, ply + 1)
                state.pop()
                if v > best:
                    best, best_move = v, mv
                if ab:
                    if best > alpha:
                        alpha = best
                    if alpha >= beta:
                        break
        else:
            best = INF
            for mv in moves:
                state.push(mv)
                v = self.search(state, depth - 1, alpha, beta, ply + 1)
                state.pop()
                if v < best:
                    best, best_move = v, mv
                if ab:
                    if best < beta:
                        beta = best
                    if alpha >= beta:
                        break
        if tt is not None:
            flag = UPPER if best <= alpha0 else (LOWER if best >= beta0 else EXACT)
            if len(tt) > 400000:
                tt.clear()
            tt[state.h] = (depth, flag, best, best_move)
        return best

    def root_search(self, state, depth):
        """Search the root position to ``depth`` plies; returns (value, best_move)."""
        moves = self.gen_moves(state, shuffle=True)
        pb = self.prev_best
        if pb is not None and pb in moves:
            moves.remove(pb)
            moves.insert(0, pb)
        best, best_move = -INF, None
        alpha, beta = -INF, INF
        for mv in moves:
            state.push(mv)
            v = self.search(state, depth - 1, alpha, beta, 1)
            state.pop()
            if v > best:
                best, best_move = v, mv
            if self.ab and best > alpha:
                alpha = best
        return best, best_move
