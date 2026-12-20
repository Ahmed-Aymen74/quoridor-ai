"""Quoridor rules engine: board, pawns, walls, path rule, undo/redo, save/load.

This module knows nothing about the GUI or the AI.  It is written so that the AI
can use it as a fast "make / unmake" search state (push / pop) while the GUI uses
the safe wrappers (apply / undo / redo).

Coordinates
-----------
* A cell is stored as an integer ``cell = row * n + col`` (row 0 is the top).
* Walls are two squares long and sit on the *edges* between squares:
    - HWALL (r, c): horizontal wall on the edge between row r and row r+1,
      covering columns c and c+1.
    - VWALL (r, c): vertical wall on the edge between column c and column c+1,
      covering rows r and r+1.
  Both r and c are in ``0 .. n-2``.

Moves are plain tuples (hashable, easy to save):
    (MOVE, cell)   (HWALL, r, c)   (VWALL, r, c)   (PASS,)
"""
from __future__ import annotations

import json
import random

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DR = (-1, 1, 0, 0)
DC = (0, 0, -1, 1)
MOVE, HWALL, VWALL, PASS = 0, 1, 2, 3
PERP = {UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT), LEFT: (UP, DOWN), RIGHT: (UP, DOWN)}

# ----------------------------------------------------------------------------
# Static, shared tables (board geometry and Zobrist keys)
# ----------------------------------------------------------------------------
_GEOM = {}
_ZOB = {}


def geometry(n):
    """For every cell: tuple of (direction_bit, neighbour_cell, direction)."""
    if n not in _GEOM:
        table = []
        for r in range(n):
            for c in range(n):
                lst = []
                for d in range(4):
                    rr, cc = r + DR[d], c + DC[d]
                    if 0 <= rr < n and 0 <= cc < n:
                        lst.append((1 << d, rr * n + cc, d))
                table.append(tuple(lst))
        _GEOM[n] = tuple(table)
    return _GEOM[n]


def zobrist(n, nplayers, maxwalls):
    key = (n, nplayers, maxwalls)
    if key not in _ZOB:
        rng = random.Random(0xC0FFEE)
        g = lambda: rng.getrandbits(64)  # noqa: E731
        _ZOB[key] = {
            "pos": [[g() for _ in range(n * n)] for _ in range(nplayers)],
            "h": [[g() for _ in range(n)] for _ in range(n)],
            "v": [[g() for _ in range(n)] for _ in range(n)],
            "wl": [[g() for _ in range(maxwalls + 2)] for _ in range(nplayers)],
            "turn": [g() for _ in range(nplayers)],
        }
    return _ZOB[key]


def start_layout(n, nplayers):
    """(row, col, goal_axis, goal_value) for each player.  Player 0 is at the bottom."""
    m = n // 2
    if nplayers == 2:
        return [(n - 1, m, 0, 0), (0, m, 0, n - 1)]
    # 4 players, clockwise turn order: bottom, left, top, right
    return [(n - 1, m, 0, 0), (m, 0, 1, n - 1), (0, m, 0, n - 1), (m, n - 1, 1, 0)]


def default_walls(n, nplayers):
    return 10 if nplayers == 2 else 5


class Quoridor:
    """A Quoridor position (2 or 4 players, any board size >= 3)."""

    def __init__(self, n=9, nplayers=2, walls=None):
        if nplayers not in (2, 4):
            raise ValueError("Only 2- and 4-player games are supported")
        if n < 3 or n > 15:
            raise ValueError("Board size must be between 3 and 15")
        if walls is None:
            walls = default_walls(n, nplayers)
        if walls < 0 or walls > 40:
            raise ValueError("Walls per player must be between 0 and 40")
        self.n = n
        self.np = nplayers
        self.init_walls = walls
        self.nbr = geometry(n)
        layout = start_layout(n, nplayers)
        self.pos = [r * n + c for r, c, _, _ in layout]
        self.goal = []
        for _, _, axis, val in layout:
            self.goal.append([(i // n if axis == 0 else i % n) == val for i in range(n * n)])
        self.walls_left = [walls] * nplayers
        self.blocked = [0] * (n * n)  # bit d set => leaving this cell in direction d is blocked
        self.hw = set()
        self.vw = set()
        self.turn = 0
        self.winner = None
        self.history = []     # undo records
        self.redo_stack = []
        self.z = zobrist(n, nplayers, max(walls, 1))
        self.dh = 0           # hash of pawns + walls (what path lengths depend on)
        for p in range(nplayers):
            self.dh ^= self.z["pos"][p][self.pos[p]]
        self.h = self.dh
        for p in range(nplayers):
            self.h ^= self.z["wl"][p][walls]
        self.h ^= self.z["turn"][0]
        self._dcache = {}
        self._pcache = {}

    # ------------------------------------------------------------------ copy
    def copy(self):
        g = Quoridor.__new__(Quoridor)
        g.n, g.np, g.init_walls, g.nbr = self.n, self.np, self.init_walls, self.nbr
        g.pos = list(self.pos)
        g.goal = self.goal
        g.walls_left = list(self.walls_left)
        g.blocked = list(self.blocked)
        g.hw, g.vw = set(self.hw), set(self.vw)
        g.turn, g.winner = self.turn, self.winner
        g.history, g.redo_stack = [], []
        g.z, g.dh, g.h = self.z, self.dh, self.h
        g._dcache, g._pcache = {}, {}
        return g

    # ------------------------------------------------------------ primitives
    def _set_wall(self, t, r, c, on):
        n, b = self.n, self.blocked
        a = r * n + c
        if t == HWALL:
            cells = ((a, 1 << DOWN), (a + 1, 1 << DOWN), (a + n, 1 << UP), (a + n + 1, 1 << UP))
            s, zk = self.hw, self.z["h"][r][c]
        else:
            cells = ((a, 1 << RIGHT), (a + n, 1 << RIGHT), (a + 1, 1 << LEFT), (a + n + 1, 1 << LEFT))
            s, zk = self.vw, self.z["v"][r][c]
        if on:
            for cell, bit in cells:
                b[cell] |= bit
            s.add((r, c))
        else:
            for cell, bit in cells:
                b[cell] &= ~bit
            s.discard((r, c))
        self.dh ^= zk
        self.h ^= zk

    def push(self, mv):
        """Play a move WITHOUT validation (fast; used by the search)."""
        p, t, z = self.turn, mv[0], self.z
        self.history.append((mv, self.pos[p], self.winner))
        if t == MOVE:
            old, new = self.pos[p], mv[1]
            x = z["pos"][p][old] ^ z["pos"][p][new]
            self.dh ^= x
            self.h ^= x
            self.pos[p] = new
            if self.goal[p][new]:
                self.winner = p
        elif t == HWALL or t == VWALL:
            self._set_wall(t, mv[1], mv[2], True)
            k = self.walls_left[p]
            self.walls_left[p] = k - 1
            self.h ^= z["wl"][p][k] ^ z["wl"][p][k - 1]
        nxt = (p + 1) % self.np
        self.h ^= z["turn"][p] ^ z["turn"][nxt]
        self.turn = nxt

    def pop(self):
        """Undo the last pushed move (fast)."""
        mv, oldpos, oldwin = self.history.pop()
        z = self.z
        p = (self.turn - 1) % self.np
        self.h ^= z["turn"][self.turn] ^ z["turn"][p]
        self.turn = p
        t = mv[0]
        if t == MOVE:
            x = z["pos"][p][self.pos[p]] ^ z["pos"][p][oldpos]
            self.dh ^= x
            self.h ^= x
            self.pos[p] = oldpos
        elif t == HWALL or t == VWALL:
            self._set_wall(t, mv[1], mv[2], False)
            k = self.walls_left[p]
            self.walls_left[p] = k + 1
            self.h ^= z["wl"][p][k] ^ z["wl"][p][k + 1]
        self.winner = oldwin
        return mv

    # ------------------------------------------------------------- pathfinding
    def dist_from(self, p, start=None):
        """BFS length of the shortest path to player p's goal line, -1 if none.

        Pawns are ignored (standard for the Quoridor path rule).
        """
        if start is None:
            start = self.pos[p]
        goal = self.goal[p]
        if goal[start]:
            return 0
        nbr, blk = self.nbr, self.blocked
        seen = [False] * (self.n * self.n)
        seen[start] = True
        frontier, d = [start], 0
        while frontier:
            d += 1
            nxt = []
            for cur in frontier:
                b = blk[cur]
                for bit, j, _ in nbr[cur]:
                    if b & bit or seen[j]:
                        continue
                    if goal[j]:
                        return d
                    seen[j] = True
                    nxt.append(j)
            frontier = nxt
        return -1

    def all_dists(self):
        """Tuple of shortest-path lengths for every player, or None if someone is blocked."""
        c = self._dcache
        v = c.get(self.dh)
        if v is None:
            ds = []
            for p in range(self.np):
                d = self.dist_from(p)
                if d < 0:
                    ds = False
                    break
                ds.append(d)
            v = tuple(ds) if ds is not False else False
            if len(c) > 300000:
                c.clear()
            c[self.dh] = v
        return v or None

    def shortest_path(self, p):
        """List of cells (start .. goal) of one shortest path for player p, or None."""
        key = (self.dh, p)
        cache = self._pcache
        if key in cache:
            return cache[key]
        start = self.pos[p]
        goal = self.goal[p]
        res = None
        if goal[start]:
            res = [start]
        else:
            nbr, blk = self.nbr, self.blocked
            parent = {start: -1}
            frontier = [start]
            while frontier and res is None:
                nxt = []
                for cur in frontier:
                    b = blk[cur]
                    for bit, j, _ in nbr[cur]:
                        if b & bit or j in parent:
                            continue
                        parent[j] = cur
                        if goal[j]:
                            res = [j]
                            while parent[res[-1]] != -1:
                                res.append(parent[res[-1]])
                            res.reverse()
                            break
                        nxt.append(j)
                    if res is not None:
                        break
                frontier = nxt
        if len(cache) > 200000:
            cache.clear()
        cache[key] = res
        return res

    # ------------------------------------------------------------ move rules
    def pawn_moves(self, p=None):
        """Legal pawn destinations for player p (steps, straight jumps, diagonal jumps)."""
        if p is None:
            p = self.turn
        pos, blk, nbr = self.pos, self.blocked, self.nbr
        cur = pos[p]
        occ = {pos[q] for q in range(self.np) if q != p}
        res = []
        for bit, j, d in nbr[cur]:
            if blk[cur] & bit:
                continue
            if j not in occ:
                res.append(j)
                continue
            # adjacent opponent: try the straight jump first
            jumped = False
            for bit2, k, d2 in nbr[j]:
                if d2 == d:
                    if not (blk[j] & bit2) and k not in occ:
                        res.append(k)
                        jumped = True
                    break
            if not jumped:  # wall / edge / pawn behind: diagonal moves
                for bit2, k, d2 in nbr[j]:
                    if d2 in PERP[d] and not (blk[j] & bit2) and k not in occ:
                        res.append(k)
        return res

    def wall_fits(self, t, r, c):
        """Geometric legality only: inside the board, no overlap, no crossing."""
        n = self.n
        if not (0 <= r < n - 1 and 0 <= c < n - 1):
            return False
        if t == HWALL:
            hw = self.hw
            return (r, c) not in hw and (r, c - 1) not in hw and (r, c + 1) not in hw and (r, c) not in self.vw
        vw = self.vw
        return (r, c) not in vw and (r - 1, c) not in vw and (r + 1, c) not in vw and (r, c) not in self.hw

    def wall_legal(self, t, r, c, p=None):
        """Full wall legality: walls left, geometry, and the path rule (BFS)."""
        if p is None:
            p = self.turn
        if self.walls_left[p] <= 0 or not self.wall_fits(t, r, c):
            return False
        self._set_wall(t, r, c, True)
        ok = self.all_dists() is not None
        self._set_wall(t, r, c, False)
        return ok

    def wall_reason(self, t, r, c, p=None):
        """None if the wall is legal, otherwise a human-readable reason."""
        if p is None:
            p = self.turn
        if self.winner is not None:
            return "The game is over."
        if self.walls_left[p] <= 0:
            return "You have no walls left."
        n = self.n
        if not (0 <= r < n - 1 and 0 <= c < n - 1):
            return "Walls must stay inside the board."
        if not self.wall_fits(t, r, c):
            if (t == HWALL and (r, c) in self.vw) or (t == VWALL and (r, c) in self.hw):
                return "A wall cannot cross another wall."
            return "A wall cannot overlap another wall."
        if not self.wall_legal(t, r, c, p):
            return "That wall would completely block a player's path to the goal."
        return None

    def legal_walls(self, p=None):
        out = []
        for t in (HWALL, VWALL):
            for r in range(self.n - 1):
                for c in range(self.n - 1):
                    if self.wall_legal(t, r, c, p):
                        out.append((t, r, c))
        return out

    def legal_moves(self, p=None):
        if p is None:
            p = self.turn
        mv = [(MOVE, j) for j in self.pawn_moves(p)]
        if self.walls_left[p] > 0:
            mv += self.legal_walls(p)
        return mv or [(PASS,)]

    def is_legal(self, mv):
        if self.winner is not None:
            return False
        t = mv[0]
        if t == MOVE:
            return mv[1] in self.pawn_moves()
        if t in (HWALL, VWALL):
            return self.wall_legal(t, mv[1], mv[2])
        if t == PASS:
            return self.legal_moves() == [(PASS,)]
        return False

    # -------------------------------------------------- safe API for the GUI
    def apply(self, mv):
        mv = tuple(mv)
        if not self.is_legal(mv):
            raise ValueError(f"Illegal move {mv}")
        self.push(mv)
        self.redo_stack.clear()

    def undo(self):
        if not self.history:
            return None
        mv = self.pop()
        self.redo_stack.append(mv)
        return mv

    def redo(self):
        if not self.redo_stack:
            return None
        mv = self.redo_stack.pop()
        self.push(mv)
        return mv

    @property
    def moves(self):
        return [rec[0] for rec in self.history]

    # ----------------------------------------------------------- save / load
    def to_dict(self, extra=None):
        d = {"version": 1, "size": self.n, "players": self.np, "walls": self.init_walls,
             "moves": [list(m) for m in self.moves]}
        if extra:
            d["config"] = extra
        return d

    @staticmethod
    def from_dict(d):
        try:
            g = Quoridor(int(d["size"]), int(d["players"]), int(d["walls"]))
            for m in d["moves"]:
                g.apply(tuple(int(x) for x in m))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"Corrupt save file: {e}") from e
        return g

    def save(self, path, extra=None):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(extra), f, indent=1)

    @staticmethod
    def load(path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return Quoridor.from_dict(d), d.get("config")

    # ------------------------------------------------------------- debugging
    def ascii(self):
        n = self.n
        sym = {cell: str(p + 1) for p, cell in enumerate(self.pos)}
        lines = []
        for r in range(n):
            row = ""
            for c in range(n):
                i = r * n + c
                row += " " + sym.get(i, ".") + " "
                if c < n - 1:
                    row += "|" if self.blocked[i] & (1 << RIGHT) else " "
            lines.append(row)
            if r < n - 1:
                row = ""
                for c in range(n):
                    i = r * n + c
                    row += "---" if self.blocked[i] & (1 << DOWN) else "   "
                    if c < n - 1:
                        row += " "
                lines.append(row)
        return "\n".join(lines)
