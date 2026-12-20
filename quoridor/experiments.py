"""Experiments for the report (section 3.5 of the project sheet).

    python -m quoridor.experiments winrates  --games 50 --workers 4
    python -m quoridor.experiments strength  --games 50 --workers 4
    python -m quoridor.experiments pruning   --positions 20 --depth 3
    python -m quoridor.experiments depth     --positions 30
    python -m quoridor.experiments innovation --games 20 --workers 4    (bonus: MCTS / no-TT)
    python -m quoridor.experiments all       --games 50 --workers 4

Results are printed as Markdown tables and written to ``results/`` (CSV + PNG).
Games alternate sides; each pair of games shares the same random 4-ply opening
so that results are not 50 copies of one deterministic game.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import random
import statistics
import time

from .ai import make_ai
from .game import Quoridor, MOVE
from .search import Searcher, Weights

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def spec(level, **kw):
    return {"level": level, "kw": kw}


def build(sp, seed):
    kw = {k: v for k, v in sp["kw"].items() if k != "label"}   # "label" is display-only
    return make_ai(sp["level"], seed=seed, **kw)


def label(sp):
    names = {"easy": "Easy", "random": "Random", "medium": "Medium", "hard": "Hard", "mcts": "MCTS"}
    extra = sp["kw"].get("label")
    return extra or names[sp["level"]]


def play_game(sp0, sp1, opening_seed, seed, max_plies=240, opening_plies=4):
    """Play one game; sp0 moves first (bottom player). Returns (winner or None, plies)."""
    g = Quoridor(9, 2)
    rng = random.Random(opening_seed)
    for _ in range(opening_plies):                       # shared random opening
        g.apply((MOVE, rng.choice(g.pawn_moves())))
    ais = [build(sp0, seed), build(sp1, seed + 1)]
    while g.winner is None and len(g.history) < max_plies:
        g.apply(ais[g.turn].choose_move(g.copy()))
    return g.winner, len(g.history)


def _job(args):
    spA, spB, k, base_seed = args
    pair = k // 2
    swap = k % 2 == 1
    opening_seed = base_seed * 100003 + pair
    seed = base_seed * 7919 + k
    if not swap:
        w, plies = play_game(spA, spB, opening_seed, seed)
        a_won = None if w is None else (w == 0)
    else:
        w, plies = play_game(spB, spA, opening_seed, seed)
        a_won = None if w is None else (w == 1)
    return a_won, plies, swap


def run_match(spA, spB, games, workers, seed=1):
    jobs = [(spA, spB, k, seed) for k in range(games)]
    if workers > 1:
        with mp.Pool(workers) as pool:
            res = pool.map(_job, jobs, chunksize=1)
    else:
        res = [_job(j) for j in jobs]
    a = sum(1 for r in res if r[0] is True)
    b = sum(1 for r in res if r[0] is False)
    d = games - a - b
    return {"A": label(spA), "B": label(spB), "games": games, "A_wins": a, "B_wins": b, "draws": d,
            "A_rate": a / games, "avg_plies": statistics.mean(r[1] for r in res)}


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def write_csv(name, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def save_bar(name, title, labels, series, ylabel):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - chart skipped)")
        return
    os.makedirs(RESULTS, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    k = len(series)
    width = 0.8 / k
    for i, (sname, vals) in enumerate(series.items()):
        xs = [x + i * width for x in range(len(labels))]
        bars = ax.bar(xs, vals, width, label=sname)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks([x + width * (k - 1) / 2 for x in range(len(labels))])
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if k > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, name), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------
def exp_winrates(games, workers, tl):
    easy, med, hard = spec("easy"), spec("medium"), spec("hard", time_limit=tl)
    rows = []
    for a, b in ((easy, med), (easy, hard), (med, hard)):
        t = time.time()
        r = run_match(a, b, games, workers)
        r["A_rate"] = f"{100 * r['A_rate']:.1f}%"
        r["avg_plies"] = f"{r['avg_plies']:.1f}"
        rows.append(r)
        print(f"  {r['A']} vs {r['B']}: {r['A_wins']}-{r['B_wins']} ({r['draws']} draws) in {time.time() - t:.0f}s", flush=True)
    cols = ["A", "B", "games", "A_wins", "B_wins", "draws", "A_rate", "avg_plies"]
    write_csv("winrates.csv", rows)
    print(md_table(rows, cols))
    labels = [f"{r['A']} vs {r['B']}" for r in rows]
    save_bar("winrates.png", f"Win rates ({games} games each, sides alternating)", labels,
             {"first-named AI wins": [r["A_wins"] for r in rows],
              "second-named AI wins": [r["B_wins"] for r in rows]}, "games won")
    return rows


def exp_strength(games, workers, tl):
    hard = spec("hard", time_limit=tl)
    rows = []
    for opp, target in ((spec("random"), 0.90), (spec("easy", label="Greedy"), 0.70)):
        r = run_match(hard, opp, games, workers, seed=2)
        rate = r["A_wins"] / games
        rows.append({"opponent": r["B"], "games": games, "hard_wins": r["A_wins"], "opp_wins": r["B_wins"],
                     "draws": r["draws"], "hard_win_rate": f"{100 * rate:.1f}%",
                     "target": f">= {100 * target:.0f}%", "target_met": "YES" if rate >= target else "NO"})
        print(f"  Hard vs {r['B']}: {r['A_wins']}/{games}", flush=True)
    cols = list(rows[0].keys())
    write_csv("strength.csv", rows)
    print(md_table(rows, cols))
    save_bar("strength.png", f"Hard AI win rate (target 90% / 70%)", [r["opponent"] for r in rows],
             {"win rate %": [round(100 * r["hard_wins"] / games, 1) for r in rows]}, "win rate (%)")
    return rows


def sample_positions(count, seed=0, min_ply=4, max_ply=36):
    """Mid-game positions from random self-play (pawn moves + occasional walls)."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        g = Quoridor()
        for _ in range(rng.randint(min_ply, max_ply)):
            if g.winner is not None:
                break
            if rng.random() < 0.35 and g.walls_left[g.turn] > 0:
                walls = g.legal_walls()
                mv = rng.choice(walls) if walls else (MOVE, rng.choice(g.pawn_moves()))
            else:
                mv = (MOVE, rng.choice(g.pawn_moves()))
            g.apply(mv)
        if g.winner is None:
            out.append(g)
    return out


def exp_pruning(positions, depth):
    configs = [("Minimax (no pruning)", False, False, False),
               ("Alpha-beta", True, False, False),
               ("Alpha-beta + move ordering", True, True, False),
               ("Alpha-beta + ordering + TT", True, True, True)]
    pos = sample_positions(positions, seed=42)
    totals = {c[0]: {"nodes": [], "time": []} for c in configs}
    for i, g in enumerate(pos):
        vals = []
        for name, ab, order, tt in configs:
            s = Searcher(g.turn, Weights(), alpha_beta=ab, ordering=order, tt={} if tt else None,
                         rng=None)
            t = time.perf_counter()
            val, _ = s.root_search(g.copy(), depth)
            totals[name]["nodes"].append(s.nodes)
            totals[name]["time"].append(time.perf_counter() - t)
            vals.append(val)
        # exactness check: pruning must never change the minimax value
        assert vals[0] == vals[1] == vals[2], f"value mismatch on position {i}: {vals}"
        print(f"  position {i + 1}/{positions} done", flush=True)
    base = statistics.mean(totals[configs[0][0]]["nodes"])
    rows = []
    for name, *_ in configs:
        n = statistics.mean(totals[name]["nodes"])
        rows.append({"search": name, "avg_nodes_per_move": f"{n:.0f}",
                     "avg_seconds": f"{statistics.mean(totals[name]['time']):.2f}",
                     "nodes_vs_minimax": f"{100 * n / base:.1f}%", "reduction": f"{base / n:.1f}x"})
    write_csv("pruning.csv", rows)
    print(f"Depth {depth}, {positions} positions (root values identical for minimax / alpha-beta / ordering)")
    print(md_table(rows, list(rows[0].keys())))
    save_bar("pruning.png", f"Average nodes per move at depth {depth} ({positions} positions)",
             [c[0].replace(" + ", "\n+ ") for c in configs],
             {"nodes": [round(statistics.mean(totals[c[0]]['nodes'])) for c in configs]}, "nodes searched")
    return rows


def exp_depth(positions, tl):
    pos = sample_positions(positions, seed=7, min_ply=2, max_ply=40)
    ai = make_ai("hard", seed=1, time_limit=tl, use_book=False)
    depths, nodes, times = [], [], []
    for i, g in enumerate(pos):
        mv = ai.choose_move(g)
        assert g.is_legal(mv)
        depths.append(ai.last_depth)
        nodes.append(ai.last_nodes)
        times.append(ai.last_time)
    dist = {d: depths.count(d) for d in sorted(set(depths))}
    rows = [{"positions": positions, "time_limit_s": tl, "avg_depth": f"{statistics.mean(depths):.2f}",
             "min_depth": min(depths), "max_depth": max(depths),
             "avg_nodes": f"{statistics.mean(nodes):.0f}", "max_seconds": f"{max(times):.3f}"}]
    write_csv("depth.csv", rows)
    print(md_table(rows, list(rows[0].keys())))
    print("depth distribution:", dist)
    save_bar("depth.png", f"Depth reached by Hard AI in {tl:g}s ({positions} positions)",
             [str(d) for d in dist], {"positions": list(dist.values())}, "number of positions")
    return rows


def exp_innovation(games, workers, tl):
    """Bonus: compare AI innovations against plain alpha-beta (no ordering, no TT, no book)."""
    plain = spec("hard", time_limit=tl, ordering=False, use_tt=False, use_book=False, label="Plain alpha-beta")
    full = spec("hard", time_limit=tl, label="AB+ordering+TT+book")
    notype = spec("hard", time_limit=tl, use_tt=False, label="AB+ordering (no TT)")
    mcts = spec("mcts", time_limit=tl, label="MCTS")
    rows = []
    for a, b in ((full, plain), (notype, plain), (mcts, plain), (mcts, full)):
        r = run_match(a, b, games, workers, seed=3)
        r["A_rate"] = f"{100 * r['A_rate']:.1f}%"
        r["avg_plies"] = f"{r['avg_plies']:.1f}"
        rows.append(r)
        print(f"  {r['A']} vs {r['B']}: {r['A_wins']}-{r['B_wins']} ({r['draws']} draws)", flush=True)
    write_csv("innovation.csv", rows)
    print(md_table(rows, ["A", "B", "games", "A_wins", "B_wins", "draws", "A_rate"]))
    save_bar("innovation.png", f"AI innovations ({games} games each)", [f"{r['A']}\nvs {r['B']}" for r in rows],
             {"first AI wins": [r["A_wins"] for r in rows], "second AI wins": [r["B_wins"] for r in rows]}, "games")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["winrates", "strength", "pruning", "depth", "innovation", "all"])
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--positions", type=int, default=20)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--time-limit", type=float, default=2.0)
    a = ap.parse_args()
    w = a.which
    if w in ("winrates", "all"):
        print("\n## Win rates"); exp_winrates(a.games, a.workers, a.time_limit)
    if w in ("strength", "all"):
        print("\n## Strength targets"); exp_strength(a.games, a.workers, a.time_limit)
    if w in ("pruning", "all"):
        print("\n## Alpha-beta pruning"); exp_pruning(max(a.positions, 20) if w == "all" else a.positions, a.depth)
    if w in ("depth", "all"):
        print("\n## Iterative deepening"); exp_depth(max(a.positions, 20) if w == "all" else a.positions, a.time_limit)
    if w in ("innovation", "all"):
        print("\n## Bonus: AI innovations"); exp_innovation(max(4, a.games // 2) if w == "all" else a.games, a.workers, a.time_limit)


if __name__ == "__main__":
    main()
