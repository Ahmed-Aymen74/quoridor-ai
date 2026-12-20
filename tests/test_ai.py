import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quoridor.game import Quoridor, MOVE, HWALL, VWALL  # noqa: E402
from quoridor.ai import RandomAI, GreedyAI, MediumAI, HardAI, make_ai  # noqa: E402
from quoridor.mcts import MCTSAI  # noqa: E402
from quoridor.search import Searcher, Weights  # noqa: E402


def midgame(seed, plies):
    rng = random.Random(seed)
    g = Quoridor()
    for _ in range(plies):
        if g.winner is not None:
            break
        mv = rng.choice([(MOVE, j) for j in g.pawn_moves()]) if rng.random() < 0.7 else rng.choice(g.legal_moves())
        g.apply(mv)
    return g


def test_every_ai_returns_legal_moves():
    ais = [RandomAI(seed=1), GreedyAI(seed=1), MediumAI(seed=1),
           HardAI(time_limit=0.4, seed=1), MCTSAI(time_limit=0.4, seed=1)]
    for seed in range(4):
        g = midgame(seed, 6 + 5 * seed)
        for ai in ais:
            before = (g.h, list(g.pos), list(g.walls_left))
            mv = ai.choose_move(g)
            assert g.is_legal(mv), (ai.name, mv)
            assert before == (g.h, g.pos, g.walls_left), "AI must not modify the state it is given"


def test_greedy_follows_shortest_path():
    g = Quoridor()
    mv = GreedyAI(seed=0).choose_move(g)
    assert mv == (MOVE, 7 * 9 + 4)
    d0 = g.all_dists()[0]
    g.apply(mv)
    assert g.all_dists()[0] == d0 - 1


def test_hard_respects_time_limit_and_is_legal():
    ai = HardAI(time_limit=2.0, use_book=False)
    worst = 0.0
    for seed in range(5):
        g = midgame(100 + seed, 8 + 4 * seed)
        t = time.perf_counter()
        mv = ai.choose_move(g)
        worst = max(worst, time.perf_counter() - t)
        assert g.is_legal(mv)
        assert ai.last_depth >= 1
    assert worst <= 2.0, f"hard AI took {worst:.3f}s"


def test_hard_takes_an_immediate_win():
    g = Quoridor(n=5)
    g.pos = [1 * 5 + 2, 3 * 5 + 2]               # player 0 one step from row 0
    mv = HardAI(time_limit=0.5, use_book=False).choose_move(g)
    assert mv == (MOVE, 0 * 5 + 2)
    assert MediumAI().choose_move(g) == (MOVE, 0 * 5 + 2)


def test_hard_blocks_an_imminent_loss():
    """Opponent is one step from winning and we are far away: only a wall helps."""
    g = Quoridor(n=9)
    g.pos = [8 * 9 + 4, 7 * 9 + 4]               # player 1 is one row from its goal (row 8)
    g.turn = 0
    mv = HardAI(time_limit=1.0, use_book=False).choose_move(g)
    assert mv[0] in (HWALL, VWALL), mv


def test_alpha_beta_equals_minimax_and_prunes():
    for seed in (1, 2, 3):
        g = midgame(seed, 10 + 3 * seed)
        res = {}
        for name, ab, order in (("mm", False, False), ("ab", True, False), ("abo", True, True)):
            s = Searcher(g.turn, Weights(), alpha_beta=ab, ordering=order, tt=None)
            val, _ = s.root_search(g.copy(), 3)
            res[name] = (val, s.nodes)
        assert res["mm"][0] == res["ab"][0] == res["abo"][0], res
        assert res["ab"][1] < res["mm"][1]
        assert res["abo"][1] <= res["ab"][1]


def test_tt_search_value_matches_without_tt():
    g = midgame(7, 14)
    a = Searcher(g.turn, Weights(), True, True, tt=None).root_search(g.copy(), 3)[0]
    b = Searcher(g.turn, Weights(), True, True, tt={}).root_search(g.copy(), 3)[0]
    assert a == b


def test_weight_change_changes_value():
    g = midgame(4, 12)
    a = Searcher(g.turn, Weights(walls=0.0), True, True).root_search(g.copy(), 2)[0]
    b = Searcher(g.turn, Weights(walls=9.0), True, True).root_search(g.copy(), 2)[0]
    assert a != b


def test_four_player_ai_moves():
    g = Quoridor(n=9, nplayers=4)
    for _ in range(3):
        g.apply((MOVE, g.pawn_moves()[0]))
    for ai in (GreedyAI(seed=1), MediumAI(seed=1), HardAI(time_limit=0.5, seed=1), MCTSAI(time_limit=0.4, seed=1)):
        mv = ai.choose_move(g)
        assert g.is_legal(mv), (ai.name, mv)


def test_factory():
    for lvl in ("random", "easy", "medium", "hard", "mcts"):
        assert make_ai(lvl, seed=1) is not None


def test_complete_game_hard_vs_greedy_terminates():
    g = Quoridor()
    hard, greedy = HardAI(time_limit=0.3, seed=2), GreedyAI(seed=2)
    for _ in range(200):
        if g.winner is not None:
            break
        g.apply((hard if g.turn == 0 else greedy).choose_move(g))
    assert g.winner == 0
