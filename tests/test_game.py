import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

from quoridor.game import Quoridor, MOVE, HWALL, VWALL, PASS  # noqa: E402


def cell(g, r, c):
    return r * g.n + c


def test_initial_setup_2p():
    g = Quoridor()
    assert g.n == 9 and g.np == 2
    assert g.pos == [cell(g, 8, 4), cell(g, 0, 4)]
    assert g.walls_left == [10, 10]
    assert g.all_dists() == (8, 8)
    assert sorted(g.pawn_moves(0)) == sorted([cell(g, 7, 4), cell(g, 8, 3), cell(g, 8, 5)])



def test_straight_jump_and_diagonal_jump():
    g = Quoridor()
    g.pos = [cell(g, 4, 4), cell(g, 3, 4)]
    assert cell(g, 2, 4) in g.pawn_moves(0)          # straight jump
    assert cell(g, 3, 4) not in g.pawn_moves(0)      # cannot enter opponent
    # wall behind the opponent -> diagonals only
    g._set_wall(HWALL, 2, 4, True)                   # between rows 2 and 3, cols 4-5
    moves = g.pawn_moves(0)
    assert cell(g, 2, 4) not in moves
    assert cell(g, 3, 3) in moves and cell(g, 3, 5) in moves


def test_diagonal_jump_at_board_edge():
    g = Quoridor()
    g.pos = [cell(g, 1, 4), cell(g, 0, 4)]           # opponent on the top edge
    moves = g.pawn_moves(0)
    assert cell(g, 0, 3) in moves and cell(g, 0, 5) in moves


def test_wall_overlap_and_cross_rejected():
    g = Quoridor()
    g.apply((HWALL, 3, 3))
    assert not g.wall_legal(HWALL, 3, 3)             # identical
    assert not g.wall_legal(HWALL, 3, 4)             # overlaps half
    assert not g.wall_legal(HWALL, 3, 2)
    assert not g.wall_legal(VWALL, 3, 3)             # crosses at centre
    assert g.wall_legal(HWALL, 3, 5)                 # adjacent is fine
    assert g.wall_legal(VWALL, 2, 3)                 # perpendicular, not crossing
    assert "cross" in g.wall_reason(VWALL, 3, 3)
    assert "overlap" in g.wall_reason(HWALL, 3, 4)


def test_wall_outside_board_rejected():
    g = Quoridor()
    assert not g.wall_legal(HWALL, 8, 0)
    assert not g.wall_legal(VWALL, 0, 8)
    assert not g.wall_legal(HWALL, -1, 0)




def test_path_rule_rejects_blocking_wall():
    """Create a real near-seal on a 3x3 board and check BFS rejects the closing wall."""
    g = Quoridor(n=3, nplayers=2, walls=5)
    # player 1 at (0,1); goal row 2.  Block (0,1)->(1,1) with H(0,0) (covers cols 0,1)
    g._set_wall(HWALL, 0, 0, True)
    assert g.all_dists() is not None                 # can go via column 2
    # now H(0,1) would overlap; use V(0,1)?  It blocks (0,1)<->(0,2): top row blocked right
    # leaving no way down for (0,1): (0,0) is down-blocked too, so the top-left pair is sealed.
    assert not g.wall_legal(VWALL, 0, 1)
    assert "block" in g.wall_reason(VWALL, 0, 1)



def test_pawn_cannot_move_through_wall():
    g = Quoridor()
    g.apply((HWALL, 7, 4))              # edge between rows 7/8, columns 4 and 5
    assert cell(g, 7, 4) not in g.pawn_moves(1) or g.turn == 1
    g.apply((MOVE, cell(g, 1, 4)))      # player 1 moves, now player 0 to move again
    assert cell(g, 7, 4) not in g.pawn_moves(0)       # blocked by the wall above it
    assert cell(g, 8, 3) in g.pawn_moves(0)           # sideways still fine


def test_path_rule_allows_wall_that_leaves_a_route():
    g = Quoridor(n=3, nplayers=2, walls=5)
    g.apply((HWALL, 0, 0))               # blocks (0,0),(0,1) from going down
    assert g.all_dists() is not None     # route through column 2 remains


def test_win_detection_and_game_over():
    g = Quoridor(n=5)
    g.pos = [cell(g, 1, 0), cell(g, 3, 4)]
    g.apply((MOVE, cell(g, 0, 0)))
    assert g.winner == 0
    assert not g.is_legal((MOVE, cell(g, 0, 1)))
    with pytest.raises(ValueError):
        g.apply((MOVE, cell(g, 0, 1)))
    g.undo()
    assert g.winner is None


def test_out_of_walls():
    g = Quoridor(n=9, nplayers=2, walls=1)
    g.apply((HWALL, 0, 0))
    g.apply((HWALL, 0, 2))
    assert g.walls_left == [0, 0]
    assert not g.wall_legal(HWALL, 5, 5)
    assert "no walls" in g.wall_reason(HWALL, 5, 5)


def test_undo_redo_and_hash_consistency():
    g = Quoridor()
    h0 = g.h
    g.apply((MOVE, cell(g, 7, 4)))
    g.apply((HWALL, 3, 3))
    g.apply((VWALL, 5, 5))
    h3 = g.h
    g.undo()
    g.undo()
    g.undo()
    assert g.h == h0 and g.walls_left == [10, 10] and g.turn == 0
    assert g.undo() is None
    g.redo()
    g.redo()
    g.redo()
    assert g.h == h3
    assert g.redo() is None
    g.apply((MOVE, cell(g, 1, 4)))     # player 1 moves; a new move clears redo
    assert not g.redo_stack


def test_incremental_hash_matches_fresh_replay():
    rng = random.Random(3)
    g = Quoridor()
    for _ in range(40):
        if g.winner is not None:
            break
        mv = rng.choice(g.legal_moves())
        g.apply(mv)
    r = Quoridor()
    for m in g.moves:
        r.apply(m)
    assert r.h == g.h and r.dh == g.dh
    # push/pop is exactly reversible
    snap = (g.h, list(g.pos), list(g.walls_left), list(g.blocked))
    mv = rng.choice(g.legal_moves())
    g.push(mv)
    g.pop()
    assert snap == (g.h, g.pos, g.walls_left, g.blocked)


def test_save_load_roundtrip():
    rng = random.Random(5)
    g = Quoridor(n=7, nplayers=2, walls=6)
    for _ in range(20):
        if g.winner is not None:
            break
        g.apply(rng.choice(g.legal_moves()))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.json")
        g.save(path, extra={"mode": "hvc"})
        g2, cfg = Quoridor.load(path)
    assert cfg == {"mode": "hvc"}
    assert g2.pos == g.pos and g2.walls_left == g.walls_left and g2.hw == g.hw and g2.vw == g.vw
    assert g2.turn == g.turn and g2.h == g.h
    g2.undo()                                           # history survives loading


def test_corrupt_save_rejected():
    with pytest.raises(ValueError):
        Quoridor.from_dict({"size": 9, "players": 2, "walls": 10, "moves": [[1, 0, 0], [1, 0, 0]]})
    with pytest.raises(ValueError):
        Quoridor.from_dict({"nonsense": 1})


def test_custom_board_sizes_and_walls():
    for n in (5, 7, 9, 11):
        g = Quoridor(n=n, nplayers=2, walls=4)
        assert g.all_dists() == (n - 1, n - 1)
        assert g.walls_left == [4, 4]
    with pytest.raises(ValueError):
        Quoridor(n=2)


def test_four_player_mode():
    g = Quoridor(n=9, nplayers=4)
    assert g.np == 4 and g.walls_left == [5] * 4
    assert g.pos == [cell(g, 8, 4), cell(g, 4, 0), cell(g, 0, 4), cell(g, 4, 8)]
    assert g.all_dists() == (8, 8, 8, 8)
    order = []
    for _ in range(4):
        order.append(g.turn)
        g.apply((MOVE, g.pawn_moves()[0]))
    assert order == [0, 1, 2, 3] and g.turn == 0
    # goal axes: player 1 (left) goes to the right column, player 3 to the left column
    g2 = Quoridor(n=5, nplayers=4)
    g2.pos[3] = cell(g2, 4, 4)                       # move the right-hand pawn out of the way
    g2.pos[1] = cell(g2, 2, 3)
    g2.turn = 1
    g2.apply((MOVE, cell(g2, 2, 4)))
    assert g2.winner == 1


def test_four_player_jump_over_two_pawns_is_diagonal():
    g = Quoridor(n=9, nplayers=4)
    g.pos = [cell(g, 4, 4), cell(g, 3, 4), cell(g, 2, 4), cell(g, 0, 0)]
    moves = g.pawn_moves(0)
    assert cell(g, 2, 4) not in moves                # occupied
    assert cell(g, 3, 3) in moves and cell(g, 3, 5) in moves


def test_random_games_never_break_invariants():
    rng = random.Random(11)
    for _ in range(15):
        g = Quoridor()
        for _ in range(120):
            if g.winner is not None:
                break
            d = g.all_dists()
            assert d is not None                     # path rule always holds
            g.apply(rng.choice(g.legal_moves()))
