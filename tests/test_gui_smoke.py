"""Headless GUI test: drives the real App with synthetic mouse events."""
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pygame  # noqa: E402

from quoridor.gui import App  # noqa: E402
from quoridor.game import HWALL, MOVE  # noqa: E402


def click(app, pos, button=1):
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=button))


def wait_ai(app, timeout=10):
    t = time.time()
    while app.thinking and time.time() - t < timeout:
        time.sleep(0.05)
        app.update()


def test_full_gui_flow(tmp_path, monkeypatch):
    import quoridor.gui as gui
    monkeypatch.setattr(gui, "SAVE_DIR", str(tmp_path))
    monkeypatch.setattr(gui, "SAVE_PATH", str(tmp_path / "s.json"))
    app = App()
    app.draw()
    app.cfg.update(mode="Human vs Computer", level="Easy", size=9, players=2, walls="Default", side="First")
    app.new_game()
    s = app.state
    assert app.scene == "game" and s.turn == 0

    # click a legal square: pawn forward
    r, c = divmod(s.pawn_moves()[0], 9)
    target = [j for j in s.pawn_moves() if j // 9 == 7][0]
    click(app, app.cell_rect(7, 4).center)
    assert s.pos[0] == 7 * 9 + 4 and s.history
    wait_ai(app)
    app.update()
    assert s.turn == 0 and len(s.history) == 2          # computer answered

    # illegal pawn click gives a message and changes nothing
    n_hist = len(s.history)
    click(app, app.cell_rect(0, 0).center)
    assert len(s.history) == n_hist and "Illegal" in app.message

    # place a wall by clicking the gutter above the human pawn (row 6/7, between col 4 and 5)
    wr = app.wall_rect(HWALL, 5, 6)
    click(app, wr.center)
    assert (5, 6) in s.hw and s.walls_left[0] == 9
    wait_ai(app)

    # overlapping wall rejected with message
    click(app, app.wall_rect(HWALL, 5, 6).center)
    assert s.turn == 0 and "overlap" in app.message

    # undo returns to the human's turn; redo restores
    h = len(s.history)
    app.undo()
    assert len(s.history) < h and s.turn == 0
    app.redo()
    wait_ai(app)
    # save / load
    app.save_game()
    assert os.path.exists(gui.SAVE_PATH)
    moves = list(s.moves)
    app.new_game()
    assert app.state.moves == []
    assert app.load_game()
    assert app.state.moves == moves
    app.draw()
    app.to_menu()
    app.draw()
    assert app.scene == "menu"


def test_human_vs_human_and_four_players():
    app = App()
    app.cfg.update(mode="Human vs Human", size=7, players=4, walls="Default")
    app.new_game()
    s = app.state
    assert s.np == 4 and s.walls_left == [5] * 4 and all(p is None for p in app.players)
    for _ in range(4):
        j = s.pawn_moves()[0]
        click(app, app.cell_rect(j // 7, j % 7).center)
    assert s.turn == 0 and len(s.history) == 4
    app.draw()
