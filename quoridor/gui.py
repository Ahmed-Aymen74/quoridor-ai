"""Pygame front-end: menu, board, wall placement, AI threads, undo/redo, save/load."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

import pygame

from .ai import make_ai, GreedyAI
from .game import Quoridor, MOVE, HWALL, VWALL, PASS

W, H = 1000, 720
BOARD_PX = 640
OX, OY = 30, 40
PANEL_X = OX + BOARD_PX + 30

BG = (24, 26, 33)
PANEL_BG = (33, 36, 46)
CELL = (58, 63, 78)
CELL_ALT = (64, 70, 87)
WALL_COL = (214, 160, 76)
TEXT = (232, 234, 240)
MUTED = (150, 156, 172)
GOOD = (90, 210, 130)
BAD = (235, 90, 90)
PLAYER_COLORS = [(66, 135, 245), (235, 72, 72), (60, 190, 100), (245, 166, 35)]
PLAYER_NAMES = ["Blue", "Red", "Green", "Orange"]

# When packaged with PyInstaller, __file__ points into a temp folder that is deleted on exit,
# so saved games go next to the .exe instead.
if getattr(sys, "frozen", False):
    _BASE_DIR = os.path.dirname(sys.executable)
else:
    _BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR = os.path.join(_BASE_DIR, "saves")
SAVE_PATH = os.path.join(SAVE_DIR, "savegame.json")

MENU_OPTIONS = [
    ("Mode", "mode", ["Human vs Computer", "Human vs Human"]),
    ("Computer level", "level", ["Easy", "Medium", "Hard", "MCTS (bonus)"]),
    ("Players", "players", [2, 4]),
    ("Board size", "size", [9, 5, 7, 11]),
    ("Walls each", "walls", ["Default", 3, 5, 8, 10, 12, 15, 20]),
    ("You play", "side", ["First", "Second"]),
]
DEFAULT_CFG = {"mode": "Human vs Computer", "level": "Hard", "players": 2, "size": 9,
               "walls": "Default", "side": "First"}


class Button:
    def __init__(self, rect, label, action):
        self.rect, self.label, self.action = pygame.Rect(rect), label, action
        self.enabled = True

    def draw(self, surf, font, mouse):
        hot = self.enabled and self.rect.collidepoint(mouse)
        col = (88, 110, 170) if hot else ((62, 72, 104) if self.enabled else (44, 48, 60))
        pygame.draw.rect(surf, col, self.rect, border_radius=8)
        img = font.render(self.label, True, TEXT if self.enabled else MUTED)
        surf.blit(img, img.get_rect(center=self.rect.center))


def wrap(font, text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.size(t)[0] <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class App:
    def __init__(self, load_path=None):
        pygame.init()
        pygame.display.set_caption("Quoridor - CSE472s")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.f_big = pygame.font.Font(None, 52)
        self.f_mid = pygame.font.Font(None, 30)
        self.f = pygame.font.Font(None, 24)
        self.f_small = pygame.font.Font(None, 20)
        self.cfg = dict(DEFAULT_CFG)
        self.scene = "menu"
        self.state = None
        self.players = []
        self.message, self.msg_good = "", True
        self.hover = None
        self.thinking = False
        self.ai_started = 0.0
        self.req = 0
        self.ai_result = None
        self.running = True
        self.menu_rects = []
        self.buttons = []
        self._build_menu_buttons()
        if load_path:
            self.load_game(load_path)

    # ------------------------------------------------------------- geometry
    def _layout(self):
        n = self.state.n if self.state else 9
        self.pitch = BOARD_PX // n
        self.g = max(6, self.pitch // 5)
        self.cs = self.pitch - self.g
        self.board_size = n * self.pitch - self.g

    def cell_rect(self, r, c):
        return pygame.Rect(OX + c * self.pitch, OY + r * self.pitch, self.cs, self.cs)

    def wall_rect(self, t, r, c):
        x, y = OX + c * self.pitch, OY + r * self.pitch
        if t == HWALL:
            return pygame.Rect(x, y + self.cs, 2 * self.cs + self.g, self.g)
        return pygame.Rect(x + self.cs, y, self.g, 2 * self.cs + self.g)

    def hit_test(self, mx, my):
        n = self.state.n
        bx, by = mx - OX, my - OY
        if not (0 <= bx < self.board_size and 0 <= by < self.board_size):
            return None
        tol = 6

        def gutter(v):
            k = max(0, min(n - 2, round((v - (self.cs + self.g / 2)) / self.pitch)))
            return k, abs(v - (k * self.pitch + self.cs + self.g / 2))

        kx, dx = gutter(bx)
        ky, dy = gutter(by)
        thr = self.g / 2 + tol
        in_v, in_h = dx <= thr, dy <= thr
        if not in_v and not in_h:
            return ("cell", min(n - 1, by // self.pitch), min(n - 1, bx // self.pitch))
        if in_h and (not in_v or dy <= dx):
            return ("wall", HWALL, ky, kx)
        return ("wall", VWALL, ky, kx)

    # ------------------------------------------------------------- game flow
    def _cfg_values(self):
        c = self.cfg
        walls = None if c["walls"] == "Default" else int(c["walls"])
        return int(c["size"]), int(c["players"]), walls

    def _build_players(self):
        c, np_ = self.cfg, self.state.np
        if c["mode"] == "Human vs Human":
            return [None] * np_
        level = c["level"].split()[0].lower()
        human = 1 if (np_ == 2 and c["side"] == "Second") else 0
        return [None if i == human else make_ai(level, seed=None) for i in range(np_)]

    def new_game(self):
        n, np_, walls = self._cfg_values()
        self.state = Quoridor(n, np_, walls)
        self.scene = "game"
        self._start_common("New game started.")

    def _start_common(self, msg):
        self._layout()
        self.players = self._build_players()
        self._cancel_ai()
        self._build_game_buttons()
        self.say(msg)
        self.after_move()

    def say(self, text, good=True):
        self.message, self.msg_good = text, good

    def is_human(self, p):
        return self.players[p] is None

    def pname(self, p):
        if self.cfg["mode"] == "Human vs Human":
            return PLAYER_NAMES[p]
        return PLAYER_NAMES[p] + (" (you)" if self.is_human(p) else " (computer)")

    def _cancel_ai(self):
        self.req += 1
        self.thinking = False
        self.ai_result = None

    def after_move(self):
        """Called after every change of the position: win check, auto-pass, start AI."""
        s = self.state
        if s.winner is not None:
            self.say(f"{PLAYER_NAMES[s.winner]} wins! Press New Game to play again.")
            return
        if s.legal_moves() == [(PASS,)]:
            s.push((PASS,))
            self.say(f"{PLAYER_NAMES[(s.turn - 1) % s.np]} has no legal move and passes.", False)
            return self.after_move()
        if not self.is_human(s.turn):
            self.start_ai()

    def start_ai(self):
        p = self.state.turn
        ai = self.players[p]
        snap = self.state.copy()
        self.req += 1
        rid = self.req
        self.thinking = True
        self.ai_started = time.time()
        self.ai_result = None

        def work():
            try:
                mv = ai.choose_move(snap)
            except Exception:  # never let a bug freeze the game
                traceback.print_exc()
                mv = None
            self.ai_result = (rid, mv)

        threading.Thread(target=work, daemon=True).start()

    def commit(self, mv):
        try:
            self.state.apply(mv)
        except ValueError as e:
            self.say(str(e), False)
            return False
        self.say("")
        self.after_move()
        return True

    def update(self):
        if self.scene != "game":
            return
        if self.thinking and self.ai_result and self.ai_result[0] == self.req \
                and time.time() - self.ai_started >= 0.3:
            mv = self.ai_result[1]
            self.thinking, self.ai_result = False, None
            if mv is None or not self.state.is_legal(mv):
                mv = GreedyAI().choose_move(self.state)
            self.commit(mv)
        self.hover = None
        if not self.thinking and self.state.winner is None and self.is_human(self.state.turn):
            self.hover = self.hit_test(*pygame.mouse.get_pos())

    # --------------------------------------------------------------- actions
    def undo(self):
        s = self.state
        if not s.history:
            return self.say("Nothing to undo.", False)
        self._cancel_ai()
        s.undo()
        if self.cfg["mode"] != "Human vs Human":      # undo back to a human turn
            while s.history and not self.is_human(s.turn):
                s.undo()
        self.say("Move undone.")
        self.after_move()

    def redo(self):
        s = self.state
        if not s.redo_stack:
            return self.say("Nothing to redo.", False)
        self._cancel_ai()
        s.redo()
        if self.cfg["mode"] != "Human vs Human" and s.redo_stack and not self.is_human(s.turn):
            s.redo()
        self.say("Move redone.")
        self.after_move()

    def _pick_file(self, saving):
        """Open the system file dialog so the player chooses the file name and folder.

        Returns the chosen path, "" if the player cancelled, or None when no dialog is
        available (headless tests, tkinter missing) so the caller can use the default file.
        """
        if os.environ.get("SDL_VIDEODRIVER") == "dummy":
            return None
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            return None
        os.makedirs(SAVE_DIR, exist_ok=True)
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
        except tk.TclError:  # no display available
            return None
        try:
            opts = dict(initialdir=SAVE_DIR,
                        filetypes=[("Quoridor saves", "*.json"), ("All files", "*.*")])
            if saving:
                return filedialog.asksaveasfilename(title="Save game", defaultextension=".json",
                                                    initialfile="game1.json", **opts)
            return filedialog.askopenfilename(title="Load game", **opts)
        finally:
            root.destroy()

    def save_game(self, path=None):
        if path is None:
            path = self._pick_file(saving=True)
            if path == "":
                return self.say("Save cancelled.", False)
            path = path or SAVE_PATH
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self.state.save(path, extra=dict(self.cfg))
        except OSError as e:
            return self.say(f"Could not save: {e}", False)
        self.say(f"Game saved: {os.path.basename(path)}")

    def load_game(self, path=None):
        if path is None:
            path = self._pick_file(saving=False)
            if path == "":
                self.say("Load cancelled.", False)
                return False
            path = path or SAVE_PATH
        try:
            state, cfg = Quoridor.load(path)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            self.say(f"Could not load: {e}", False)
            return False
        if cfg:
            self.cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_CFG})
        self.cfg["players"], self.cfg["size"] = state.np, state.n
        self.state = state
        self.scene = "game"
        self._start_common("Game loaded.")
        return True

    def to_menu(self):
        self._cancel_ai()
        self.scene = "menu"
        self._build_menu_buttons()

    # ---------------------------------------------------------------- events
    def handle_event(self, ev):
        if ev.type == pygame.QUIT:
            self.running = False
        elif self.scene == "menu":
            self._menu_event(ev)
        else:
            self._game_event(ev)

    def _menu_event(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
            for b in self.buttons:
                if b.rect.collidepoint(ev.pos):
                    b.action()
                    return
            for rect, (_, key, vals) in self.menu_rects:
                if rect.collidepoint(ev.pos):
                    i = vals.index(self.cfg[key])
                    self.cfg[key] = vals[(i + (1 if ev.button == 1 else -1)) % len(vals)]
        elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_RETURN:
            self.new_game()

    def _game_event(self, ev):
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.to_menu()
            elif ev.key == pygame.K_z:
                self.undo()
            elif ev.key == pygame.K_y:
                self.redo()
            elif ev.key == pygame.K_F5:
                self.save_game()
            elif ev.key == pygame.K_F9:
                self.load_game()
            elif ev.key == pygame.K_n:
                self.new_game()
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for b in self.buttons:
                if b.enabled and b.rect.collidepoint(ev.pos):
                    b.action()
                    return
            self._board_click(ev.pos)

    def _board_click(self, pos):
        s = self.state
        if s.winner is not None:
            return self.say("The game is over. Press New Game.", False)
        if self.thinking or not self.is_human(s.turn):
            return self.say("Wait for the computer to move.", False)
        hit = self.hit_test(*pos)
        if hit is None:
            return
        if hit[0] == "cell":
            _, r, c = hit
            j = r * s.n + c
            if j in s.pawn_moves():
                self.commit((MOVE, j))
            else:
                self.say("Illegal move: click one of the highlighted squares.", False)
        else:
            _, t, r, c = hit
            reason = s.wall_reason(t, r, c)
            if reason is None:
                self.commit((t, r, c))
            else:
                self.say("Illegal wall: " + reason, False)

    # --------------------------------------------------------------- drawing
    def _build_menu_buttons(self):
        self.buttons = [Button((320, 560, 170, 48), "Start game", self.new_game),
                        Button((510, 560, 170, 48), "Load game", lambda: self.load_game()),
                        Button((415, 620, 170, 40), "Quit", lambda: setattr(self, "running", False))]
        self.menu_rects = []
        for i, opt in enumerate(MENU_OPTIONS):
            self.menu_rects.append((pygame.Rect(320, 170 + i * 62, 360, 48), opt))

    def _build_game_buttons(self):
        x, w, y = PANEL_X, 130, 425
        specs = [("New game", self.new_game), ("Menu", self.to_menu),
                 ("Undo (Z)", self.undo), ("Redo (Y)", self.redo),
                 ("Save (F5)", self.save_game), ("Load (F9)", lambda: self.load_game())]
        self.buttons = []
        for i, (lab, act) in enumerate(specs):
            self.buttons.append(Button((x + (i % 2) * (w + 10), y + (i // 2) * 52, w, 42), lab, act))

    def draw(self):
        self.screen.fill(BG)
        if self.scene == "menu":
            self._draw_menu()
        else:
            self._draw_game()
        pygame.display.flip()

    def _draw_menu(self):
        mouse = pygame.mouse.get_pos()
        t = self.f_big.render("QUORIDOR", True, TEXT)
        self.screen.blit(t, t.get_rect(center=(W // 2, 70)))
        for rect, (label, key, _) in self.menu_rects:
            hot = rect.collidepoint(mouse)
            pygame.draw.rect(self.screen, (62, 72, 104) if not hot else (88, 110, 170), rect, border_radius=8)
            self.screen.blit(self.f.render(label, True, MUTED), (rect.x + 14, rect.y + 15))
            v = self.f_mid.render(str(self.cfg[key]), True, TEXT)
            self.screen.blit(v, v.get_rect(midright=(rect.right - 14, rect.centery)))
        for b in self.buttons:
            b.draw(self.screen, self.f_mid, mouse)
        if self.message:
            m = self.f.render(self.message, True, GOOD if self.msg_good else BAD)
            self.screen.blit(m, m.get_rect(center=(W // 2, 672)))
        hint = self.f_small.render("Click an option to change it (right-click goes back).  Enter = start.",
                                   True, MUTED)
        self.screen.blit(hint, hint.get_rect(center=(W // 2, 695)))

    def _draw_game(self):
        s = self.state
        mouse = pygame.mouse.get_pos()
        n = s.n
        # goal lines tinted with their owner's colour
        for r in range(n):
            for c in range(n):
                rect = self.cell_rect(r, c)
                pygame.draw.rect(self.screen, CELL if (r + c) % 2 else CELL_ALT, rect, border_radius=6)
        for p in range(s.np):
            tint = tuple(int(0.25 * a + 0.75 * b) for a, b in zip(PLAYER_COLORS[p], CELL))
            for i in range(n * n):
                if s.goal[p][i]:
                    pygame.draw.rect(self.screen, tint, self.cell_rect(i // n, i % n), border_radius=6)
        # valid move highlighting
        human_turn = s.winner is None and not self.thinking and self.is_human(s.turn)
        if human_turn:
            for j in s.pawn_moves():
                rect = self.cell_rect(j // n, j % n)
                pygame.draw.circle(self.screen, GOOD, rect.center, max(5, self.cs // 6))
                pygame.draw.rect(self.screen, GOOD, rect, 2, border_radius=6)
        # walls
        for (r, c) in s.hw:
            pygame.draw.rect(self.screen, WALL_COL, self.wall_rect(HWALL, r, c), border_radius=3)
        for (r, c) in s.vw:
            pygame.draw.rect(self.screen, WALL_COL, self.wall_rect(VWALL, r, c), border_radius=3)
        # wall preview
        if human_turn and self.hover and self.hover[0] == "wall":
            _, t, r, c = self.hover
            ok = s.wall_reason(t, r, c) is None
            rect = self.wall_rect(t, r, c)
            ov = pygame.Surface(rect.size, pygame.SRCALPHA)
            ov.fill((90, 210, 130, 170) if ok else (235, 90, 90, 170))
            self.screen.blit(ov, rect)
        # pawns
        for p in range(s.np):
            rect = self.cell_rect(s.pos[p] // n, s.pos[p] % n)
            pygame.draw.circle(self.screen, (15, 15, 20), (rect.centerx, rect.centery + 2), self.cs // 2 - 3)
            pygame.draw.circle(self.screen, PLAYER_COLORS[p], rect.center, self.cs // 2 - 4)
            pygame.draw.circle(self.screen, (255, 255, 255), rect.center, self.cs // 2 - 4, 2)
            lab = self.f_small.render(str(p + 1), True, (255, 255, 255))
            self.screen.blit(lab, lab.get_rect(center=rect.center))
        self._draw_panel(mouse)

    def _draw_panel(self, mouse):
        s = self.state
        panel = pygame.Rect(PANEL_X - 10, 20, W - PANEL_X - 10, H - 40)
        pygame.draw.rect(self.screen, PANEL_BG, panel, border_radius=12)
        x = PANEL_X
        # turn indicator
        if s.winner is not None:
            txt, col = f"{PLAYER_NAMES[s.winner]} wins!", PLAYER_COLORS[s.winner]
        elif self.thinking:
            dots = "." * (int(time.time() * 3) % 4)
            txt, col = f"{PLAYER_NAMES[s.turn]}: thinking{dots}", PLAYER_COLORS[s.turn]
        else:
            txt, col = f"{PLAYER_NAMES[s.turn]}'s turn", PLAYER_COLORS[s.turn]
        pygame.draw.circle(self.screen, col, (x + 14, 52), 12)
        self.screen.blit(self.f_mid.render(txt, True, TEXT), (x + 36, 42))
        # walls left
        self.screen.blit(self.f.render("Walls left", True, MUTED), (x, 90))
        for p in range(s.np):
            y = 120 + p * 34
            active = s.turn == p and s.winner is None
            if active:
                pygame.draw.rect(self.screen, (52, 58, 78), (x - 6, y - 6, 250, 30), border_radius=6)
            pygame.draw.circle(self.screen, PLAYER_COLORS[p], (x + 10, y + 9), 9)
            self.screen.blit(self.f.render(self.pname(p), True, TEXT), (x + 28, y))
            cnt = self.f_mid.render(str(s.walls_left[p]), True, TEXT)
            self.screen.blit(cnt, cnt.get_rect(midright=(x + 236, y + 10)))
        # message
        y0 = 120 + s.np * 34 + 14
        self.screen.blit(self.f.render("Messages", True, MUTED), (x, y0))
        for i, line in enumerate(wrap(self.f, self.message, 250)[:4]):
            self.screen.blit(self.f.render(line, True, GOOD if self.msg_good else BAD), (x, y0 + 26 + i * 22))
        # controls help
        helps = ["Click a green square to move.", "Hover a gap + click to place a wall.",
                 "Green wall = legal, red = illegal."]
        for i, h in enumerate(helps):
            self.screen.blit(self.f_small.render(h, True, MUTED), (x, 610 + i * 20))
        undo_ok = bool(self.state.history)
        self.buttons[2].enabled = undo_ok
        self.buttons[3].enabled = bool(self.state.redo_stack)
        for b in self.buttons:
            b.draw(self.screen, self.f, mouse)

    # ------------------------------------------------------------------ loop
    def run(self):
        while self.running:
            for ev in pygame.event.get():
                self.handle_event(ev)
            self.update()
            self.draw()
            self.clock.tick(60)
        pygame.quit()
