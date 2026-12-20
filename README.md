# Quoridor with Classical AI (CSE472s, Fall 2026)

A complete Python implementation of **Quoridor** with a Pygame GUI and a computer
opponent built on classical search: minimax, alpha-beta pruning, iterative deepening
and a hand-designed evaluation function. All bonus features are included.

> Demo video: https://drive.google.com/file/d/1OBy9u-iKn5UJMiFZSn-X-FmRR1g5mHGA/view?usp=drive_link
> 
> Team: 1- Ahmed Ayman Ismael  2200853,
>       2- Eyad Wael Ghanem  2201572,
>       3- Karim Bakr Ragab  2200329,
>       4- Mohamed Alaa Shawky  2200289


![menu](docs/screenshots/01_menu.png)
![vs hard](docs/screenshots/03_vs_hard.png)
![4 players](docs/screenshots/04_four_players.png)

## Install and run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # pygame, matplotlib, pytest
python main.py                                        # menu
python main.py --load saves/savegame.json             # open a saved game directly
```
Python 3.9+ is required (developed on 3.12).

## Windows executable
On Windows, double-click `build_exe.bat` (needs Python installed). It creates `Quoridor.exe` in the same folder;
the game then runs without Python. Saved games are stored in the `saves` folder next to the exe.

## Rules implemented
9x9 board, 10 walls each, pawn steps, straight jumps, diagonal jumps when the straight jump is blocked
by a wall / edge / another pawn, walls two squares long that cannot overlap or cross, and the **path rule**:
a wall is rejected if BFS finds that any player can no longer reach their goal line.

## Controls
| Action | How |
|---|---|
| Move pawn | click a green-highlighted square |
| Place wall | hover a gap between squares (preview: green = legal, red = illegal) and click |
| Undo / Redo | `Z` / `Y` or the buttons (in Human vs Computer, undo goes back to your turn) |
| Save / Load | `F5` / `F9` or buttons - a file dialog lets you choose the file name and folder (default folder `saves/`) |
| New game / Menu | `N` / `Esc` or buttons |

The side panel shows whose turn it is, walls left per player and game messages
(invalid move, illegal wall with the reason, winner announcement).

## Menu options (bonus: custom sizes, 4 players)
Mode (Human vs Human / Human vs Computer), computer level, players (2 or 4), board size (5/7/9/11),
walls per player (default 10 for 2 players, 5 for 4 players), and which side you play.

## AI levels
| Level | Algorithm |
|---|---|
| Easy | greedy: always the pawn move with the shortest remaining path (`GreedyAI`); `RandomAI` is used as an experiment baseline |
| Medium | plain minimax, fixed depth 3 (`MediumAI`) |
| Hard | minimax + alpha-beta + iterative deepening, **2 s per move** (hard deadline checked every node, 0.1 s safety margin), move ordering, transposition table, tiny opening book (`HardAI`) |
| MCTS (bonus) | UCT with truncated epsilon-greedy playouts + the evaluation function (`MCTSAI`) |

**Move generation.** Pawn moves plus only those walls that touch the opponent's current shortest path
(the only walls that can lengthen it). This keeps the branching factor around 20 instead of ~130.

**Evaluation** (from the AI's point of view, `quoridor/search.py`):

`score = 10 * (opp_dist - my_dist) + 2 * (my_walls - opp_walls) + 0.5 * (my_moves - opp_moves)`

* path difference - the main signal; one square of advantage is worth 10.
* walls in hand - a wall is only worth spending if it costs the opponent more than 1 square (2 < 10).
* mobility - small tie-breaker that rewards open positions and jump options.
* a win/loss is +-100000 minus the ply, so faster wins / slower losses are preferred.

With more than two players the opponents are combined (mean + min of their distances) and the search is "paranoid".
`python tools/weight_demo.py` prints positions where changing one weight changes the AI's move (report 3.4).

## Bonus features
| Bonus | Where |
|---|---|
| Save / load | `Quoridor.save/load` (move-list JSON, so undo still works after loading), GUI F5/F9 |
| Undo / redo | `Quoridor.undo/redo`, GUI |
| 4-player mode | `Quoridor(nplayers=4)`, menu option "Players" |
| Custom board size and walls | menu options |
| AI innovation | MCTS, transposition table, opening book, move ordering - compared in `experiments innovation` |

## Experiments (report section 3.5)
```bash
python -m quoridor.experiments winrates   --games 50 --workers 4   # Easy/Medium/Hard round robin
python -m quoridor.experiments strength   --games 50 --workers 4   # Hard vs Random (>=90%) and vs Greedy (>=70%)
python -m quoridor.experiments pruning    --positions 20 --depth 3 # nodes with / without alpha-beta
python -m quoridor.experiments depth      --positions 30           # average depth reached in 2 s
python -m quoridor.experiments innovation --games 20 --workers 4   # bonus comparison
python -m quoridor.experiments all --games 50 --workers 4
```
Tables are printed as Markdown and saved with charts to `results/`. Games alternate sides and each pair of
games shares a random 4-ply opening. Full 50-game runs take a long time (Hard thinks up to 2 s per move);
use `--workers` = number of CPU cores, and `--time-limit` only for quick tests.

## Tests
```bash
python -m pytest tests -q
```
Covers: rules (jumps, walls, path rule, win, undo/redo, hashing, save/load, 4 players), every AI returns legal moves
and does not mutate the state, Hard obeys 2 s, alpha-beta value == minimax value, and a headless GUI run.

## Project layout
```
main.py                  entry point
quoridor/game.py         rules engine (no UI / AI): board, walls, BFS path rule, undo/redo, save/load
quoridor/search.py       evaluation function + minimax / alpha-beta / ordering / TT engine
quoridor/ai.py           Random, Greedy(Easy), Medium, Hard
quoridor/mcts.py         Monte Carlo tree search (bonus)
quoridor/gui.py          Pygame interface
quoridor/experiments.py  all experiments of section 3.5
tools/                   screenshots, weight-change demo
tests/                   unit + headless GUI tests
```
