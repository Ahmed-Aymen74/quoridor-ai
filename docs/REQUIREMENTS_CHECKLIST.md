# Project sheet -> where it is implemented

| Requirement | Status / where |
|---|---|
| Full rules incl. jumps, walls, path rule (BFS) | `game.py` (`pawn_moves`, `wall_legal`, `dist_from`) + `tests/test_game.py` |
| Human vs Human, Human vs Computer, level choice | `gui.py` menu |
| GUI: board, turn indicator, walls left, highlighting, illegal-move prevention + messages, winner, reset | `gui.py` |
| Easy / Medium / Hard (2 s, always legal) | `ai.py`; `test_hard_respects_time_limit_and_is_legal` |
| Evaluation function + weight demo | `search.py`, `tools/weight_demo.py` |
| Win-rate, strength, pruning, depth experiments | `experiments.py` (YOU must run the full 50-game versions) |
| README | `README.md` (add video link + names) |
| Report PDF (6-10 pages), demo video (3-5 min) | **to be written / recorded by the team** |
| Bonus: save/load, undo/redo, 4 players, custom size/walls, MCTS/TT/book/ordering | all implemented (see README) |
