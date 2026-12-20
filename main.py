"""Entry point:  python main.py [--load saves/savegame.json]"""
import argparse


def main():
    ap = argparse.ArgumentParser(description="Quoridor with classical AI")
    ap.add_argument("--load", help="open a saved game file directly")
    args = ap.parse_args()
    from quoridor.gui import App
    App(load_path=args.load).run()


if __name__ == "__main__":
    main()
