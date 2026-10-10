"""Launch the Gomoku GUI: python main.py [--board 15 --win 5 --time 5]."""

import argparse
import math
import multiprocessing

from gomoku_game import GomokuGame


def main():
    parser = argparse.ArgumentParser(description="广义五子棋：人人、人机、机机对战")
    parser.add_argument("--board", type=int, default=15, help="棋盘边长 N，5～15")
    parser.add_argument("--win", type=int, default=5, help="获胜连珠数 K，3～N")
    parser.add_argument("--time", type=float, default=5.0, help="AI 每步时限，0.1～30 秒")
    args = parser.parse_args()
    try:
        GomokuGame(args.board, args.win)
        if not math.isfinite(args.time) or not 0.1 <= args.time <= 30:
            raise ValueError("每步时限必须在 0.1～30 秒之间。")
    except ValueError as exc:
        parser.error(str(exc))
    from gui import launch
    launch(args.board, args.win, args.time)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
