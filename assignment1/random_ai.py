"""Protocol-compatible random player for local testing."""

import random

NAME = "Random AI"


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length

    def get_move(self, board, last_opponent_move, time_limit):
        empty = [(r, c) for r in range(self.board_size)
                 for c in range(self.board_size) if board[r][c] == 0]
        return random.choice(empty)
