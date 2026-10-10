"""Generalized Gomoku rules, independent of the interface and AI."""

from dataclasses import dataclass

EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def winning_line(board, row, col, player, win_length):
    """Return the complete winning line through the last move, including overlines."""
    n = len(board)
    if board[row][col] != player:
        return []
    for dr, dc in DIRECTIONS:
        before, after = [], []
        for sign, cells in ((-1, before), (1, after)):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < n and 0 <= c < n and board[r][c] == player:
                cells.append((r, c))
                r, c = r + sign * dr, c + sign * dc
        line = list(reversed(before)) + [(row, col)] + after
        if len(line) >= win_length:
            return line
    return []


@dataclass(frozen=True)
class Move:
    player: int
    row: int
    col: int


class GomokuGame:
    """A fresh instance represents one game. winner=None means still playing."""

    def __init__(self, board_size=15, win_length=5):
        if type(board_size) is not int or not 5 <= board_size <= 15:
            raise ValueError("棋盘大小 N 必须是 5～15 的整数。")
        if type(win_length) is not int or not 3 <= win_length <= board_size:
            raise ValueError("连珠数 K 必须满足 3 ≤ K ≤ N。")
        self.board_size = board_size
        self.win_length = win_length
        self.board = [[EMPTY] * board_size for _ in range(board_size)]
        self.current_player = BLACK
        self.winner = None
        self.result_reason = ""
        self.winning_cells = []
        self.history = []
        self.last_moves = {BLACK: None, WHITE: None}

    @property
    def finished(self):
        return self.winner is not None

    def validate_move(self, row, col):
        if self.finished:
            raise ValueError("本局已结束，请开始新对局。")
        if type(row) is not int or type(col) is not int:
            raise ValueError("落子坐标必须是整数。")
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            raise ValueError("落子坐标超出棋盘范围。")
        if self.board[row][col] != EMPTY:
            raise ValueError("该位置已经有棋子。")

    def play(self, row, col):
        self.validate_move(row, col)
        player = self.current_player
        self.board[row][col] = player
        move = Move(player, row, col)
        self.history.append(move)
        self.last_moves[player] = (row, col)
        self.winning_cells = winning_line(
            self.board, row, col, player, self.win_length
        )
        if self.winning_cells:
            self.winner = player
            self.result_reason = f"连成 {self.win_length} 子及以上"
        elif len(self.history) == self.board_size ** 2:
            self.winner = EMPTY
            self.result_reason = "棋盘已满"
        else:
            self.current_player = 3 - player
        return move

    def forfeit(self, player, reason):
        if not self.finished:
            self.winner = 3 - player
            self.result_reason = reason

    def snapshot(self):
        return [row[:] for row in self.board]
