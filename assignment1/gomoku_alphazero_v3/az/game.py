"""Immutable search positions. to_play switches even after a terminal move."""

from dataclasses import dataclass


def _wins(cells, n, k, action, player):
    row, col = divmod(action, n)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = 1
        for sign in (-1, 1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < n and 0 <= c < n and cells[r * n + c] == player:
                length += 1
                r, c = r + sign * dr, c + sign * dc
        if length >= k:
            return True
    return False


@dataclass(frozen=True, slots=True)
class State:
    """Use new/from_board/from_game/play to construct validated positions.

    winner is None while playing, 0 for a draw, otherwise the winning color.
    Snapshot validation checks counts/winners, not the existence of every
    historical move ordering. An unknown last move is encoded as an empty plane.
    """

    board_size: int
    win_length: int
    cells: tuple[int, ...]
    to_play: int = 1
    last_move: int | None = None
    winner: int | None = None

    @classmethod
    def new(cls, board_size=5, win_length=3):
        cls._validate_rules(board_size, win_length)
        return cls(board_size, win_length, (0,) * (board_size * board_size))

    @staticmethod
    def _validate_rules(n, k):
        if type(n) is not int or type(k) is not int or not (5 <= n and 3 <= k <= n):
            raise ValueError("Expected integer N >= 5 and 3 <= K <= N")

    @classmethod
    def from_board(cls, board, win_length, to_play, last_move=None):
        n = len(board)
        cls._validate_rules(n, win_length)
        if any(len(row) != n for row in board):
            raise ValueError("Board must be square")
        cells = tuple(cell for row in board for cell in row)
        if any(type(cell) is not int or cell not in (0, 1, 2) for cell in cells):
            raise ValueError("Board entries must be Python integers 0, 1 or 2")
        black, white = cells.count(1), cells.count(2)
        if black not in (white, white + 1):
            raise ValueError("Stone counts violate alternating play")
        expected = 1 if black == white else 2
        if type(to_play) is not int or to_play != expected:
            raise ValueError("to_play must be the next player, including at terminal states")
        if last_move is not None:
            if (type(last_move) is not int or not 0 <= last_move < n * n
                    or cells[last_move] != 3 - to_play):
                raise ValueError("last_move must identify the previous player's stone")
        winners = {p for a, p in enumerate(cells) if p and _wins(cells, n, win_length, a, p)}
        if len(winners) > 1 or (winners and next(iter(winners)) != 3 - to_play):
            raise ValueError("Winner is inconsistent with alternating play")
        winner = next(iter(winners)) if winners else (0 if 0 not in cells else None)
        if winners and last_move is not None:
            before = list(cells)
            before[last_move] = 0
            if any(p and _wins(before, n, win_length, a, p) for a, p in enumerate(before)):
                raise ValueError("The position was already won before last_move")
        return cls(n, win_length, cells, to_play, last_move, winner)

    @classmethod
    def from_game(cls, game):
        last = game.history[-1] if game.history else None
        # GomokuGame keeps current_player at the last mover in terminal states.
        to_play = 3 - last.player if last else 1
        action = last.row * game.board_size + last.col if last else None
        state = cls.from_board(game.board, game.win_length, to_play, action)
        if state.winner != game.winner:
            raise ValueError("Forfeits and inconsistent game snapshots are not rule terminals")
        return state

    @property
    def terminal(self):
        return self.winner is not None

    def legal_actions(self):
        return () if self.terminal else tuple(i for i, p in enumerate(self.cells) if p == 0)

    def terminal_value(self):
        if not self.terminal:
            raise ValueError("Nonterminal positions have no exact value")
        return 0.0 if self.winner == 0 else (1.0 if self.winner == self.to_play else -1.0)

    def play(self, action):
        if self.terminal:
            raise ValueError("Cannot play after game over")
        if type(action) is not int or not 0 <= action < len(self.cells) or self.cells[action]:
            raise ValueError("Action must be an empty, in-bounds Python integer index")
        cells = list(self.cells)
        cells[action] = self.to_play
        winner = self.to_play if _wins(cells, self.board_size, self.win_length, action, self.to_play) else None
        if winner is None and 0 not in cells:
            winner = 0
        return State(self.board_size, self.win_length, tuple(cells), 3 - self.to_play, action, winner)

    def board(self):
        n = self.board_size
        return [list(self.cells[r * n:(r + 1) * n]) for r in range(n)]
