"""Exact one-move tactics for arbitrary supported N/K; no learned thresholds."""

from functools import lru_cache
import numpy as np


@lru_cache(maxsize=88)
def segments(n, k):
    rows = []
    for r in range(n):
        for c in range(n):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= r+(k-1)*dr < n and 0 <= c+(k-1)*dc < n:
                    rows.append([(r+i*dr)*n+c+i*dc for i in range(k)])
    result = np.asarray(rows, dtype=np.int64)
    result.flags.writeable = False
    return result


def winning_actions(state):
    lines = segments(state.board_size, state.win_length)
    values = np.asarray(state.cells)[lines]
    empty = values == 0
    one_hole = empty.sum(axis=1) == 1
    return {p: tuple(int(a) for a in np.unique(lines[mask][empty[mask]]))
            for p in (1, 2)
            for mask in [one_hole & ((values == p).sum(axis=1) == state.win_length-1)]}


def tactical_actions(state):
    if state.terminal:
        raise ValueError("Tactics requires a nonterminal position")
    wins = winning_actions(state)
    if wins[state.to_play]:
        return wins[state.to_play], "win", 1.0
    opponent = wins[3-state.to_play]
    if len(opponent) == 1:
        return opponent, "block", None
    if len(opponent) > 1:
        return state.legal_actions(), "forced_loss", -1.0
    return state.legal_actions(), "quiet", None
