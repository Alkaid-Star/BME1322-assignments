"""Exact forks and bounded forcing lines for all supported N/K rules."""

from dataclasses import dataclass
import numpy as np

from .tactics_v2 import segments


class ProofLimit(Exception):
    """An unfinished proof is unknown, never a proof of safety or loss."""


class ProofBudget:
    def __init__(self, limit=1024, check=None):
        if type(limit) is not int or limit < 0:
            raise ValueError('Proof node limit must be a nonnegative integer')
        self.limit, self.check, self.nodes = limit, check, 0

    def enter(self):
        if self.check:
            self.check()
        if self.nodes >= self.limit:
            raise ProofLimit
        self.nodes += 1


class ThreatScan:
    def __init__(self, state):
        if state.terminal:
            raise ValueError('Threat scan requires a nonterminal state')
        self.state = state
        self.lines = segments(state.board_size, state.win_length)
        self.values = np.asarray(state.cells)[self.lines]
        self.empty = self.values == 0
        self.holes = self.empty.sum(axis=1)
        self.counts = {p: (self.values == p).sum(axis=1) for p in (1, 2)}
        self.wins = {p: tuple(map(int, np.unique(self.lines[mask][self.empty[mask]])))
                     for p in (1, 2)
                     for mask in [(self.holes == 1) & (self.counts[p] == state.win_length-1)]}

    def pairs(self, player):
        mask = (self.holes == 2) & (self.counts[player] == self.state.win_length-2)
        return self.lines[mask][self.empty[mask]].reshape(-1, 2)

    def forks(self, player):
        """Moves creating >=2 winning holes, with no immediate defender win.

        Can inspect either color counterfactually; no illegal turn is played.
        Immediate wins themselves are returned separately by self.wins.
        """
        existing, opponent = set(self.wins[player]), set(self.wins[3-player])
        additions = {}
        for pair in self.pairs(player):
            a, b = map(int, pair)
            additions.setdefault(a, set()).add(b)
            additions.setdefault(b, set()).add(a)
        candidates = self.state.legal_actions() if len(existing) >= 2 else sorted(additions)
        result = {}
        for action in candidates:
            holes = (existing | additions.get(action, set()))-{action}
            if action not in existing and not opponent-{action} and len(holes) >= 2:
                result[action] = tuple(sorted(holes))
        return result

    def forcing_candidates(self, player):
        return tuple(map(int, np.unique(self.pairs(player))))


@dataclass(frozen=True)
class Decision:
    actions: tuple
    reason: str
    value: float | None = None
    witness: tuple = ()


def immediate_decision(state, scan=None):
    scan = scan or ThreatScan(state)
    player = state.to_play
    if scan.wins[player]:
        return Decision(scan.wins[player], 'win', 1.)
    threats = scan.wins[3-player]
    if len(threats) > 1:
        return Decision(state.legal_actions(), 'forced_loss', -1.)
    forks = scan.forks(player)
    if forks:
        # The fork definition already excludes a defender's immediate win.
        return Decision(tuple(forks), 'fork_win', 1.)
    if threats:
        return Decision(threats, 'block')
    return Decision(state.legal_actions(), 'quiet')


def forcing_win(state, max_attacks=3, *, budget=None, scan=None):
    """Prove only forcing lines (up to five plies at max_attacks=3).

    A single threat forces the only block unless the defender can win now.
    A fork proves a win after any one reply. No heuristic value is a proof.
    """
    if max_attacks < 1 or state.terminal:
        return None
    if budget is not None:
        budget.enter()
    scan = scan or ThreatScan(state)
    player = state.to_play
    if scan.wins[player]:
        a = scan.wins[player][0]
        return Decision((a,), 'win', 1., (a,))
    if max_attacks >= 2:
        forks = scan.forks(player)
        if forks:
            a = next(iter(forks))
            return Decision((a,), 'fork_win', 1., (a,))
    if max_attacks < 3 or len(scan.wins[3-player]) > 1:
        return None
    candidates = scan.wins[3-player] or scan.forcing_candidates(player)
    for action in candidates:
        if budget is not None:
            budget.enter()
        child = state.play(action)
        if child.terminal:
            continue
        reply = ThreatScan(child)
        if reply.wins[child.to_play] or len(reply.wins[player]) != 1:
            continue
        forced_block = reply.wins[player][0]
        after = child.play(forced_block)
        proof = forcing_win(after, max_attacks-1, budget=budget)
        if proof:
            return Decision((action,), 'forcing_win', 1., (action, forced_block)+proof.witness)
    return None


def root_decision(state, *, budget=None, max_attacks=3, base=None, scan=None):
    """Exclude only moves with an exact losing reply; preserve unknown moves."""
    scan = scan or ThreatScan(state)
    base = base or immediate_decision(state, scan)
    if base.value is not None:
        return base, True
    proof = forcing_win(state, max_attacks, budget=budget, scan=scan)
    if proof:
        return proof, True
    opponent = 3-state.to_play
    if not scan.forcing_candidates(opponent) and not scan.wins[opponent]:
        return base, True
    remaining = list(base.actions)
    rejected = set()
    try:
        for action in base.actions:
            child = state.play(action)
            if not child.terminal and forcing_win(child, max_attacks, budget=budget):
                rejected.add(action)
    except ProofLimit:
        remaining = [a for a in remaining if a not in rejected]
        # At least the interrupted/unchecked action remains; no false all-lost.
        return Decision(tuple(remaining), 'defend_forcing' if rejected else base.reason), False
    remaining = [a for a in remaining if a not in rejected]
    if not remaining:
        return Decision(base.actions, 'forcing_loss', -1.), True
    return Decision(tuple(remaining), 'defend_forcing' if rejected else base.reason), True
