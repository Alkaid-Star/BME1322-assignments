"""PUCT v3: exact forks, bounded root proofs, and cached proven leaf values."""

from dataclasses import dataclass
import math
import numpy as np

from .mcts import PUCT, SearchStats, SearchResult, _Node, _Edge, _Deadline
from .tactics_v3 import ThreatScan, ProofBudget, ProofLimit, immediate_decision, root_decision


@dataclass
class ThreatStats(SearchStats):
    proven_evaluations: int = 0
    root_proof_nodes: int = 0
    root_pruned_moves: int = 0
    root_proof_complete: bool = False


@dataclass
class ThreatResult(SearchResult):
    root_tactic: str = 'quiet'
    proof_line: tuple = ()


@dataclass
class ProvenNode(_Node):
    proven_value: float | None = None


class ThreatPUCT(PUCT):
    def __init__(self, *args, proof_nodes=1024, proof_seconds=0.10, **kwargs):
        super().__init__(*args, **kwargs)
        if type(proof_nodes) is not int or proof_nodes < 0 or not math.isfinite(proof_seconds) or proof_seconds < 0:
            raise ValueError('Invalid proof budget')
        self.proof_nodes, self.proof_seconds = proof_nodes, proof_seconds

    def _make_node(self, state, stats, deadline, decision):
        self._check(deadline)
        if decision.value is not None:
            edges = {a: _Edge(1/len(decision.actions)) for a in decision.actions}
            return ProvenNode(state, edges, proven_value=decision.value), decision.value
        node, value = super()._expand(state, stats, deadline)
        edges = {a: node.edges[a] for a in decision.actions}
        mass = sum(edge.prior for edge in edges.values())
        for edge in edges.values():
            edge.prior = edge.prior/mass if mass > 0 else 1/len(edges)
        return ProvenNode(state, edges), value

    def _expand(self, state, stats, deadline):
        self._check(deadline)
        decision = immediate_decision(state)
        return self._make_node(state, stats, deadline, decision)

    def _simulate(self, root, stats, deadline):
        node, path, pending = root, [], None
        while not node.state.terminal:
            self._check(deadline)
            if node is not root and node.proven_value is not None:
                value = node.proven_value
                break
            action = self._select(node)
            edge = node.edges[action]
            path.append((node, edge))
            if edge.child is None:
                state = node.state.play(action)
                if state.terminal:
                    child, value = ProvenNode(state), state.terminal_value()
                else:
                    child, value = self._expand(state, stats, deadline)
                pending, node = (edge, child), child
                break
            node = edge.child
        else:
            value = node.state.terminal_value()
        self._check(deadline)
        if pending:
            pending[0].child = pending[1]
            if not node.state.terminal:
                stats.expanded_nodes += 1
        if node.state.terminal:
            stats.terminal_evaluations += 1
        elif node.proven_value is not None:
            stats.proven_evaluations += 1
        for parent, edge in reversed(path):
            value = -value
            edge.visits += 1
            edge.value_sum += value
            parent.visits += 1
        stats.completed_simulations += 1

    def search(self, state, *, time_limit=None, add_root_noise=False):
        if state.terminal:
            raise ValueError('Search requires a nonterminal position')
        if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
            raise ValueError('time_limit must be finite and nonnegative')
        start = self.clock()
        deadline = math.inf if time_limit is None else start+time_limit*self.config.time_fraction
        # The bounded immediate scan supplies a legal tactical fallback even at zero time.
        scan = ThreatScan(state)
        decision = immediate_decision(state, scan)
        stats = ThreatStats()
        proof_deadline = math.inf if time_limit is None else min(deadline, start+self.proof_seconds, start+time_limit*.15)
        def check_proof():
            if self.clock() >= proof_deadline:
                raise ProofLimit
        budget = ProofBudget(self.proof_nodes, check_proof)
        try:
            decision, complete = root_decision(state, budget=budget, base=decision, scan=scan)
            stats.root_proof_complete = complete
        except ProofLimit:
            # No completed root proof was returned: keep the immediate fallback.
            pass
        stats.root_proof_nodes = budget.nodes
        allowed = decision.actions
        stats.root_pruned_moves = len(state.legal_actions())-len(allowed)
        priors = np.zeros(len(state.cells), dtype=np.float64)
        priors[list(allowed)] = 1/len(allowed)
        root = ProvenNode(state)
        try:
            if self.config.simulations:
                root, _ = self._make_node(state, stats, deadline, decision)
                stats.expanded_nodes = 1
                if add_root_noise:
                    noise = self.rng.dirichlet(np.full(len(allowed), self.config.dirichlet_alpha))
                    for a, sample in zip(allowed, noise):
                        edge = root.edges[a]
                        edge.prior = (1-self.config.noise_fraction)*edge.prior+self.config.noise_fraction*float(sample)
                priors.fill(0)
                for a, edge in root.edges.items():
                    priors[a] = edge.prior
                for _ in range(self.config.simulations):
                    self._simulate(root, stats, deadline)
        except _Deadline:
            stats.timed_out, stats.stop_reason = True, 'time_limit'
        visits = np.zeros(len(state.cells), dtype=np.int64)
        q_values = np.zeros(len(state.cells), dtype=np.float64)
        for a, edge in root.edges.items():
            visits[a], q_values[a] = edge.visits, edge.q
        criterion = visits if visits.sum() else priors
        choices = np.asarray(allowed)[criterion[list(allowed)] == criterion[list(allowed)].max()]
        action = int(self.rng.choice(choices))
        stats.elapsed = self.clock()-start
        return ThreatResult(action, visits, priors, q_values, stats, decision.reason, decision.witness)
