"""Serial PUCT with learned leaf values. No rollout or candidate truncation."""

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Protocol

import numpy as np

from .game import State


class Evaluator(Protocol):
    def __call__(self, state: State) -> tuple[np.ndarray, float]:
        """Return all action logits and a value for state.to_play."""


class UniformEvaluator:
    """Rule/search testing only; no learned strength is implied."""

    def __call__(self, state):
        return np.zeros(len(state.cells), dtype=np.float64), 0.0


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 128
    c_puct: float = 1.5
    time_fraction: float = 0.85
    noise_fraction: float = 0.25
    dirichlet_alpha: float = 0.3

    def __post_init__(self):
        if type(self.simulations) is not int or self.simulations < 0:
            raise ValueError("simulations must be a nonnegative integer")
        if not math.isfinite(self.c_puct) or self.c_puct <= 0:
            raise ValueError("c_puct must be positive and finite")
        if not 0 < self.time_fraction <= 1 or not 0 <= self.noise_fraction <= 1:
            raise ValueError("Invalid time/noise fraction")
        if not math.isfinite(self.dirichlet_alpha) or self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be positive and finite")


@dataclass
class SearchStats:
    completed_simulations: int = 0
    evaluator_calls: int = 0
    expanded_nodes: int = 0
    terminal_evaluations: int = 0
    elapsed: float = 0.0
    timed_out: bool = False
    stop_reason: str = "simulation_limit"


@dataclass
class SearchResult:
    action: int
    visits: np.ndarray
    priors: np.ndarray
    q_values: np.ndarray
    stats: SearchStats

    def visit_policy(self, temperature=1.0):
        """A training target must come from actual completed simulations."""
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not self.visits.sum():
            raise ValueError("No completed visits: do not create a training target")
        policy = np.zeros_like(self.priors)
        if temperature == 0:
            policy[self.action] = 1.0
        else:
            active = self.visits > 0
            logs = np.log(self.visits[active].astype(np.float64))
            # Subtract before division to avoid overflow for very small tau.
            with np.errstate(over="ignore", under="ignore"):
                weights = np.exp((logs - logs.max()) / temperature)
            policy[active] = weights / weights.sum()
        return policy


@dataclass
class _Edge:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    child: "_Node | None" = None

    @property
    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class _Node:
    state: State
    edges: dict[int, _Edge] = field(default_factory=dict)
    visits: int = 0


class _Deadline(Exception):
    pass


class PUCT:
    """Each search builds a fresh tree; model updates cannot mix old statistics.

    Deadline checks cannot preempt an evaluator already running. The caller must
    bound single-inference latency; this core is not yet a hard-timeout AI adapter.
    """

    def __init__(self, evaluator: Evaluator, config=None, seed=0,
                 clock: Callable[[], float] = time.perf_counter):
        self.evaluator = evaluator
        self.config = config or SearchConfig()
        self.rng = np.random.default_rng(seed)
        self.clock = clock

    def _check(self, deadline):
        if self.clock() >= deadline:
            raise _Deadline

    def _expand(self, state, stats, deadline):
        self._check(deadline)
        stats.evaluator_calls += 1
        logits, value = self.evaluator(state)
        self._check(deadline)
        logits = np.asarray(logits, dtype=np.float64)
        value = float(value)
        if logits.shape != (len(state.cells),) or not np.isfinite(logits).all():
            raise ValueError("Evaluator must return finite logits for every board position")
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError("Evaluator value must be finite and in [-1, 1]")
        legal = state.legal_actions()
        scores = logits[list(legal)]
        with np.errstate(over="ignore", under="ignore"):
            probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        edges = {a: _Edge(float(p)) for a, p in zip(legal, probs)}
        self._check(deadline)
        return _Node(state, edges), value

    def _select(self, node):
        actions = list(node.edges)
        if node.visits == 0:
            scores = np.array([node.edges[a].prior for a in actions])
        else:
            scale = self.config.c_puct * math.sqrt(node.visits)
            scores = np.array([node.edges[a].q + scale * node.edges[a].prior
                               / (1 + node.edges[a].visits) for a in actions])
        tied = np.flatnonzero(scores == scores.max())
        return actions[int(self.rng.choice(tied))]

    def _simulate(self, root, stats, deadline):
        node, path = root, []
        pending = None
        while not node.state.terminal:
            self._check(deadline)
            action = self._select(node)
            edge = node.edges[action]
            path.append((node, edge))
            if edge.child is None:
                child_state = node.state.play(action)
                if child_state.terminal:
                    child, value = _Node(child_state), child_state.terminal_value()
                else:
                    child, value = self._expand(child_state, stats, deadline)
                pending = (edge, child)
                node = child
                break
            node = edge.child
        else:
            value = node.state.terminal_value()

        # Only completed leaf evaluations publish children and backup statistics.
        self._check(deadline)
        if pending is not None:
            pending[0].child = pending[1]
            if not node.state.terminal:
                stats.expanded_nodes += 1
        if node.state.terminal:
            stats.terminal_evaluations += 1
        for parent, edge in reversed(path):
            value = -value
            edge.visits += 1
            edge.value_sum += value
            parent.visits += 1
        stats.completed_simulations += 1

    def search(self, state, *, time_limit=None, add_root_noise=False):
        if state.terminal:
            raise ValueError("Search requires a nonterminal position")
        if time_limit is not None and (not math.isfinite(time_limit) or time_limit < 0):
            raise ValueError("time_limit must be finite and nonnegative")
        start = self.clock()
        deadline = math.inf if time_limit is None else start + time_limit * self.config.time_fraction
        stats = SearchStats()
        legal = state.legal_actions()
        root = _Node(state)
        priors = np.zeros(len(state.cells), dtype=np.float64)
        priors[list(legal)] = 1 / len(legal)
        try:
            if self.config.simulations:
                root, _ = self._expand(state, stats, deadline)
                stats.expanded_nodes = 1
                if add_root_noise:
                    noise = self.rng.dirichlet(np.full(len(legal), self.config.dirichlet_alpha))
                    epsilon = self.config.noise_fraction
                    for action, sample in zip(legal, noise):
                        edge = root.edges[action]
                        edge.prior = (1 - epsilon) * edge.prior + epsilon * float(sample)
                for action, edge in root.edges.items():
                    priors[action] = edge.prior
                for _ in range(self.config.simulations):
                    self._simulate(root, stats, deadline)
        except _Deadline:
            stats.timed_out, stats.stop_reason = True, "time_limit"
        visits = np.zeros(len(state.cells), dtype=np.int64)
        q_values = np.zeros(len(state.cells), dtype=np.float64)
        for action, edge in root.edges.items():
            visits[action], q_values[action] = edge.visits, edge.q
        criterion = visits if visits.sum() else priors
        choices = np.array(legal)[criterion[list(legal)] == criterion[list(legal)].max()]
        action = int(self.rng.choice(choices))
        stats.elapsed = self.clock() - start
        return SearchResult(action, visits, priors, q_values, stats)
