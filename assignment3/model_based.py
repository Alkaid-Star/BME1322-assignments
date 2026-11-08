"""Count-based model learning and synchronous value iteration (standard library).

Only supplied experience is used. This module never imports the simulator.
"""


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or not self.actions:
            raise ValueError("states and actions must be nonempty")
        if len(set(self.states)) != len(self.states) or len(set(self.actions)) != len(self.actions):
            raise ValueError("state and action names must be unique")
        if not 0 <= gamma < 1:
            raise ValueError("gamma must be in [0, 1)")
        self.gamma = float(gamma)
        # The course order is also the deterministic tie-breaking order.
        course_order = [a for a in ("w", "g", "i1", "i2") if a in self.actions]
        self._action_order = course_order + [a for a in self.actions if a not in course_order]
        self._terminal = {"B1"} & set(self.states)
        self.learn_model([])

    def learn_model(self, episodes: list):
        """Fit fresh empirical P/R; unseen pairs receive uniform P and zero R."""
        self.visit_counts = {s: {a: 0 for a in self.actions} for s in self.states}
        counts = {s: {a: {ns: 0 for ns in self.states} for a in self.actions}
                  for s in self.states}
        reward_sums = {s: {a: 0.0 for a in self.actions} for s in self.states}
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.visit_counts[state][action] += 1
                counts[state][action][next_state] += 1
                reward_sums[state][action] += float(reward)
        self.transitions = {}
        self.rewards = {}
        for state in self.states:
            self.transitions[state] = {}
            self.rewards[state] = {}
            for action in self.actions:
                n = self.visit_counts[state][action]
                self.transitions[state][action] = {
                    ns: counts[state][action][ns] / n if n else 1.0 / len(self.states)
                    for ns in self.states
                }
                self.rewards[state][action] = reward_sums[state][action] / n if n else 0.0
        self.values = {s: 0.0 for s in self.states}
        self.iterations = 0
        self.last_delta = 0.0

    def _action_value(self, state, action, values):
        # V(B1)=0: rewards for entering B1 are already included in R_hat.
        continuation = sum(prob * values[ns]
                           for ns, prob in self.transitions[state][action].items()
                           if ns not in self._terminal)
        return self.rewards[state][action] + self.gamma * continuation

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        if theta <= 0 or max_iterations < 0:
            raise ValueError("theta must be positive and max_iterations nonnegative")
        self.iterations = 0
        for _ in range(max_iterations):
            old_values = self.values
            # Every entry in this sweep uses the SAME previous value vector.
            new_values = {
                s: 0.0 if s in self._terminal else
                max(self._action_value(s, a, old_values) for a in self._action_order)
                for s in self.states
            }
            self.last_delta = max(abs(new_values[s] - old_values[s]) for s in self.states)
            self.values = new_values
            self.iterations += 1
            if self.last_delta < theta:
                break

    def get_transition(self, state, action) -> dict:
        return dict(self.transitions[state][action])

    def get_reward(self, state, action) -> float:
        return float(self.rewards[state][action])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_action_value(self, state, action) -> float:
        """Planning Q value, also useful for explaining a policy choice."""
        return float(self._action_value(state, action, self.values))

    def get_policy(self, state):
        # Even reset()->B1 requires an initial action. Use its fitted outgoing
        # model here, while its continuation value remains the terminal zero.
        return max(self._action_order, key=lambda a: self._action_value(state, a, self.values))
