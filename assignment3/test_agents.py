"""Independent small examples for algorithm semantics, not grading thresholds.

Run from the repository root:
    python -m unittest discover -s assignment3 -p test_agents.py -v
"""

import unittest

from model_based import ModelBasedAgent
from q_learning import QLearningAgent


class ModelTests(unittest.TestCase):
    def test_counts_mean_and_unseen_pair(self):
        agent = ModelBasedAgent(["x", "y", "z"], ["a", "b"])
        agent.learn_model([[('x', 'a', 2, 'y', False), ('x', 'a', -1, 'z', True)],
                           [('x', 'a', 5, 'y', False)]])
        self.assertEqual(agent.get_transition("x", "a"), {"x": 0, "y": 2 / 3, "z": 1 / 3})
        self.assertEqual(agent.get_reward("x", "a"), 2)
        self.assertEqual(agent.get_reward("z", "b"), 0)
        self.assertEqual(agent.get_transition("z", "b"), dict.fromkeys(["x", "y", "z"], 1 / 3))

    def test_fitting_resets_and_returned_distribution_is_copy(self):
        agent = ModelBasedAgent(["x"], ["a"])
        agent.learn_model([[('x', 'a', 3, 'x', False)]])
        dist = agent.get_transition("x", "a")
        dist["x"] = 0
        self.assertEqual(agent.get_transition("x", "a")["x"], 1)
        agent.learn_model([])
        self.assertEqual(agent.get_reward("x", "a"), 0)
        self.assertEqual(agent.visit_counts["x"]["a"], 0)

    def test_synchronous_sweep(self):
        agent = ModelBasedAgent(["y", "x"], ["a"], gamma=0.5)
        agent.learn_model([[('y', 'a', 2, 'y', False), ('x', 'a', 0, 'y', False)]])
        agent.run_value_iteration(max_iterations=1)
        self.assertEqual(agent.get_value("y"), 2)
        self.assertEqual(agent.get_value("x"), 0)  # In-place scanning would give 1.
        agent.run_value_iteration(max_iterations=1)
        self.assertEqual(agent.get_value("y"), 3)
        self.assertEqual(agent.get_value("x"), 1)

    def test_known_discounted_solution(self):
        agent = ModelBasedAgent(["x"], ["a"], gamma=0.9)
        agent.learn_model([[('x', 'a', 2, 'x', False)]])
        agent.run_value_iteration(theta=1e-10)
        self.assertAlmostEqual(agent.get_value("x"), 20, places=8)

    def test_terminal_boundary_and_initial_b1_action(self):
        agent = ModelBasedAgent(["B1", "B3"], ["w", "g"], gamma=0.9)
        agent.learn_model([[('B1', 'w', -10, 'B1', True)],
                           [('B1', 'g', 1, 'B3', False)],
                           [('B3', 'w', -10, 'B1', True)],
                           [('B3', 'g', -10.5, 'B1', True)]])
        agent.run_value_iteration()
        self.assertEqual(agent.get_value("B1"), 0)
        self.assertEqual(agent.get_value("B3"), -10)
        self.assertEqual(agent.get_policy("B1"), "g")

    def test_course_tie_breaking_with_permuted_actions(self):
        agent = ModelBasedAgent(["B1", "B2"], ["i2", "i1", "g", "w"])
        self.assertEqual(agent.get_policy("B2"), "w")


class QTests(unittest.TestCase):
    def test_zero_initialization_and_numeric_update(self):
        agent = QLearningAgent(["x", "y"], ["a", "b"], gamma=0.9, alpha=0.5)
        self.assertEqual(agent.get_q_value("x", "a"), 0)
        agent.update("y", "b", 4, "x", True)  # Q(y,b) = 2.
        agent.update("x", "a", 1, "y", False)
        self.assertAlmostEqual(agent.get_q_value("x", "a"), 1.4)
        agent.update("x", "a", 1, "y", False)
        self.assertAlmostEqual(agent.get_q_value("x", "a"), 2.1)

    def test_any_done_masks_bootstrap_including_time_limit(self):
        agent = QLearningAgent(["B1", "B3"], ["w"], alpha=1)
        agent.update("B3", "w", 100, "B3", True)
        agent.update("B1", "w", -10, "B3", True)
        self.assertEqual(agent.get_q_value("B1", "w"), -10)
        agent.update("B3", "w", 1, "B3", True)  # Non-B1 truncation.
        self.assertEqual(agent.get_q_value("B3", "w"), 1)

    def test_learn_order_exactly_once_and_no_action_sampling(self):
        data = [[('x', 'a', 2, 'x', True), ('x', 'a', -2, 'x', True)],
                [('x', 'a', 4, 'x', True)]]
        agent = QLearningAgent(["x"], ["a"], alpha=0.5, seed=12)
        initial_rng = agent.rng.getstate()
        def forbidden(*args):
            self.fail("offline learn sampled an action")
        agent.select_action = forbidden
        agent.learn(data, mode="decay")
        self.assertEqual(agent.get_q_value("x", "a"), 1.75)
        self.assertEqual(agent.rng.getstate(), initial_rng)
        self.assertEqual(agent.epsilon, 0.3)

    def test_modes_do_not_change_offline_results(self):
        data = [[('x', 'a', 2, 'x', False), ('x', 'b', 1, 'x', True)]]
        a = QLearningAgent(["x"], ["a", "b"], seed=0)
        b = QLearningAgent(["x"], ["a", "b"], seed=1)
        a.learn(data, mode="fixed")
        b.learn(data, mode="decay")
        self.assertEqual(a.q, b.q)

    def test_online_schedule_floor_and_reproducibility(self):
        a = QLearningAgent(["x"], ["w", "g"], seed=1)
        b = QLearningAgent(["x"], ["w", "g"], seed=1)
        self.assertEqual([a.select_action("x") for _ in range(100)],
                         [b.select_action("x") for _ in range(100)])
        for _ in range(2000):
            a.decay_epsilon()
        self.assertEqual(a.epsilon, 0.05)

    def test_initial_b1_can_learn_outgoing_action(self):
        agent = QLearningAgent(["B1", "B3"], ["i2", "i1", "g", "w"], alpha=1)
        self.assertEqual(agent.get_policy("B1"), "w")
        agent.update("B1", "g", 1, "B3", False)
        self.assertEqual(agent.get_policy("B1"), "g")


if __name__ == "__main__":
    unittest.main()
