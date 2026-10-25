"""Focused probability, protocol, and data-integrity checks (no MNIST needed)."""

import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bayes_net import (
    CLASS_NODE, FEATURE_NAMES, N_STATES, PARENTS, BayesNetClassifier,
    discretize_features, extract_continuous_features, extract_features,
    learn_bin_edges, validate_structure,
)
from main import classification_metrics, read_idx
from naive_bayes import NaiveBayesClassifier


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((4, 784), dtype=np.uint8)
        self.X[:2, 0] = 255
        self.X[2, 1] = 255
        self.y = np.array([0, 0, 1, 1])

    def test_bernoulli_counts_and_joint_score(self):
        model = NaiveBayesClassifier().fit(self.X, self.y)
        self.assertAlmostEqual(np.exp(model.feature_log_prob_[0, 0]), 3 / 4)
        self.assertAlmostEqual(np.exp(model.feature_log_prob_[1, 1]), 1 / 2)
        self.assertAlmostEqual(np.exp(model.class_log_prior_[0]), 3 / 14)
        # One ink pixel, 783 background pixels; both likelihood terms count.
        expected = np.log(3 / 14) + np.log(3 / 4) + 783 * np.log(3 / 4)
        self.assertAlmostEqual(model.decision_function(self.X[:1])[0, 0], expected)

    def test_network_cpt_against_direct_counting(self):
        rng = np.random.default_rng(21)
        X = np.zeros((30, 28, 28), dtype=np.uint8)
        for image in X:
            image[rng.random((28, 28)) < rng.uniform(0.01, 0.7)] = 255
        y = np.arange(len(X)) % 3
        model = BayesNetClassifier(alpha=0.5).fit(X.reshape(-1, 784), y)
        features = model.transform(X)
        for label in range(10):
            expected = np.log(((y == label).sum() + 0.5) / (len(y) + 5))
            for index, parents in enumerate(PARENTS):
                rows = np.ones(len(y), dtype=bool)
                for parent in parents:
                    rows &= (y == label) if parent == CLASS_NODE else (features[:, parent] == features[0, parent])
                observed_count = (rows & (features[:, index] == features[0, index])).sum()
                expected += np.log((observed_count + 0.5) / (rows.sum() + 0.5 * model.n_states_[index]))
                np.testing.assert_allclose(np.exp(model.log_cpt_[index]).sum(axis=-1), 1)
            self.assertAlmostEqual(model.decision_function(X[:1])[0, label], expected)
        # Absent classes and never-observed parent configurations stay uniform.
        for index, table in enumerate(model.log_cpt_):
            if CLASS_NODE in PARENTS[index]:
                shape = tuple(10 if p == CLASS_NODE else int(model.n_states_[p]) for p in PARENTS[index]) + (int(model.n_states_[index]),)
                missing = np.take(table.reshape(shape), 9, axis=PARENTS[index].index(CLASS_NODE))
                np.testing.assert_allclose(np.exp(missing), 1 / model.n_states_[index])

    def test_dag_contract(self):
        self.assertEqual(len(FEATURE_NAMES), 12)
        self.assertTrue(np.all((N_STATES >= 2) & (N_STATES <= 5)))
        self.assertGreaterEqual(sum(sum(p != CLASS_NODE for p in parents) for parents in PARENTS), 2)
        order = validate_structure(PARENTS)
        for child, parents in enumerate(PARENTS):
            self.assertLessEqual(len(parents), 2)  # Y is explicit if present.
            self.assertTrue(all(p == CLASS_NODE or order.index(p) < order.index(child) for p in parents))
        self.assertTrue(all(CLASS_NODE in parents for parents in PARENTS))

    def test_cycle_and_parent_limit_rejected(self):
        cyclic = list(PARENTS)
        cyclic[0] = (CLASS_NODE, 6)
        with self.assertRaises(ValueError):
            validate_structure(cyclic)
        too_many = list(PARENTS)
        too_many[0] = (CLASS_NODE, 9, 10)
        with self.assertRaises(ValueError):
            validate_structure(too_many)

    def test_class_independent_leaf_cancels_from_posterior(self):
        model = BayesNetClassifier()
        model.parents_ = ((CLASS_NODE,),) * 11 + ((0, 1),)
        model.fit(self.X, self.y)
        before = model.predict_proba(self.X)
        scores_before = model.decision_function(self.X)
        # Changing a class-independent leaf changes each class's joint score
        # equally, and hence cannot change the normalized posterior.
        distribution = np.array([0.2, 0.3, 0.5])
        model.log_cpt_[-1] = np.log(np.broadcast_to(distribution, model.log_cpt_[-1].shape)).copy()
        difference = model.decision_function(self.X) - scores_before
        np.testing.assert_allclose(np.ptp(difference, axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(model.predict_proba(self.X), before)

    def test_observed_context_affects_class_conditional_child(self):
        # F0 has no Y parent but is a co-parent of Y's child F1.  Its observed
        # state must therefore be able to change the class posterior.
        model = BayesNetClassifier()
        model.parents_ = ((), (CLASS_NODE, 0)) + ((CLASS_NODE,),) * 10
        features = np.zeros((40, 12), dtype=np.int64)
        labels = np.repeat([0, 1], 20)
        features[:, 0] = np.tile(np.repeat([0, 1], 10), 2)
        features[:, 1] = features[:, 0] ^ labels
        model._fit_features(features, labels)
        observed = np.zeros((2, 12), dtype=np.int64)
        observed[1, 0] = 1
        np.testing.assert_array_equal(model._score_features(observed).argmax(axis=1), [0, 1])

    def test_feature_meanings_and_empty_images(self):
        images = np.zeros((3, 28, 28), dtype=np.uint8)
        images[1, :9, :9] = 255
        images[2] = 255
        features = extract_continuous_features(images)
        self.assertEqual(features.shape, (3, 12))
        np.testing.assert_array_equal(features[0, :9], 0)
        np.testing.assert_array_equal(features[0, 9:], [0, 1, 0])
        np.testing.assert_array_equal(features[1, :9], 1)  # Solid ink bounding box.
        np.testing.assert_array_equal(features[1, 10:], [1, 0])
        np.testing.assert_array_equal(features[2, :9], 1)
        np.testing.assert_array_equal(features[2, 10:], [1, 0])
        self.assertEqual(extract_features(np.empty((0, 784))).shape, (0, 12))

    def test_hole_counts_and_background_connectivity(self):
        images = np.zeros((4, 28, 28), dtype=np.uint8)
        images[1, 3:20, 4:20] = 255
        images[1, 6:17, 7:17] = 0
        images[2] = images[1]
        images[2, 11, 7:17] = 255  # A bridge makes two holes.
        images[3, :, 0] = 255  # Border-touching ink does not split exterior.
        np.testing.assert_array_equal(extract_continuous_features(images)[:, 11], [0, 1, 2, 0])
        diagonal = np.zeros((1, 28, 28), dtype=np.uint8)
        diagonal[0, 10:13, 10:13] = 255
        diagonal[0, 11, 11] = diagonal[0, 10, 10] = 0
        # The center is 4-disconnected from exterior despite a diagonal gap.
        self.assertEqual(extract_continuous_features(diagonal)[0, 11], 1)

    def test_bbox_translation_invariance(self):
        image = np.zeros((1, 28, 28), dtype=np.uint8)
        image[0, 3:14, 5] = 255
        image[0, 12:14, 5:16] = 255
        moved = np.roll(image, (5, 4), axis=(1, 2))
        np.testing.assert_allclose(extract_continuous_features(image), extract_continuous_features(moved))

    def test_quantile_ties_and_natural_states(self):
        raw = np.zeros((100, 12))
        raw[80:, :11] = np.linspace(0.1, 1, 20)[:, None]
        raw[:, 11] = np.arange(100) % 3
        for strategy in ("quantile", "zero_aware"):
            edges = learn_bin_edges(raw, 4, strategy, natural_holes=True)
            features = discretize_features(raw, edges)
            for index, edge in enumerate(edges):
                self.assertTrue(np.all(np.diff(edge) > 0))
                self.assertLessEqual(len(edge) + 1, 4)
                self.assertGreaterEqual(len(edge) + 1, 2)
                self.assertTrue(np.all(features[:80, index] == features[0, index]) if index < 11 else True)
            np.testing.assert_array_equal(features[:, 11], raw[:, 11])
        binary = np.zeros((100, 12))
        binary[-1] = 1
        learn_bin_edges(binary, 3, "zero_aware")  # A single distinct positive value.

    def test_thresholds_reused_without_batch_leakage(self):
        rng = np.random.default_rng(71)
        X = (rng.random((30, 784)) > np.linspace(.1, .95, 30)[:, None]).astype(np.uint8) * 255
        y = np.arange(30) % 10
        model = BayesNetClassifier().fit(X, y)
        original = [edge.copy() for edge in model.bin_edges_]
        one = model.predict_proba(X[:1])
        whole = model.predict_proba(X)
        np.testing.assert_allclose(one, whole[:1])
        np.testing.assert_array_equal(model.transform(X), extract_features(X, model.bin_edges_))
        for before, after in zip(original, model.bin_edges_):
            np.testing.assert_array_equal(before, after)
        other = BayesNetClassifier().fit(np.zeros_like(X), y)
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(original, other.bin_edges_)))
        # Fitting another model cannot mutate the first model's thresholds.
        for before, after in zip(original, model.bin_edges_):
            np.testing.assert_array_equal(before, after)

    def test_protocol_shapes_and_probability_normalization(self):
        for classifier in (NaiveBayesClassifier, BayesNetClassifier):
            model = classifier()
            self.assertIs(model.fit(self.X, self.y), model)
            prediction = model.predict(self.X)
            self.assertEqual(prediction.shape, (4,))
            self.assertTrue(np.issubdtype(prediction.dtype, np.integer))
            probabilities = model.predict_proba(self.X)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)
            np.testing.assert_allclose(np.exp(model.predict_log_proba(self.X)), probabilities)
            np.testing.assert_array_equal(model.predict(self.X.reshape(-1, 28, 28)), prediction)
            self.assertEqual(model.predict(np.empty((0, 784))).shape, (0,))
            self.assertEqual(model.predict_proba(np.empty((0, 784))).shape, (0, 10))

    def test_reject_invalid_inputs(self):
        for classifier in (NaiveBayesClassifier, BayesNetClassifier):
            for alpha in (0, -1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    classifier(alpha)
            with self.assertRaises(RuntimeError):
                classifier().predict(self.X)
            for invalid_y in ([-1, 0, 1, 1], [0.2, 0, 1, 1], [[0], [0], [1], [1]], []):
                with self.assertRaises(ValueError):
                    classifier().fit(self.X, invalid_y)
            for invalid_X in (np.zeros((4, 783)), np.full((4, 784), np.nan),
                              np.full((4, 784), -1), np.full((4, 784), 256)):
                with self.assertRaises(ValueError):
                    classifier().fit(invalid_X, self.y)

    def test_metrics_with_hand_computed_example(self):
        metrics = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_precision"], (1 + 2 / 3) / 10)
        self.assertAlmostEqual(metrics["macro_recall"], 0.15)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.8) / 10)
        self.assertEqual(np.asarray(metrics["confusion_matrix"]).sum(), 4)

    def test_idx_header_and_payload_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.gz"
            valid = bytes((0, 0, 8, 1)) + struct.pack(">I", 2) + bytes((3, 5))
            path.write_bytes(gzip.compress(valid))
            np.testing.assert_array_equal(read_idx(path, (2,)), [3, 5])
            with self.assertRaises(ValueError):
                read_idx(path, (3,))
            for invalid in (valid[:-1], b"BAD!" + valid[4:], valid[:6]):
                path.write_bytes(gzip.compress(invalid))
                with self.assertRaises(ValueError):
                    read_idx(path, (2,))


if __name__ == "__main__":
    unittest.main()
