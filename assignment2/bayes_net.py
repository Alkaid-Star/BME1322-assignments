"""A hand-designed discrete Bayesian network classifier for MNIST.

The network has class root Y and twelve observed image features.  The feature
extractor is deliberately independent of the classifier so it can be reused
by an evaluator or by the report's examples.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


FEATURE_NAMES = (
    "top_left_ink",
    "top_center_ink",
    "top_right_ink",
    "middle_left_ink",
    "middle_center_ink",
    "middle_right_ink",
    "bottom_left_ink",
    "bottom_center_ink",
    "bottom_right_ink",
    "bbox_aspect",
    "left_right_symmetry",
    "holes",
)

# Every parent is explicit.  Y is a root, not an implicit parent of all nodes.
CLASS_NODE = -1
PARENTS = (
    (CLASS_NODE,), (CLASS_NODE,), (CLASS_NODE,),
    (CLASS_NODE, 0), (CLASS_NODE, 1), (CLASS_NODE, 2),
    (CLASS_NODE, 3), (CLASS_NODE, 4), (CLASS_NODE, 5),
    (CLASS_NODE,), (CLASS_NODE,), (CLASS_NODE,),
)

FEATURE_MODE = "bbox_topology"
BINNING = "quantile"
TARGET_BINS = 4
DAG_NAME = "vertical"
N_STATES = np.array([4] * 11 + [3], dtype=np.int64)
# The one-argument extractor uses a published reference quantizer.  Model.fit
# always learns its own edges using only the data passed to that model.
DEFAULT_BIN_EDGES = (
    (0.075, 0.3638888888888889, 0.5916666666666667),
    (0.4809523809523809, 0.6361111111111111, 0.7642857142857142),
    (0.4226190476190476, 0.6408730158730158, 0.8027777777777778),
    (0.15476190476190477, 0.430952380952381, 0.6726190476190477),
    (0.4023809523809524, 0.5976190476190476, 0.7666666666666666),
    (0.29591836734693877, 0.5051020408163265, 0.6619047619047619),
    (0.175, 0.5773809523809523, 0.7746031746031746),
    (0.45068027210884354, 0.6035714285714285, 0.7525510204081632),
    (0.05918367346938776, 0.4064625850340136, 0.6096938775510203),
    (0.7184210526315788, 0.8210526315789474, 0.975),
    (0.450130890052356, 0.5616729816380064, 0.6618176047397376),
    (0.5, 1.5),
)


def validate_structure(parents) -> tuple[int, ...]:
    """Check a fixed observed-feature DAG and return its topological order."""
    if len(parents) != len(FEATURE_NAMES):
        raise ValueError("one parent tuple is required per feature")
    for child, node_parents in enumerate(parents):
        if len(node_parents) > 2 or len(set(node_parents)) != len(node_parents):
            raise ValueError("each node must have at most two distinct parents")
        if any(parent not in range(-1, len(parents)) or parent == child for parent in node_parents):
            raise ValueError("invalid parent index")
    order = []
    observed = {CLASS_NODE}
    while len(order) < len(parents):
        ready = [node for node in range(len(parents))
                 if node not in observed and set(parents[node]) <= observed]
        if not ready:
            raise ValueError("the graph contains a directed cycle")
        order.extend(ready)
        observed.update(ready)
    return tuple(order)


def parent_cardinality(parents, n_states=None) -> int:
    sizes = N_STATES if n_states is None else n_states
    return int(np.prod([10 if node == CLASS_NODE else int(sizes[node]) for node in parents]))


def _as_images(X) -> np.ndarray:
    array = np.asarray(X)
    if array.ndim == 3 and array.shape[1:] == (28, 28):
        images = array
    elif array.ndim == 2 and array.shape[1] == 784:
        images = array.reshape(len(array), 28, 28)
    else:
        raise ValueError("X must have shape (n_samples, 784) or (n_samples, 28, 28)")
    if not np.issubdtype(images.dtype, np.number) or not np.isfinite(images).all():
        raise ValueError("pixels must be finite numbers")
    if np.any((images < 0) | (images > 255)):
        raise ValueError("pixels must be in 0..255")
    return images


def extract_continuous_features(X, feature_mode=None) -> np.ndarray:
    """Extract nine densities, width/height, and two observed shape features.

    bbox modes partition the ink bounding box without interpolating pixels.
    Topology counts use 8-connected foreground and 4-connected background.
    """
    images = _as_images(X)
    mode = FEATURE_MODE if feature_mode is None else feature_mode
    if mode not in ("canvas", "bbox", "bbox_topology"):
        raise ValueError("unknown feature mode")
    output = np.empty((len(images), 12), dtype=np.float64)
    for start in range(0, len(images), 1024):
        mask = images[start:start + 1024] > 0
        n = len(mask)
        row_any, col_any = mask.any(axis=2), mask.any(axis=1)
        top = row_any.argmax(axis=1)
        bottom = 28 - row_any[:, ::-1].argmax(axis=1)
        left = col_any.argmax(axis=1)
        right = 28 - col_any[:, ::-1].argmax(axis=1)
        height, width = bottom - top, right - left
        mass = mask.sum(axis=(1, 2))
        integral = np.pad(mask.cumsum(1, dtype=np.int32).cumsum(2, dtype=np.int32),
                          ((0, 0), (1, 0), (1, 0)))
        rows = np.arange(n)
        for row in range(3):
            for col in range(3):
                if mode == "canvas":
                    edges = (0, 9, 19, 28)
                    y0, y1, x0, x1 = edges[row], edges[row + 1], edges[col], edges[col + 1]
                else:
                    y0, y1 = top + height * row // 3, top + height * (row + 1) // 3
                    x0, x1 = left + width * col // 3, left + width * (col + 1) // 3
                area = (y1 - y0) * (x1 - x0)
                ink = integral[rows, y1, x1] - integral[rows, y0, x1] - integral[rows, y1, x0] + integral[rows, y0, x0]
                output[start:start + n, row * 3 + col] = np.divide(
                    ink, area, out=np.zeros(n), where=np.asarray(area) > 0)
        output[start:start + n, 9] = np.where(mass > 0, width / height, 0.0)
        for axis in (0, 1):
            if mode == "canvas":
                reflected = mask[:, :, ::-1] if axis == 0 else mask[:, ::-1, :]
            elif axis == 0:
                x = left[:, None, None] + right[:, None, None] - 1 - np.arange(28)[None, None, :]
                reflected = mask[rows[:, None, None], np.arange(28)[None, :, None], x.clip(0, 27)]
            else:
                y = top[:, None, None] + bottom[:, None, None] - 1 - np.arange(28)[None, :, None]
                reflected = mask[rows[:, None, None], y.clip(0, 27), np.arange(28)[None, None, :]]
            intersection = (mask & reflected).sum(axis=(1, 2))
            output[start:start + n, 10 + axis] = np.divide(
                intersection, mass, out=np.ones(n), where=mass > 0)
        if mode == "bbox_topology":
            for offset, image in enumerate(mask):
                # Padding makes all exterior background one component, even
                # when ink touches an image border.  The rest are holes.
                background = np.pad(~image, 1, constant_values=True)
                _, components = ndimage.label(background, structure=ndimage.generate_binary_structure(2, 1))
                output[start + offset, 11] = min(components - 1, 2)
    return output


def learn_bin_edges(raw, n_bins=3, strategy="quantile", natural_holes=False):
    """Fit tie-aware, per-feature thresholds without labels or validation data."""
    if n_bins not in (3, 4) or strategy not in ("quantile", "zero_aware"):
        raise ValueError("expected 3/4 bins and quantile/zero_aware strategy")
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 12 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("nonempty finite (n, 12) features required")
    edges = []
    for index, values in enumerate(raw.T):
        if natural_holes and index == 11:
            edges.append(np.array([0.5, 1.5]))
            continue
        unique = np.unique(values)
        if len(unique) == 1:
            edges.append(np.array([unique[0]]))  # Two legal states, one observed.
            continue
        separate_zero = strategy == "zero_aware" and index < 9 and np.mean(values == 0) >= 1 / n_bins
        pool = values[values > 0] if separate_zero else values
        pool_unique = np.unique(pool)
        if separate_zero and len(pool_unique):
            cuts = [(0.0 + pool_unique[0]) / 2]
            quantiles = np.linspace(0, 1, n_bins)[1:-1]
        else:
            cuts = []
            pool, pool_unique = values, unique
            quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
        values_to_cut = np.quantile(pool, quantiles) if len(pool_unique) > 1 else []
        for value in values_to_cut:
            # Place cuts between distinct observed values; never split ties.
            upper = min(np.searchsorted(pool_unique, value, side="right"), len(pool_unique) - 1)
            upper = max(upper, 1)
            cuts.append((pool_unique[upper - 1] + pool_unique[upper]) / 2)
        edges.append(np.unique(cuts))
    return tuple(edges)


def discretize_features(raw, bin_edges):
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != 12 or len(bin_edges) != 12:
        raise ValueError("expected twelve feature columns and edge arrays")
    return np.column_stack([np.searchsorted(edge, raw[:, i], side="right")
                            for i, edge in enumerate(bin_edges)]).astype(np.int64)


def extract_features(X, bin_edges=None) -> np.ndarray:
    """Reusable discrete extractor; pass model.bin_edges_ after model.fit.

    With one argument it uses the reference thresholds published with this
    submission, not thresholds inferred from the prediction batch.
    """
    return discretize_features(extract_continuous_features(X),
                               DEFAULT_BIN_EDGES if bin_edges is None else bin_edges)


class BayesNetClassifier:
    """Discrete Bayesian network with hand-specified feature dependencies."""

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)
        self.classes_ = np.arange(10, dtype=np.int64)
        self.class_log_prior_: np.ndarray | None = None
        self.log_cpt_: list[np.ndarray] | None = None
        self.parents_ = PARENTS
        self.n_states_ = N_STATES.copy()
        self.bin_edges_ = None

    def fit(self, X, y):
        raw = extract_continuous_features(X)
        self.bin_edges_ = learn_bin_edges(raw, TARGET_BINS, BINNING, FEATURE_MODE == "bbox_topology")
        self.n_states_ = np.array([len(edge) + 1 for edge in self.bin_edges_])
        features = discretize_features(raw, self.bin_edges_)
        self.feature_summary_ = []
        for index, values in enumerate(raw.T):
            histogram, boundaries = np.histogram(values, bins=(-.5, .5, 1.5, 2.5) if index == 11 else 24)
            self.feature_summary_.append({
                "minimum": float(values.min()), "maximum": float(values.max()),
                "zero_fraction": float((values == 0).mean()),
                "quantiles": np.quantile(values, [0, .25, .5, .75, 1]).tolist(),
                "state_counts": np.bincount(features[:, index], minlength=int(self.n_states_[index])).tolist(),
                "histogram_counts": histogram.tolist(), "histogram_edges": boundaries.tolist(),
            })
        return self._fit_features(features, y)

    def transform(self, X):
        self._check_fitted()
        if self.bin_edges_ is None:
            raise RuntimeError("fit raw images before transforming images")
        return extract_features(X, self.bin_edges_)

    def _fit_features(self, features, y):
        """Internal entry for controlled comparisons with identical features."""
        self.topological_order_ = validate_structure(self.parents_)
        features = np.asarray(features)
        if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
            raise ValueError("unexpected discrete feature shape")
        if not np.issubdtype(features.dtype, np.integer):
            raise ValueError("features must be integer states")
        if np.any((features < 0) | (features >= self.n_states_)):
            raise ValueError("feature state outside its domain")
        y_array = np.asarray(y)
        if y_array.ndim != 1 or len(features) != len(y_array) or not len(y_array):
            raise ValueError("y must be nonempty, one-dimensional, and match X")
        if not np.issubdtype(y_array.dtype, np.number) or not np.isfinite(y_array).all():
            raise ValueError("labels must be integers in 0..9")
        if np.any((y_array < 0) | (y_array > 9) | (y_array != np.floor(y_array))):
            raise ValueError("labels must be integers in 0..9")
        y_array = y_array.astype(np.int64)

        class_counts = np.bincount(y_array, minlength=10).astype(np.float64)
        self.class_log_prior_ = np.log(
            (class_counts + self.alpha) / (len(y_array) + 10.0 * self.alpha)
        )
        self.log_cpt_ = []
        self.parent_counts_ = []
        for feature_index, parent_indices in enumerate(self.parents_):
            n_states = int(self.n_states_[feature_index])
            cardinality = parent_cardinality(parent_indices, self.n_states_)
            counts = np.full((cardinality, n_states), self.alpha, dtype=np.float64)
            parent_code = np.zeros(len(features), dtype=np.int64)
            for parent_index in parent_indices:
                size = 10 if parent_index == CLASS_NODE else int(self.n_states_[parent_index])
                observed = y_array if parent_index == CLASS_NODE else features[:, parent_index]
                parent_code = parent_code * size + observed
            flat_index = parent_code * n_states + features[:, feature_index]
            counts += np.bincount(
                flat_index,
                minlength=cardinality * n_states,
            ).reshape(counts.shape)
            denominators = counts.sum(axis=1, keepdims=True)
            self.parent_counts_.append(denominators[:, 0] - self.alpha * n_states)
            self.log_cpt_.append(np.log(counts / denominators))
        return self

    def _check_fitted(self) -> None:
        if self.class_log_prior_ is None or self.log_cpt_ is None:
            raise RuntimeError("fit must be called before prediction")

    def decision_function(self, X) -> np.ndarray:
        """Return log P(y, F), before posterior normalization."""
        self._check_fitted()
        features = self.transform(X)
        return self._score_features(features)

    def _score_features(self, features) -> np.ndarray:
        self._check_fitted()
        scores = np.broadcast_to(self.class_log_prior_, (len(features), 10)).copy()
        for feature_index, parent_indices in enumerate(self.parents_):
            observed = features[:, feature_index]
            for label in self.classes_:
                parent_code = np.zeros(len(features), dtype=np.int64)
                for parent_index in parent_indices:
                    size = 10 if parent_index == CLASS_NODE else int(self.n_states_[parent_index])
                    values = label if parent_index == CLASS_NODE else features[:, parent_index]
                    parent_code = parent_code * size + values
                scores[:, label] += self.log_cpt_[feature_index][parent_code, observed]
        return scores

    def predict_log_proba(self, X) -> np.ndarray:
        log_scores = self.decision_function(X)
        log_scores -= log_scores.max(axis=1, keepdims=True)
        return log_scores - np.log(np.exp(log_scores).sum(axis=1, keepdims=True))

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.decision_function(X), axis=1).astype(np.int64)
