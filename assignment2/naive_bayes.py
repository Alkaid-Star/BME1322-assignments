"""A self-contained Bernoulli Naive Bayes classifier for MNIST.

Pixels are binarized as ink/non-ink and each pixel has a class-conditional Bernoulli
parameter estimated with Laplace smoothing.
"""

from __future__ import annotations

import numpy as np


class NaiveBayesClassifier:
    """Naive Bayes Protocol v1 —— 课程评测程序将按此接口加载并调用你的模型。"""
    """Bernoulli Naive Bayes with a numerically stable log-score."""

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)
        self.classes_ = np.arange(10, dtype=np.int64)
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None
        self.feature_log_inv_prob_: np.ndarray | None = None

    @staticmethod
    def _prepare(X) -> np.ndarray:
        array = np.asarray(X)
        if array.ndim == 3 and array.shape[1:] == (28, 28):
            array = array.reshape(array.shape[0], 784)
        if array.ndim != 2 or array.shape[1] != 784:
            raise ValueError("X must have shape (n_samples, 784) or (n_samples, 28, 28)")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError("pixels must be finite numbers")
        if np.any((array < 0) | (array > 255)):
            raise ValueError("pixels must be in 0..255")
        # 根据像素值 > 0 进行二值化
        return array > 0

    def fit(self, X, y):
        X_bin = self._prepare(X)
        y_array = np.asarray(y)
        if y_array.ndim != 1 or len(X_bin) != len(y_array) or not len(y_array):
            raise ValueError("y must be nonempty, one-dimensional, and match X")
        if not np.issubdtype(y_array.dtype, np.number) or not np.isfinite(y_array).all():
            raise ValueError("labels must be integers in 0..9")
        if np.any((y_array < 0) | (y_array > 9) | (y_array != np.floor(y_array))):
            raise ValueError("labels must be integers in 0..9")
        y_array = y_array.astype(np.int64)

        counts = np.bincount(y_array, minlength=10).astype(np.float64)
        self.class_log_prior_ = np.log((counts + self.alpha) / (len(y_array) + 10 * self.alpha))
        # Beta(alpha, alpha) smoothing keeps both the ink and non-ink terms > 0.
        ink_counts = np.zeros((10, 784), dtype=np.float64)
        for label in self.classes_:
            rows = X_bin[y_array == label]
            if len(rows):
                ink_counts[label] = rows.sum(axis=0)
        probabilities = (ink_counts + self.alpha) / (counts[:, None] + 2.0 * self.alpha)
        self.feature_log_prob_ = np.log(probabilities)
        self.feature_log_inv_prob_ = np.log1p(-probabilities)
        return self

    def _check_fitted(self) -> None:
        if self.class_log_prior_ is None or self.feature_log_prob_ is None:
            raise RuntimeError("fit must be called before prediction")

    def decision_function(self, X) -> np.ndarray:
        """Return log P(y, X), before posterior normalization."""
        self._check_fitted()
        X_bin = self._prepare(X)
        # log P(x|y) = sum_i [x_i log p_i + (1-x_i) log(1-p_i)].
        scores = np.empty((len(X_bin), 10), dtype=np.float64)
        weights = (self.feature_log_prob_ - self.feature_log_inv_prob_).T
        offset = self.class_log_prior_ + self.feature_log_inv_prob_.sum(axis=1)
        for start in range(0, len(X_bin), 2048):
            batch = X_bin[start:start + 2048].astype(np.float64)
            scores[start:start + len(batch)] = batch @ weights + offset
        return scores

    def predict_log_proba(self, X) -> np.ndarray:
        log_scores = self.decision_function(X)
        log_scores -= log_scores.max(axis=1, keepdims=True)
        return log_scores - np.log(np.exp(log_scores).sum(axis=1, keepdims=True))

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.decision_function(X), axis=1).astype(np.int64)
