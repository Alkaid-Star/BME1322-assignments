"""Train, evaluate, and visualize both Assignment 2 classifiers.

Run from this directory with the course data available under
``assignment2-data/mnist``.  The script uses only the two self-written models;
the metric calculations are included here so no ready-made classifier is used.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from bayes_net import (
    BINNING, CLASS_NODE, DAG_NAME, FEATURE_MODE, FEATURE_NAMES, N_STATES,
    PARENTS, TARGET_BINS, BayesNetClassifier, parent_cardinality, validate_structure,
)
from naive_bayes import NaiveBayesClassifier


BASE_DIR = Path(__file__).resolve().parent
# Course manifest values; raw data stays local and is never downloaded here.
DATA_FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def read_idx(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Read uint8 IDX with shape and payload checks, following the course loader."""
    with gzip.open(path, "rb") as stream:
        header = stream.read(4)
        if header != bytes((0, 0, 8, len(expected_shape))):
            raise ValueError(f"Invalid IDX header: {path.name}")
        shape_bytes = stream.read(4 * len(expected_shape))
        if len(shape_bytes) != 4 * len(expected_shape):
            raise ValueError(f"Truncated IDX dimensions: {path.name}")
        shape = struct.unpack(">" + "I" * len(expected_shape), shape_bytes)
        if shape != expected_shape:
            raise ValueError(f"Unexpected shape {shape}, expected {expected_shape}")
        payload = stream.read()
    if len(payload) != int(np.prod(expected_shape)):
        raise ValueError(f"Invalid IDX payload length: {path.name}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(expected_shape)


def load_mnist(data_dir: Path) -> tuple:
    """Verify the four course files before parsing them; needs no external loader."""
    arrays = []
    expected = ((60000, 28, 28), (60000,), (10000, 28, 28), (10000,))
    for (filename, checksum), shape in zip(DATA_FILES.items(), expected):
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing course data: {path}; use --data-dir to set its location")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != checksum:
            raise ValueError(f"SHA-256 mismatch for {filename}: {actual}")
        arrays.append(read_idx(path, shape))
    if any(np.any(labels > 9) for labels in (arrays[1], arrays[3])):
        raise ValueError("MNIST labels must be in 0..9")
    return tuple(arrays)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not len(y_true):
        raise ValueError("labels must be equally sized nonempty vectors")
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    precision = np.zeros(10, dtype=np.float64)
    recall = np.zeros(10, dtype=np.float64)
    f1 = np.zeros(10, dtype=np.float64)
    for label in range(10):
        tp = float(confusion[label, label])
        predicted = float(confusion[:, label].sum())
        actual = float(confusion[label, :].sum())
        precision[label] = tp / predicted if predicted else 0.0
        recall[label] = tp / actual if actual else 0.0
        denominator = precision[label] + recall[label]
        f1[label] = 2.0 * precision[label] * recall[label] / denominator if denominator else 0.0
    return {
        "accuracy": float(np.trace(confusion) / len(y_true)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def plot_confusions(results: dict, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
    for axis, (name, result) in zip(axes, results.items()):
        matrix = np.asarray(result["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1200)
        axis.set_title(name)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
        axis.set_xticks(range(10))
        axis.set_yticks(range(10))
        threshold = matrix.max() * 0.55
        for row in range(10):
            for col in range(10):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                          color="white" if matrix[row, col] > threshold else "black", fontsize=7)
    figure.colorbar(image, ax=axes, shrink=0.82, label="Count")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_network(output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(14, 10), constrained_layout=True)
    coordinates = {
        0: (0.08, 0.78), 1: (0.32, 0.78), 2: (0.56, 0.78),
        3: (0.08, 0.46), 4: (0.32, 0.46), 5: (0.56, 0.46),
        6: (0.08, 0.14), 7: (0.32, 0.14), 8: (0.56, 0.14),
        9: (0.87, 0.78), 10: (0.87, 0.46), 11: (0.87, 0.14),
    }
    positions = {"Y": (0.50, 1.06)}
    positions.update({name: coordinates[index] for index, name in enumerate(FEATURE_NAMES)})
    boxes = {}
    for name, position in positions.items():
        label = "Y: digit class" if name == "Y" else f"F{FEATURE_NAMES.index(name)}: " + name.replace("_", " ")
        if name != "Y":
            words = label.split()
            label = " ".join(words[:2]) + "\n" + " ".join(words[2:])
        text = axis.text(*position, label, ha="center", va="center", color="white",
                         fontsize=10, zorder=3,
                         bbox={"boxstyle": "round,pad=0.7,rounding_size=0.15",
                               "fc": "#8b1e3f" if name == "Y" else "#197278", "ec": "none"})
        boxes[name] = text.get_bbox_patch()
    class_edges = 0
    feature_edges = 0
    for child_index, parent_indices in enumerate(PARENTS):
        child = FEATURE_NAMES[child_index]
        for parent_index in parent_indices:
            is_class_edge = parent_index == CLASS_NODE
            parent = "Y" if is_class_edge else FEATURE_NAMES[parent_index]
            class_edges += int(is_class_edge)
            feature_edges += int(not is_class_edge)
            axis.annotate("", xy=positions[child], xytext=positions[parent],
                          arrowprops={"arrowstyle": "-|>",
                                      "color": "#9b9fa4" if is_class_edge else "#c95d0c",
                                      "alpha": 0.6 if is_class_edge else 1.0,
                                      "lw": 1.0 if is_class_edge else 2.0,
                                      "patchA": boxes[parent], "patchB": boxes[child]},
                          zorder=1 if is_class_edge else 2)
    axis.set_title("Hand-designed Bayesian network: class-conditional vertical stroke dependencies", pad=18)
    axis.text(0.48, -0.08, f"Gray: class edges ({class_edges}).  Orange: feature edges ({feature_edges}).  "
              "Every node has at most 2 parents.",
              ha="center", fontsize=10)
    axis.set_xlim(-0.04, 1.04)
    axis.set_ylim(-0.13, 1.15)
    axis.axis("off")
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_feature_distributions(model, output_path):
    figure, axes = plt.subplots(3, 4, figsize=(13, 8.5), constrained_layout=True)
    for index, axis in enumerate(axes.flat):
        summary = model.feature_summary_[index]
        boundaries = np.asarray(summary["histogram_edges"])
        axis.bar(boundaries[:-1], summary["histogram_counts"], width=np.diff(boundaries),
                 align="edge", color="#197278", edgecolor="white", linewidth=.3)
        for edge in model.bin_edges_[index]:
            axis.axvline(edge, color="#b13b3b", linewidth=1)
        axis.set_title(f"F{index}: " + FEATURE_NAMES[index].replace("_", " "), fontsize=10)
        axis.tick_params(labelsize=8)
        axis.set_ylabel("Train samples", fontsize=8)
        if index == 11:
            axis.set_xticks([0, 1, 2], labels=["0", "1", "2+"])
    figure.suptitle("Full-training feature distributions; red lines are fitted bin edges", fontsize=13)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_misclassified(images: np.ndarray, y_true: np.ndarray, predictions: dict, output_path: Path) -> list:
    selected = []
    for model_name, prediction in predictions.items():
        wrong = np.flatnonzero(prediction != y_true)
        seen_pairs = set()
        for index in wrong:
            pair = (int(y_true[index]), int(prediction[index]))
            if pair in seen_pairs:
                continue
            selected.append((model_name, int(index)))
            seen_pairs.add(pair)
            if len(seen_pairs) == 3:
                break
    figure, axes = plt.subplots(2, 3, figsize=(9, 6.6), constrained_layout=True)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (model_name, index) in zip(axes.ravel(), selected):
        axis.imshow(images[index], cmap="gray_r", vmin=0, vmax=255)
        short_name = "NB" if model_name == "Naive Bayes" else "BN"
        axis.set_title(f"{short_name} | test #{index}\nTrue {y_true[index]}, predicted {predictions[model_name][index]}", fontsize=11)
    figure.suptitle("Test errors: first 3 distinct error types per model", fontsize=13)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return [{"model": name, "test_index": index, "true": int(y_true[index]),
             "predicted": int(predictions[name][index])} for name, index in selected]


def most_confused_pairs(matrix: list[list[int]], limit: int = 8) -> list[dict]:
    array = np.asarray(matrix)
    entries = [
        {"true": int(row), "predicted": int(col), "count": int(array[row, col])}
        for row in range(10) for col in range(10) if row != col
    ]
    return sorted(entries, key=lambda item: item["count"], reverse=True)[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "assignment2-data/mnist")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    print("Verifying course data SHA-256 and IDX shapes...", flush=True)
    X_train, y_train, X_test, y_test = load_mnist(data_dir)
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)
    models = {
        "Naive Bayes": NaiveBayesClassifier(alpha=1.0),
        "Bayesian Network": BayesNetClassifier(alpha=1.0),
    }
    predictions = {}
    results = {}
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        started = perf_counter()
        model.fit(X_train_flat, y_train)
        fit_seconds = perf_counter() - started
        print(f"Predicting {name}...", flush=True)
        started = perf_counter()
        predictions[name] = model.predict(X_test_flat)
        predict_seconds = perf_counter() - started
        results[name] = classification_metrics(y_test, predictions[name])
        results[name].update({"fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
        print(json.dumps({key: results[name][key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}, indent=2))

    for result in results.values():
        result["most_confused_pairs"] = most_confused_pairs(result["confusion_matrix"])
    plot_confusions(results, figure_dir / "confusion_matrices.png")
    plot_network(figure_dir / "bayesian_network_structure.png")
    plot_feature_distributions(models["Bayesian Network"], figure_dir / "feature_distributions.png")
    examples = plot_misclassified(X_test, y_test, predictions, figure_dir / "misclassified_examples.png")
    predictions_table = np.column_stack((np.arange(len(y_test)), y_test, *predictions.values()))
    np.savetxt(output_dir / "test_predictions.csv", predictions_table, fmt="%d", delimiter=",",
               header="test_index,true_label,naive_bayes,bayes_net", comments="")
    metadata = {
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "data_sha256": DATA_FILES,
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "train_label_counts": np.bincount(y_train, minlength=10).tolist(),
        "test_label_counts": np.bincount(y_test, minlength=10).tolist(),
        "alpha": 1.0,
        "pixel_threshold": 0,
        "models": results,
        "feature_names": list(FEATURE_NAMES),
        "feature_states": models["Bayesian Network"].n_states_.tolist(),
        "feature_thresholds": {
            name: edge.tolist() for name, edge in zip(FEATURE_NAMES, models["Bayesian Network"].bin_edges_)
        },
        "feature_mode": FEATURE_MODE,
        "binning": BINNING,
        "target_bins": TARGET_BINS,
        "training_feature_summary": dict(zip(FEATURE_NAMES, models["Bayesian Network"].feature_summary_)),
        "feature_parents": {
            FEATURE_NAMES[i]: ["Y" if j == CLASS_NODE else FEATURE_NAMES[j] for j in parents]
            for i, parents in enumerate(PARENTS)
        },
        "dag": {
            "name": DAG_NAME,
            "class_root": "Y",
            "all_parents_explicit": True,
            "topological_order": [FEATURE_NAMES[i] for i in validate_structure(PARENTS)],
            "class_edges": sum(CLASS_NODE in parents for parents in PARENTS),
            "feature_edges": sum(sum(parent != CLASS_NODE for parent in parents) for parents in PARENTS),
            "free_parameters": 9 + sum(parent_cardinality(parents, models["Bayesian Network"].n_states_)
                                       * (int(models["Bayesian Network"].n_states_[i]) - 1)
                                       for i, parents in enumerate(PARENTS)),
        },
        "cpt_support": {
            name: {"parent_rows": len(counts), "empty_rows": int((counts == 0).sum()),
                   "rows_below_20": int((counts < 20).sum()),
                   "minimum": int(counts.min()), "median": float(np.median(counts))}
            for name, counts in zip(FEATURE_NAMES, models["Bayesian Network"].parent_counts_)
        },
        "misclassified_examples": examples,
    }
    (output_dir / "results.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved figures and results under {output_dir}")


if __name__ == "__main__":
    main()
