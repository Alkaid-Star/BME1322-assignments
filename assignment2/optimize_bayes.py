"""Compare prewritten feature/quantizer/DAG configurations on training only.

All three complete feature DAGs below are fixed before evaluation.  There is
no edge search, structure induction, or test-set access.  Folds share identical
stratified indices; quantizers are fitted on the 50,000 fitting rows only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bayes_net import (
    CLASS_NODE as Y, BayesNetClassifier, discretize_features,
    extract_continuous_features, learn_bin_edges, parent_cardinality,
)
from main import BASE_DIR, DATA_FILES, classification_metrics, read_idx


SEEDS = (20261021, 7, 19)
STRUCTURES = {
    "vertical": ((Y,), (Y,), (Y,), (Y, 0), (Y, 1), (Y, 2),
                 (Y, 3), (Y, 4), (Y, 5), (Y,), (Y,), (Y,)),
    "horizontal": ((Y,), (Y, 0), (Y, 1), (Y,), (Y, 3), (Y, 4),
                   (Y,), (Y, 6), (Y, 7), (Y,), (Y,), (Y,)),
    "center_out": ((Y, 1), (Y, 4), (Y, 1), (Y, 4), (Y, 9), (Y, 4),
                   (Y, 7), (Y, 4), (Y, 7), (Y,), (Y,), (Y,)),
}
FEATURE_MODES = ("canvas", "bbox", "bbox_topology")
QUANTIZERS = (("quantile", 3), ("quantile", 4), ("zero_aware", 3))


def stratified_split(labels, seed=20261021, validation_size=10000):
    """Allocate validation counts proportionally, preserving exactly its size."""
    counts = np.bincount(labels, minlength=10)
    target = counts * validation_size / len(labels)
    allocation = np.floor(target).astype(int)
    remainder = validation_size - allocation.sum()
    allocation[np.argsort(-(target - allocation), kind="stable")[:remainder]] += 1
    rng = np.random.default_rng(seed)
    validation = np.sort(np.concatenate([
        rng.permutation(np.flatnonzero(labels == label))[:allocation[label]]
        for label in range(10)
    ]))
    training = np.setdiff1d(np.arange(len(labels)), validation)
    return training, validation


def metrics(model, features, labels):
    scores = model._score_features(features)
    result = classification_metrics(labels, scores.argmax(axis=1))
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_proba = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return {key: result[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")} | {
        "negative_log_likelihood": float(-log_proba[np.arange(len(labels)), labels].mean()),
        "free_parameters": 9 + sum(parent_cardinality(p, model.n_states_) * (int(model.n_states_[i]) - 1)
                                   for i, p in enumerate(model.parents_)),
        "empty_parent_rows": int(sum((c == 0).sum() for c in model.parent_counts_)),
        "parent_rows_below_20": int(sum((c < 20).sum() for c in model.parent_counts_)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "assignment2-data/mnist")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "experiments/optimization")
    args = parser.parse_args()
    arrays = []
    for filename, shape in (("train-images-idx3-ubyte.gz", (60000, 28, 28)),
                            ("train-labels-idx1-ubyte.gz", (60000,))):
        path = args.data_dir / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_FILES[filename]:
            raise ValueError(f"SHA-256 mismatch: {filename}")
        arrays.append(read_idx(path, shape))
    images, labels = arrays
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Cache only in memory; raw images and derived per-sample features are not exported.
    raw_features = {mode: extract_continuous_features(images, mode) for mode in FEATURE_MODES}
    candidates = {}
    for mode in FEATURE_MODES:
        for strategy, bins in QUANTIZERS:
            for graph in STRUCTURES:
                name = f"{mode}/{strategy}{bins}/{graph}"
                candidates[name] = {"feature_mode": mode, "binning": strategy, "target_bins": bins,
                                    "dag": graph, "folds": []}
    splits = []
    for seed in SEEDS:
        training, validation = stratified_split(labels, seed=seed)
        splits.append({"seed": seed, "training_size": len(training), "validation_size": len(validation),
                       "validation_indices_sha256": hashlib.sha256(validation.astype("<i8").tobytes()).hexdigest()})
        for mode in FEATURE_MODES:
            raw = raw_features[mode]
            for strategy, bins in QUANTIZERS:
                edges = learn_bin_edges(raw[training], bins, strategy, mode == "bbox_topology")
                states = np.array([len(e) + 1 for e in edges])
                fit_features = discretize_features(raw[training], edges)
                val_features = discretize_features(raw[validation], edges)
                for graph, parents in STRUCTURES.items():
                    model = BayesNetClassifier(alpha=1.0)
                    model.parents_, model.n_states_ = parents, states
                    model._fit_features(fit_features, labels[training])
                    result = metrics(model, val_features, labels[validation])
                    result.update({"seed": seed, "n_states": states.tolist()})
                    name = f"{mode}/{strategy}{bins}/{graph}"
                    candidates[name]["folds"].append(result)
        print(f"Completed seed {seed}: {len(candidates)} fixed configurations", flush=True)
    for candidate in candidates.values():
        for key in ("accuracy", "macro_f1", "negative_log_likelihood"):
            values = [fold[key] for fold in candidate["folds"]]
            candidate[f"mean_{key}"] = float(np.mean(values))
            candidate[f"std_{key}"] = float(np.std(values, ddof=1))
    # Primary selection is average macro F1; accuracy is a secondary tie-break.
    ranking = sorted(candidates, key=lambda name: (candidates[name]["mean_macro_f1"],
                                                  candidates[name]["mean_accuracy"]), reverse=True)
    selected = candidates[ranking[0]]
    independent = []
    selected_raw = raw_features[selected["feature_mode"]]
    for seed in SEEDS:
        training, validation = stratified_split(labels, seed=seed)
        edges = learn_bin_edges(selected_raw[training], selected["target_bins"], selected["binning"],
                                selected["feature_mode"] == "bbox_topology")
        model = BayesNetClassifier(alpha=1.0)
        model.parents_, model.n_states_ = ((Y,),) * 12, np.array([len(edge) + 1 for edge in edges])
        model._fit_features(discretize_features(selected_raw[training], edges), labels[training])
        independent.append(metrics(model, discretize_features(selected_raw[validation], edges), labels[validation]))
    record = {"training_only": True, "alpha": 1.0, "splits": splits,
              "selection": "highest mean validation macro F1, then accuracy",
              "manual_graphs": STRUCTURES, "candidates": candidates, "ranking": ranking,
              "selected": ranking[0],
              "ablation_selected_features_independent": independent}
    (args.output_dir / "validation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    for name in ranking[:10]:
        c = candidates[name]
        print(f"{name}: accuracy={c['mean_accuracy']:.4f}, macro_f1={c['mean_macro_f1']:.4f}", flush=True)
    raw = raw_features[selected["feature_mode"]]
    edges = learn_bin_edges(raw, selected["target_bins"], selected["binning"],
                           selected["feature_mode"] == "bbox_topology")
    full_features = discretize_features(raw, edges)
    distributions = {str(index): {
        "minimum": float(values.min()), "maximum": float(values.max()),
        "zero_fraction": float((values == 0).mean()),
        "quantiles": np.quantile(values, [0, .25, 1 / 3, .5, 2 / 3, .75, 1]).tolist(),
        "bin_edges": edges[index].tolist(),
        "state_counts": np.bincount(full_features[:, index], minlength=len(edges[index]) + 1).tolist(),
    } for index, values in enumerate(raw.T)}
    (args.output_dir / "feature_distribution.json").write_text(
        json.dumps({"feature_mode": selected["feature_mode"], "features": distributions}, indent=2), encoding="utf-8")
    print("Selected configuration frozen before any final-test evaluation:", ranking[0], flush=True)


if __name__ == "__main__":
    main()
