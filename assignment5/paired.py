"""Paired image bootstrap, conditional on the fitted checkpoints (no retraining)."""
import numpy as np
from scipy.stats import binomtest


def f1_batches(y, pred, idx):
    # Each row of idx specifies a bootstrap resample. Accumulate one 7x7 matrix per row.
    offset = 49 * np.arange(len(idx))[:, None]
    cells = (7*y + pred)[idx] + offset
    cm = np.bincount(cells.ravel(), minlength=49*len(idx)).reshape(-1, 7, 7)
    den = cm.sum(1) + cm.sum(2)
    return (2*cm.diagonal(axis1=1, axis2=2) / np.maximum(den, 1)).mean(1)


def paired_stats(y, preds):
    rng = np.random.default_rng(1322)
    pairs = {"curve"+str(p): ("cnn_p"+str(p), "vit_p"+str(p)) for p in (10,25,50)}
    pairs.update(curve100=("cnn_s0", "vit_s0"), center=("cnn_center", "cnn_s0"),
                 position=("vit_nopos", "vit_s0"), wide=("mlp_wide", "mlp_s0"))
    diffs = {k: [] for k in pairs}
    for _ in range(50):
        idx = rng.integers(0, len(y), size=(100,len(y)))
        scores = {n: f1_batches(y, preds[n], idx) for n in set(sum(pairs.values(), ()))}
        for k, (a,b) in pairs.items():
            diffs[k].extend(scores[a] - scores[b])
    win = int(((preds["cnn_border"] == y) & (y != 5)).sum())
    loss = int(((preds["cnn_border"] != y) & (y == 5)).sum())
    return dict(intervals={k: np.quantile(v,[.025,.975]).tolist() for k,v in diffs.items()},
                border_wins=win, border_losses=loss, border_p=float(binomtest(win,win+loss).pvalue))
