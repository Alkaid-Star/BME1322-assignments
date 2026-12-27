"""Metrics for raw seven-class probabilities. Rows are true classes throughout."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score


def fit_temperature(val_logits, val_y):
    # Minimize multiclass NLL on the validation split in log(T) coordinates.
    def nll(log_t):
        z = val_logits / np.exp(log_t)
        return np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), val_y])
    optimum = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    assert optimum.success and optimum.fun <= nll(0.0) + 1e-9
    return float(np.exp(optimum.x))


def calibration(p, y):
    confidence = p.max(1)
    hit = p.argmax(1) == y
    result = []
    error = 0.0
    edges = np.linspace(0, 1, 16)
    for left, right in zip(edges[:-1], edges[1:]):
        sel = (confidence > left) & (confidence <= right)
        n = int(sel.sum())
        if n:
            c, a = float(confidence[sel].mean()), float(hit[sel].mean())
            error += n * abs(a - c)
            result.append([n, c, a])
        else:
            result.append([0, None, None])
    assert sum(b[0] for b in result) == len(y)
    return {"ece": error / len(y), "bins": result,
            "confidence_minus_acc": float(confidence.mean() - hit.mean())}


def selective(p, y):
    # Ties resolved by increasing split index. No interpolation at the 10% cutoff.
    order = np.argsort(-p.max(1), kind="stable")
    k = np.arange(1, len(y)+1)
    wrong = (p.argmax(1) != y)[order]
    errors = np.cumsum(wrong)
    valid = k[10 * errors < k]
    last = int(valid[-1]) if len(valid) else 0
    n = round(0.8 * len(y))
    mel = (y == 4)[order]
    return errors / k, dict(coverage10=last/len(y), accepted10=last,
                            errors10=int(errors[last-1]) if last else 0,
                            risk80=float(errors[n-1]/n), errors80=int(errors[n-1]),
                            mel_missed80=int((mel[:n] & wrong[:n]).sum()),
                            mel_referred80=int(mel[n:].sum()))


def evaluate(p, y):
    pred = p.argmax(1)
    labels = list(range(7))
    cm = confusion_matrix(y, pred, labels=labels)
    recall = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    np.testing.assert_allclose(recall, cm.diagonal()/cm.sum(1))
    pos = y == 4
    flag = p[:, 4] >= 0.5
    tp, tn = int(flag[pos].sum()), int((~flag[~pos]).sum())
    return dict(acc=float((pred == y).mean()), bacc=float(recall.mean()),
                macro_f1=float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
                per_class_recall=recall.tolist(), confusion=cm.tolist(),
                per_class_f1=f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
                auc_ovr=float(roc_auc_score(y, p, multi_class="ovr", average="macro")),
                auc_mel=float(roc_auc_score(pos, p[:, 4])), threshold=0.5, tp=tp, tn=tn,
                sensitivity=float(tp/pos.sum()), specificity=float(tn/(~pos).sum()),
                **calibration(p, y), **selective(p, y)[1])
