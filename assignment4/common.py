"""Shared, independently implemented fixed-fold evaluation and artifact utilities."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, r2_score, mean_absolute_error, mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

ROOT = Path(__file__).resolve().parent
SEED = 42

def load(data_dir=None):
    directory = Path(data_dir) if data_dir else ROOT / 'assignment4-data'
    df = pd.read_csv(directory / 'heart_cleveland.csv')
    specification = json.loads((directory / 'splits.json').read_text(encoding='utf-8'))['cleveland']
    assert len(df) == specification['n'] == 303
    tests = [np.array(f, dtype=int) for f in specification['folds']]
    assert len(tests) == 5 and sorted(np.concatenate(tests).tolist()) == list(range(len(df)))
    cv = [(np.setdiff1d(np.arange(len(df)), t), t) for t in tests]
    X = df.drop(columns='num')
    return df, X, df.num.to_numpy(float), cv, directory

def pipeline(model, scale=True, polynomial=False):
    steps = [('impute', SimpleImputer(strategy='median'))]
    if polynomial:
        steps += [('poly', PolynomialFeatures(2, include_bias=False))]
    if scale:
        steps += [('scale', StandardScaler())]
    return Pipeline(steps + [('model', model)])

def cls_metrics(y, pred, score):
    m = dict(accuracy=accuracy_score(y, pred),
             precision=precision_score(y, pred, zero_division=0),
             recall=recall_score(y, pred, zero_division=0),
             f1=f1_score(y, pred, zero_division=0), auc=roc_auc_score(y, score),
             specificity=recall_score(y, pred, pos_label=0, zero_division=0),
             precision_negative=precision_score(y, pred, pos_label=0, zero_division=0),
             f1_negative=f1_score(y, pred, pos_label=0, zero_division=0),
             auc_negative=roc_auc_score(1-y, -score), hard_auc=roc_auc_score(y, pred))
    return m

def reg_metrics(y, pred):
    return dict(r2=r2_score(y, pred), mae=mean_absolute_error(y, pred),
                mse=mean_squared_error(y, pred), rmse=np.sqrt(mean_squared_error(y, pred)))

def evaluate(pipe, X, y, cv, task, name='', factory=None):
    rows, models = [], []
    pred = np.empty(len(y)); score = np.empty(len(y)); fold_ids = np.empty(len(y), int)
    for fold, (train, test) in enumerate(cv):
        fitted = factory(train, fold) if factory else clone(pipe)
        fitted.fit(X.iloc[train], y[train]); models.append(fitted)
        p = fitted.predict(X.iloc[test]); pred[test] = p; fold_ids[test] = fold
        if task == 'cls':
            s = fitted.decision_function(X.iloc[test]) if hasattr(fitted, 'decision_function') else fitted.predict_proba(X.iloc[test])[:, 1]
            ts = fitted.decision_function(X.iloc[train]) if hasattr(fitted, 'decision_function') else fitted.predict_proba(X.iloc[train])[:, 1]
            score[test] = s
            row = cls_metrics(y[test], p, s)
            row.update(train_auc=roc_auc_score(y[train], ts), train_accuracy=accuracy_score(y[train], fitted.predict(X.iloc[train])))
        else:
            score[test] = p; row = reg_metrics(y[test], p)
            row['train_r2'] = r2_score(y[train], fitted.predict(X.iloc[train]))
            model = fitted[-1]
            if hasattr(model, 'tree_'):
                leaves = model.tree_.children_left == -1
                counts = model.tree_.n_node_samples[leaves]
                row.update(leaves=model.get_n_leaves(), depth=model.get_depth(),
                           leaf_samples_min=counts.min(), leaf_samples_median=np.median(counts),
                           singleton_leaf_fraction=np.mean(counts == 1), ccp_alpha=model.ccp_alpha)
        row.update(fold=fold, n_train=len(train), n_test=len(test))
        rows.append(row)
    frame = pd.DataFrame(rows)
    metrics = {c: float(frame[c].mean()) for c in frame if c not in ['fold', 'n_train', 'n_test']}
    if task == 'reg':
        metrics['rmse'] = float(np.sqrt(frame.mse.mean()))  # course baseline convention
    return dict(name=name, metrics=metrics, folds=frame, pred=pred, score=score, fold_ids=fold_ids, models=models)

def summary(results):
    return pd.DataFrame([dict(name=r['name'], **r['metrics']) for r in results])

def save_results(results, prefix, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    summary(results).to_csv(output / f'{prefix}_summary.csv', index=False)
    pd.concat([r['folds'].assign(name=r['name']) for r in results]).to_csv(output / f'{prefix}_folds.csv', index=False)
    pd.concat([pd.DataFrame(dict(row=np.arange(len(r['pred'])), fold=r['fold_ids'], pred=r['pred'], score=r['score'], name=r['name'])) for r in results]).to_csv(output / f'{prefix}_oof.csv', index=False)

def best(results, metric='auc'):
    return max(results, key=lambda r:r['metrics'][metric])

def md_table(frame):
    def fmt(x):
        if pd.isna(x):
            return '-'
        return f'{x:.6f}' if isinstance(x, (float, np.floating)) else str(x)
    return '| ' + ' | '.join(map(str, frame.columns)) + ' |\n|' + '|'.join(['---']*len(frame.columns)) + '|\n' + '\n'.join('| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None))

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
