"""Task A: SVM kernel and hyperparameter experiments (continuous-score AUC)."""
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from common import load, pipeline, evaluate, best, save_results, ROOT

C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100]
RBF_C_VALUES = [0.001, 0.01, 0.1, 1, 10, 30, 100, 300, 1000, 3000, 10000]
GAMMAS = ['scale', 0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1, 10]

def run(X, num, cv, output):
    y = (num > 0).astype(int)
    baseline = [evaluate(pipeline(SVC(kernel=k, C=1, random_state=42)), X, y, cv, 'cls', f'baseline {k}') for k in ['linear', 'rbf']]
    linear = [evaluate(pipeline(SVC(kernel='linear', C=c)), X, y, cv, 'cls', f'linear C={c}') for c in C_VALUES]
    rbf = [evaluate(pipeline(SVC(C=c, gamma=g)), X, y, cv, 'cls', f'rbf C={c} gamma={g}') for c in RBF_C_VALUES for g in GAMMAS]
    dummy = evaluate(pipeline(DummyClassifier(strategy='most_frequent'), scale=False), X, y, cv, 'cls', 'majority train-only')
    save_results(baseline+linear+rbf+[dummy], 'classification', output)
    return dict(baseline=baseline, linear=linear, rbf=rbf, optimal=[best(linear), best(rbf)], dummy=dummy)

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--data-dir'); p.add_argument('--output', default=str(ROOT/'results'))
    a=p.parse_args(); _,X,y,cv,_=load(a.data_dir); run(X,y,cv,a.output)
