"""Task B: depth / training-only pruning paths / Ridge and Lasso diagnostics."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.dummy import DummyRegressor
from common import pipeline, evaluate, save_results, best, load, ROOT

DEPTHS = [1,2,3,4,5,6,8,10,None]
ALPHAS = [1e-8,0.01,0.1,1,10,100,1000,10000]
PRUNING_Q = [0,0.25,0.5,0.65,0.75,0.85,0.9,0.95,1]

def run(X, y, cv, output):
    from pathlib import Path
    Path(output).mkdir(parents=True, exist_ok=True)
    baseline = [evaluate(pipeline(DecisionTreeRegressor(max_depth=3, random_state=42), False),X,y,cv,'reg','baseline tree d=3'),
                evaluate(pipeline(Ridge(alpha=1)),X,y,cv,'reg','baseline Ridge alpha=1')]
    depth=[evaluate(pipeline(DecisionTreeRegressor(max_depth=d,random_state=42),False),X,y,cv,'reg',f'tree depth={d}') for d in DEPTHS]
    # Each fold's candidate alphas derive exclusively from that fold's training data.
    # Tune path position, rather than mixing label-dependent paths across test folds.
    paths=[]; path_rows=[]
    from sklearn.impute import SimpleImputer
    for fold,(train,_) in enumerate(cv):
        z=SimpleImputer(strategy='median').fit_transform(X.iloc[train])
        path=DecisionTreeRegressor(random_state=42).cost_complexity_pruning_path(z,y[train])
        paths.append(path.ccp_alphas)
        path_rows += [dict(fold=fold, index=i, alpha=a, impurity=imp) for i,(a,imp) in enumerate(zip(path.ccp_alphas,path.impurities))]
    pd.DataFrame(path_rows).to_csv(Path(output)/'pruning_paths.csv',index=False)
    pruning=[]
    for q in PRUNING_Q:
        def factory(train,fold):
            alpha=float(paths[fold][int(q*(len(paths[fold])-1))])
            return pipeline(DecisionTreeRegressor(ccp_alpha=alpha,random_state=42),False)
        pruning.append(evaluate(None,X,y,cv,'reg',f'prune q={q}',factory=factory))
    ridge=[evaluate(pipeline(Ridge(alpha=a)),X,y,cv,'reg',f'Ridge alpha={a}') for a in ALPHAS]
    # Small auxiliary Lasso experiment directly checks the lecture's zero-coefficient claim.
    lasso=[evaluate(pipeline(Lasso(alpha=a,max_iter=10000)),X,y,cv,'reg',f'Lasso alpha={a}') for a in [0.01,0.1,1,10]]
    dummy=evaluate(pipeline(DummyRegressor(strategy='mean'),False),X,y,cv,'reg','training mean')
    coefs=[]
    for r in ridge+lasso:
        for fold,m in enumerate(r['models']):
            coefs += [dict(name=r['name'],fold=fold,feature=f,coefficient=float(c)) for f,c in zip(X.columns,m[-1].coef_)]
    pd.DataFrame(coefs).to_csv(Path(output)/'coefficients.csv',index=False)
    save_results(baseline+depth+pruning+ridge+lasso+[dummy],'regression',output)
    return dict(baseline=baseline,depth=depth,pruning=pruning,ridge=ridge,lasso=lasso,
                optimal=[best(depth+pruning,'r2'),best(ridge,'r2')], dummy=dummy)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data-dir');p.add_argument('--output',default=str(ROOT/'results'))
    a=p.parse_args();_,X,y,cv,_=load(a.data_dir);run(X,y,cv,a.output)
