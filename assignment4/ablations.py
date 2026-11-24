"""Required ablations and mechanism checks, using unchanged course folds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.linear_model import Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from common import load, pipeline, evaluate, save_results, reg_metrics, ROOT, best, sha256
from classify import C_VALUES


def run(X,y,cv,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reduced=X.drop(columns=['ca','thal']); results=[]
    for label,features in [('full',X),('without ca thal',reduced)]:
        for k in ['linear','rbf']:
            results.append(evaluate(pipeline(SVC(kernel=k,C=1)),features,(y>0).astype(int),cv,'cls',f'{label} SVM {k} C=1'))
        for model,scale,name in [(DecisionTreeRegressor(max_depth=3,random_state=42),False,'tree d=3'),(Ridge(alpha=1),True,'Ridge alpha=1')]:
            results.append(evaluate(pipeline(model,scale),features,y,cv,'reg',f'{label} {name}'))
    preprocessing=[]
    for scale in [True,False]:
        for k in ['linear','rbf']:
            for c in C_VALUES:
                preprocessing.append(evaluate(pipeline(SVC(kernel=k,C=c),scale),X,(y>0).astype(int),cv,'cls',f'scale={scale} {k} C={c}'))
    splits=[]
    for seed in range(10):
        tr,te=train_test_split(np.arange(len(y)),test_size=0.2,random_state=seed)
        m=pipeline(DecisionTreeRegressor(max_depth=3,random_state=42),False).fit(X.iloc[tr],y[tr])
        splits.append(dict(seed=seed,**reg_metrics(y[te],m.predict(X.iloc[te]))))
    pd.DataFrame(splits).to_csv(output/'single_splits.csv',index=False)
    polynomial=[evaluate(pipeline(Ridge(alpha=a),polynomial=True),X,y,cv,'reg',f'quadratic Ridge alpha={a}') for a in [1,10,100,1000,10000]]
    save_results(results,'feature_ablation',output);save_results(preprocessing,'scaling',output);save_results(polynomial,'capacity',output)
    return dict(features=results,preprocessing=preprocessing,splits=pd.DataFrame(splits),polynomial=polynomial)

def run_followup(data_dir=None):
    df,X,y,cv,directory=load(data_dir)
    out=ROOT/'results'/'followup';out.mkdir(parents=True,exist_ok=True)
    print('Follow-up: extended RBF grid',flush=True)
    cs=[10,30,100,300,1000,3000,10000]
    gs=[0.00001,0.00003,0.0001,0.0003,0.001,0.003,0.01]
    results=[evaluate(pipeline(SVC(C=c,gamma=g)),X,(y>0).astype(int),cv,'cls',f'C={c} gamma={g}') for c in cs for g in gs]
    save_results(results,'rbf_extended',out);opt=best(results)
    # Pair rankings with the original linear optimum and record kernel geometry.
    linear=evaluate(pipeline(SVC(kernel='linear',C=.01)),X,(y>0).astype(int),cv,'cls','linear C=.01')
    geometry=[]
    for fold,(tr,te) in enumerate(cv):
        model=opt['models'][fold];z=model[:-1].transform(X.iloc[tr])
        dist=((z[:,None,:]-z[None,:,:])**2).sum(axis=2)
        upper=dist[np.triu_indices(len(z),1)];gamma=model[-1]._gamma
        geometry.append(dict(fold=fold,score_pearson=np.corrcoef(opt['score'][te],linear['score'][te])[0,1],
            gamma_distance_median=np.median(gamma*upper),support_fraction=len(model[-1].support_)/len(tr),
            auc_rbf=opt['folds'].iloc[fold].auc,auc_linear=linear['folds'].iloc[fold].auc))
    pd.DataFrame(geometry).to_csv(out/'rbf_geometry.csv',index=False)
    pruning=[evaluate(pipeline(DecisionTreeRegressor(random_state=42,ccp_alpha=alpha),False),X,y,cv,'reg',f'alpha={alpha}') for alpha in [0,.001,.003,.005,.01,.02,.03,.04,.05,.075,.1,.2,.4,.6]]
    save_results(pruning,'direct_ccp_alpha',out)
    print('Follow-up: tree structure, paired errors and training perturbations',flush=True)
    variants={};nodes=[];errors=[];stability=[]
    for label,features in [('full',X),('drop_ca',X.drop(columns='ca')),('drop_thal',X.drop(columns='thal')),('drop_both',X.drop(columns=['ca','thal']))]:
        r=evaluate(pipeline(DecisionTreeRegressor(max_depth=3,random_state=42),False),features,y,cv,'reg',label);variants[label]=r
        for fold,((tr,te),model) in enumerate(zip(cv,r['models'])):
            tree=model[-1].tree_
            for node in range(tree.node_count):
                if tree.feature[node]>=0:
                    nodes.append(dict(variant=label,fold=fold,node=node,feature=features.columns[tree.feature[node]],threshold=tree.threshold[node],samples=tree.n_node_samples[node],impurity=tree.impurity[node]))
            for row in te:errors.append(dict(variant=label,fold=fold,row=row,true=y[row],pred=r['pred'][row],squared_error=(r['pred'][row]-y[row])**2))
    save_results(list(variants.values()),'tree_feature_controls',out)
    pd.DataFrame(nodes).to_csv(out/'tree_nodes.csv',index=False)
    err=pd.DataFrame(errors);err.to_csv(out/'tree_patient_errors.csv',index=False)
    paired=err.pivot(index=['fold','row','true'],columns='variant',values='squared_error').reset_index()
    paired['squared_error_saved']=paired.full-paired.drop_both
    paired.sort_values('squared_error_saved',ascending=False).to_csv(out/'tree_paired_errors.csv',index=False)
    # Keep the test folds fixed and subsample only the training fold to perturb tree fitting.
    for fold,(tr,te) in enumerate(cv):
        for label,features in [('full',X),('drop_both',X.drop(columns=['ca','thal']))]:
            ps=[]
            for seed in range(30):
                sampled=np.random.default_rng(20261123+seed).choice(tr,size=int(.9*len(tr)),replace=False)
                model=pipeline(DecisionTreeRegressor(max_depth=3,random_state=42),False).fit(features.iloc[sampled],y[sampled])
                pred=model.predict(features.iloc[te]);ps.append(pred)
                stability.append(dict(variant=label,fold=fold,seed=seed,test_mse=mean_squared_error(y[te],pred)))
            np.save(out/f'tree_perturbation_{label}_fold{fold}.npy',np.asarray(ps))
    pd.DataFrame(stability).to_csv(out/'tree_perturbation.csv',index=False)
    print('Follow-up: natural and controlled correlated-feature Lasso',flush=True)
    coefficients=[];duplicate=[];near=[]
    for fold,(tr,te) in enumerate(cv):
        for seed in range(30):
            sampled=np.random.default_rng(20261123+seed).choice(tr,size=len(tr),replace=True)
            m=pipeline(Lasso(alpha=.1,max_iter=100000,tol=1e-7)).fit(X.iloc[sampled],y[sampled])
            coefficients += [dict(fold=fold,seed=seed,feature=f,coefficient=v) for f,v in zip(X.columns,m[-1].coef_)]
        # Deliberately duplicated ca provides a clean non-identifiability control.
        d=X.copy();d['ca_copy']=d.ca
        for order in ['original_first','copy_first']:
            columns=list(d.columns) if order=='original_first' else ['ca_copy']+[f for f in X.columns]
            m=pipeline(Lasso(alpha=.1,max_iter=100000,tol=1e-8)).fit(d[columns].iloc[tr],y[tr])
            co=dict(zip(columns,m[-1].coef_))
            duplicate.append(dict(fold=fold,order=order,ca=co['ca'],ca_copy=co['ca_copy'],test_mse=mean_squared_error(y[te],m.predict(d[columns].iloc[te]))))
        # Near-copy: deterministic perturbation 0.1% of a training standard deviation;
        # bootstrap the training set. This is a mechanism control, not new clinical data.
        for seed in range(30):
            rng=np.random.default_rng(20261123+seed)
            sampled=rng.choice(tr,size=len(tr),replace=True)
            d=X.copy();d['ca_copy']=d.ca + rng.normal(0,.001*X.ca.iloc[tr].std(),size=len(X))
            # Random coordinate order/updates reveals allocation instability at near-degeneracy.
            m=pipeline(Lasso(alpha=.1,max_iter=100000,tol=1e-6,selection='random',random_state=seed)).fit(d.iloc[sampled],y[sampled])
            co=dict(zip(d.columns,m[-1].coef_))
            near.append(dict(fold=fold,seed=seed,ca=co['ca'],ca_copy=co['ca_copy'],pair_sum=co['ca']+co['ca_copy'],
                correlation=d[['ca','ca_copy']].iloc[tr].corr().iloc[0,1],test_mse=mean_squared_error(y[te],m.predict(d.iloc[te]))))
    pd.DataFrame(coefficients).to_csv(out/'lasso_bootstrap_coefficients.csv',index=False)
    pd.DataFrame(duplicate).to_csv(out/'lasso_duplicate_order.csv',index=False)
    pd.DataFrame(near).to_csv(out/'lasso_near_duplicate.csv',index=False)
    info=dict(rbf_best=opt['name'],rbf_metrics=opt['metrics'],C_grid=cs,gamma_grid=gs,
        linear_auc=linear['metrics']['auc'],bootstrap_repetitions=30,date='2026-11-23',
        inputs={p.name:sha256(p) for p in directory.iterdir() if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2),flush=True)
    return info

def run_imputation(data_dir=None):
    _,X,y,cv,_=load(data_dir)
    out=ROOT/'results'/'followup'
    results=[]
    for strategy in ['median','mean','most_frequent','constant']:
        for name,model,scale,task in [
            ('linear SVM C=1',SVC(kernel='linear',C=1),True,'cls'),
            ('RBF SVM C=1',SVC(C=1),True,'cls'),
            ('tree depth=3',DecisionTreeRegressor(max_depth=3,random_state=42),False,'reg'),
            ('tree depth=5',DecisionTreeRegressor(max_depth=5,random_state=42),False,'reg'),
            ('Ridge alpha=10',Ridge(alpha=10),True,'reg')]:
            pipe=pipeline(model,scale)
            pipe.set_params(impute=SimpleImputer(strategy=strategy,fill_value=0))
            results.append(evaluate(pipe,X,(y>0).astype(int) if task=='cls' else y,cv,task,f'{strategy}: {name}'))
    save_results(results,'imputation_controls',out)
    frame=pd.DataFrame([dict(name=r['name'],**r['metrics']) for r in results])
    print(frame[['name','auc','r2','mae']].to_string(index=False))
    return frame

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir')
    args = parser.parse_args()
    _, X, y, cv, _ = load(args.data_dir)
    run(X, y, cv, ROOT / 'results')
    run_followup(args.data_dir)
    run_imputation(args.data_dir)

