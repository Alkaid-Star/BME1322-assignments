"""Independently recompute saved test-fold metrics without retraining models."""
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                            roc_auc_score,r2_score,mean_absolute_error,mean_squared_error)

def run(root=None,data_dir=None):
    root=Path(root or Path(__file__).resolve().parent);out=root/'results'
    data_dir=Path(data_dir or root/'assignment4-data')
    df=pd.read_csv(data_dir/'heart_cleveland.csv');y=df.num.to_numpy();binary=(y>0).astype(int)
    folds=json.loads((data_dir/'splits.json').read_text())['cleveland']['folds']
    assert sorted(sum(folds,[]))==list(range(len(df)))
    count=0;largest=0
    for prefix in ['classification','regression','feature_ablation','scaling','capacity',
                   'followup/rbf_extended','followup/tree_feature_controls','followup/direct_ccp_alpha',
                   'followup/imputation_controls']:
        predictions=pd.read_csv(out/f'{prefix}_oof.csv')
        stats=pd.read_csv(out/f'{prefix}_summary.csv').set_index('name')
        for name,g in predictions.groupby('name',sort=False):
            assert sorted(g.row.tolist())==list(range(303))
            values=[]
            for fold,test in enumerate(folds):
                z=g[g.fold==fold].sort_values('row');assert z.row.tolist()==sorted(test)
                target=y[z.row];p=z.pred.to_numpy();s=z.score.to_numpy()
                if prefix in ['classification','scaling','followup/rbf_extended'] or (prefix in ['feature_ablation','followup/imputation_controls'] and pd.notna(stats.loc[name,'auc'])):
                    t=(target>0).astype(int)
                    assert set(p).issubset({0,1}) and np.isfinite(s).all()
                    m=dict(accuracy=accuracy_score(t,p),precision=precision_score(t,p,zero_division=0),
                        recall=recall_score(t,p,zero_division=0),f1=f1_score(t,p,zero_division=0),
                        auc=roc_auc_score(t,s),specificity=recall_score(t,p,pos_label=0,zero_division=0))
                else:
                    m=dict(r2=r2_score(target,p),mae=mean_absolute_error(target,p),mse=mean_squared_error(target,p))
                values.append(m)
            recomputed=pd.DataFrame(values).mean().to_dict()
            if 'mse' in recomputed:recomputed['rmse']=np.sqrt(recomputed['mse'])
            for k,v in recomputed.items():
                delta=abs(v-stats.loc[name,k]);largest=max(largest,delta)
                assert delta<1e-10,(prefix,name,k,delta)
                count+=1
    check=pd.read_csv(out/'reproduction_check.csv')
    assert len(check)==19 and check.difference.abs().max()<=0.01
    manifest=json.loads((out/'manifest.json').read_text())
    for name,expected in manifest['inputs'].items():
        assert hashlib.sha256((data_dir/name).read_bytes()).hexdigest()==expected
    duplicate=pd.read_csv(out/'followup/lasso_duplicate_order.csv')
    mse=duplicate.pivot(index='fold',columns='order',values='test_mse')
    assert np.max(np.abs(mse.original_first-mse.copy_first))<1e-6
    natural=pd.read_csv(out/'followup/lasso_bootstrap_coefficients.csv')
    assert len(natural)==5*30*13
    near=pd.read_csv(out/'followup/lasso_near_duplicate.csv')
    assert len(near)==150 and near.correlation.min()>.99999
    import re
    for doc in ['report.md','analysis.md']:
        content=(root/doc).read_text(encoding='utf-8')
        assert 'nan' not in content.lower()
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',content):
            if not target.startswith('http'):assert (root/target).is_file(),target
    result=dict(status='passed',recomputed_metric_count=count,max_saved_metric_difference=largest,
                reproduction_metric_count=len(check),reproduction_max_delta=float(check.difference.abs().max()),
                input_hashes_unchanged=True,report_links_valid=True)
    (out/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':run()
