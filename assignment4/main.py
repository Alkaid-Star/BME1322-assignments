"""One-command reproduction: python main.py [--data-dir assignment4-data].

Exact tested versions are recorded in requirements.txt and results/manifest.json.
All learning runs locally on CPU; no external datasets or network are required.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import sys
import warnings
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from common import ROOT, load, sha256
import classify
import regress
import ablations

def reproduce_baseline(data_dir, mine):
    # Execute the unchanged course script from its data directory.
    spec=importlib.util.spec_from_file_location('course_baselines',data_dir/'baselines.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    old=Path.cwd(); out={}; stream=io.StringIO()
    try:
        os.chdir(data_dir)
        with contextlib.redirect_stdout(stream):
            module.heart(out)
            module.verify(mine,out)
    finally:
        os.chdir(old)
    return out,stream.getvalue()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,default=ROOT/'assignment4-data')
    args=parser.parse_args(); data_dir=args.data_dir.resolve()
    df,X,num,cv,_=load(data_dir)
    out=ROOT/'results';out.mkdir(exist_ok=True);(ROOT/'figures').mkdir(exist_ok=True)
    original={p.name:sha256(p) for p in data_dir.iterdir() if p.is_file()}
    warnings.filterwarnings('error',category=ConvergenceWarning)
    print('1/5 classification',flush=True); c=classify.run(X,num,cv,out)
    print('2/5 regression',flush=True); r=regress.run(X,num,cv,out)
    print('3/5 ablations',flush=True); a=ablations.run(X,num,cv,out)
    mapping={
        'cleveland/cls/SVM (linear)':c['baseline'][0],
        'cleveland/cls/SVM (RBF)':c['baseline'][1],
        'cleveland/reg/Regression Tree (d=3)':r['baseline'][0],
        'cleveland/reg/Ridge (alpha=1)':r['baseline'][1],
        'cleveland/reg/Lasso (alpha=0.01)':r['lasso'][0]}
    mine={key:{k:float(v['metrics'][k]) for k in (['accuracy','precision','recall','f1','auc'] if '/cls/' in key else ['r2','mae','rmse'])} for key,v in mapping.items()}
    print('4/5 independent course baseline verification',flush=True)
    reference,log=reproduce_baseline(data_dir,mine)
    check=[]
    for key,metrics in mine.items():
        for metric,value in metrics.items():
            ref=reference[key][metric];delta=value-ref
            check.append(dict(method=key,metric=metric,baseline=ref,mine=value,difference=delta))
    check=pd.DataFrame(check); assert check.difference.abs().max()<=0.01
    check.to_csv(out/'reproduction_check.csv',index=False)
    (out/'baseline_verify.txt').write_text(log,encoding='utf-8')
    for filename,value in [('mine.json',mine),('baseline.json',reference)]:
        (out/filename).write_text(json.dumps(value,indent=2),encoding='utf-8')
    from reporting import render
    print('5/5 tables, figures, analysis and report',flush=True)
    render(df,cv,c,r,a,check)
    ablations.run_followup(data_dir)
    ablations.run_imputation(data_dir)
    from reporting import render_followup
    render_followup()
    assert original=={p.name:sha256(p) for p in data_dir.iterdir() if p.is_file()}
    manifest=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,seed=42,single_split_seeds=list(range(10)),
        inputs=original,max_reproduction_delta=float(check.difference.abs().max()),
        fixed_fold_sizes=[len(te) for _,te in cv],class_selection='mean fold AUC',regression_selection='mean fold R2',
        source_hashes={p.name:sha256(p) for p in ROOT.glob('*.py')},
        limitations='Same fixed folds used for scanning and selection: descriptive CV, no unbiased final test estimate.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    from verify import run as verify_saved
    verify_saved(ROOT,data_dir)
    print('DONE: report.md, analysis.md, figures/, results/',flush=True)

if __name__=='__main__':main()
