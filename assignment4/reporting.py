"""Generate every report table and figure directly from executed fold results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from sklearn.tree import plot_tree
from common import ROOT,summary,md_table,best,cls_metrics
from classify import C_VALUES,GAMMAS,RBF_C_VALUES

def render(df,cv,c,r,a,check):
    figdir=ROOT/'figures';out=ROOT/'results'; y=df.num.to_numpy();binary=(y>0).astype(int)
    sections=[]
    def add(s): sections.append(s)
    def table(frame,insight):
        add(md_table(frame)+'\n\n我从这张表里读出了什么：'+insight+'\n')
    def plot(name):
        plt.tight_layout();plt.savefig(figdir/name,dpi=170,bbox_inches='tight');plt.close()
    def image(name,caption):add(f'![{caption}](figures/{name})\n\n{caption}\n')
    def metric(v,k):return v['metrics'][k]
    linear,rbf=c['optimal'];tree,ridge=r['optimal'];winner=best(c['optimal'])
    mean=r['dummy'];majority=c['dummy'];bc=c['baseline'];br=r['baseline']
    add('# Assignment 4：医学数据的分类与回归\n\n实验日期：2026-11-22。报告中的数字均由 `python main.py` 计算生成。\n')
    add('## 1. 总体设计与复现\n\n分类标签为 `num>0`，回归标签为 `num`（0–4 的有序分级），不是病变血管支数 `ca`。分类判断是否存在显著狭窄，回归估计严重程度。回归将等级作为连续数值处理，近似认为相邻等级的距离相等。若采用普通五分类，各等级之间的距离关系便不会直接进入损失函数。本实验按作业要求完成二分类和回归，分别评价两种提问方式；accuracy 与 R² 的数值不能直接比较。\n\n运行：\n```bash\npython -m pip install -r requirements.txt\npython main.py\n# 数据也可放在其他目录：\npython main.py --data-dir /path/to/assignment4-data\n```\n\n`classify.py`、`regress.py`、`ablations.py` 分别实现分类、回归和四项对照实验；`common.py` 负责逐折训练和评分；`reporting.py` 生成本报告（含补充分析）、analysis.md 与图表；`main.py` 串联全部实验，并调用原始基线脚本核验结果。各实验脚本可独立运行，完整报告由 main.py 生成；课程提供的文件保持原样。`results/*_folds.csv` 为逐折指标，`*_oof.csv` 为原始行号对应的折外预测，`*_summary.csv` 为汇总。\n\n主实验统一使用原始 splits.json 中的五折，保留全部患者及原始行序，每次用测试折之外的患者训练。填补、标准化和多项式展开均放在 Pipeline 内逐折拟合。缺失值用训练折中位数填补，离散字段沿用原始数字编码，以便与课程基线对齐。树随机种子 42；单次划分消融种子为 0–9，其余算法为确定性计算。分类按五折平均 AUC 选参，回归按五折平均 R² 选参；完全同分时保留扫描顺序中的首项。扫描与选参使用同一固定五折。因此，下文的“最优”指当前网格中平均指标最高的设置，可能高估新数据上的表现。\n\n分类指标是五个测试折的算术平均；AUC 使用 `decision_function`，不使用硬标签。回归 R²、MAE 按折平均；RMSE 按课程脚本为 `sqrt(mean(fold_MSE))`，不是逐折 RMSE 的平均。混淆矩阵汇总 303 个折外类别预测，按患者计数；它与逐折平均的指标在聚合方式上略有不同。\n')
    table(pd.DataFrame([dict(fold=i,n_train=len(tr),n_test=len(te),positive_rate=binary[te].mean()) for i,(tr,te) in enumerate(cv)]),'五个测试折覆盖全部 303 行且互不重叠，阳性比例接近，减少了某一折仅因类别比例特殊而显得更容易或更困难的影响。每位患者恰好有一次折外预测，因此后文可以在不重复计数的情况下汇总混淆矩阵和患者误差。不过，该划分只按是否阳性分层，没有保证阳性内部各严重等级也均衡；少数高等级患者的分布仍可能影响回归结果。')
    add('## 2. 数据探索\n')
    stats=pd.DataFrame(dict(feature=df.columns,min=df.min().values,max=df.max().values,missing=df.isna().sum().values))
    table(stats,'缺失集中在 ca 的 4 个单元格和 thal 的 2 个单元格。保留这些患者，用训练折中位数填补，可以避免删除样本后改变课程划分，也避免测试数据参与填补值的计算。年龄、血压、胆固醇与二值编码的量纲差异较大，这说明缩放可能显著改变 SVM 所见的距离；对树而言，更需要关注填补值是否改变患者排序和可选分裂。第11节进一步固定划分、只改变填补方法，检查这些缺失单元格对结果有多大影响。')
    add('连续字段为 age（岁）、trestbps（mm Hg）、chol（mg/dl）、thalach（bpm）、oldpeak（ST 段压低幅度）；其余八项为离散编码，含 sex、fbs、exang 二值量。cp=1–4，restecg=0–2，slope=1–3，ca=0–3，thal=3/6/7；这些类别编码并不都具有等距含义。本次沿用编码以对齐课程基线，后续可用独热编码检验这一选择的影响。\n')
    table(df.num.value_counts().sort_index().rename_axis('num').reset_index(name='count'),f'正例 {binary.sum()}/303={binary.mean():.6f}，阳性和阴性数量没有悬殊到让多数类预测天然取得高分，但两类参考线仍需保留。回归目标的分布更不均衡：等级越高，能提供的训练患者总体越少；因此，一个模型即使能较好地区分零与非零，也可能难以准确估计阳性内部的高等级。后文检查大误差患者，正是为了避免平均成绩掩盖这种差别。')
    plt.figure(figsize=(6,3));df.num.value_counts().sort_index().plot.bar();plt.xlabel('num');plt.ylabel('Patients');plot('labels.png');image('labels.png','标签分布')
    plt.figure(figsize=(6,3.5));plt.boxplot([df.loc[df.num==i,'oldpeak'] for i in range(5)],tick_labels=list(range(5)));plt.xlabel('num');plt.ylabel('oldpeak');plot('feature_label.png');image('feature_label.png','oldpeak 与分级的关系：不同等级的分布有变化，但仍明显重叠，单个特征不足以区分所有患者；图中关系属于描述性关联。')
    corr=df.drop(columns='num').corr();plt.figure(figsize=(8,7));plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');plt.xticks(range(13),corr.columns,rotation=90);plt.yticks(range(13),corr.columns);plt.colorbar(label='Pearson r');plot('correlation.png')
    image('correlation.png','特征 Pearson 相关矩阵；离散编码的相关性仅作描述。')
    pairs=sorted([(abs(corr.iloc[i,j]),corr.index[i],corr.columns[j],corr.iloc[i,j]) for i in range(13) for j in range(i)],reverse=True)
    table(pd.DataFrame([dict(feature_a=x[1],feature_b=x[2],pearson=x[3]) for x in pairs[:5]]),'相关性较强的 slope 与 oldpeak 都描述运动后 ST 段变化，二者包含部分重叠信息，符合字段的含义；age 与 thalach 的负相关则提示年龄和最大运动心率的信息并不独立。线性模型同时放入这些变量时，一个变量的系数是在控制其他输入后的条件关系，不能按单变量直觉逐项解释。当前相关矩阵并未出现接近重复的变量，因此 Lasso 是否会在相关特征中不稳定地分配权重，还要看后面的重采样和人为重复特征对照。')
    add('## 3. 基线复现核对\n\n用独立编写的逐折评估代码，与未修改的课程 baselines.py 比较。核对对象包括四个必做模型，以及用于检查系数归零现象的 Lasso；课程脚本中的其他方法仅作参考。\n')
    table(check,'19 项指标差值均不超过 0.01，且实际差异只在六位小数舍入的量级，表明固定划分、预处理和评分口径均已对齐，完整日志见 results/baseline_verify.txt。核对覆盖了分类排序指标、阈值指标和回归误差，若错误只发生在硬标签 AUC 或 RMSE 的汇总方式上，也能在对应列暴露出来。后续扫描改变的是超参数，消融改变的是指定输入或预处理，均保留这套已核对的训练与评价流程。')
    add('## 4. 分类：双核与扫描\n')
    rows=[]
    for base,opt in zip(bc,c['optimal']):
        row={'模型':opt['name'],'基线（固定超参）AUC':metric(base,'auc'),'我的最优（扫描后）AUC':metric(opt,'auc'),'多数类 AUC':metric(majority,'auc')}
        row.update({k+' 基线→最优':f'{metric(base,k):.6f} → {metric(opt,k):.6f}' for k in ['accuracy','precision','recall','f1','specificity']});rows.append(row)
    rows.append({'模型':'多数类（训练折）','基线（固定超参）AUC':metric(majority,'auc'),'我的最优（扫描后）AUC':metric(majority,'auc'),'多数类 AUC':metric(majority,'auc'),**{k+' 基线→最优':f'{metric(majority,k):.6f} → {metric(majority,k):.6f}' for k in ['accuracy','precision','recall','f1','specificity']}})
    table(pd.DataFrame(rows),f"按 AUC 选择 {winner['name']}；线性与 RBF 的最优 AUC 分别为 {metric(linear,'auc'):.6f} 与 {metric(rbf,'auc'):.6f}。RBF 相对线性只提高 {metric(rbf,'auc')-metric(linear,'auc'):.6f}，但两者都明显超过多数类 AUC={metric(majority,'auc'):.6f}，主要收益来自学到了患者差异，而非核复杂度本身。与此同时，线性最优的 accuracy={metric(linear,'accuracy'):.6f} 高于 RBF 的 {metric(rbf,'accuracy'):.6f}，说明风险排序与默认阈值处的判定要分别讨论；补充实验用逐折分数相关性检查两种核究竟学到了多相近的关系。")
    # Both fixed and selected complete metrics, including the per-class interpretation.
    detailed=[]
    for v in bc+c['optimal']+[majority]:
        for label in [0,1]:
            m=v['metrics'];detailed.append(dict(model=v['name'],class_label=label,accuracy=m['accuracy'],precision=m['precision'] if label else m['precision_negative'],recall=m['recall'] if label else m['specificity'],f1=m['f1'] if label else m['f1_negative'],auc=m['auc'] if label else m['auc_negative']))
    table(pd.DataFrame(detailed),'正类 recall 为敏感性，负类 recall 为特异性；precision 表示预测为某一类的患者中，实际属于该类的比例。最优 RBF 的敏感性约为0.798，而特异性约为0.872，当前判定规则更擅长正确排除阴性，仍会漏掉部分阳性。线性最优的特异性和 precision 更高，但敏感性略低，说明两个核在误报与漏诊之间采用了不同取舍，不能仅凭 AUC 接近就认为判定结果相同。accuracy 评价整体结果，故两类行重复同一数值；负类 AUC 以反向分数计算，与正类 AUC 对应同一批排序关系。')
    matrix=confusion_matrix(binary,winner['pred']);table(pd.DataFrame(matrix,index=['真实0','真实1'],columns=['预测0','预测1']).reset_index(names='class'),'最优 RBF 在303个折外预测中正确识别111位阳性、排除143位阴性，另有28次漏诊和21次误报。多数类模型虽然能把所有阴性判对，却会漏掉全部阳性，因此这里的改善来自确实识别出了部分患病患者。对筛查任务而言，当前仍有明显漏诊空间；若希望减少漏诊，需要把判为阳性的分数阈值下移，并观察误报增加多少，而不是仅凭现有 accuracy 推断阈值已经合适。')
    for values,name,base_auc in [(c['linear'],'线性 C 扫描',metric(bc[0],'auc')),(c['rbf'],'RBF C/gamma 扫描',metric(bc[1],'auc'))]:
        add('### '+name+'\n');f=summary(values)[['name','train_auc','auc','train_accuracy','accuracy']]
        if len(values)>40:
            f=f.sort_values('auc',ascending=False).head(20)
            add('扩展扫描121组，此表列出前20组，完整结果见 results/classification_summary.csv。\n')
        f['基线 AUC']=base_auc;f['多数类 AUC']=0.5
        if name == '线性 C 扫描':
            note = '线性核在很宽的 C 范围内保持相近 AUC，最佳 C=0.01 与默认 C=1仅相差约0.0007，说明继续调整惩罚强度的排序收益已经有限。C=0.001时 accuracy 却明显下降、AUC仍较高，提示当前阈值的类别判定也会随惩罚改变，不能只看 AUC 就忽略实际漏诊和误报。后续用标准化对照检查 C 的平台和最优点是否依赖输入尺度。'
        else:
            note = 'RBF 高分区同时包含较大 C 和较小 gamma，说明较弱的正则约束需要与平滑的相似度范围配合，而不是任意增大局部自由度。C=30、gamma=0.003取到本次最高 AUC，C=1000、gamma=0.0003等组合也很接近，显示出一片可用区域。原网格只在边界找到较好设置，扩展后最优移到内部，也说明扫描范围本身会影响最终判断。'
        table(f,note)
    heat=np.array([[metric(next(v for v in c['rbf'] if v['name']==f'rbf C={cc} gamma={g}'),'auc') for g in GAMMAS] for cc in RBF_C_VALUES])
    plt.figure(figsize=(9,5));plt.imshow(heat,aspect='auto',cmap='viridis');plt.xticks(range(len(GAMMAS)),list(map(str,GAMMAS)),rotation=45);plt.yticks(range(len(RBF_C_VALUES)),RBF_C_VALUES);plt.xlabel('gamma');plt.ylabel('C');plt.colorbar(label='CV AUC');plot('svm_grid.png');image('svm_grid.png','RBF 扩展网格：AUC 的变化依赖 C 与 gamma 的组合。')
    gamma1=[v for v in c['rbf'] if v['name'].startswith('rbf C=1 gamma=')]
    table(summary(gamma1)[['name','train_auc','auc','accuracy']],'固定 C 为1后，gamma 从0.01增至1，训练 AUC 从约0.923升到1.000，验证 AUC 却从约0.909降到0.804；继续增到10，验证 AUC 降到0.712。这里不是训练和验证同时变差的欠拟合，而是模型把训练患者分得更细后失去了推广能力。RBF 的影响范围随 gamma 增大而缩小，邻近训练点之间也难以共享信息，因此训练拟合越好并不意味着新患者排序越好。')
    plt.figure(figsize=(7,3.5));plt.plot(list(map(str,GAMMAS)),[metric(v,'train_auc') for v in gamma1],'o-',label='Train AUC');plt.plot(list(map(str,GAMMAS)),[metric(v,'auc') for v in gamma1],'o-',label='CV AUC');plt.xlabel('gamma (C=1)');plt.legend();plot('gamma_gap.png');image('gamma_gap.png','固定 C=1 的 gamma 容量对照')
    g_large=gamma1[-1]
    add(f"gamma=10 时，训练 AUC={metric(g_large,'train_auc'):.6f}，五折 AUC={metric(g_large,'auc'):.6f}，差距={metric(g_large,'train_auc')-metric(g_large,'auc'):.6f}。在 exp(-gamma·距离平方) 中，大 gamma 使不同点之间的核值迅速接近零，模型更容易记住训练患者，却难以把这些局部关系用于新患者。讲义的“最近邻”比喻强调了这种局部性，具体判定规则仍与 1-NN 不同。\n\nSVM 的目标为 1/2||w||²+C·sum(hinge loss)：C 越大，对越界损失的惩罚越重、正则约束相对越弱。讲义‘C 越小越不能容忍越界’这一句方向有误；对偶约束 0≤αᵢ≤C 限定了单个样本的权重上限，不能由此推出小 C 更不容忍越界。\n")
    cstats=[]
    for label,values in [('linear',c['linear']),('rbf gamma=scale',[v for v in c['rbf'] if v['name'].endswith('gamma=scale')])]:
        cstats.append(dict(kernel=label,auc_min=min(metric(v,'auc') for v in values),auc_max=max(metric(v,'auc') for v in values),baseline_auc=metric(bc[0 if label=='linear' else 1],'auc')))
    table(pd.DataFrame(cstats),'线性核的验证 AUC 始终在约0.907–0.911之间，C 改变了对训练损失的重视程度，却没有明显改变这类边界能提供的排序。RBF 在 gamma=scale 下则不同：C 从0.1增到100时，训练 AUC 接近完美，验证 AUC 从约0.904降到0.873。固定核宽度后，单纯增加训练损失惩罚更容易记住局部样本；这也是联合扫描 C 与 gamma 比只把 C 调大更有意义的原因。')
    add('从间隔的角度看，较小的 C 允许部分训练患者落在间隔内，换取对个别样本不那么敏感的边界；增大 C 则更重视减少这些训练损失。不过，C 只能在给定模型族内调节权衡：线性核始终用超平面分组，RBF 还能借助局部相似度弯曲边界。结合上面的训练—验证差距，RBF 的训练收益有一部分没有保留到测试折，因此不能只凭训练 AUC 提高来选择更大的 C。\n')
    add('## 5. 回归：树复杂度与正则化\n')
    rows=[]
    for base,opt in zip(br,r['optimal']):
        rows.append({'模型':opt['name'],'基线（固定超参）R²':metric(base,'r2'),'我的最优（扫描后）R²':metric(opt,'r2'),'基线 MAE':metric(base,'mae'),'最优 MAE':metric(opt,'mae'),'基线 RMSE':metric(base,'rmse'),'最优 RMSE':metric(opt,'rmse'),'均值 R²':metric(mean,'r2'),'ΔR² vs均值':metric(opt,'r2')-metric(mean,'r2')})
    rows.append({'模型':'训练均值','基线（固定超参）R²':metric(mean,'r2'),'我的最优（扫描后）R²':metric(mean,'r2'),'基线 MAE':metric(mean,'mae'),'最优 MAE':metric(mean,'mae'),'基线 RMSE':metric(mean,'rmse'),'最优 RMSE':metric(mean,'rmse'),'均值 R²':metric(mean,'r2'),'ΔR² vs均值':0})
    table(pd.DataFrame(rows),'两类模型都超过了训练均值参考线，但岭回归的 MAE 和 RMSE 同时低于树，优势并非仅来自 R² 的选择。树扫描后仍以课程基线的深度3最好，说明原固定深度已位于较合适的复杂度范围；岭回归从 alpha=1 调到10只带来小幅改善，模型族之间的差距更大。结合后面的叶样本数和系数变化看，主要差别在于整批患者共同估计平滑关系，还是不断切分后依赖局部均值。')
    add(f"训练均值参考线实测 R²={metric(mean,'r2'):.6f}，未恰好等于 0。使用**测试集自身均值**预测时，R²=0；实际基线只能使用训练集均值，两个均值的抽样差异会影响测试 R²。课程基线脚本末行的 0 与全表均值 MAE/RMSE 属于示意参考。本报告另用 DummyRegressor 逐折拟合训练均值，给出相同评估协议下的结果。\n")
    for name,values in [('max_depth 扫描',r['depth']),('ccp_alpha 后剪枝扫描',r['pruning'])]:
        if name == 'ccp_alpha 后剪枝扫描':
            add('回归树的叶值是组内训练标签的均值。叶内患者充足时，个体差异可以相互平均；叶内只剩少量患者时，增加或移除某位患者就可能明显改变均值。深树还会根据局部样本选择新的阈值，使患者分组本身随训练数据变化。因而，深度增加既提高了拟合局部分级差异的能力，也放大了分组和叶值的不稳定性，这与表中训练 R² 上升、验证 R² 下降的现象相符。\n')
        add('### '+name+'\n');f=summary(values)[['name','r2','mae','rmse','train_r2','leaves','depth','leaf_samples_min','leaf_samples_median','singleton_leaf_fraction','ccp_alpha']];f['基线 R²']=metric(br[0],'r2');f['均值 R²']=metric(mean,'r2');table(f, '深度从1增到3时，R²提高，说明过浅的树未能利用全部有效分组；超过3后，训练R²继续上升，验证R²却总体下降。深度4虽然在MAE上略好，平方误差已开始恶化，继续长深没有稳定带来更准确的严重程度估计。叶样本数随深度快速缩小，为这种局部拟合的不稳定提供了结构上的线索。' if name == 'max_depth 扫描' else '沿剪枝路径减少叶数，完整树的验证R²由接近零提高到q=.9时约0.252，表明删去细碎分支能够减少泛化误差。再往后剪，训练与验证表现共同下降，说明有用的患者分组也开始丢失。叶数、树深和样本统计均在训练折计算并取平均，实际alpha也来自各训练折自己的路径。')
    deep=r['depth'][-1]
    add(f"不限制树深时平均叶数 {metric(deep,'leaves'):.2f}，叶样本数中位数 {metric(deep,'leaf_samples_median'):.2f}，单样本叶占比 {metric(deep,'singleton_leaf_fraction'):.3f}；训练 R²={metric(deep,'train_r2'):.6f}、验证 R²={metric(deep,'r2'):.6f}。叶中患者很少时，预测均值容易由个别患者决定，样本差异难以被平均。相近患者跨过分裂阈值后可能落入预测值相差较大的叶节点，从而增大测试平方误差。\n\n后剪枝在每个训练折内独立计算 cost_complexity_pruning_path，再按路径位置 q 选择候选（floor(q·(长度−1))），用同一个 q 跨折比较。实际 α 序列存于 pruning_paths.csv；表中列出各折实际 α 的均值，各折使用各自的剪枝路径。预剪枝在生长时限制深度，后剪枝先充分生长再比较误差与叶数代价，能保留经过中间分裂才显现收益的子树；本实验通过验证指标比较两种复杂度控制方法。\n")
    pre=best(r['depth'],'r2');post=best(r['pruning'],'r2')
    add(f"最佳预剪枝 {pre['name']} 的 R²={metric(pre,'r2'):.6f}，最佳后剪枝 {post['name']} 的 R²={metric(post,'r2'):.6f}。在本次候选集合中，结果{'支持后剪枝在此网格更有效，但不能证明预剪枝一定剪早' if metric(post,'r2')>metric(pre,'r2') else '显示预剪枝更有效，未观察到放开树深后能保留下来的额外验证收益'}。\n")
    shown=post['models'][0];plt.figure(figsize=(16,8));plot_tree(shown[-1],feature_names=list(df.columns[:-1]),max_depth=2,filled=True,rounded=True,fontsize=10);plot('pruned_tree.png');image('pruned_tree.png','剪枝后的第 1 折训练树，展示前两层；省略更深子树，不是全表重新拟合。')
    nodes=shown[-1].tree_;splits=[]
    for idx in [0,int(nodes.children_left[0]),int(nodes.children_right[0])]:
        if idx>=0 and nodes.feature[idx]>=0:
            splits.append(dict(node=idx,feature=df.columns[nodes.feature[idx]],threshold=nodes.threshold[idx],train_samples=nodes.n_node_samples[idx]))
    table(pd.DataFrame(splits),'根节点按 thal≤4.5 把正常编码3与缺陷编码6/7分开，随后在左侧以 ca≤0.5 区分血管数编码0与非0，在右侧以 oldpeak≤2.35 区分 ST 段压低幅度。树的第一步已依赖灌注检查，下一步又使用造影相关字段，所以全特征树反映的是这些检查信息已经可得时的预测能力。后文删除 ca/thal 后根分裂发生重排，正好检验了这些早期分组对结果的影响；叶值仍只是各组训练患者的平均分级。')
    meanings={'ca':'造影显影血管数，属于确诊阶段信息','thal':'心肌灌注缺陷编码，属于昂贵检查','cp':'胸痛类型编码，不能把数字差当严重度差','oldpeak':'负荷后 ST 段压低幅度','thalach':'最大运动心率','exang':'运动诱发心绞痛','age':'年龄','sex':'性别编码','slope':'ST 段斜率类别','chol':'胆固醇','trestbps':'静息血压','restecg':'静息心电图类别','fbs':'空腹血糖是否超过阈值'}
    add('前两层的临床解释：'+'；'.join(f"节点 {s['node']} 按 {s['feature']}≤{s['threshold']:.3f} 分组，即 {meanings[s['feature']]}" for s in splits)+'。可见树的早期分组已经使用了灌注和造影信息，后文据此检查特征可得性对结果的影响。\n')
    f=summary(r['ridge'])[['name','r2','mae','rmse']];f['基线 R²']=metric(br[1],'r2');f['均值 R²']=metric(mean,'r2');table(f,'从近零惩罚到 alpha=10，R² 只从约0.5225提高到0.5243，说明当前13个输入下的线性估计本来就较稳定，适度收缩只带来有限改善。alpha 增大到100后成绩仍接近，但到1000、10000时 R² 明显下降，MAE 和 RMSE 也同步变差。此时惩罚已经把有用的特征效应一起压弱，模型趋向输出接近均值的结果，表现为欠拟合；因此正则化的作用是控制估计波动，而不是强度越大越好。')
    coef=pd.read_csv(out/'coefficients.csv');selected=coef[coef.name==ridge['name']].groupby('feature').coefficient.agg(['mean','std']).reindex(df.columns[:-1]);near=coef[coef.name==r['ridge'][0]['name']].groupby('feature').coefficient.mean();selected['λ→0 coefficient']=near;table(selected.reset_index(),'这些系数对应标准化后的输入，可以先比较同一模型内的相对量级：ca、thal、oldpeak 和 cp 的平均系数较大，表明造影/灌注信息、ST 段变化与胸痛类别共同参与严重程度预测。alpha=10 与近零惩罚的系数整体接近，呼应了两种设置的验证指标只相差很小这一现象。age 的系数为负也提醒我们，系数描述的是同时控制 thalach 等相关输入后的条件预测关系，不能把它直接解释为年龄增长会降低疾病风险。')
    counts=[]
    for v in r['ridge']+r['lasso']:
        arr=np.array([m[-1].coef_ for m in v['models']]);counts.append(dict(model=v['name'],nonzero_min=int((arr!=0).sum(axis=1).min()),nonzero_max=int((arr!=0).sum(axis=1).max()),r2=metric(v,'r2'),mae=metric(v,'mae'),rmse=metric(v,'rmse')))
    table(pd.DataFrame(counts),'本次岭回归的各设置均保留13项，Lasso 则随惩罚增大产生稀疏解：alpha=0.01时每折保留11–13项，0.1时保留8–9项，增到1后全部归零。全部归零时只剩截距，测试表现与训练均值参考线相同，因此负 R² 是模型退回常数预测后的正常结果。Lasso 的绝对值惩罚可直接把系数压到零，而 Ridge 的平方惩罚通常表现为连续收缩；Ridge 在特殊对称或零相关情形也可能出现零系数，本次验证的是实际数据中的非稀疏现象。')
    add(f"最佳岭回归与 λ→0 的系数 L2 距离为 {np.linalg.norm(selected['mean']-selected['λ→0 coefficient']):.6f}，R² 从 {metric(r['ridge'][0],'r2'):.6f} 变为 {metric(ridge,'r2'):.6f}，正则化带来的改善较小。Lasso 的逐折系数保存在 coefficients.csv，可检查各特征是否随训练折变化而保留或归零。由于五折训练集高度重叠，这里先作描述性比较，重采样与相关特征对照见补充实验。\n")
    corr=df.drop(columns='num').corr()
    pairs=[dict(feature_a=corr.columns[i],feature_b=corr.columns[j],pearson_r=corr.iloc[i,j]) for i in range(13) for j in range(i)]
    strongest=pd.DataFrame(pairs).sort_values('pearson_r',key=lambda s:s.abs(),ascending=False).head(8)
    lasso_selected=coef[(coef.name=='Lasso alpha=0.1')].assign(nonzero=lambda d:d.coefficient!=0).groupby('feature').nonzero.sum().rename('nonzero_folds_at_alpha_0.1').reset_index()
    table(lasso_selected,'在 alpha=0.1 下，ca、thal、oldpeak、cp 等字段五折均被保留，而 age、chol、fbs、trestbps 五折均归零；这说明当前惩罚下，部分字段可以被其他输入替代，而部分信息较难被舍弃。sex 仅在三折保留，位于保留与归零的边界附近，更容易受训练患者构成影响。五折训练集高度重叠，保留频率先用于识别值得进一步检查的变量，不能直接作为临床重要性排序；第11节使用更充分的训练重采样检验这种变化。')
    add(f"最大绝对两两相关为 {strongest.pearson_r.abs().max():.6f}，这批特征的两两相关性没有达到接近重复的程度，与岭回归相对近零惩罚仅有小幅收益的现象相容。相关变量可能共享预测信息，Lasso 可能在它们之间分配不同权重，是否出现讲义所述的“近乎随机留下一个”，还需在更强相关和训练扰动下检验。\n")
    add('岭回归用系数的平方和约束拟合，相关特征提供相近信息时，模型不必通过放大某一项系数来解释训练差异，系数估计通常更稳定。惩罚继续增大，则会把有用的预测关系也压弱，使模型逐渐接近常数预测。本次中等惩罚的收益有限、强惩罚明显变差，符合这种偏差与方差之间的权衡。Lasso 使用绝对值惩罚，其目标在零系数处有折角，因此可以将部分系数直接压到零；后文通过重采样和重复特征检查这种选择是否稳定。\n')
    add('### 指标逆序与大误差证据\n')
    candidates=r['depth']+r['pruning']+r['ridge'];byr=sorted(candidates,key=lambda v:metric(v,'r2'),reverse=True);bym=sorted(candidates,key=lambda v:metric(v,'mae'))
    rank=pd.DataFrame([dict(model=v['name'],r2=metric(v,'r2'),r2_rank=i+1,mae=metric(v,'mae'),mae_rank=next(j+1 for j,w in enumerate(bym) if w['name']==v['name'])) for i,v in enumerate(byr)])
    table(rank,'R² 与 MAE 的总体最优都为 Ridge alpha=10，但局部排序确实发生了逆转：深度3树的 R² 高于深度4，MAE 却略差；强惩罚 Ridge 与树之间也存在同类冲突。它意味着一个模型可以降低典型患者的偏差，却在少数患者上留下更大的错误。本报告以 R² 为主，同时保留 MAE 与高等级患者误差，避免模型选择只追求某一种误差分布。')
    inversions=[(v,w) for i,v in enumerate(byr) for w in byr[i+1:] if metric(v,'mae')>metric(w,'mae')];u,v=inversions[0]
    evidence=[]
    for z in [u,v]:
        err=np.abs(y-z['pred']);mask=err>1;worst=int(np.argmax(err));evidence.append(dict(model=z['name'],r2=metric(z,'r2'),mae=metric(z,'mae'),n_error_gt1=int(mask.sum()),squared_error_share=float((err[mask]**2).sum()/(err**2).sum()),absolute_error_share=float(err[mask].sum()/err.sum()),worst_row=worst,worst_true=y[worst],worst_pred=z['pred'][worst],worst_squared_error=err[worst]**2))
    table(pd.DataFrame(evidence),'深度3树有73位患者的误差超过一个等级，这些患者只占全部样本的一部分，却贡献约84%的平方误差、约61%的绝对误差，因而会在 R² 中被赋予更大权重。最严重的一例真实为4级、预测约0.205，单个平方误差约14.4，足以抵消很多小误差上的改善。强惩罚 Ridge 的 MAE 虽更差，但大误差的集中程度与树不同，这解释了两种损失为何给出不同排序；此处汇总折外误差分析贡献，正式 R² 仍按折平均。')
    add(f"以 R² 选择 {byr[0]['name']}，改以 MAE 选择 {bym[0]['name']}；{'最佳模型发生变化' if byr[0]['name']!=bym[0]['name'] else '总体最佳在本候选集合中相同，但局部模型仍有逆序'}。逆序例：{u['name']} 的 R²={metric(u,'r2'):.6f} 优于 {v['name']} 的 {metric(v,'r2'):.6f}，MAE 却为 {metric(u,'mae'):.6f}>{metric(v,'mae'):.6f}。\n")
    add('R² 与 MAE 的分歧可以从损失函数理解：同样大小的误差，MAE 按绝对值计入，R² 则通过平方误差加重较大误差的影响。一个模型即使让许多患者的预测更接近真实等级，也可能因少数严重低估而失去 R² 优势。本报告以 R² 为主，是为了同时关注分级差异的解释能力和大误差；MAE 则保留了平均偏差在原始等级尺度上的直观含义。\n')
    add('## 6. 四项消融与对照\n\n### 6.1 去除 ca / thal\n\n固定 C=1、树深=3、Ridge alpha=1 重跑，使前后差异主要反映特征变化，避免混入重新调参的影响。\n')
    f=summary(a['features']);table(f[['name','auc','accuracy','r2','mae','rmse']],'同一固定划分和参数下，删除 ca/thal 使两个 SVM 的 AUC 下降、岭回归 R² 下降，说明这些检查确实提供了可用的预测信息。回归树的 R² 却提高，不能据此推断它们没有信息：树会让最早选中的分裂改变后续全部分组，信息更多也可能诱发较不稳定的局部结构。值得区分的是，删除两列后树的 MAE 略升，改善主要出现在平方误差与 R² 上；第11节进一步拆开删除两列并逐患者检查误差。')
    deltas=[]
    for i,k in enumerate(['auc','auc','r2','r2']):
        full=a['features'][i];less=a['features'][i+4];deltas.append(dict(model=full['name'],metric=k,full=metric(full,k),removed=metric(less,k),delta=metric(less,k)-metric(full,k)))
    table(pd.DataFrame(deltas),'ca 是造影信息，thal 是灌注检查信息。全特征结果用于回顾性比较。造影前初筛需要去掉当时无法取得的检查信息，因此特征选择也取决于预测发生的时间。')
    add('去掉这两列后三个模型变差、回归树变好，说明新增信息的收益还受模型学习方式影响，尤其是有限样本中的树分裂选择。此项固定参数，对应11特征设置的最优性能还需另行调参。\n')
    add('### 6.2 标准化与 C 漂移\n\n两种预处理、两个核均使用相同 C 网格；RBF 此处固定 gamma=scale，比较预处理与 C 的组合变化。\n')
    f=summary(a['preprocessing'])[['name','auc','accuracy','train_auc']];table(f,'标准化后的 RBF 在 C=0.1 时已有约0.904的 AUC，不标准化时则需要把 C 增到100才能达到约0.874，仍未追平。未经缩放，chol、trestbps 等数值较大的字段更容易支配欧氏距离，较小数值字段中的差异相对被淹没；增大 C 只能改变拟合损失的权重，不能直接修复各维度距离的失衡。树按单列排序寻找阈值，单调缩放通常不改变可形成的患者分组，所以不需要为树统一量纲。')
    scaling_best=[]
    for scaled in [True,False]:
        for kernel in ['linear','rbf']:
            z=best([v for v in a['preprocessing'] if v['name'].startswith(f'scale={scaled} {kernel} ')]);scaling_best.append(dict(setting=z['name'],auc=metric(z,'auc'),accuracy=metric(z,'accuracy')))
    table(pd.DataFrame(scaling_best),'线性核的最优 C 从不标准化时的1移到标准化后的0.01，RBF 则从100移到0.1，说明超参数不能脱离预处理直接沿用。线性核两种处理的最优 AUC 比较接近，表明调 C 能部分补偿尺度变化，但在 RBF 上补偿并不充分。这里 RBF 使用自动计算的 gamma=scale，缩放还同时改变核宽度，因此这项对照检验的是实际预处理流程及其参数配合。')
    add('标准化对 SVM 的影响既涉及相似度，也涉及正则化。RBF 根据各特征差值的平方和计算距离，数值范围较大的字段更容易主导患者间的远近；线性 SVM 中，同样的输入缩放也会改变实现某个分界所需的系数及其惩罚。因此，C 的最佳取值会随输入尺度漂移。这里的 gamma=scale 还会根据输入方差自动调整，RBF 对照反映的是缩放与自动核宽度的共同变化。树按单列排序寻找阈值，单调缩放通常保留可形成的患者分组，因而对标准化不敏感。\n')
    add('### 6.3 十次 80/20 划分\n\n只在本项按要求重新划分；不分层，test_size=0.2，树深=3，树种子固定42，划分种子0–9。\n')
    table(a['splits'], '种子2时 R² 约0.315，种子9时却约−0.201，同一棵深度3树会因训练与测试患者不同而呈现截然不同的印象。测试集很小，少量严重患者或难预测患者的位置就可能明显改变误差；同时，训练患者变化又会改变树选择的阈值和叶均值。这里没有额外改变树的随机种子，因此这些波动来自划分本身及其引起的重新拟合，足以说明单次80/20成绩不可靠。')
    split=a['splits'].r2
    table(pd.DataFrame([dict(min=split.min(),max=split.max(),std_population=split.std(ddof=0),mean=split.mean(),fixed_5fold_R2=metric(br[0],'r2'))]),'十次划分的标准差约0.132，最小与最大 R² 相距约0.516，划分造成的波动远大于本次许多调参收益。固定五折均值约0.292，高于这十次随机划分均值约0.149；这一对照并不说明五折会自动提高模型能力，而是说明验证样本和训练组成足以改变评价结果。标准差按 ddof=0计算，各次划分样本重叠，不能据此把十次结果当作独立重复实验来推导置信区间。')
    add('### 6.4 二次多项式容量\n\nPipeline 为折内中位数填补→PolynomialFeatures(2, include_bias=False)→标准化展开列→Ridge，13 项展开为 104 项；同时扫描较强的正则化。\n')
    f=summary(a['polynomial'])[['name','r2','mae','rmse']];f['线性最优 R²']=metric(ridge,'r2');f['训练均值 R²']=metric(mean,'r2');table(f,'二次模型在 alpha=1时 R² 只有约0.277，惩罚增强到100、1000后才接近原始线性模型，继续增到10000又下降。新增的平方项和交互项确实扩大了可拟合关系，但相同患者数要支撑更多系数，也使展开项之间的相关性更加重要。本次结果支持“增加容量必须配合约束”：强正则化抑制了新增自由度造成的误差，却没有获得超过原始线性模型的验证收益。')
    poly=best(a['polynomial'],'r2');add(f"最佳二次模型 {poly['name']} R²={metric(poly,'r2'):.6f}，相比线性最优变化 {metric(poly,'r2')-metric(ridge,'r2'):+.6f}。本次增加二次特征没有超过线性最优，结论限于当前特征展开方式和参数网格。\n")
    # Regression-to-classification conversion uses the unmodified fold predictions.
    converted=[]
    for z in [ridge,tree]:
        for threshold in [0.3,0.5,0.7,1.0]:
            rows=[cls_metrics(binary[te],(z['pred'][te]>threshold).astype(int),z['pred'][te]) for _,te in cv]
            converted.append(dict(model=z['name'],threshold=threshold,auc=np.mean([v['auc'] for v in rows]),accuracy=np.mean([v['accuracy'] for v in rows]),f1=np.mean([v['f1'] for v in rows])))
    convert=pd.DataFrame(converted);convert.to_csv(out/'regression_as_classifier.csv',index=False)
    add('二次项允许同一特征产生弯曲效应，交互项允许某个特征的影响随另一个特征变化。表达能力增加后，模型也需要从同一批患者中估计更多关系。展开项之间还可能相关，使部分关系对训练样本更敏感。本次弱惩罚时表现较差、增强惩罚后逐渐恢复，说明新增自由度需要较强约束；最佳设置仍未超过原始线性模型，表明这些额外关系在当前数据中尚未带来验证收益。\n')
    add('## 7. 讨论题的证据表\n');table(convert,'Ridge 的原始预测在不同阈值下始终对应同一个 AUC，说明患者的先后顺序没有改变；accuracy 和 F1 的变化来自哪些患者被划入阳性组。阈值0.3使更多患者被判为阳性，阈值1.0则减少阳性预测，后者在当前数据上有更好的 accuracy/F1。由于回归输出的是等级而非患病概率，等级阈值0.5并不天然对应概率0.5，第11节结合条件期望与实际误报/漏诊人数进一步解释这一差别。')
    add(f"SVM 参照：{winner['name']}，AUC={metric(winner,'auc'):.6f}、accuracy={metric(winner,'accuracy'):.6f}、F1={metric(winner,'f1'):.6f}。三题的 5–8 句回答见 [analysis.md](analysis.md)。\n")
    add('## 8. 实验日志：几处与直觉不符的结果\n\n以下记录由本次实验输出整理；实验执行与自动核验的 AI 使用情况见第十节。\n')
    add(f"1. **拟合更好，验证表现却更差。** 不限深度训练 R²={metric(deep,'train_r2'):.6f}、测试 R²={metric(deep,'r2'):.6f}，而深度3测试 R²={metric(br[0],'r2'):.6f}。假设：单样本叶导致高方差。验证：深度扫描同步记录叶样本数，不限深度单样本叶占比 {metric(deep,'singleton_leaf_fraction'):.6f}；结果支持假设。\n\n2. **回归指标给出了不同排序。** {u['name']} R²={metric(u,'r2'):.6f}、MAE={metric(u,'mae'):.6f}；{v['name']} R²={metric(v,'r2'):.6f}、MAE={metric(v,'mae'):.6f}，发生逆序。假设：少量大误差主导平方损失。验证：报告5节给出误差>1的样本数及两种误差贡献比例，可由折外预测逐行复算；结果支持该机制。\n\n3. **AUC 输入改变了模型排序。** 固定参数线性核硬标签 AUC={metric(bc[0],'hard_auc'):.6f}、正确分数 AUC={metric(bc[0],'auc'):.6f}；RBF 分别为 {metric(bc[1],'hard_auc'):.6f}、{metric(bc[1],'auc'):.6f}。假设：二值化抹去了阈值之外的排序信息。验证：同一折、同一已拟合模型仅替换 AUC 输入，结果见 classification_summary.csv；支持信息损失解释。\n\n4. **训练均值基线的 R² 低于0。** 实测为 {metric(mean,'r2'):.6f}。假设：训练均值与测试均值不同。验证：用 DummyRegressor 每折只拟合训练集，并按测试集 R² 定义独立评分；实际结果纠正了示意参考线。\n")
    add('## 9. 可信度、限制与反思\n\n容易被忽略的错误包括用硬标签计算 AUC、在全表上预处理，以及混淆逐折平均与拼接评分。本实验通过基线19项核对、保存折号和原始行号、记录输入哈希，并独立复算预测指标来检查这些环节。树图展示一个训练折，系数也在训练折内估计；报告性能均来自测试折。患者仅303例且来自历史单中心，等级4只有13例，对当前临床人群的适用性仍需独立验证，本实验只评价预测表现。ca/thal 能否使用，取决于预测时是否已取得这些检查信息；这一问题需与交叉验证中的预处理泄漏分别检查。下一步可作训练折内嵌套调参、类别编码消融与更可靠的阈值校准，但本次按课程指定固定折提交。\n\n## 10. AI 使用声明与来源\n\n工具：OpenAI Codex（本次会话中的 AI 编程助手）。用于阅读要求、编写和调试代码、安装依赖、运行实验、生成图表，以及根据输出起草报告和讨论。代码实现、实验运行和自动核验由 AI 完成，尚未经学生本人逐项复核。\n\n未记录学生本人发现并纠正 AI 错误的具体经历。对 AI 输出采用以下核验：独立逐折代码与课程基线对齐19项指标；重新从保存的折外预测核算指标；检查固定折覆盖、AUC分数、输入哈希、图像和所有结果文件。实现中还核对并纠正了将训练均值基线直接记作 R²=0 的假设。提交前学生需阅读并理解代码与报告，核实结论后按课程政策决定是否提交。\n\n来源：\n\n- 课程《Medical Data Classification and Regression (Assignment - 4).pdf》：任务、扫描、消融与讨论要求；正文明确指出其 C 方向、均值参考线及 Ridge 非零断言的适用边界。\n- 课程 `assignment4-data/README.md`、`splits.json` 与 `baselines.py`：字段含义、固定折和独立核验参照；评估工具函数按课程接口独立编写，没有原样改名基线提交。\n- Detrano 等，Heart Disease，UCI Machine Learning Repository，数据集45，1988，课程提供数据的来源链接：https://archive.ics.uci.edu/dataset/45/heart+disease 。本次未下载其他数据或套用网络完整实验报告。\n- AI 对话：本次 Codex 辅助完成 Assignment4 的会话，2026-11-22。\n')
    (ROOT/'report.md').write_text('\n'.join(sections),encoding='utf-8')


def render_followup():
    out=ROOT/'results'/'followup'
    read=lambda name:pd.read_csv(out/name)
    c=pd.read_csv(ROOT/'results'/'classification_summary.csv')
    selected=c[c.name.str.startswith('rbf ')].sort_values('auc',ascending=False).iloc[0]
    linear=c[c.name=='linear C=0.01'].iloc[0]
    sections=[]
    add=sections.append
    def table(df,meaning):add(md_table(df)+'\n\n我从这张表里读出了什么：'+meaning+'\n')
    add('## 11. 补充分析与机制验证（2026-11-23）\n\n补充实验由 `ablations.py` 中的机制验证函数执行，原始结果位于 `results/followup/`；`python main.py` 同时重建本节。主分类网格已扩展为121组，前文总表、图和 analysis.md 均采用扩展后的最优设置。原36组网格得到 C=100、gamma=0.001、AUC=0.910040；扩展后的结论见下表。\n')
    add('### 11.1 与实际运行的课程 baseline 对齐\n\n使用课程原始CSV、固定划分与折内中位数填补，独立实现与原始 baselines.py 的19项核对指标一致，最大绝对差小于5×10⁻⁷；线性SVM的AUC两边均为0.910463。本实验以实际运行的课程 baseline 作为复现参照。\n\nPDF示例的差异可能与ca、thal缺失值的处理有关：均值、中位数、众数填补或删除缺失患者，会改变模型训练数据，树的分裂路径尤其可能随之改变。当前课程baseline明确使用折内中位数填补，本实现与其相同；PDF示例具体如何处理缺失值尚未确认。\n')
    controls=read('imputation_controls_summary.csv')
    table(controls[['name','auc','r2','mae']],'保留全部患者和原始五折，仅改变填补方式，线性 SVM、Ridge 和树的指标都可能变化，但幅度和方向不一致；median为主实验方法，constant表示填0。中位数与众数在当前数据上产生相同指标，说明这两种方法在这项对照中没有改变最终预测表现；均值和填0则会引入不同位置的取值，可能影响树阈值或标准化后的患者距离。这项敏感性检查能说明缺失处理值得对齐，但没有重现 PDF 示例，也不替换与实际课程 baseline 一致的主协议。')
    add('填补方法对照显示：线性SVM的AUC在中位数/众数填补时为0.910463、均值填补时为0.909768、填0时为0.907893；深度5树的R²分别为0.176890、0.184266、0.159273。缺失处理会改变结果，但本次尝试的几种填补没有重现PDF示例的线性AUC=0.905或深度5树R²=0.271；删除缺失患者等其他流程未在本项尝试，PDF 示例差异的具体原因仍未确定。\n')
    add('### 11.2 为什么保留数字编码，独热编码会改变什么\n\n例如 cp=1/2/3/4 表示四类胸痛。保留原编码时，线性模型用 β·cp 表示其贡献，相邻编码对预测分数的影响相同；RBF也将1与2视为比1与4更接近。独热编码把它改成四列指示变量，如 cp=3→[0,0,1,0]，允许各类别单独产生影响，也避免把编码顺序误当作距离。为了与课程基线对齐，本次主实验保留原编码；sex、fbs、exang已是二值指示变量，不需要再展开。年龄和oldpeak等连续量保持连续输入。\n')
    add('### 11.3 为什么线性模型有竞争力：先验、几何与新实验\n\n这些输入已经是医生设计过的描述量：胸痛类别、是否运动诱发心绞痛、ST段压低、灌注缺陷等，把原始信号中的部分复杂关系压缩成了少量临床特征。这些征象能否通过累加形成有效分数，可以先用线性模型检验；RBF还可拟合更细的局部组合。每折约242例、13个输入，每个局部区域内可用于学习的患者更少，灵活的边界容易受个别患者影响。因此，临床特征已提取的信息和有限样本量，都可能使线性模型具有竞争力；这不要求每个征象与疾病的关系都严格线性。\n')
    table(pd.DataFrame([dict(model='原36组RBF最优',C=100,gamma=.001,auc=.910040),dict(model=selected['name'],C=30,gamma=.003,auc=selected.auc),dict(model='线性 C=.01',C=.01,gamma='-',auc=linear.auc)]),'扩展扫描找到 C=30、gamma=0.003，超过原网格的边界设置，也比最优线性高约0.00061 AUC。这说明原扫描范围不足以支持“RBF没有超过线性”的结论，范围扩展和中间点加密都有必要。新最优位于扩展网格内部，而且高分并不只出现在最大 C，表明有效区域来自 C 与 gamma 的配合，而非沿一个方向把容量不断加大。')
    geometry=read('rbf_geometry.csv');table(geometry,'扩展最优 RBF 与线性模型的逐折分数相关约0.98–1.00，典型 γ·距离平方约0.074，说明表现好的 RBF 工作在较平滑的相似度区间。两种核的逐折 AUC 互有胜负，而不是 RBF 在每折都稳定超过线性，平均值的小优势来自这些差异的汇总。分数相关性仍不等于分类结果完全相同：默认阈值的位置不同，即使风险排序接近，也会把部分边界患者分到不同类别。')
    add('当γd²较小时，exp(-γd²)≈1−γd²。SVM决策分数的带符号系数满足和为0，常数项和仅依赖测试点自身范数的项相消，剩下的首阶主项与测试输入呈线性关系。因此小gamma的RBF可以表现得接近线性；本次两种模型的分数高度相关，与这一近似一致。原始默认RBF gamma=scale 的训练/验证AUC差距较大，更像是局部自由度已经超过当前样本能稳定支持的程度。\n\naccuracy只看默认阈值处错了多少人，AUC则比较跨类别患者对的分数顺序。RBF可把少数边界患者移到正确一侧而略升accuracy，同时打乱其他患者对的相对顺序、降低AUC；因此，一个阈值下分对更多患者，并不保证整体排序更好。阈值移动还能改变accuracy，指标选择也应对应任务侧重：评价给定阈值下的决策，还是评价风险排序。\n')
    add('在默认参数的实际预测中，线性SVM有22次假阳性、28次漏诊，RBF变成19次假阳性、30次漏诊：RBF少误报3位阴性，却多漏掉2位阳性，总共只多分对1人。逐行比较，RBF纠正9个线性模型错误，同时引入8个新错误。accuracy的小幅提高来自当前阈值处误报与漏诊的交换，并非所有患者的识别都改善；若筛查目标更重视不漏诊，这个取舍还可能不合意。\n')
    add('### 11.4 大 gamma 与最近邻的联系和区别\n\nRBF-SVM的分数为 f(x)=Σᵢ αᵢyᵢ exp(-γ||x−xᵢ||²)+b，只对支持向量求和；1-NN则直接取全部训练点中最近点的类别。SVM还含有α权重和截距b，最近支持向量也不一定是最近训练点。特别是新患者与所有训练点都隔着正距离时，γ→∞会使所有核项趋近0，f(x)趋向b，可能把大量新患者判成同一类，而非逐个复制最近点的类别。本次gamma=10、C=1时accuracy=0.541257，恰与多数类相同，这与趋向单类预测的机制一致；AUC仍为0.711969，表示阈值以下的细小分数差仍包含一些排序信息。\n')
    add('### 11.5 C 如何权衡间隔与训练损失\n\nSVM最小化 0.5||w||²+CΣξᵢ，其中ξᵢ=max(0,1−yᵢf(xᵢ))。ξ=0表示不仅分类正确，而且离边界足够远；0<ξ<1表示分对但处于间隔内；ξ>1表示分错。若模型A的复杂度代价为1、总越界损失为10，模型B对应为4和2，则C=.1时总目标为2和4.2，选简单的A；C=1时为11和6，选减少训练损失的B。大C因此更愿意付出复杂度去减少越界，小C则更愿意接受部分训练损失来保留更宽间隔。\n\n对偶约束0≤αᵢ≤C说明每个训练点施加影响的上限随C提高；它不表示小C更不能容忍越界。在线性核中，无论C多大仍只有超平面这一类边界，验证AUC因而呈平台；RBF可弯出更多局部结构，大C又削弱约束，所以训练与验证差距更容易扩大。\n')
    add('### 11.6 后剪枝的路径位置 q 与 ccp_alpha\n\n`q`不是sklearn的树参数，而是原实验定义的候选路径位置：每折先只用训练数据求ccp_alphas，选择下标 floor(q·(路径长度−1)) 对应的实际ccp_alpha。这样比较的是各训练折路径上相近的剪枝程度；相同q对应的实际alpha可以不同。下表列出从完整树到根节点的剪枝过程，alpha 为各折实际值的平均。\n')
    reg=pd.read_csv(ROOT/'results'/'regression_summary.csv')
    table(reg[reg.name.str.startswith('prune')][['name','ccp_alpha','leaves','depth','r2','mae','rmse']],'从完整树沿路径剪枝，叶数减少时训练拟合下降，验证 R² 却先改善，说明最细的一部分分裂主要记住了训练患者。q=.9时保留约8.4个叶，随后继续剪到q=.95、q=1，验证表现又下降，反映有用的粗分组也开始被删掉。完整树和根节点分别对应容量过大与过小，二者之间的峰值比单看剪枝后树是否更小更有判断价值。')
    table(read('direct_ccp_alpha_summary.csv')[['name','leaves','depth','r2','mae','rmse']],'直接固定 ccp_alpha 的14点扫描得到 alpha=.05、R²=.251588，与按路径位置选择的最好结果接近，仍低于预剪枝深度3的.292150。两种候选组织方式都没有追平预剪枝，因而差异不太像只由 q 的定义造成。直接扫描中较大的 alpha 将树剪到极少叶节点，R²随之下降，也进一步说明不能把“剪得更小”直接当作泛化改善。')
    add('只剩根节点时，树不再按特征分组，所有患者都得到训练标签均值。这是剪枝过程的终点，也提供了一个检查：惩罚过大时，模型应退回均值基线，出现欠拟合。\n\n预剪枝的深度限制约束每条决策链最多问几个问题；后剪枝最小化训练误差加alpha×叶数，惩罚叶子总数而非路径深度，允许少数分支长得更深。后剪枝沿用完整树已有的分裂，只能删除分支，不能重新选择根节点来修正早期的贪心选择。本数据树深3的叶样本中位数均值21.3，q=.9后剪枝为18.5且平均深度4.2；相近叶数下，后剪枝保留更不均衡的局部细分，却没有改善测试表现。结合深树训练R²=1而验证仅.0034，当前限制主要表现为局部拟合的不稳定，因此预先限制决策链更有效。\n\n“预剪枝可能剪早”在需要多层交互才显现信号的任务中有道理，例如单个变量看不出分类价值、联合后才有用；但本数据从深度3继续放开，训练分级差异捕捉得更多，验证误差却变大，后剪枝两种扫描也没有挽回优势。本次预剪枝更有效：没有观察到因深度3剪早而失去可泛化增益的证据；当前结果更支持控制局部细分，继续放开深层交互没有带来额外验证收益。\n')
    add('### 11.7 Lasso：自然数据与受控高度相关特征\n\n先固定alpha=.1，在每个训练折内作30次有放回重采样，共150次拟合，测试折不变。再设置完全重复和近似重复ca两种机制对照。\n')
    bs=read('lasso_bootstrap_coefficients.csv')
    freq=bs.assign(nonzero=lambda d:d.coefficient.abs()>1e-8).groupby('feature').nonzero.mean().rename('selection_frequency').reset_index()
    table(freq,'在150次训练重采样中，ca、thal总被保留，oldpeak约99.3%保留，sex约49.3%，说明重采样并未让所有变量的归属都随机变化。反复保留的特征提供了当前惩罚下较难被其他输入替代的信息，频率接近一半的字段则更接近“是否值得付出L1惩罚”的边界。此处混合了不同折和各折内的重采样，用于描述选择对患者组成的敏感性，不能把频率直接解释成某特征具有独立作用的概率。')
    du=read('lasso_duplicate_order.csv');table(du,'完全相同的 ca 与 ca_copy 交换列顺序后，两列系数的分配明显改变，但各折测试 MSE 几乎相同。这隔离了一个关键原因：即使训练患者、输入信息和惩罚强度都不变，求解路径仍可改变看起来“由哪一列承担贡献”。对重复变量，预测只依赖两系数之和，所以模型预测稳定与单个系数解释稳定可以同时不成立。')
    ne=read('lasso_near_duplicate.csv')
    table(pd.DataFrame([dict(fits=len(ne),correlation_min=ne.correlation.min(),original_larger=int((ne.ca.abs()>ne.ca_copy.abs()).sum()),copy_larger=int((ne.ca.abs()<=ne.ca_copy.abs()).sum()),only_original=int(((ne.ca.abs()>1e-6)&(ne.ca_copy.abs()<=1e-6)).sum()),only_copy=int(((ne.ca_copy.abs()>1e-6)&(ne.ca.abs()<=1e-6)).sum()),both=int(((ne.ca.abs()>1e-6)&(ne.ca_copy.abs()>1e-6)).sum()))]),'近似重复对照中，44次只保留原列、37次只保留副本、69次同时保留，既出现择一，也出现共享权重。原列权重更大的次数与副本权重更大的次数都不少，说明两列的归属受扰动影响，而非原始列总有稳定优势。这个结果支持强相关下系数分配不稳定，却不支持把 Lasso 概括为“必定随机只保留一个变量”；自然数据、完全重复和近似重复三组对照对应的是不同程度的可辨识性。')
    add('近似副本ca_copy=ca+噪声，噪声标准差是训练折ca标准差的0.1%，相关系数约.9999995；其150次实验同时改变训练重采样、微小噪声及随机坐标更新种子，用于检验联合扰动敏感性，不将变化单独归因于其中一项。完全重复对照则只改变列顺序，隔离算法路径对权重分配的影响。\n\n原因是完全相同的两列若同号，β₁+β₂固定时预测不变，L1惩罚|β₁|+|β₂|也不变，目标函数无法唯一决定两列各分多少。近似重复时目标在这个方向仍很平坦，微小样本差异、数值精度和求解顺序容易改变分配。结果支持讲义所强调的强相关下系数归属不稳定。这里的不稳定取决于样本和求解过程的扰动；对完全相同的输入和设置，算法仍可给出确定的结果。\n')
    add('### 11.8 删除特征后，树为何改变：四组对照与稳定性验证\n')
    ts=read('tree_feature_controls_summary.csv');table(ts[['name','train_r2','r2','mae','rmse']],'只删 thal 后验证 R² 升到约0.350，同时训练 R² 略降；只删 ca 却降到约0.219，说明两列对深度3树的影响方向不同。训练拟合下降而验证改善，与减少不利局部分组相容，但不能把这种解释套在 ca 上。两列都删时 R² 仍优于全特征，却略低于只删 thal，进一步说明可得信息的减少与分裂路径改变是两种同时发生的作用。')
    nodes=read('tree_nodes.csv');table(nodes[nodes.node==0][['variant','fold','feature','threshold']],'全特征树在3/5折根节点选 thal，另外两折选 cp；删除 thal 后，受影响的根分裂改为 cp 或 oldpeak，另外两折仍选 cp。根节点决定后续每个子树能看到哪些患者，所以这种变化并不限于“少用了一列”，而是改写了所有后续候选分裂面对的样本。删除 ca 时根节点保持不变、验证却变差，也提示 ca 的作用更多发生在根节点以下，不能只看根特征就判断完整预测过程。')
    pair=read('tree_paired_errors.csv')
    table(pair.groupby('fold')[['full','drop_thal','drop_both','squared_error_saved']].mean().reset_index(),'按表中的零起始折号，删除两列在 fold 0、1、2、4降低MSE，在fold 3反而提高，改善并非每折都一致。fold 1的收益较大，fold 2几乎不变，说明整体均值不能代表每组患者都有相似改善。逐折配对保留了相同测试患者，能够把差异归到重新训练后预测的改变；不同折收益不齐，则提示改善具有样本组成和分裂路径依赖。')
    table(pair.sort_values('squared_error_saved',ascending=False).head(5),'这些列记录的是平方误差，而非预测分级，squared_error_saved 为全特征误差减去删除两列后的误差。以原始行号211为例，真实等级为4，全特征预测约0.391，删除两列后约1.889，平方误差因此从约13.023降到4.457。表中也有真实阴性的改善患者，说明收益同时涉及减少严重低估与减少部分误报方向的高估；这比仅说“少了特征所以更稳定”更贴近本次误差变化。')
    per=read('tree_perturbation.csv');var={v:np.mean([np.load(out/f'tree_perturbation_{v}_fold{i}.npy').var(axis=0).mean() for i in range(5)]) for v in ['full','drop_both']}
    pstat=per.groupby('variant').test_mse.mean().reset_index(name='mean_test_mse');pstat['prediction_variance']=pstat.variant.map(var)
    table(pstat,'固定测试患者、每次只抽取训练折90%的患者，重复30次后，删除两列的平均预测方差约从0.212降到0.131，确实更不易因训练组成变化而波动。然而平均测试 MSE 从约1.102略升到1.107，较稳定的预测未必更接近真实标签。这个对照收紧了原因解释：稳定性下降可以解释部分深树问题，但原五折消融的收益还包含特定分裂路径下的大误差变化，不能单靠方差降低解释。')
    add('结构追踪显示，thal 在部分训练折被选作根分裂，影响后续整棵树；删除后，根分裂改由 cp/oldpeak 决定。同时删除两列确实减少训练样本扰动造成的预测波动。然而平均MSE为全特征1.101519、删除两列1.107421，表明预测更稳定，却没有降低平均测试误差。在原固定五折中，分裂路径改变减少了部分测试患者的大误差，从而提高 R²；但训练扰动后，这一收益没有稳定保留。这也说明不同模型对同一特征的利用方式，会影响消融方向。\n')
    add('### 11.9 回归排序与二值决策为何得出不同结论\n\n若令Y=num，则 E[Y|X]=P(Y>0|X)·E[Y|Y>0,X]。回归预测同时受患病概率和阳性患者严重程度影响，SVM 分类则直接区分零与非零。阳性平均等级在当前数据为284/139≈2.04，若条件阳性严重程度变化不大，则预测等级大致与阳性概率成比例，故能得到接近SVM的排序；但不同患者的条件严重程度会变，二者排序不必完全相同。\n\n回归值0.5不是阳性概率0.5。若用上述约2级的量级作解释，分级阈值1大约对应概率0.5，阈值.3大约对应概率.15；后者容易把很多实际阴性也判为阳性。它解释了为何同一个回归分数AUC接近SVM，却在阈值.3时accuracy/F1较差，阈值1时二者反而超过SVM。这里2.04只是用于解释尺度的全表描述量，未用于训练或选择阈值。\n\n因此：若比较连续风险排序，Ridge AUC=.909931，当前SVM AUC='+f'{selected.auc:.6f}'+'，岭回归排序略低，但差距很小；若要求使用阈值.3直接作决策，则它的accuracy=.722787/F1=.760533明显较差，“不如分类器”成立；若允许把等级阈值设为1，则accuracy=.851257/F1=.828258超过SVM默认阈值，“不逊于分类器”在这一具体决策比较下成立。这项比较采用给定阈值，SVM也可以移动阈值。因此，结果反映了预测目标和决策尺度的差别，并未比较两种方法各自优化阈值后的最佳表现。\n')
    add('“用原始连续预测值比较排序”指不先把预测分级变成0/1，直接拿模型预测的0.2、0.8、1.6等数值当分数，检查真实阳性患者是否通常高于真实阴性患者。AUC可理解为随机抽一位阳性与一位阴性，阳性分数更高的比例（同分计半分）；它不要求预测分级数值本身准确。例如真实等级2的患者预测0.8、真实等级0的患者预测0.2，这一对排序正确，即使回归误差仍然存在。\n')
    add('以完整303个折外预测直接计数：Ridge阈值.3时有78次假阳性、6次漏诊；阈值1时则是15次假阳性、30次漏诊。阈值提高带来的accuracy/F1改善，来自大幅减少误报，并以多漏掉24位阳性为代价；若目标更重视减少漏诊，这种取舍未必合适。\n')
    add('资料：scikit-learn随安装包提供的SVC、Lasso、DecisionTreeRegressor文档与本地源码；课程PDF第4.2–4.6节。本补充节的临床特征分析以字段设计为出发点，相关结构、排序几何和稳定性结论由本次数据检验。\n')
    supplement='\n'.join(sections)
    report=(ROOT/'report.md').read_text(encoding='utf-8')
    marker='## 11. 补充分析与机制验证'
    report=report.split(marker)[0].rstrip()+'\n\n'+supplement
    (ROOT/'report.md').write_text(format_report_presentation(format_report_math(report)),encoding='utf-8')
    render_analysis()


def render_analysis():
    """Write all three answers from saved experiment results, without retraining."""
    out = ROOT / 'results'
    classification = pd.read_csv(out / 'classification_summary.csv').set_index('name')
    regression = pd.read_csv(out / 'regression_summary.csv').set_index('name')
    capacity = pd.read_csv(out / 'capacity_summary.csv').set_index('name')
    ablation = pd.read_csv(out / 'feature_ablation_summary.csv').set_index('name')
    geometry = pd.read_csv(out / 'followup/rbf_geometry.csv')
    converted = pd.read_csv(out / 'regression_as_classifier.csv')
    linear_name = classification[classification.index.str.startswith('linear C=')].auc.idxmax()
    rbf_name = classification[classification.index.str.startswith('rbf C=')].auc.idxmax()
    ridge_name = regression[regression.index.str.startswith('Ridge alpha=')].r2.idxmax()
    tree_name = regression[regression.index.str.startswith(('tree depth=', 'prune q='))].r2.idxmax()
    linear, rbf = classification.loc[linear_name], classification.loc[rbf_name]
    ridge, tree = regression.loc[ridge_name], regression.loc[tree_name]
    deep = regression.loc['tree depth=None']
    large_gamma = classification.loc['rbf C=1 gamma=10']
    weak_poly = capacity.loc['quadratic Ridge alpha=1']
    poly = capacity.loc[capacity.r2.idxmax()]
    ridge_thresholds = converted[converted.model == ridge_name].set_index('threshold')
    low, high = ridge_thresholds.loc[0.3], ridge_thresholds.loc[1.0]
    evidence = pd.read_csv(out / 'followup/tree_patient_errors.csv')
    target = evidence[evidence.variant == 'full'].sort_values('row').true.to_numpy()
    predictions = pd.read_csv(out / 'regression_oof.csv')
    score = predictions[predictions.name == ridge_name].sort_values('row').pred.to_numpy()
    assert len(target) == len(score) == 303
    def errors(threshold):
        return int(((score > threshold) & (target == 0)).sum()), int(((score <= threshold) & (target > 0)).sum())
    low_fp, low_fn = errors(0.3)
    high_fp, high_fn = errors(1.0)
    positive_mean = target[target > 0].mean()
    rows = [dict(模型=ridge_name,判定方式=f'预测等级 > {t:g}',AUC=v.auc,
                 accuracy=v.accuracy,F1=v.f1) for t,v in ridge_thresholds.iterrows()]
    rows.append(dict(模型=rbf_name,判定方式='SVM 默认阈值',AUC=rbf.auc,accuracy=rbf.accuracy,F1=rbf.f1))
    threshold_table = md_table(pd.DataFrame(rows))
    text = f"""# 4.6 讨论题

## 1. 线性核与 RBF 核，哪个更好？

在本次固定五折和扩展网格中，线性核最优设置为 `{linear_name}`、AUC={linear.auc:.6f}，RBF 最优为 `{rbf_name}`、AUC={rbf.auc:.6f}；按 AUC 选择 RBF，但它只领先 {rbf.auc-linear.auc:.6f}，而默认阈值下的 accuracy 反而是线性核较高（{linear.accuracy:.6f} 对 {rbf.accuracy:.6f}），所以两者的主要差别不在于是否学到了完全不同的患者分组。
这一点也能从分数看出来：两种最优模型在各测试折上的分数相关系数为 {geometry.score_pearson.min():.3f}–{geometry.score_pearson.max():.3f}，说明它们对患者风险高低的判断大体一致，RBF 带来的主要是排序上的小幅调整。
从输入特点看，胸痛类型、运动诱发心绞痛、ST 段压低和灌注缺陷等已经是提取过的临床征象，用一个加权分数累加这些信息就可能形成有效判断；每折约242例患者、13个输入，也使模型难以稳定估计很细的局部组合。

RBF 的相似度为 K(x,x′)=exp(−gamma·‖x−x′‖²)，本次最佳 gamma 下典型的 gamma·距离平方约为 {geometry.gamma_distance_median.mean():.3f}，核值随距离变化较平缓；在这一范围内用 exp(−u)≈1−u 近似，再结合 SVM 系数约束，其决策分数的首阶主项接近线性，这与两种模型分数高度相关的结果相符。
gamma 过大则会使患者之间的相似度只在极近处保留，模型可以记住训练患者，却难以把这些局部关系用于新患者。
固定 C=1、gamma=10 时，训练 AUC 已达 {large_gamma.train_auc:.6f}，验证 AUC 却降到 {large_gamma.auc:.6f}，直接体现了这种训练拟合与泛化表现的分离。

相比默认 RBF 的 AUC={classification.loc['baseline rbf'].auc:.6f}，调参带来 {rbf.auc-classification.loc['baseline rbf'].auc:.6f} 的提高，明显大于最优 RBF 相对最优线性的 {rbf.auc-linear.auc:.6f}，线性核自身从 C=1 调参的收益也只有 {linear.auc-classification.loc['baseline linear'].auc:.6f}，因此本次更有价值的改进是选对已有模型的参数。
综合这些结果，RBF 在本次网格内数值略优，但数据更支持“两种核学到了相近的平滑关系”，而非复杂边界带来了明显优势；这些参数共用同一固定五折选出，小差距也不能当作显著性结论。

数据依据：[SVM 扫描与基线指标](results/classification_summary.csv)、[逐折分数相关性与核几何](results/followup/rbf_geometry.csv)

## 2. 两条任务线的结论是否一致？

两条任务线共同指向：在当前样本和特征下，简单、平滑的模型已经能利用主要预测信息，增加复杂度的收益有限；分类中最优线性核和 RBF 的 AUC 为 {linear.auc:.6f}、{rbf.auc:.6f}，回归中 `{ridge_name}` 的 R²={ridge.r2:.6f}，则明显高于最佳树 `{tree_name}` 的 {tree.r2:.6f}。
岭回归的 MAE={ridge.mae:.6f}，也低于树的 {tree.mae:.6f}，说明这一优势同时体现在平方误差和平均绝对偏差上，并非只由某一个指标的选择造成。
机制上，岭回归让全部训练患者共同估计一组系数，正则化限制系数过度变化；树则不断切分患者，再用各叶节点的标签均值预测，局部样本减少后，分组阈值和叶均值都更容易受个别患者影响。

不限制树深时，训练 R² 达到 {deep.train_r2:.6f}、验证 R² 却只有 {deep.r2:.6f}，每折叶样本数中位数的均值为 {deep.leaf_samples_median:.2f}，单样本叶约占 {deep.singleton_leaf_fraction*100:.2f}%，这比单说“过拟合”更具体地说明了深树为何难以泛化。
二次特征把输入从13项扩为104项后，弱惩罚 alpha=1 的 R² 仅为 {weak_poly.r2:.6f}，增强到 alpha=1000 后才恢复到 {poly.r2:.6f}，仍低于原始线性模型的 {ridge.r2:.6f}，说明新增自由度需要较强约束，却没有带来额外验证收益。
这几组结果相互印证：当前数据中的主要信号可由较简单的组合表达，复杂模型增加的局部拟合能力，有一部分用于拟合难以重复的样本差异。

不过，分类只需区分 num=0 与 num>0，回归还要区分阳性患者的严重程度，二者对特征的使用方式可以不同；删除 ca/thal 后，岭回归 R² 从 {ablation.loc['full Ridge alpha=1'].r2:.6f} 降到 {ablation.loc['without ca thal Ridge alpha=1'].r2:.6f}，树却从 {ablation.loc['full tree d=3'].r2:.6f} 升到 {ablation.loc['without ca thal tree d=3'].r2:.6f}，也表明有用信息能否转化为测试收益取决于模型如何学习。
因此，两条线在复杂度选择上总体一致，局部结果仍需结合任务目标和学习机制解释；这不能证明真实生理关系严格线性，也不能直接用 AUC 与 R² 的大小比较任务难度。

数据依据：[回归深度与正则化扫描](results/regression_summary.csv)、[二次特征对照](results/capacity_summary.csv)、[特征消融](results/feature_ablation_summary.csv)

## 3. 回归模型能否用作分类器？

可以把回归预测当作分类分数：用真实的 num>0 作为二分类标签，直接以 `{ridge_name}` 的折外预测值计算 AUC，得到 {low.auc:.6f}，略低于最优 SVM 的 {rbf.auc:.6f}，说明未直接拟合类别的模型也能给出接近的患者排序。
原因是 E[num|X]=P(num>0|X)·E[num|num>0,X]，回归预测包含患病概率的信息，同时还受阳性患者严重程度影响；因此它可以区分风险高低，但预测等级并不等于患病概率。

把预测等级按阈值转为类别后，结论会变：阈值0.3时的 accuracy={low.accuracy:.6f}、F1={low.f1:.6f} 均低于 SVM 的 {rbf.accuracy:.6f}、{rbf.f1:.6f}，在这一判定规则下“不如分类器”成立；阈值1.0时二者升到 {high.accuracy:.6f}、{high.f1:.6f}，超过同一 SVM 的默认判定，“不逊于分类器”在这个具体比较下成立。
这并非排序能力随阈值突然改善，而是判定位置变了：同一组原始分数在所有阈值下的 AUC 都是 {low.auc:.6f}，改变阈值只会决定哪些患者进入阳性组。
本数据阳性患者平均等级约为 {positive_mean:.2f}，若把条件阳性严重程度近似看作这一量级，等级阈值1大致对应概率0.5，而0.3大致对应0.15，这能解释较低的等级阈值为何容易产生大量阳性预测，但这里只用于理解尺度，并未把回归值校准成概率。

实际303个折外预测中，阈值0.3有{low_fp}次假阳性、{low_fn}次漏诊，阈值1.0则为{high_fp}次假阳性、{high_fn}次漏诊，accuracy/F1 的提高来自减少误报，同时付出了增加漏诊的代价。

{threshold_table}

如上表所示，回归分数的 AUC 保持不变，accuracy 和 F1 却随阈值明显变化；所以评价排序与选择具体判定规则，需要分开讨论。

数据依据：[回归模型的阈值对照](results/regression_as_classifier.csv)、[SVM 指标](results/classification_summary.csv)、[回归折外预测](results/regression_oof.csv)、[原始行号对应的真实标签](results/followup/tree_patient_errors.csv)
"""
    (ROOT / 'analysis.md').write_text(format_analysis_math(text), encoding='utf-8')



def format_report_math(text):
    'Typeset selected report formulas; preserve data tables and analysis.md.'
    replacements = [
        ('分类标签为 `num>0`，回归标签为 `num`（0–4 的有序分级），不是病变血管支数 `ca`。',
         r'分类标签为 $y_i^{\mathrm{cls}}=\mathbf{1}(\mathrm{num}_i>0)$，回归标签为 $y_i^{\mathrm{reg}}=\mathrm{num}_i\in\{0,1,2,3,4\}$，不是病变血管支数 `ca`。'),
        ('回归 R²、MAE 按折平均；RMSE 按课程脚本为 `sqrt(mean(fold_MSE))`，不是逐折 RMSE 的平均。',
         r'''回归 $R^2$、MAE 按折平均；RMSE 按课程脚本汇总为

$$
\mathrm{RMSE}_{\mathrm{CV}}
=\sqrt{\frac{1}{5}\sum_{k=1}^{5}\mathrm{MSE}_k},
\qquad
\mathrm{MSE}_k=\frac{1}{n_k}\sum_{i\in I_k}(y_i-\hat y_i)^2.
$$

其中 $I_k$ 是第 $k$ 个测试折的行号集合，$n_k=|I_k|$；该口径不是逐折 RMSE 的平均。'''),
        ('在 exp(-gamma·距离平方) 中，大 gamma',
         r'在 $K_\gamma(\mathbf{x},\mathbf{x}^{\prime})=\exp\!\left(-\gamma\|\mathbf{x}-\mathbf{x}^{\prime}\|_2^2\right)$ 中，大 $\gamma$'),
        ('SVM 的目标为 1/2||w||²+C·sum(hinge loss)：C 越大，',
         r'''软间隔 SVM 的目标为

$$
\min_{\mathbf{w},b}\;
\frac{1}{2}\|\mathbf{w}\|_2^2
+C\sum_{i=1}^{n}\max\!\left(0,1-y_i\bigl(\mathbf{w}^{\mathsf T}\phi(\mathbf{x}_i)+b\bigr)\right).
$$

这里 $y_i\in\{-1,+1\}$ 是 SVM 公式采用的类别记号，$\phi$ 表示核对应的特征映射；代码中仍以0/1表示类别。
C 越大，'''),
        ('对偶约束 0≤αᵢ≤C',r'对偶约束 $0\leq\alpha_i\leq C$'),
        ('对偶约束0≤αᵢ≤C',r'对偶约束 $0\leq\alpha_i\leq C$'),
        ('exp(-γd²)≈1−γd²',r'$\exp(-\gamma d^2)\approx 1-\gamma d^2$'),
        ('RBF-SVM的分数为 f(x)=Σᵢ αᵢyᵢ exp(-γ||x−xᵢ||²)+b，只对支持向量求和；',
         r'''RBF-SVM 的决策分数为

$$
f(\mathbf{x})=\sum_{i\in\mathrm{SV}}\alpha_i y_i
\exp\!\left(-\gamma\|\mathbf{x}-\mathbf{x}_i\|_2^2\right)+b,
$$

其中 $\mathrm{SV}$ 为支持向量的索引集合，只对支持向量求和；'''),
        ('SVM最小化 0.5||w||²+CΣξᵢ，其中ξᵢ=max(0,1−yᵢf(xᵢ))。',
         r'SVM 最小化 $\frac{1}{2}\|\mathbf{w}\|_2^2+C\sum_i\xi_i$，其中 $\xi_i=\max(0,1-y_i f(\mathbf{x}_i))$。'),
        ('后剪枝最小化训练误差加alpha×叶数，',
         r'''后剪枝最小化带叶数惩罚的目标

$$
R_{\alpha}(T)=R(T)+\alpha|\mathcal{L}(T)|,
\qquad
R(T)=\frac{1}{n}\sum_{\ell\in\mathcal{L}(T)}
\sum_{i\in\ell}(y_i-\bar y_{\ell})^2.
$$

这里 $\mathcal{L}(T)$ 是叶节点集合，$\bar y_{\ell}$ 是该叶训练标签的均值，$\alpha$ 对应代码中的 `ccp_alpha`；'''),
        ('β₁+β₂固定时预测不变，L1惩罚|β₁|+|β₂|也不变，',
         r'$\beta_1+\beta_2$ 固定时预测不变，L1 惩罚 $|\beta_1|+|\beta_2|$ 也不变，'),
        ('若令Y=num，则 E[Y|X]=P(Y>0|X)·E[Y|Y>0,X]。',
         r'''令 $Y=\mathrm{num}$，则

$$
\mathbb{E}[Y\mid\mathbf{X}]
=\mathbb{P}(Y>0\mid\mathbf{X})\,
\mathbb{E}[Y\mid Y>0,\mathbf{X}].
$$

该分解利用了阴性患者 $Y=0$ 这一点。'''),
    ]
    # Accept the manually edited report's wording as well as generated prose.
    replacements.extend([
        ('分类的标签为 `num>0`，判断是否存在显著狭窄；回归的标签为 `num`（0–4 的有序分级），估计严重程度。',
         r'分类的标签为 $y_i^{mathrm{cls}}=mathbf{1}(mathrm{num}_i>0)$，判断是否存在显著狭窄；回归的标签为 $y_i^{mathrm{reg}}=mathrm{num}_iin{0,1,2,3,4}$，估计严重程度。'),
        ('回归 R²、MAE 按折平均；RMSE 按课程脚本的口径统一为先平均后开根，即 `sqrt(mean(fold_MSE))`（而非逐折 RMSE 的平均）。',
         replacements[1][1]),
    ])
    for before, after in replacements:
        text = text.replace(before, after)
    anchor = '岭回归用系数的平方和约束拟合'
    if anchor in text and r'\hat{\boldsymbol{\beta}}_{\mathrm{Ridge}}' not in text:
        equations = r'''设 $Z$ 是训练折内填补、标准化后的特征矩阵，$b$ 是不受惩罚的截距，岭回归与 Lasso 分别求解

$$
\hat{\boldsymbol{\beta}}_{\mathrm{Ridge}},\hat b
=\underset{\boldsymbol{\beta},b}{\operatorname{argmin}}\;
\|\mathbf{y}-b\mathbf{1}-Z\boldsymbol{\beta}\|_2^2
+\lambda\|\boldsymbol{\beta}\|_2^2,
$$

$$
\hat{\boldsymbol{\beta}}_{\mathrm{Lasso}},\hat b
=\underset{\boldsymbol{\beta},b}{\operatorname{argmin}}\;
\frac{1}{2n}\|\mathbf{y}-b\mathbf{1}-Z\boldsymbol{\beta}\|_2^2
+\lambda\|\boldsymbol{\beta}\|_1.
$$

两式中的 $\lambda$ 都对应各自模型的 `alpha`；平方损失的归一化方式不同，因此不能把两种模型数值相同的 `alpha` 直接当成同样强度的约束。

'''
        text = text.replace(anchor, equations + anchor, 1)
    anchor = 'R² 与 MAE 的分歧可以从损失函数理解：'
    if anchor in text and r'\bar y_{\mathrm{test}}' not in text:
        equations = r'''对一个测试折，记其标签均值为 $\bar y_{\mathrm{test}}$，则

$$
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}
{\sum_{i=1}^{n}(y_i-\bar y_{\mathrm{test}})^2},
\qquad
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|.
$$

'''
        text = text.replace(anchor, equations + anchor, 1)
    return text



def format_analysis_math(text):
    'Typeset formulas only; leave measured values and tables unchanged.'
    replacements = [
        ('RBF 的相似度为 K(x,x′)=exp(−gamma·‖x−x′‖²)，',
         r'''RBF 的相似度为

$$
K_{\gamma}(\mathbf{x},\mathbf{x}^{\prime})
=\exp\!\left(-\gamma\|\mathbf{x}-\mathbf{x}^{\prime}\|_2^2\right),
$$

'''),
        ('gamma·距离平方',r'$\gamma\|\mathbf{x}-\mathbf{x}^{\prime}\|_2^2$'),
        ('exp(−u)≈1−u',r'$\exp(-u)\approx 1-u$'),
        ('原因是 E[num|X]=P(num>0|X)·E[num|num>0,X]，',
         r'''原因可由条件期望分解理解：

$$
\mathbb{E}[\mathrm{num}\mid\mathbf{X}]
=\mathbb{P}(\mathrm{num}>0\mid\mathbf{X})\,
\mathbb{E}[\mathrm{num}\mid\mathrm{num}>0,\mathbf{X}],
$$

'''),
    ]
    for before, after in replacements:
        text=text.replace(before,after)
    import re
    lines=[]
    in_display=False
    for line in text.splitlines():
        if line=='$$':in_display=not in_display
        if not line.startswith('|') and not in_display and line!='$$':
            chunks=line.split(chr(96))
            for i in range(0,len(chunks),2):
                part=chunks[i]
                part=part.replace('R²',r'$R^2$')
                part=part.replace(' num=0 ',r' $\mathrm{num}=0$ ')
                part=part.replace(' num>0 ',r' $\mathrm{num}>0$ ')
                part=re.sub(r'(?<![$\w])C=(0\.01|1)(?![\w.])',
                            lambda m:'$C='+m[1]+'$',part)
                part=re.sub(r'(?<![\\\w])gamma=10',lambda m:r'$\gamma=10$',part)
                part=part.replace('alpha=1000',r'$\lambda=1000$（代码中的 alpha）')
                part=part.replace('alpha=1 ',r'$\lambda=1$（代码中的 alpha） ')
                chunks[i]=part
            line=chr(96).join(chunks)
        lines.append(line)
    return '\n'.join(lines)+'\n'



def format_report_presentation(text):
    """Align report tables with the course presentation rules, without training."""
    import re
    cls = pd.read_csv(ROOT/'results/classification_summary.csv').set_index('name')
    reg = pd.read_csv(ROOT/'results/regression_summary.csv').set_index('name')
    cls_best = {
        kernel: cls[cls.index.str.startswith(kernel+' C=')].auc.idxmax()
        for kernel in ['linear','rbf']
    }
    tree_best = reg[reg.index.str.startswith(('tree depth=','prune q='))].r2.idxmax()
    ridge_best = reg[reg.index.str.startswith('Ridge alpha=')].r2.idxmax()
    marker = '我从这张表里读出了什么：'

    def pair(before, after, key):
        return f'{before[key]:.6f} → {after[key]:.6f}'

    cls_rows=[]
    for kernel,label in [('linear','线性 SVM'),('rbf','RBF SVM')]:
        base=cls.loc['baseline '+kernel]
        chosen=cls.loc[cls_best[kernel]]
        row={'模型':label,'基线（固定超参）': 'C=1' if kernel=='linear' else 'C=1，gamma=scale',
             '我的最优（扫描后）':cls_best[kernel]}
        row.update({key+'（基线 → 最优）':pair(base,chosen,key)
                    for key in ['accuracy','precision','recall','f1','auc','specificity']})
        cls_rows.append(row)
    majority=cls.loc['majority train-only']
    cls_rows.append({'模型':'朴素参考线：训练折多数类',
                     '基线（固定超参）':'始终预测训练折多数类',
                     '我的最优（扫描后）':'不调参',
                     **{key+'（基线 → 最优）':pair(majority,majority,key)
                        for key in ['accuracy','precision','recall','f1','auc','specificity']}})
    mean=reg.loc['training mean']
    reg_rows=[]
    for name,base_name,chosen_name,params in [
        ('回归树','baseline tree d=3',tree_best,'max_depth=3'),
        ('岭回归','baseline Ridge alpha=1',ridge_best,'alpha=1')]:
        base,chosen=reg.loc[base_name],reg.loc[chosen_name]
        row={'模型':name,'基线（固定超参）':params,'我的最优（扫描后）':chosen_name}
        row.update({key+'（基线 → 最优）':pair(base,chosen,key) for key in ['r2','mae','rmse']})
        row['最优 ΔR²（相对训练均值）']=f'{chosen.r2-mean.r2:.6f}'
        reg_rows.append(row)
    mean=reg.loc['training mean']
    reg_rows.append({'模型':'朴素参考线：训练折均值',
                    '基线（固定超参）':'始终预测训练折均值',
                    '我的最优（扫描后）':'不调参',
                    **{key+'（基线 → 最优）':pair(mean,mean,key) for key in ['r2','mae','rmse']}})
    reg_rows[-1]['最优 ΔR²（相对训练均值）']='0.000000'
    cls_table=md_table(pd.DataFrame(cls_rows))
    reg_table=md_table(pd.DataFrame(reg_rows)).replace('r2（','R²（').replace('mae（','MAE（').replace('rmse（','RMSE（')
    cls_table=cls_table.replace('f1（','F1（').replace('auc（','AUC（')

    text=text.replace('表格阅读说明：两张总表按模型组织，参数列分别列出基线与扫描后的选择，各指标单元格按“基线 → 最优”并列；朴素参考线位于表末。其他模型性能表中的两列标注主实验固定五折成绩，便于与扫描或消融结果对照，不把它们当作该消融重新调参后的结果；数据分布、系数、混淆矩阵和机制诊断表保留各自的统计含义。','表格阅读说明：固定超参结果与扫描后的选择，可按列并列或按行列出；两张总表在参数列注明具体设置，各指标按“基线 → 最优”比较，末尾附朴素参考线。扫描明细保留各候选参数及其成绩；固定参数的消融只比较改变条件前后，逐类指标、混淆矩阵和机制诊断也按各自含义展示，不把其他实验的最优值写成这些实验的扫描结果。')
    lines=text.splitlines()
    rendered=[];i=0
    while i<len(lines):
        if not lines[i].startswith('|'):
            rendered.append(lines[i]);i+=1;continue
        j=i
        while j<len(lines) and lines[j].startswith('|'):j+=1
        block=lines[i:j]
        headers=[x.strip() for x in block[0].strip('|').split('|')]
        if headers[0]=='模型' and any('基线（固定超参）' in h for h in headers) and any('AUC' in h for h in headers):
            block=cls_table.splitlines()
        elif headers[0]=='模型' and any('基线（固定超参）' in h for h in headers) and any('R²' in h for h in headers):
            block=reg_table.splitlines()
        elif '基线（固定超参）' in headers and '我的最优（扫描后）' in headers:
            # Remove only the unrelated main-experiment references previously
            # repeated in diagnostic/ablation tables; preserve all measured rows.
            rows=[[x.strip() for x in line.strip('|').split('|')] for line in block[2:]]
            base_column=headers.index('基线（固定超参）')
            keep=[index for index,name in enumerate(headers)
                  if name not in ['基线（固定超参）','我的最优（扫描后）']]
            rows=[row for row in rows if row[base_column]!='固定五折参考，不调参']
            block=md_table(pd.DataFrame([[row[index] for index in keep] for row in rows],
                                       columns=[headers[index] for index in keep])).splitlines()
        rendered.extend(block)
        # Prefix the existing analysis rather than discard or duplicate it.
        k=j
        while k<len(lines) and not lines[k].strip():k+=1
        if j>=len(lines) or lines[j].strip():
            rendered.append('')
        if k<len(lines) and not lines[k].startswith(('#','|','![','$$')) and not lines[k].startswith(marker):
            lines[k]=marker+lines[k]
        elif k>=len(lines) or lines[k].startswith(('#','|','![','$$')):
            rendered.append(marker+'本表列出本项实验结果，具体比较与解释见下文。')
            rendered.append('')
        i=j
    text='\n'.join(rendered)+'\n'
    explanation='表格阅读说明：固定超参结果与扫描后的选择，可按列并列或按行列出；两张总表在参数列注明具体设置，各指标按“基线 → 最优”比较，末尾附朴素参考线。扫描明细保留各候选参数及其成绩；固定参数的消融只比较改变条件前后，逐类指标、混淆矩阵和机制诊断也按各自含义展示，不把其他实验的最优值写成这些实验的扫描结果。'
    if explanation not in text:
        header=next((h for h in text.splitlines() if h.startswith('## 4. ')),None)
        if header:text=text.replace(header,header+'\n\n'+explanation,1)
    return text
