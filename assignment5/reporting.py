"""Regenerate the report tables and plots, preserving authored text outside markers."""
import csv
import json
import re

import numpy as np

import charts
from data import CLASSES, ROOT, load_splits, subset
from explain import get_probs
from metrics import evaluate
from paired import paired_stats
from plotting import NAMES
from reproduction import assess_main

RESULTS = ROOT / "results"
PRED = ROOT / "preds"
RUNS = ROOT / "runs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"]+["---:"]*(len(headers)-1)), *map(line, rows)])


def pm(values, digits=4):
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=0):.{digits}f}"


def course_classes(refs, data):
    """Align three-seed local scores with the three-decimal erratum, class by class."""
    with (ROOT / "course_per_class.csv").open(encoding="utf-8", newline="") as fh:
        header, *rows = csv.reader(fh)
    assert header == ["model", "metric", *CLASSES]
    assert [r[:2] for r in rows] == [[m, k] for m in NAMES for k in ("recall", "f1")]
    published = {}
    for model, metric, *values in rows:
        scores = np.array(values, dtype=float)
        assert len(scores) == len(CLASSES)
        ref = refs[model]
        # Rounding to 3 and 4 decimals contributes up to 0.0005 + 0.00005.
        if metric == "f1":
            np.testing.assert_allclose(scores, ref["per_class_recall_mean"], atol=.00055, rtol=0)
        key = "bacc" if metric == "recall" else "macro_f1"
        np.testing.assert_allclose(scores.mean(), ref["mean"][key], atol=.00055, rtol=0)
        published[model, metric] = scores
    body = []
    for model, title in NAMES.items():
        for i, label in enumerate(CLASSES):
            cells = [title, label]
            for metric in ("recall", "f1"):
                values = [s[f"per_class_{metric}"][i] for s in data[model]]
                target = published[model, metric][i]
                cells.extend([pm(values), f"{target:.3f}", f"{np.mean(values)-target:+.4f}"])
            body.append(cells)
    return table(["模型", "类别", "本机召回率", "课程召回率", "Δ召回率",
                  "本机 F1", "课程 F1", "ΔF1"], body)


def mask_table(probe, raw, y):
    def top(p):
        k = int(np.argmax(p))
        return f"{CLASSES[k]} {p[k]:.3f}"
    rows = []
    for i, idx in enumerate(probe["ids"]):
        rows.append([idx, CLASSES[y[idx]], top(raw["cnn_s0"][idx]), top(raw["vit_s0"][idx]),
                     top(probe["cnn_s0"]["center"][i]), top(probe["vit_s0"]["center"][i]),
                     top(raw["cnn_center"][idx]), top(raw["cnn_border"][idx])])
    return table(["图号", "真值", "CNN 原图", "ViT 原图", "CNN 遮边", "ViT 遮边",
                  "中心训练", "边框训练"], rows)


def referral_audit(probs, y, data):
    rows = {}
    for m in NAMES:
        for seed, p in enumerate(probs[m]):
            order = np.argsort(-p.max(1), kind="stable")
            key = f"{m}_s{seed}"
            rows[key] = {}
            for k in [len(y), round(.8*len(y)), data[m][seed]["accepted10"]]:
                accepted = order[:k]
                flag = p[accepted].argmax(1) == 4
                pos = y[accepted] == 4
                rows[key][k] = dict(abstained=len(y)-k, accepted_mel_calls=int(flag.sum()),
                                    total_review=int(len(y)-k+flag.sum()),
                                    missed_mel=int((pos & ~flag).sum()),
                                    false_mel_calls=int((flag & ~pos).sum()))
    (RESULTS / "referral.json").write_text(json.dumps(rows, indent=2))


def report():
    arrays = load_splits()
    y = arrays["test"][1]
    names = {m: [f"{m}_s{i}" for i in range(3)] for m in NAMES}
    all_metrics = {f.name.split(".")[0]: read(f) for f in PRED.glob("*.metrics.json")}
    raw = {n: get_probs(n) for n in all_metrics}
    probs = {m: [raw[n] for n in ns] for m,ns in names.items()}
    data = {m: [all_metrics[n] for n in ns] for m,ns in names.items()}
    referral_audit(probs, y, data)
    logs = {m: [np.genfromtxt(RUNS/n/"log.csv", delimiter=",", names=True) for n in ns]
            for m,ns in names.items()}
    meta = {n: read(RUNS/n/"training.json") for ns in names.values() for n in ns}
    refs = read(ROOT / "assignment5-data/baseline_scores.json")
    reproduction = assess_main(refs, all_metrics)
    (RESULTS / "reproduction.json").write_text(json.dumps(reproduction, indent=2), encoding="utf-8")
    checks = read(RESULTS / "reference_check.json")
    attention = read(RESULTS / "attention.json")
    uncertainty = paired_stats(y, {n: p.argmax(1) for n,p in raw.items()})
    (RESULTS / "paired.json").write_text(json.dumps(uncertainty, indent=2))
    intervals = uncertainty["intervals"]
    majority = evaluate(np.eye(7)[np.full(len(y), 5)], y)
    t = {}
    counts = np.stack([np.bincount(labels) for images, labels in arrays.values()])
    t["distribution"] = table(["类别", "训练", "验证", "测试", "训练占比"],
        [[label, *counts[:,i], f"{counts[0,i]/counts[0].sum():.2%}"] for i,label in enumerate(CLASSES)]
        + [["合计", *counts.sum(1), "100%"]])
    resources = []
    for m, ns in names.items():
        run = [meta[n] for n in ns]
        resources.append([NAMES[m], f"{run[0]['params']:,}", "/".join(str(q["best_epoch"]) for q in run),
                          pm([q["epoch_seconds"] for q in run], 3), pm([q["seconds"] for q in run], 2),
                          pm([q["peak_mib"] for q in run], 2) if run[0]["peak_mib"] is not None else "CPU",
                          pm([s["images_per_second"] for s in data[m]], 0)])
    t["cost"] = table(["模型","参数量","最佳轮 0/1/2","秒/轮","秒/次","峰值 MiB","推理图/秒"], resources)
    for m in NAMES:
        compare = []
        for i,s in enumerate(data[m]):
            row = reproduction["runs"][f"{m}_s{i}"]
            ref, delta = row["reference"], row["delta"]
            mark = "通过" if row["passed"] else "**超差**"
            compare.append([i, f"{s['acc']:.4f} / {s['macro_f1']:.4f}",
                            f"{ref['acc']:.4f} / {ref['macro_f1']:.4f}",
                            f"{delta['acc']:+.4f} / {delta['macro_f1']:+.4f}　{mark}"])
        t[m] = table(["种子", "实测", "课程参考", "差值"], compare)
    t["audit"] = table(["复核组", "本机课程代码准确率 / macro-F1", "最佳验证 macro-F1", "权重逐位相同", "混淆矩阵相同"],
        [[n, f"{v['acc']:.4f} / {v['macro_f1']:.4f}", f"{v['best_val_macro_f1']:.4f}",
          "是" if v["same_weights"] else "否", "是" if v["same_confusion"] else "否"] for n,v in checks.items()])
    def group(keys):
        return [[NAMES[m], *[pm([s[k] for s in data[m]]) for k in keys]] for m in NAMES]
    keys = ["acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece"]
    t["main"] = table(["模型", "准确率", "平衡准确率", "macro-F1", "AUC OvR", "AUC mel", "ECE"],
                      group(keys) + [["恒报 nv", *[f"{majority[k]:.4f}" for k in keys]]])
    t["recall"] = table(["真实类", "每种子例数", *NAMES.values(), "恒报 nv"],
        [[label, counts[2,i], *[" / ".join(str(s["confusion"][i][i]) for s in data[m]) for m in NAMES],
          counts[2,i] if i==5 else 0] for i,label in enumerate(CLASSES)])
    t["class_means"] = table(
        ["模型", "本机平衡准确率", "课程平衡准确率", "本机 macro-F1", "课程 macro-F1"],
        [[NAMES[m], *[f"{value:.4f}" for k in ("bacc", "macro_f1")
                      for value in (np.mean([s[k] for s in data[m]]), refs[m]["mean"][k])]]
         for m in NAMES])
    t["course_classes"] = course_classes(refs, data)
    t["mel"] = table(["模型","AUC mel","敏感度","特异度","TP / 223（各种子）","TN / 1782（各种子）"],
        [row + ["/".join(str(s[k]) for s in data[m]) for k in ["tp","tn"]]
         for m,row in zip(NAMES,group(["auc_mel","sensitivity","specificity"]))])
    t["errors"] = table(["模型", *CLASSES],
        [[NAMES[m], *["/".join(str(s["confusion"][4][i]) for s in data[m]) for i in range(7)]] for m in NAMES])
    t["calibration"] = table(["模型","平均置信度减准确率","原 ECE","温度 T","校准 ECE","ECE 降低量"],
        [row + [pm([s["calibrated"]["ece"] for s in data[m]]),
                pm([s["ece"] - s["calibrated"]["ece"] for s in data[m]])]
         for m, row in zip(NAMES,group(["confidence_minus_acc","ece","temperature"]))])
    t["risk"] = table(["模型","错误率 < 10% 的最大覆盖率","80% 时错误率","错误数 / 1604","转交的 mel","保留却判错的 mel"],
        [row + ["/".join(str(s[k]) for s in data[m]) for k in ("errors80", "mel_referred80","mel_missed80")]
         for m,row in zip(NAMES,group(["coverage10","risk80"]))])
    t["maps"] = table(["测试下标","CNN 峰位","ViT 峰位","两图相关","无位置峰位","两种 ViT 相关"],
        [[a["index"], *[str(tuple(p)) if p else "平坦" for p in a["peaks"][:2]],
          f"{a['corr']:.3f}" if a["corr"] is not None else "无定义", str(tuple(a["peaks"][2])),
          f"{a['no_pos_corr']:.3f}" if a["no_pos_corr"] is not None else "无定义"] for a in attention["pairs"]])
    probe = read(RESULTS / "mask_probe.json")
    assert probe["ids"] == attention["ids"]
    t["mask_probe"] = mask_table(probe, raw, y)
    curves = {m: [] for m in NAMES}
    fractions = []
    for fraction in [10,25,50,100]:
        for m in NAMES:
            key = f"{m}_p{fraction}" if fraction<100 else f"{m}_s0"
            curves[m].append(all_metrics[key]["macro_f1"])
        low, high = intervals[f"curve{fraction}"]
        fractions.append([f"{fraction}%", len(subset(fraction)), *[f"{v[-1]:.4f}" for v in curves.values()],
                          f"{curves['cnn'][-1]-curves['vit'][-1]:+.4f}", f"[{low:+.4f}, {high:+.4f}]"])
    t["curve"] = table(["比例","图数","MLP","CNN","ViT","CNN 减 ViT","差值 95% 区间"], fractions)
    controls = []
    for n,label,base in [("mlp_s0","MLP 256",None), ("mlp_wide","MLP 512","mlp_s0"),
                         ("vit_s0","ViT",None), ("vit_nopos","ViT 无位置编码","vit_s0"),
                         ("cnn_s0","CNN 完整",None), ("cnn_border","CNN 边框","cnn_s0"),
                         ("cnn_center","CNN 中心","cnn_s0")]:
        s = all_metrics[n]
        controls.append([label, f"{s['acc']:.4f}", f"{s['macro_f1']:.4f}",
                         f"{s['macro_f1']-all_metrics[base]['macro_f1']:+.4f}" if base else "基准",
                         f"{s['per_class_recall'][4]:.4f}", f"{s['auc_mel']:.4f}"])
    t["controls"] = table(["种子 0","准确率","macro-F1","同结构 ΔF1","mel 召回","mel AUC"],controls)
    charts.samples(arrays)
    charts.training(logs)
    charts.confusion(data)
    charts.reliability(data)
    charts.risk_curve(probs, y)
    charts.ablation_curve(curves)
    summary = dict(training=meta, majority=majority,
                   subset_counts={p:np.bincount(arrays["train"][1][subset(p)]).tolist() for p in (10,25,50,100)},
                   duplicate_images={a+"_"+b:len(set(map(bytes,arrays[a][0])) & set(map(bytes,arrays[b][0])))
                                     for a,b in (("train","val"),("train","test"),("val","test"))})
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    path = ROOT / "report.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    for key, body in t.items():
        start = f"<!-- table:{key} -->"
        end = "<!-- /table -->"
        replacement = f"{start}\n\n{body}\n\n{end}"
        if start in text:
            text, count = re.subn(re.escape(start)+".*?"+re.escape(end), lambda m:replacement, text, flags=re.S)
            assert count==1, key
        else:
            text += "\n\n"+replacement
    path.write_text(text.rstrip()+"\n", encoding="utf-8")
    print(f"Rebuilt {len(t)} tables and 6 summary figures.")


if __name__ == "__main__":
    report()
