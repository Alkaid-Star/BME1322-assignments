"""Validate saved artifacts independently of training and report generation."""
import csv
import hashlib
import json
import re

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from ablations import plan
from data import CLASSES, MEAN, ROOT, STD, load_splits, mask_input, subset
from models import build
from reproduction import REPEAT_CASES, assess_main, check_supplements, compare
from train import schedule


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_run(job, y):
    name = job["name"]
    folder = ROOT / "runs" / name
    ckpt = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
    net = build(ckpt["model"], ckpt["config"])
    net.load_state_dict(ckpt["state_dict"])
    assert ckpt["seed"] == job["seed"] and ckpt["model"] == job["model"]
    assert ckpt["params"] == sum(t.numel() for t in net.parameters())
    assert ckpt["classes"] == CLASSES and ckpt["mean"] == MEAN and ckpt["std"] == STD
    assert ckpt["n_train"] == len(subset(job.get("percent", 100)))
    assert ckpt["mask"] == job.get("mask", "full") and ckpt["workers"] == 4
    if ckpt["device"] == "cuda":
        assert ckpt["amp"] and ckpt["peak_mib"] > 0 and ckpt["seconds"] <= 180
    if name == "vit_nopos":
        assert net.pos_embed.count_nonzero() == 0 and not net.pos_embed.requires_grad
    if name == "mlp_wide":
        assert ckpt["config"]["hidden"] == 512
    log = np.genfromtxt(folder/"log.csv", delimiter=",", names=True)
    assert log.dtype.names == ("epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds")
    assert np.array_equal(log["epoch"], np.arange(1,41)) and (log["seconds"]>0).all()
    assert np.isfinite(log["train_loss"]).all()
    assert log["val_macro_f1"].argmax()+1 == ckpt["best_epoch"]
    assert log["val_macro_f1"].max() == ckpt["best_val_macro_f1"]
    bs = ckpt["n_train"] // 128
    np.testing.assert_allclose(log["lr"], [1e-3*schedule(i*bs,bs) for i in range(1,41)])
    path = ROOT/"preds"/(name+".csv")
    metrics = read(path.with_suffix(".metrics.json"))
    assert metrics == read(folder/"metrics.json")
    assert metrics["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        assert next(reader) == ["index", *["prob_"+k for k in CLASSES], "pred", "confidence"]
        rows = np.array(list(reader), dtype=float)
    assert rows.shape == (2005,10) and np.array_equal(rows[:,0], np.arange(len(y)))
    p = rows[:,1:8]
    error = float(np.abs(p.sum(1)-1).max())
    assert error < 1e-5 and ((0 <= p) & (p <= 1)).all()
    predicted = p.argmax(1)
    assert np.array_equal(predicted,rows[:,8]) and np.array_equal(p.max(1),rows[:,9])
    cm = np.bincount(7*y + predicted, minlength=49).reshape(7,7)
    assert np.array_equal(cm,metrics["confusion"])
    tp = cm.diagonal()
    recall = tp/cm.sum(1)
    f1 = 2*tp/(cm.sum(1)+cm.sum(0))
    np.testing.assert_allclose(recall, metrics["per_class_recall"])
    np.testing.assert_allclose(f1, metrics["per_class_f1"])
    confidence = p.max(1)
    bins = np.searchsorted(np.linspace(0,1,16)[1:],confidence)
    ece = np.abs(np.bincount(bins,weights=(predicted==y).astype(float)-confidence)).sum()/len(y)
    auc = [roc_auc_score(y==k, p[:,k]) for k in range(7)]
    pos = y==4
    np.testing.assert_allclose([metrics[k] for k in ("acc","bacc","macro_f1","ece","auc_ovr",
                                                       "auc_mel","sensitivity","specificity")],
        [tp.sum()/len(y),recall.mean(),f1.mean(),ece,np.mean(auc),auc[4],
         (p[pos,4]>=.5).mean(),(p[~pos,4]<.5).mean()], atol=1e-12, rtol=0)
    # softmax(z/T) also equals p**(1/T) divided by the row sum.
    transformed = p**(1/metrics["temperature"])
    transformed /= transformed.sum(1,keepdims=True)
    conf_t = transformed.max(1)
    bins_t = np.searchsorted(np.linspace(0,1,16)[1:],conf_t)
    calibrated = np.abs(np.bincount(bins_t, weights=(predicted==y).astype(float)-conf_t)).sum()/len(y)
    np.testing.assert_allclose(calibrated, metrics["calibrated"]["ece"], atol=1e-12, rtol=0)
    order = np.argsort(-confidence, kind="stable")
    errors = np.cumsum((predicted!=y)[order])
    k = np.arange(1,len(y)+1)
    assert metrics["errors80"] == errors[1603]
    assert metrics["accepted10"] == np.max(k[errors/k < .10], initial=0)
    if name[-3:-1]=="_s":
        assert metrics["repeat_identical"] and metrics["batch_max_abs"] < 1e-6
        for count, row in read(ROOT/"results/referral.json")[name].items():
            sent = set(order[int(count):]) | set(np.flatnonzero(predicted==4))
            missed = set(np.flatnonzero(pos)) - sent
            assert row["total_review"] == len(sent) and row["missed_mel"] == len(missed)
    return error, metrics


def verify_reproduction(main, audit):
    # Inclusive limits. Rounding to four places first can reverse the verdict.
    ref = {"acc": .75, "macro_f1": .5}
    for sign in (-1, 1):
        boundary = {"acc": .75 + sign * .015, "macro_f1": .5 + sign * .03}
        assert compare(boundary, ref)["passed"]
        for key in boundary:
            outside = {**boundary, key: boundary[key] + sign * .000001}
            assert not compare(outside, ref)["passed"]

    refs = read(ROOT/"assignment5-data/baseline_scores.json")
    result = assess_main(refs, main)
    assert result == read(ROOT/"results/reproduction.json")
    misses = [name for name, row in result["runs"].items() if not row["passed"]]
    print("2026-12-27 tolerance:", result["passed"], "/ 9. Exceptions:", misses)
    assert not misses, misses
    # A local repeat is a separate check of the implementation, not a failed comparison.
    assert set(REPEAT_CASES) <= audit.keys()
    for name, row in audit.items():
        meta = read(ROOT/"runs"/name/"training.json")
        assert row["device"] == meta["device"] and row["same_weights"] and row["same_confusion"]
        assert row["best_val_macro_f1"] == meta["best_val_macro_f1"]
        for metric in ("acc", "macro_f1"):
            assert abs(row[metric] - main[name][metric]) < 1e-12, (name, metric)
    check_supplements(refs)


def check_probes(attn, labels):
    from explain import get_probs, select_pairs
    from reporting import mask_table
    raw = {k: get_probs(k) for k in ("cnn_s0", "vit_s0", "cnn_center", "cnn_border")}
    ids = select_pairs(labels, raw["cnn_s0"], raw["vit_s0"])
    probe = read(ROOT/"results/mask_probe.json")
    assert ids == attn["ids"] == probe["ids"] and tuple(probe["classes"]) == CLASSES
    for name in ("cnn_s0", "vit_s0"):
        for mode in ("full", "center", "border"):
            p = np.asarray(probe[name][mode])
            assert p.shape == (6, 7) and np.all((0 < p) & (p <= 1))
            np.testing.assert_allclose(p.sum(1), 1., atol=1e-12, rtol=0)
        np.testing.assert_allclose(probe[name]["full"], raw[name][ids], atol=1e-10, rtol=0)
    gap = probe["cnn_s0"]["nv_minus_mel"]
    spatial = np.asarray(gap["spatial_terms"])
    assert spatial.shape == (6, 7, 7)
    p = raw["cnn_s0"][ids]
    np.testing.assert_allclose(spatial.sum((1, 2)) + gap["bias"],
                               np.log(p[:, CLASSES.index("nv")] / p[:, CLASSES.index("mel")]),
                               atol=1e-10, rtol=0)
    assert mask_table(probe, raw, labels) in (ROOT/"report.md").read_text(encoding="utf-8")


def verify():
    torch.set_num_threads(4)
    arrays = load_splits()
    x = arrays["train"][0].astype(np.float64)/255
    np.testing.assert_allclose(x.mean((0,1,2)),MEAN,atol=.00005)
    np.testing.assert_allclose(x.std((0,1,2)),STD,atol=.00005)
    for first,second in [(10,25),(25,50),(50,100)]:
        assert set(subset(first)) < set(subset(second))
    z = torch.ones(1,3,28,28)
    center, border = mask_input(z,"center"), mask_input(z,"border")
    assert center.sum()==1200 and border.sum()==1152 and torch.equal(center+border,z)
    audit = read(ROOT/"results/reference_check.json")
    main, errors = {}, []
    for job in plan():
        err, metrics = check_run(job,arrays["test"][1])
        errors.append(err)
        if job["name"][-3:-1] == "_s":
            main[job["name"]] = metrics
    assert len(errors)==22 and len(main)==9
    verify_reproduction(main, audit)
    for file in ("report.md","analysis.md"):
        content = (ROOT/file).read_text(encoding="utf-8")
        assert "\ufffd" not in content and "@@" not in content
        for link in re.findall(r"\]\(([^)]+)\)",content):
            assert (ROOT/link).exists(), link
        if file == "report.md":
            assert content.count("<!-- table:")==content.count("<!-- /table -->")==18
            for model in ("mlp", "cnn", "vit"):
                block = content.split(f"<!-- table:{model} -->")[1].split("<!-- /table -->")[0]
                assert block.count("通过") == 3
            from reporting import course_classes, pm
            refs = read(ROOT/"assignment5-data/baseline_scores.json")
            data = {m: [main[f"{m}_s{i}"] for i in range(3)] for m in ("mlp","cnn","vit")}
            assert course_classes(refs, data) in content
            for m, scores in data.items():
                f1 = [s["macro_f1"] for s in scores]
                assert pm(f1) in content
                published = [s["macro_f1"] for s in refs[m]["seeds"].values()]
                assert abs(np.std(published, ddof=0) - refs[m]["std"]["macro_f1"]) < .0001
            assert content.count("![")==10
        else:
            assert len(re.findall(r"^## [1-4]",content,re.M))==4
    for path in (ROOT/"figures").glob("*.png"):
        with Image.open(path) as im:
            im.verify()
    attn = read(ROOT/"results/attention.json")
    check_probes(attn, arrays["test"][1])
    with np.load(ROOT/"results/maps.npz") as maps:
        assert np.array_equal(maps["ids"],attn["ids"])
        for k in ("grad_cam","rollout","no_pos"):
            assert maps[k].shape==(6,7,7) and np.isfinite(maps[k]).all()
    for model in ("cnn","vit"):
        ids = np.array(attn["ids"])
        csv_path = ROOT/"preds"/f"{model}_s0.csv"
        rows = np.loadtxt(csv_path, delimiter=",", skiprows=1)[ids]
        correct = rows[:,8]==arrays["test"][1][ids]
        assert correct[:4].all() and not correct[4:].any()
        assert (rows[:2,9]>=.80).all() and (rows[2:4,9]<.60).all()
    print(f"{len(errors)} training logs, checkpoints and test CSVs passed. "
          f"Max probability sum error {max(errors):.3g}.")
    print("18 generated tables, 10 figures, 12 heatmaps, mask probes, 4 discussions and links checked.")


if __name__ == "__main__":
    verify()
