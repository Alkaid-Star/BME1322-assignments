"""Train one model with the handout protocol. See main.py for all runs."""
import argparse
import csv
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn

from data import CLASSES, MEAN, ROOT, STD, Loaders, load_splits, mask_input, subset
from models import CONFIG, build


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_for(name):
    torch.set_num_threads(4)
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA build or explicitly pass --device cpu.")
    return torch.device(name)


def device_label(device):
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"


def schedule(step, batches):
    warm, end = batches * 3, batches * 40
    if step < warm:
        return (step + 1) / warm
    return (1 + math.cos(math.pi * (step - warm) / (end - warm))) / 2


@torch.no_grad()
def validate(net, loader, device, mask):
    from sklearn.metrics import f1_score
    net.eval()
    dtype = next(net.parameters()).dtype
    predictions, targets = [], []
    for x, y in loader:
        z = net(mask_input(x.to(device=device, dtype=dtype), mask))
        predictions.append(z.softmax(dim=1).argmax(1).cpu())
        targets.append(y)
    pred, true = torch.cat(predictions).numpy(), torch.cat(targets).numpy()
    return float((pred == true).mean()), float(f1_score(true, pred, labels=range(7), average="macro"))


def train_one(loaders, device, name, model, seed, percent=100, mask="full",
              *, dtype=torch.float32, **overrides):
    import sklearn.metrics  # Import before timing and outside spawned workers.
    set_seed(seed)
    cuda = device.type == "cuda"
    amp = cuda and dtype == torch.float32
    folder = ROOT / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    cfg = CONFIG[model] | overrides
    ids = subset(percent)
    batches = len(ids) // 128
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    # Cast after initialization so both precision runs start at identical weights.
    net = build(model, cfg).to(device=device, dtype=dtype)
    count = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: schedule(step, batches))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    meta = dict(model=model, config=cfg, seed=seed, classes=CLASSES, mean=MEAN, std=STD,
                percent=percent, n_train=len(ids), mask=mask, params=count,
                device=str(device), hardware=device_label(device), amp=amp, parameter_dtype=str(dtype),
                torch_version=str(torch.__version__), workers=4, epochs=40, batch_size=128)
    print(f"START {name} {meta['hardware']} {device=} {dtype=} AMP={amp} params={count} n={len(ids)}", flush=True)
    best = -1.0
    start = time.perf_counter()
    with (folder / "log.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds"])
        for epoch in range(1, 41):
            t0 = time.perf_counter()
            net.train()
            total_loss = torch.zeros((), device=device, dtype=dtype)
            for x, y in loaders.epoch(ids):
                x = mask_input(x.to(device=device, dtype=dtype, non_blocking=True), mask)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp):
                    loss = loss_fn(net(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if dtype == torch.float64 and "fp64_first_update_verified" not in meta:
                    p = next(net.parameters())
                    tensors = (x, loss, p, p.grad, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])
                    assert all(t.dtype == dtype and t.device == device for t in tensors)
                    meta["fp64_first_update_verified"] = True
                sched.step()
                total_loss += loss.detach()
            acc, f1 = validate(net, loaders.epoch(), device, mask)
            if f1 > best:
                best = f1
                meta.update(best_epoch=epoch, best_val_macro_f1=f1)
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            elapsed = time.perf_counter() - t0
            avg = total_loss.item() / batches
            if not math.isfinite(avg):
                raise FloatingPointError(f"Nonfinite loss for {name} epoch {epoch}")
            writer.writerow([epoch, avg, acc, f1, sched.get_last_lr()[0], elapsed])
            fh.flush()
            if epoch % 5 == 0 or epoch == 1:
                print(f"{name} epoch {epoch:02d} loss {avg:.5f} val F1 {f1:.5f} {elapsed:.2f}s", flush=True)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
    meta.update(seconds=seconds, epoch_seconds=seconds/40, peak_mib=peak)
    torch.save(dict(**meta, state_dict=state), folder / "best.tmp")
    (folder / "best.tmp").replace(folder / "best.pt")
    (folder / "training.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE {name} epoch={meta['best_epoch']} val={best:.6f} time={seconds:.1f}s peak_MiB={peak}", flush=True)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    device = device_for(args.device)
    train_one(Loaders(load_splits(), device.type == "cuda"), device,
              f"{args.model}_s{args.seed}", args.model, args.seed)
