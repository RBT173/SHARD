"""
Training script for Shard pair classifier. (Owner: Raghad)

Example (from repo root):
  python src/train.py --model resnet18 --lr 1e-4 --batch 64 --opt adamw --epochs 15 --dropout 0.3 --wd 1e-4

Every run saves:
  models/<run_name>.pt                 best weights (by validation macro-F1)
  results/history/<run_name>.csv       per-epoch train/val loss, accuracy, F1
  results/figures/<run_name>_curve.png learning curve
  results/runs.csv                     one summary row per run (-> report Table 3)
"""
import argparse, csv, os, sys, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_loaders
from models import build_model, count_params


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18",
                    choices=["resnet18", "efficientnet_b0", "mobilenetv3", "convnext_tiny"])
    ap.add_argument("--data", default="data/toy_pairs")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--opt", default="adamw", choices=["sgd", "adam", "adamw"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay")
    ap.add_argument("--patience", type=int, default=4, help="early stopping: epochs without val-F1 improvement")
    ap.add_argument("--max_train", type=int, default=None, help="limit training samples (dataset-size curve)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--tag", default="", help="extra text for the run name, e.g. comboA")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def make_optimizer(name, params, lr, wd):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                out = model(x)
                loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            preds += out.argmax(1).tolist()
            labels += y.tolist()
    n = len(labels)
    return total_loss / n, accuracy_score(labels, preds), f1_score(labels, preds, average="macro")


def save_curve(hist, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["epoch"], hist["train_acc"], label="train")
    ax[1].plot(hist["epoch"], hist["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run = f"{a.model}_lr{a.lr:g}_b{a.batch}_{a.opt}_do{a.dropout:g}_wd{a.wd:g}"
    if a.max_train: run += f"_n{a.max_train}"
    if a.tag: run += f"_{a.tag}"
    for d in ["models", "results/history", "results/figures"]:
        os.makedirs(d, exist_ok=True)
    print(f"Run: {run}  |  device: {device}")

    train_dl, val_dl, _ = get_loaders(a.data, a.batch, a.workers, a.max_train)
    model = build_model(a.model, a.dropout, pretrained=not a.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(a.opt, model.parameters(), a.lr, a.wd)
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    print(f"train {len(train_dl.dataset)} | val {len(val_dl.dataset)} | params {count_params(model)/1e6:.2f}M")

    hist, best_f1, best_epoch, bad = [], -1, 0, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_dl, criterion, device, optimizer, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, val_dl, criterion, device)
        hist.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc, train_f1=tr_f1,
                         val_loss=va_loss, val_acc=va_acc, val_f1=va_f1))
        flag = ""
        if va_f1 > best_f1:
            best_f1, best_epoch, bad = va_f1, ep, 0
            torch.save({"model": a.model, "dropout": a.dropout, "state_dict": model.state_dict()},
                       f"models/{run}.pt")
            flag = "  <- best, saved"
        else:
            bad += 1
        print(f"ep {ep:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} F1 {va_f1:.3f}{flag}")
        if bad >= a.patience:
            print(f"Early stopping: no val-F1 improvement for {a.patience} epochs")
            break
    train_time = time.time() - t0

    h = pd.DataFrame(hist)
    h.to_csv(f"results/history/{run}.csv", index=False)
    save_curve(h, f"results/figures/{run}_curve.png", run)

    best = h.loc[h.epoch == best_epoch].iloc[0]
    summary = dict(run=run, model=a.model, lr=a.lr, batch=a.batch, optimizer=a.opt, dropout=a.dropout,
                   weight_decay=a.wd, max_train=a.max_train or len(train_dl.dataset),
                   epochs_run=len(h), best_epoch=best_epoch,
                   train_acc=round(best.train_acc, 4), train_f1=round(best.train_f1, 4),
                   val_acc=round(best.val_acc, 4), val_f1=round(best.val_f1, 4),
                   params_M=round(count_params(model) / 1e6, 2),
                   model_MB=round(os.path.getsize(f"models/{run}.pt") / 1e6, 1),
                   train_time_s=round(train_time, 1), device=device)
    new_file = not os.path.exists("results/runs.csv")
    with open("results/runs.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new_file:
            w.writeheader()
        w.writerow(summary)
    print(f"\nBest epoch {best_epoch}: val acc {best.val_acc:.3f}, val F1 {best.val_f1:.3f} | "
          f"time {train_time/60:.1f} min\nSaved models/{run}.pt and results/runs.csv")


if __name__ == "__main__":
    main()