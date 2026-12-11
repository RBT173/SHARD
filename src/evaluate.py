"""
Test-set evaluation for Shard. (Owner: Raghad)

Picks the BEST run of each architecture (highest validation F1 in results/runs.csv),
loads its saved model, and tests it ONCE on the test set.

Usage (from repo root):
  python src/evaluate.py                 -> best run of every architecture
  python src/evaluate.py --run RUN_NAME  -> one specific run

Saves:
  results/test_results.csv                       one row per model (-> report Table 4)
  results/figures/report/cm_<run>.png            confusion matrix per model
  results/test_report_<run>.txt                  per-class precision / recall / F1
"""
import argparse, os, sys, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CLASS_NAMES, get_loaders
from models import build_model, count_params

FIG = "results/figures/report"


def load_model(run, device):
    ckpt = torch.load(f"models/{run}.pt", map_location=device)
    model = build_model(ckpt["model"], ckpt["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader, device):
    preds, labels = [], []
    # warm-up so the first-batch GPU start-up cost doesn't distort the timing
    x0, _ = next(iter(loader))
    model(x0.to(device))
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for x, y in loader:
        out = model(x.to(device))
        preds += out.argmax(1).tolist()
        labels += y.tolist()
    if device == "cuda":
        torch.cuda.synchronize()
    ms_per_pair = (time.time() - t) * 1000 / len(labels)
    return np.array(labels), np.array(preds), ms_per_pair


def plot_confusion(cm, title, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted", color="#666666")
    ax.set_ylabel("True", color="#666666")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm_norm[i, j]
            ax.text(j, i, f"{cm[i, j]}\n{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else "#191919")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#191919")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--data", default="data/toy_pairs")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(FIG, exist_ok=True)

    if a.run:
        runs = [a.run]
    else:
        r = pd.read_csv("results/runs.csv")
        r = r[r["run"].apply(lambda x: os.path.exists(f"models/{x}.pt"))]
        runs = r.sort_values("val_f1").groupby("model").tail(1)["run"].tolist()
    print("Testing:", *runs, sep="\n  ")

    _, _, test_dl = get_loaders(a.data, a.batch)
    rows = []
    for run in runs:
        model = load_model(run, device)
        y, p, ms = predict(model, test_dl, device)
        row = dict(run=run, model=run.split("_lr")[0],
                   test_acc=round(accuracy_score(y, p), 4),
                   test_precision=round(precision_score(y, p, average="macro", zero_division=0), 4),
                   test_recall=round(recall_score(y, p, average="macro", zero_division=0), 4),
                   test_f1=round(f1_score(y, p, average="macro"), 4),
                   params_M=round(count_params(model) / 1e6, 2),
                   model_MB=round(os.path.getsize(f"models/{run}.pt") / 1e6, 1),
                   ms_per_pair=round(ms, 3), device=device, test_samples=len(y))
        rows.append(row)
        plot_confusion(confusion_matrix(y, p, labels=range(len(CLASS_NAMES))),
                       f"{row['model']}: test confusion matrix", f"{FIG}/cm_{run}.png")
        rep = classification_report(y, p, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES,
                                    digits=3, zero_division=0)
        with open(f"results/test_report_{run}.txt", "w") as f:
            f.write(rep)
        print(f"\n=== {run} ===\n{rep}"
              f"accuracy {row['test_acc']:.3f} | macro-F1 {row['test_f1']:.3f} | {ms:.2f} ms per pair on {device}")

    out = pd.DataFrame(rows)
    if os.path.exists("results/test_results.csv"):
        old = pd.read_csv("results/test_results.csv")
        out = pd.concat([old[~old["run"].isin(out["run"])], out])
    out.to_csv("results/test_results.csv", index=False)
    print("\nSaved results/test_results.csv and confusion matrices in", FIG)


if __name__ == "__main__":
    main()