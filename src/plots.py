"""
Report-quality figures for Shard. (Owner: Raghad)

Usage (from repo root):
  python src/plots.py            -> every run in results/history/
  python src/plots.py --run NAME -> one run only

Saves 300-dpi PNGs (ready for the Word report) to results/figures/report/:
  <run>.png             learning curves: loss, accuracy, macro-F1 (train vs validation)
  runs_comparison.png   best validation F1 of every run in results/runs.csv
  all_runs_val_f1.png   every run's validation F1 curve on one chart
Add --theme dark for dark versions (saved to results/figures/dark/) for the slides.
"""
import argparse, os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "results/figures/report"
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", muted="#666666", grid="#e6e6e6", edge="#bdbdbd",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]),
    "dark": dict(bg="#1c1c1c", ink="#efefef", muted="#9c9c9c", grid="#333333", edge="#444444",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]),
}
T = THEMES["light"]


def set_theme(name):
    """Apply a colour theme to every figure made afterwards."""
    global T, OUT
    T = THEMES[name]
    OUT = "results/figures/report" if name == "light" else f"results/figures/{name}"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": T["ink"],
        "axes.facecolor": T["bg"],
        "axes.edgecolor": T["edge"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": T["muted"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": T["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y" if name == "dark" else "both",
        "axes.axisbelow": True,
        "grid.color": T["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": T["muted"],
        "ytick.color": T["muted"],
        "legend.frameon": False,
        "legend.labelcolor": T["ink"],
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": T["bg"],
        "savefig.facecolor": T["bg"],
    })


def pretty_name(run):
    """resnet18_lr0.0003_b64_adamw_do0.3_wd0.0001_plus -> readable title + settings line."""
    names = {"resnet18": "ResNet-18", "efficientnet": "EfficientNet-B0",
             "mobilenetv3": "MobileNetV3-Small", "convnext": "ConvNeXt-Tiny"}
    title = next((v for k, v in names.items() if run.startswith(k)), run.split("_")[0])
    # drop the model name itself (e.g. "efficientnet_b0") so "b0" is not read as a batch size
    rest = run.split("_lr", 1)
    parts = (["lr" + rest[1]] if len(rest) == 2 else [run])[0].split("_")
    settings = []
    for p in parts:
        if p.startswith("lr"): settings.append(f"lr {p[2:]}")
        elif p.startswith("b") and p[1:].isdigit(): settings.append(f"batch {p[1:]}")
        elif p in ("sgd", "adam", "adamw"): settings.append({"sgd": "SGD", "adam": "Adam", "adamw": "AdamW"}[p])
        elif p.startswith("do"): settings.append(f"dropout {p[2:]}")
        elif p.startswith("wd"): settings.append(f"weight decay {p[2:]}")
        elif p.startswith("n") and p[1:].isdigit(): settings.append(f"{p[1:]} train samples")
    known = ("lr", "do", "wd", "sgd", "adam", "adamw")
    tag = parts[-1] if len(parts) > 1 and len(rest) == 2 and not parts[-1].startswith(known) and not parts[-1][1:].isdigit() else ""
    if tag:
        title = f"{title} ({tag})"
    return title, "  ·  ".join(settings)


def learning_curves(hist_csv):
    run = os.path.splitext(os.path.basename(hist_csv))[0]
    h = pd.read_csv(hist_csv)
    best = h.loc[h["val_f1"].idxmax()]
    title, settings = pretty_name(run)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [("loss", "Loss", False), ("acc", "Accuracy", True), ("f1", "Macro-F1", True)]
    for ax, (key, label, is_score) in zip(axes, panels):
        mk = dict(marker="o", ms=4) if T is THEMES["light"] else {}
        ax.plot(h["epoch"], h[f"train_{key}"], color=T["series"][0], lw=2, label="Train", **mk)
        ax.plot(h["epoch"], h[f"val_{key}"], color=T["series"][1], lw=2, label="Validation", **mk)
        ax.axvline(best["epoch"], color=T["muted"], lw=1, ls="--", zorder=0)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_xticks(h["epoch"])
        if len(h) > 12:
            ax.set_xticks(h["epoch"][::2])
        if is_score:
            ax.set_ylim(0, 1.02)
        else:
            ax.set_ylim(bottom=0)
    # mark the saved (best) epoch once, on the F1 panel
    f1ax = axes[2]
    f1ax.annotate(f"best epoch {int(best['epoch'])}\nval F1 {best['val_f1']:.3f}",
                  xy=(best["epoch"], best["val_f1"]), xytext=(-10, -38), textcoords="offset points",
                  ha="right", fontsize=9, color=T["ink"],
                  arrowprops=dict(arrowstyle="-", color=T["muted"], lw=0.8))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 1.06), ncol=2)
    fig.suptitle(f"{title} learning curves", x=0.01, ha="left", fontsize=13, fontweight="bold", color=T["ink"], y=1.04)
    fig.text(0.01, 0.955, settings, ha="left", fontsize=9, color=T["muted"])
    fig.tight_layout()
    path = os.path.join(OUT, f"{run}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def runs_comparison(runs_csv="results/runs.csv"):
    if not os.path.exists(runs_csv):
        return None
    r = pd.read_csv(runs_csv).drop_duplicates("run", keep="last").sort_values("val_f1")
    labels = [f"{pretty_name(x)[0]}\n{pretty_name(x)[1]}" for x in r["run"]]
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(r) + 1.2))
    bars = ax.barh(range(len(r)), r["val_f1"], color=T["series"][0], height=0.6)
    for b, v in zip(bars, r["val_f1"]):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=T["ink"])
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(labels, fontsize=8.5, color=T["ink"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Best validation macro-F1")
    ax.grid(axis="y", visible=False)
    ax.set_title("Validation macro-F1 by run", loc="left")
    path = os.path.join(OUT, "runs_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


ARCH_ORDER = ["resnet18", "efficientnet", "mobilenetv3", "convnext"]
DASHES = ["-", "--", ":", "-."]


def all_runs_overlay(metric="val_f1"):
    """Every run's validation curve on one chart.
    Colour = architecture, line style = hyperparameter combination (1st, 2nd, 3rd... run of that model)."""
    files = sorted(glob("results/history/*.csv"))
    if not files:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.2))
    seen = {}
    for f in files:
        run = os.path.splitext(os.path.basename(f))[0]
        arch = next((i for i, k in enumerate(ARCH_ORDER) if run.startswith(k)), 0)
        n = seen.get(arch, 0); seen[arch] = n + 1
        h = pd.read_csv(f)
        title, settings = pretty_name(run)
        short = "  ·  ".join(x for x in settings.split("  ·  ") if x.startswith(("lr", "SGD", "Adam")))
        ax.plot(h["epoch"], h[metric], color=T["series"][arch], ls=DASHES[n % len(DASHES)], lw=2,
                label=f"{title}   {short}")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Epoch")
    ax.set_title({"val_f1": "Validation macro-F1", "val_acc": "Validation accuracy",
                  "val_loss": "Validation loss"}.get(metric, metric) + " for every run", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    path = os.path.join(OUT, f"all_runs_{metric}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run name (file name in results/history without .csv)")
    ap.add_argument("--theme", default="light", choices=list(THEMES), help="light (Word report) or dark (slides)")
    a = ap.parse_args()
    set_theme(a.theme)
    os.makedirs(OUT, exist_ok=True)
    files = [f"results/history/{a.run}.csv"] if a.run else sorted(glob("results/history/*.csv"))
    for f in files:
        print("saved", learning_curves(f))
    for p in (runs_comparison(), all_runs_overlay("val_f1")):
        if p:
            print("saved", p)


if __name__ == "__main__":
    main()