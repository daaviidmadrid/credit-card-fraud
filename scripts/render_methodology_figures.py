"""Render the aggregate and illustrative figures used in the methodology."""

import hashlib
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/assets"
INK = "#14243a"
MUTED = "#40546d"
PAPER = "#f8fafc"
GRID = "#d9e3ec"
BLUE = "#145b89"
TEAL = "#087e80"
AMBER = "#9b5318"

mpl.rcParams.update(
    {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "figure.dpi": 150,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "svg.fonttype": "none",
        "svg.hashsalt": "credit-card-fraud-methodology",
    }
)


def save(fig, name):
    path = OUTPUT / f"{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    # Matplotlib adds trailing spaces to SVG path commands.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def heading(fig, title, detail):
    fig.text(0.07, 0.93, title, fontsize=18, fontweight="bold", va="top")
    fig.text(0.07, 0.83, detail, fontsize=9.5, color=MUTED, va="top")


def kaggle_scores():
    names = [
        "Logistic\nregression",
        "LightGBM",
        "Three-model\nlogit blend",
        "Independent\nsignal blend",
        "Five-fold\nRealMLP",
    ]
    scores = [0.942560, 0.945680, 0.947940, 0.948050, 0.951600]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    fig.subplots_adjust(left=0.12, right=0.93, bottom=0.24, top=0.70)
    heading(
        fig,
        "Public leaderboard progression",
        "Five verified Kaggle submissions in submission order",
    )
    x = np.arange(len(scores))
    ax.plot(x, scores, color=BLUE, linewidth=2.3, zorder=3)
    ax.scatter(x, scores, color=[BLUE] * (len(scores) - 1) + [TEAL], s=61, zorder=4)
    for i, (pos, score) in enumerate(zip(x, scores, strict=True)):
        shift_y = -20 if i == 2 else 10
        ax.annotate(
            f"{score:.6f}",
            (pos, score),
            xytext=(0, shift_y),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
            fontsize=9,
        )
    ax.set(
        xticks=x,
        xticklabels=names,
        xlim=(-0.35, len(scores) - 0.65),
        ylim=(0.942, 0.9532),
        yticks=[0.942, 0.944, 0.946, 0.948, 0.950, 0.952],
        ylabel="Public ROC-AUC",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    save(fig, "kaggle-progression")


def class_balance(train):
    legitimate, fraud = train.is_fraud.value_counts().reindex([0, 1]).to_numpy()
    share = fraud / len(train)
    fig, ax = plt.subplots(figsize=(8.6, 2.65))
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.28, top=0.62)
    heading(
        fig,
        "Fraud is rare in the training data",
        f"{len(train):,} labeled transactions",
    )
    ax.barh(0, 1 - share, height=0.38, color=BLUE)
    ax.barh(0, share, left=1 - share, height=0.38, color=AMBER)
    ax.text(
        0.02,
        0,
        f"Legitimate · {legitimate:,} ({1 - share:.2%})",
        color="white",
        va="center",
        fontweight="bold",
        fontsize=10,
    )
    ax.annotate(
        f"Fraud · {fraud:,} ({share:.2%})",
        xy=(1 - share / 2, -0.18),
        xytext=(0.99, -0.49),
        ha="right",
        va="top",
        color=AMBER,
        fontweight="bold",
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": AMBER},
    )
    ax.set(xlim=(0, 1), ylim=(-0.70, 0.38))
    ax.axis("off")
    save(fig, "class-balance")


def logistic_and_regularization():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.20, top=0.68, wspace=0.38)
    heading(
        fig,
        "From logits to scores",
        "Mathematical illustrations for logistic regression and regularization",
    )
    z = np.linspace(-5, 5, 301)
    ax, penalty = axes
    ax.plot(z, 1 / (1 + np.exp(-z)), color=BLUE, linewidth=2.4)
    ax.scatter([0, 2], [0.5, 1 / (1 + np.exp(-2))], color=AMBER, zorder=3)
    ax.set(xlabel="Logit z", ylabel="Sigmoid σ(z)", ylim=(-0.03, 1.03))
    ax.grid()
    b = np.linspace(-2, 2, 201)
    penalty.plot(b, np.abs(b), color=TEAL, linewidth=2.2, label="L1 · |β|")
    penalty.plot(b, b**2, color=AMBER, linewidth=2.2, label="L2 · β²")
    penalty.set(xlabel="Coefficient β", ylabel="Penalty")
    penalty.grid()
    penalty.legend(frameon=False, fontsize=9, loc="upper center")
    save(fig, "logistic-and-penalties")


def risk_heatmap(train):
    risk = pd.qcut(train.merchant_risk_score, 4, labels=False)
    retries = train.cvv_retry_count.clip(upper=2)
    rates = train.groupby([retries, risk]).is_fraud.agg(["size", "mean"])
    size = rates["size"].unstack().reindex(index=[0, 1, 2], columns=np.arange(4))
    values = rates["mean"].unstack().reindex_like(size) * 100
    matrix = values.where(size >= 200).to_numpy()
    cmap = LinearSegmentedColormap.from_list(
        "risk", ["#eef6fc", "#80b8cb", "#1a5677", "#10324d"]
    )
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    fig.subplots_adjust(left=0.14, right=0.85, bottom=0.22, top=0.69)
    heading(
        fig,
        "Merchant risk and CVV retries",
        "Observed training fraud rates by merchant-risk quartile",
    )
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=70, aspect="auto")
    for i, j in np.ndindex(matrix.shape):
        if np.isfinite(matrix[i, j]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.1f}%\nn={size.iloc[i, j]:,}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] >= 37 else INK,
                fontsize=9,
                fontweight="bold",
            )
    ax.set(
        xticks=range(4),
        xticklabels=["Q1 · lowest", "Q2", "Q3", "Q4 · highest"],
        xlabel="Merchant-risk quartile",
        yticks=range(3),
        yticklabels=["0", "1", "2+"],
        ylabel="CVV retries",
    )
    axis = fig.add_axes([0.89, 0.22, 0.018, 0.47])
    fig.colorbar(image, cax=axis, label="Fraud rate (%)", ticks=[0, 20, 40, 60])
    save(fig, "conditional-risk")


def main():
    OUTPUT.mkdir(exist_ok=True)
    cols = ["is_fraud", "cvv_retry_count", "merchant_risk_score"]
    data = ROOT / "data/raw/train.csv"
    with data.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    assert digest == "87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5"
    train = pd.read_csv(data, usecols=cols)
    assert (len(train), int(train.is_fraud.sum())) == (699960, 11689)
    kaggle_scores()
    class_balance(train)
    logistic_and_regularization()
    risk_heatmap(train)


if __name__ == "__main__":
    main()
