"""Generate every figure the final paper needs, at publication quality.

Writes 300-dpi PNG and vector PDF into paper/figures/. PDF is what LaTeX
should include; the PNG is for quickly looking at them.

Run:
    python src/make_figures.py
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
FIGURES = REPO / "paper" / "figures"

# A restrained palette that survives greyscale printing.
ACTIVE = "#8c3a52"
INACTIVE = "#b0a394"
BLUE = "#4a6fa5"
GOLD = "#c88a3d"
GREY = "#6b6b6b"

plt.rcParams.update({
    # Without these two, matplotlib hunts for Computer Modern, fails, and falls
    # back to a bold weight -- which makes every label in every figure bold.
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


# --------------------------------------------------------------------------

def fig_architecture() -> None:
    """Schematic of the conditional VAE. Drawn, not screenshotted."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)

    def box(x, y, w, h, text, face="white", edge=GREY, size=8, weight="normal"):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=face,
                                   edgecolor=edge, linewidth=1.0, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, zorder=3, weight=weight)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0))

    box(1, 25, 13, 9, "peptide $x$\n[B, 25]")
    box(17, 25, 15, 9, "embedding\n+ BiGRU")
    box(35, 29, 11, 6, r"$\mu$")
    box(35, 21, 11, 6, r"$\log\sigma^2$")
    box(49, 25, 15, 9, "$z = \\mu + \\sigma\\epsilon$\n[B, 32]", face="#f3eee9")
    box(1, 10, 13, 8, "label $y$")
    box(17, 10, 15, 8, "embedding\n[B, 16]")
    box(49, 1, 15, 8, "activity head\n$\\lambda L_{act}$", face="#f3eee9")
    box(69, 17, 15, 12, "autoregressive\nGRU decoder", face="#f3eee9")
    box(87, 17, 12, 12, "peptide\n$\\hat{x}$")

    arrow(14, 29.5, 17, 29.5)       # x -> encoder
    arrow(32, 29.5, 35, 32)         # encoder -> mu
    arrow(32, 29.5, 35, 24)         # encoder -> logvar
    arrow(46, 32, 49, 30.5)         # mu -> z
    arrow(46, 24, 49, 28.5)         # logvar -> z
    arrow(14, 14, 17, 14)           # y -> label embedding
    arrow(32, 14, 69, 19.5)         # label -> decoder
    arrow(56.5, 25, 56.5, 9.5)      # z -> activity head
    arrow(64, 29.5, 69, 25)         # z -> decoder
    arrow(84, 23, 87, 23)           # decoder -> output

    ax.text(76.5, 9, "+ previous residue\n(teacher forcing,\nword dropout 0.3)",
            ha="center", va="center", fontsize=7, color=GREY, style="italic")
    save(fig, "architecture")


def fig_training() -> None:
    """Reconstruction, KL and active units over training."""
    history = json.load(open(OUTPUTS / "training_history.json"))
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))

    axes[0].plot(epochs, [h["train_acc"] for h in history], color=ACTIVE,
                 lw=1.2, label="train (word dropout)")
    axes[0].plot(epochs, [h["val_acc"] for h in history], color=BLUE,
                 lw=1.2, label="val, teacher-forced")
    if "val_free_acc" in history[0]:
        axes[0].plot(epochs, [h["val_free_acc"] for h in history], color=GOLD,
                     lw=1.2, label="val, free-running")
    axes[0].set_ylabel("reconstruction accuracy")
    axes[0].legend(fontsize=6.5, loc="lower right")
    axes[0].set_title("(a) reconstruction")

    axes[1].plot(epochs, [h["kl"] for h in history], color=ACTIVE, lw=1.2)
    axes[1].axvspan(0, 20, color=GREY, alpha=0.10)
    axes[1].text(10, axes[1].get_ylim()[1] * 0.92, r"$\beta=0$", fontsize=7,
                 ha="center", color=GREY)
    axes[1].set_ylabel("KL divergence (nats)")
    axes[1].set_title("(b) KL, with annealing")

    axes[2].plot(epochs, [h["active_units"] for h in history], color=BLUE, lw=1.2)
    axes[2].set_ylim(0, 34)
    axes[2].set_ylabel("active latent units")
    axes[2].set_title("(c) no posterior collapse")

    for ax in axes:
        ax.set_xlabel("epoch")
    fig.tight_layout()
    save(fig, "training")


def fig_score_distributions() -> None:
    """Where each set of peptides lands on the AntiCP scale."""
    raw = pd.read_csv(OUTPUTS / "evaluation_raw_scores.csv")
    order = ["baseline_random", "cvae_y0", "cvae_y1", "cvae_y1_screened",
             "baseline_scrambled", "real_actives"]
    labels = ["random\n(same comp.)", "cVAE\n$y=0$", "cVAE\n$y=1$",
              "cVAE $y=1$\nscreened", "scrambled\nreal", "real\nactives"]
    colours = [GREY, INACTIVE, ACTIVE, ACTIVE, GOLD, BLUE]

    present = [(o, l, c) for o, l, c in zip(order, labels, colours)
               if o in set(raw["set"])]

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    data = [raw[raw["set"] == o]["Score"].to_numpy() for o, _, _ in present]

    parts = ax.violinplot(data, showmeans=True, showextrema=False, widths=0.8)
    for body, (_, _, colour) in zip(parts["bodies"], present):
        body.set_facecolor(colour)
        body.set_alpha(0.55)
        body.set_edgecolor(colour)
    parts["cmeans"].set_color("black")
    parts["cmeans"].set_linewidth(1.0)

    ax.axhline(0.8, ls="--", lw=0.9, color=GREY)
    ax.text(len(present) + 0.45, 0.805, "shortlist\ncutoff", fontsize=6.5,
            color=GREY, va="bottom", ha="right")

    ax.set_xticks(range(1, len(present) + 1))
    ax.set_xticklabels([l for _, l, _ in present], fontsize=7)
    ax.set_ylabel("AntiCP 2.0 score (model 1)")
    ax.set_ylim(-0.03, 1.08)
    fig.tight_layout()
    save(fig, "score_distributions")


def fig_consensus() -> None:
    """Pass rate at the three-way consensus bar, per peptide set.

    Values are read from outputs/consensus_rates.csv, which is produced by
    src/consensus_analysis.py. They used to be hard-coded constants here,
    which let the figure drift away from the run it claimed to describe.
    """
    source = OUTPUTS / "consensus_rates.csv"
    if not source.exists():
        print("  (skipping consensus: run src/consensus_analysis.py first)")
        return

    table = pd.read_csv(source).set_index("set")
    order = ["random", "generated_novel", "scrambled", "real_actives"]
    labels = ["random\n(same comp.)", "our generated\npeptides (novel)",
              "scrambled\nreal actives", "real\nactives"]
    order = [o for o in order if o in table.index]

    m1 = [table.loc[o, "pct_m1"] for o in order]
    m2 = [table.loc[o, "pct_m2"] for o in order]
    esm = [table.loc[o, "pct_esm"] for o in order]
    allthree = [table.loc[o, "pct_all_three"] for o in order]
    sets = labels[:len(order)]

    x = np.arange(len(sets))
    width = 0.2

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar(x - 1.5 * width, m1, width, label="AntiCP model 1 (dipeptide)",
           color=INACTIVE)
    ax.bar(x - 0.5 * width, m2, width, label="AntiCP model 2 (amino acid)",
           color=GOLD)
    ax.bar(x + 0.5 * width, esm, width, label="ESM-2 (contextual)", color=BLUE)
    ax.bar(x + 1.5 * width, allthree, width, label="all three agree",
           color=ACTIVE)

    for xi, value in zip(x + 1.5 * width, allthree):
        ax.text(xi, value + 2, f"{value:.1f}", ha="center", fontsize=6.5,
                color=ACTIVE)

    ax.set_xticks(x)
    ax.set_xticklabels(sets, fontsize=7.5)
    ax.set_ylabel(r"% scoring $\geq 0.8$")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, "consensus")


def fig_generation_quality() -> None:
    """Validity, uniqueness and novelty for each generated group.

    Read the groups straight from generation_summary.csv. Note the real
    training peptides sit at 0% novelty BY DEFINITION -- novelty is measured
    against them -- so any version of this chart showing real data as highly
    novel is wrong.
    """
    source = OUTPUTS / "generation_summary.csv"
    if not source.exists():
        print("  (skipping generation quality: run src/generate.py first)")
        return

    table = pd.read_csv(source)
    labels = ["cVAE\n$y=1$ (active)", "cVAE\n$y=0$ (inactive)",
              "random\nbaseline", "real training\nactives"]
    labels = labels[:len(table)]

    x = np.arange(len(table))
    width = 0.26

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.bar(x - width, table["valid_pct"], width, label="validity", color=BLUE)
    ax.bar(x, table["unique_pct"], width, label="uniqueness", color=GOLD)
    ax.bar(x + width, table["novel_pct"], width, label="novelty", color=ACTIVE)

    for xi, value in zip(x + width, table["novel_pct"]):
        ax.text(xi, value + 2, f"{value:.1f}", ha="center", fontsize=6.5,
                color=ACTIVE)

    # The last group has no novelty bar, so its slot is free for the note.
    ax.text(x[-1] + width, 30, "0% by definition:\nnovelty is measured\n"
            "against this set", fontsize=6.5, color=GREY, ha="center",
            va="bottom", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("percentage")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=7, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    save(fig, "generation_quality")


def fig_novelty_tradeoff() -> None:
    """Novelty against predicted activity, scoring novel peptides only."""
    table = pd.read_csv(OUTPUTS / "novelty_tradeoff.csv")

    fig, ax1 = plt.subplots(figsize=(4.6, 3.0))
    ax1.plot(table["noise"], table["mean_score_novel"], "o-", color=ACTIVE,
             lw=1.3, ms=4, label="mean score (novel only)")
    ax1.set_xlabel("latent noise")
    ax1.set_ylabel("mean AntiCP score", color=ACTIVE)
    ax1.tick_params(axis="y", labelcolor=ACTIVE)
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()
    ax2.plot(table["noise"], table["novel_pct"], "s--", color=BLUE,
             lw=1.3, ms=4, label="% novel")
    ax2.set_ylabel("% of output that is novel", color=BLUE)
    ax2.tick_params(axis="y", labelcolor=BLUE)
    ax2.set_ylim(0, 100)
    ax2.spines["right"].set_visible(True)

    handles = ax1.get_lines() + ax2.get_lines()
    ax1.legend(handles, [h.get_label() for h in handles], fontsize=7,
               loc="lower left")
    fig.tight_layout()
    save(fig, "novelty_tradeoff")


def fig_esm_roc() -> None:
    """ROC curve for the frozen-ESM-2 activity classifier."""
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from sklearn.metrics import roc_auc_score, roc_curve

    from esm_classifier import MODEL_PATH, embed_sequences
    from peptides import load_split

    if not MODEL_PATH.exists():
        print("  (skipping ROC: train the head first)")
        return

    bundle = pickle.load(open(MODEL_PATH, "rb"))
    _, y, df = load_split("val", bundle["max_len"])
    truth = y.squeeze(1).numpy().astype(int)
    matrix = embed_sequences(df["sequence"].tolist(), bundle["esm_model"], quiet=True)
    probability = bundle["pipeline"].predict_proba(matrix)[:, 1]

    fpr, tpr, _ = roc_curve(truth, probability)
    auc = roc_auc_score(truth, probability)

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    ax.plot(fpr, tpr, color=ACTIVE, lw=1.6, label=f"ESM-2 + logistic head\nAUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color=GREY, label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "esm_roc")


def main() -> None:
    print("Writing figures to paper/figures/")
    fig_architecture()
    fig_training()
    fig_score_distributions()
    fig_generation_quality()
    fig_consensus()
    fig_novelty_tradeoff()
    fig_esm_roc()
    print("\nInclude the .pdf versions in LaTeX.")


if __name__ == "__main__":
    main()
