"""An independent activity classifier built on frozen ESM-2 embeddings.

This is the piece the literature review proposes in section 5.1: replacing a
classifier trained from scratch on ~1,700 peptides with one that inherits its
understanding of protein sequence from a model trained on millions of them.

HOW IT WORKS

  1. ESM-2 reads each peptide and returns one vector per residue. These are
     CONTEXTUAL -- the vector for a K depends on what surrounds it -- so the
     representation carries sequence order, unlike plain composition counts.
  2. We mean-pool those into a single fixed-length vector per peptide.
  3. A small head (logistic regression, or a 2-layer MLP) is trained on top.

ESM-2 itself is FROZEN. We never update its weights. Only the head is trained,
on our 851 peptides. Fine-tuning a 8M-parameter language model on 851 examples
would overfit immediately, and UniDL4BioPep showed frozen embeddings are enough
at this scale.

WHY THE SMALLEST ESM-2

We use esm2_t6_8M_UR50D, which outputs 320 dimensions. That is deliberate, not
a shortcut: UniDL4BioPep chose the smallest variant for exactly this reason --
on a dataset this size a wider embedding buys dimensionality faster than it
buys signal. Larger checkpoints are available with --model.

WHY THIS MATTERS FOR THE PROJECT

AntiCP 2.0's two models are both composition-based, and model 2 (amino-acid
composition) is permutation-invariant -- it literally cannot tell a peptide
from a shuffled version of itself. ESM-2 embeddings are order-aware, so this
classifier is a genuinely independent third opinion rather than a third look at
the same features.

Run:
    python src/esm_classifier.py            # train and evaluate the head
    python src/esm_classifier.py --score outputs/generated_candidates.fasta
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from peptides import load_split, pick_device

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "data" / "processed"
OUTPUTS = REPO / "outputs"

# The head is tiny, so the whole thing lives in one small pickle.
MODEL_PATH = OUTPUTS / "esm_classifier.pkl"


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------

def load_esm(name: str, device):
    """Load a frozen ESM-2. Weights are cached in ~/.cache/torch after first use."""
    import esm

    model, alphabet = getattr(esm.pretrained, name)()
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False          # frozen, explicitly
    return model, alphabet.get_batch_converter(), model.num_layers


@torch.no_grad()
def embed(sequences: list[str], model, batch_converter, layer, device,
          batch_size: int = 32, quiet: bool = False) -> np.ndarray:
    """Mean-pooled final-layer representation, one vector per peptide.

    Token 0 is a start symbol and the last is an end symbol, so residues sit at
    positions 1..len(seq). We average over those only -- including padding or
    the special tokens would blur short peptides toward whatever pads them.
    """
    out = []
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        _, _, tokens = batch_converter([(str(i), s) for i, s in enumerate(chunk)])
        tokens = tokens.to(device)

        representations = model(tokens, repr_layers=[layer])["representations"][layer]

        for i, sequence in enumerate(chunk):
            residues = representations[i, 1:len(sequence) + 1]
            out.append(residues.mean(0).float().cpu().numpy())

        if not quiet:
            print(f"    {min(start + batch_size, len(sequences))}/{len(sequences)}",
                  end="\r")
    if not quiet:
        print(" " * 40, end="\r")
    return np.vstack(out)


def embed_sequences(sequences: list[str], model_name: str, device=None,
                    quiet: bool = False) -> np.ndarray:
    """Convenience wrapper: load ESM-2, embed, return the matrix."""
    device = device or pick_device()
    model, batch_converter, layer = load_esm(model_name, device)
    return embed(sequences, model, batch_converter, layer, device, quiet=quiet)


# --------------------------------------------------------------------------
# The head
# --------------------------------------------------------------------------

def build_head(kind: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logreg":
        head = LogisticRegression(max_iter=5000, C=1.0, random_state=42)
    else:
        head = MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000,
                             early_stopping=True, random_state=42)
    return Pipeline([("scale", StandardScaler()), ("head", head)])


def train(args) -> None:
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
        precision_score, recall_score, roc_auc_score,
    )

    device = pick_device()
    print(f"Loading {args.model} (frozen) on {device}")
    model, batch_converter, layer = load_esm(args.model, device)

    data = {}
    for split in ("train", "val"):
        _, y, df = load_split(split, args.max_len)
        sequences = df["sequence"].tolist()
        print(f"  embedding {split} ({len(sequences)} peptides)")
        started = time.time()
        data[split] = (
            embed(sequences, model, batch_converter, layer, device),
            y.squeeze(1).numpy().astype(int),
        )
        print(f"    {data[split][0].shape} in {time.time() - started:.0f}s")

    X_train, y_train = data["train"]
    X_val, y_val = data["val"]

    print(f"\nTraining a {args.head} head on frozen embeddings")
    pipeline = build_head(args.head)
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    def at(threshold: float) -> dict:
        """Precision and recall depend on where you put the cutoff, so we
        report both at the usual 0.5 and at the stricter 0.8 we actually use
        for shortlisting candidates."""
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, predicted).ravel()
        return {
            "threshold": threshold,
            "true_positives": int(tp), "false_positives": int(fp),
            "false_negatives": int(fn), "true_negatives": int(tn),
            "accuracy": round(float(accuracy_score(y_val, predicted)), 4),
            "precision": round(float(precision_score(y_val, predicted)), 4),
            "recall": round(float(recall_score(y_val, predicted)), 4),
            "f1": round(float(f1_score(y_val, predicted)), 4),
            "mcc": round(float(matthews_corrcoef(y_val, predicted)), 4),
        }

    half, strict = at(0.5), at(0.8)
    metrics = {
        "model": args.model,
        "head": args.head,
        "embedding_dim": int(X_train.shape[1]),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_val_active": int(y_val.sum()),
        # ROC-AUC is threshold-free: it asks whether the RANKING is right,
        # which is what we actually use the classifier for.
        "val_roc_auc": round(float(roc_auc_score(y_val, probabilities)), 4),
        "at_0.5": half,
        "at_0.8": strict,
    }

    print(f"\n  held-out set: {len(y_val)} peptides "
          f"({int(y_val.sum())} active, {int((y_val == 0).sum())} inactive)")
    print(f"  ROC-AUC (threshold-free)  {metrics['val_roc_auc']:.3f}")
    if metrics["val_roc_auc"] >= 0.80:
        print("    meets the project charter's ROC-AUC >= 0.80 bar")

    print(f"\n  {'':<12} {'cutoff 0.5':>11} {'cutoff 0.8':>11}")
    for key, name in [("accuracy", "accuracy"), ("precision", "precision"),
                      ("recall", "recall"), ("f1", "F1"), ("mcc", "MCC")]:
        print(f"  {name:<12} {half[key]:>11.3f} {strict[key]:>11.3f}")

    print(f"\n  At 0.8 -- the cutoff we shortlist with -- precision rises to "
          f"{strict['precision']:.3f}")
    print(f"  but recall falls to {strict['recall']:.3f}, so it misses "
          f"{strict['false_negatives']} of {int(y_val.sum())} real actives.")
    print("  That trade is deliberate: a false positive wastes a lab synthesis,")
    print("  a false negative just means one missed candidate among many.")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump({"pipeline": pipeline, "esm_model": args.model,
                     "max_len": args.max_len}, fh)
    (OUTPUTS / "esm_classifier_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nWrote {MODEL_PATH.name} and esm_classifier_metrics.json")


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def read_fasta(path: Path) -> list[str]:
    sequences, current = [], ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if current:
                sequences.append(current)
            current = ""
        elif line:
            current += line
    if current:
        sequences.append(current)
    return sequences


def score(path: Path, quiet: bool = False) -> pd.DataFrame:
    """Score a FASTA file. Returns sequence + probability of being anticancer."""
    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained head at {MODEL_PATH}. "
                         f"Run: python src/esm_classifier.py")
    with open(MODEL_PATH, "rb") as fh:
        bundle = pickle.load(fh)

    sequences = read_fasta(path)
    matrix = embed_sequences(sequences, bundle["esm_model"], quiet=quiet)
    probabilities = bundle["pipeline"].predict_proba(matrix)[:, 1]
    return pd.DataFrame({"sequence": sequences, "score_esm": probabilities})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="esm2_t6_8M_UR50D",
                        help="ESM-2 checkpoint (smallest by default, 320 dims)")
    parser.add_argument("--head", default="logreg", choices=["logreg", "mlp"])
    parser.add_argument("--max-len", type=int, default=25)
    parser.add_argument("--score", type=Path,
                        help="score this FASTA instead of training")
    args = parser.parse_args()

    if args.score:
        frame = score(args.score)
        out = OUTPUTS / "esm_scores.csv"
        frame.to_csv(out, index=False)
        print(f"Scored {len(frame)} peptides, mean {frame['score_esm'].mean():.3f}")
        print(f"Wrote {out}")
    else:
        train(args)


if __name__ == "__main__":
    main()
