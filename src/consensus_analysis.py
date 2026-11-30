"""Score every peptide set with all three classifiers and save the results.

This exists because the consensus percentages used to be hard-coded constants
in the plotting script. They are now computed from the current model and
written to a CSV, so the figure and the paper can never drift apart from the
run that produced them again.

The three classifiers:
  model 1   AntiCP 2.0, SVM on dipeptide composition      (partly order-aware)
  model 2   AntiCP 2.0, SVM on amino-acid composition     (order-BLIND)
  ESM-2     frozen protein language model + logistic head (order-aware)

A peptide is accepted only if all three score it >= 0.8.

Run:
    python src/consensus_analysis.py
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from esm_classifier import MODEL_PATH, embed_sequences
from generate import MIN_SCORABLE, composition_baseline
from model import ConditionalVAE
from peptides import decode, load_split, pick_device
from score_with_anticp import (DEFAULT_ANTICP_DIR, DEFAULT_ANTICP_PYTHON,
                               run_anticp)

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"
STRONG = 0.8


def write_fasta(sequences: list[str], path: Path) -> None:
    with open(path, "w") as fh:
        for i, sequence in enumerate(sequences):
            fh.write(f">s{i}\n{sequence}\n")


def score_all_three(sequences, tmp: Path, tag: str, anticp_dir, python,
                    bundle) -> pd.DataFrame:
    """Return one row per peptide with all three scores."""
    usable = [s for s in sequences if len(s) >= MIN_SCORABLE]
    fasta = tmp / f"{tag}.fasta"
    write_fasta(usable, fasta)

    m1 = run_anticp(fasta, tmp / f"{tag}_m1.csv", anticp_dir, python, model=1)
    m2 = run_anticp(fasta, tmp / f"{tag}_m2.csv", anticp_dir, python, model=2)

    frame = (
        m1[["Sequence", "Score"]].rename(columns={"Score": "score_m1"})
        .merge(m2[["Sequence", "Score"]].rename(columns={"Score": "score_m2"}),
               on="Sequence")
    )
    embeddings = embed_sequences(frame["Sequence"].tolist(),
                                 bundle["esm_model"], quiet=True)
    frame["score_esm"] = bundle["pipeline"].predict_proba(embeddings)[:, 1]
    frame["set"] = tag
    return frame


def summarise(tag: str, frame: pd.DataFrame) -> dict:
    columns = ["score_m1", "score_m2", "score_esm"]
    passes = {c: (frame[c] >= STRONG) for c in columns}
    all_three = passes["score_m1"] & passes["score_m2"] & passes["score_esm"]
    return {
        "set": tag,
        "n": len(frame),
        "mean_m1": round(float(frame["score_m1"].mean()), 4),
        "mean_m2": round(float(frame["score_m2"].mean()), 4),
        "mean_esm": round(float(frame["score_esm"].mean()), 4),
        "pct_m1": round(100 * float(passes["score_m1"].mean()), 1),
        "pct_m2": round(100 * float(passes["score_m2"].mean()), 1),
        "pct_esm": round(100 * float(passes["score_esm"].mean()), 1),
        "pct_all_three": round(100 * float(all_three.mean()), 1),
        "n_all_three": int(all_three.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="cvae_ar.pt")
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--threshold", type=float, default=0.99)
    parser.add_argument("--anticp-dir", type=Path, default=DEFAULT_ANTICP_DIR)
    parser.add_argument("--anticp-python", type=Path, default=DEFAULT_ANTICP_PYTHON)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()

    checkpoint = torch.load(OUTPUTS / args.checkpoint, map_location=device)
    config = checkpoint["config"]
    model = ConditionalVAE(
        max_len=config["max_len"], latent_dim=config["latent_dim"],
        hidden_dim=config["hidden_dim"], dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    bundle = pickle.load(open(MODEL_PATH, "rb"))

    _, _, train_df = load_split("train", config["max_len"])
    actives = train_df[train_df["label"] == 1]["sequence"].tolist()

    # Scrambling preserves composition exactly and destroys order. It is the
    # control that exposes a composition-only classifier.
    scrambled = []
    for sequence in actives:
        residues = list(sequence)
        rng.shuffle(residues)
        scrambled.append("".join(residues))

    generated = [decode(r) for r in
                 model.generate(args.n, 1.0, device, threshold=args.threshold)]

    # The headline number must be computed on NOVEL peptides only. Copies of
    # training data would otherwise inflate it -- the evaluator recognises its
    # own training set, so including them measures memorisation, not design.
    from generate import max_similarity_to_training
    active_set = set(actives)
    generated_novel = [
        s for s in sorted(set(generated))
        if len(s) >= MIN_SCORABLE
        and s not in active_set
        and max_similarity_to_training(s, actives) < 0.9
    ]

    sets = {
        "random": composition_baseline(actives, args.n, rng),
        "generated_all": generated,
        "generated_novel": generated_novel,
        "scrambled": scrambled,
        "real_actives": actives,
    }

    tmp = OUTPUTS / "_consensus"
    tmp.mkdir(parents=True, exist_ok=True)

    print(f"Scoring with three classifiers, acceptance at >= {STRONG}\n")
    rows, raw = [], []
    for tag, sequences in sets.items():
        frame = score_all_three(sequences, tmp, tag, args.anticp_dir,
                                args.anticp_python, bundle)
        raw.append(frame)
        rows.append(summarise(tag, frame))
        print(f"  {tag:<14} scored {len(frame):>4}")

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUTS / "consensus_rates.csv", index=False)
    pd.concat(raw).to_csv(OUTPUTS / "consensus_raw_scores.csv", index=False)

    print(f"\n{'set':<14} {'n':>5} {'m1':>7} {'m2':>7} {'ESM':>7} {'ALL 3':>8} {'count':>6}")
    for row in rows:
        print(f"  {row['set']:<12} {row['n']:>5} {row['pct_m1']:>6.1f}% "
              f"{row['pct_m2']:>6.1f}% {row['pct_esm']:>6.1f}% "
              f"{row['pct_all_three']:>7.1f}% {row['n_all_three']:>6}")

    by = {r["set"]: r for r in rows}
    enrichment = (by["generated_novel"]["pct_all_three"]
                  / max(1e-9, by["random"]["pct_all_three"]))
    rejected = 100 - by["real_actives"]["pct_all_three"]

    print(f"\n  HEADLINE: {by['generated_novel']['n_all_three']} novel peptides "
          f"accepted by all three, of {by['generated_novel']['n']} novel candidates")
    print(f"  enrichment over random    {enrichment:.1f}x  (novel only)")
    print(f"  real actives rejected     {rejected:.1f}%")
    print(f"  scrambled still accepted  {by['scrambled']['pct_all_three']:.1f}%")

    (OUTPUTS / "consensus_summary.json").write_text(json.dumps({
        "checkpoint": args.checkpoint,
        "acceptance_threshold": STRONG,
        "enrichment_over_random": round(float(enrichment), 1),
        "pct_real_actives_rejected": round(float(rejected), 1),
        "rows": rows,
    }, indent=2))
    print("\nWrote outputs/consensus_rates.csv and consensus_summary.json")


if __name__ == "__main__":
    main()
