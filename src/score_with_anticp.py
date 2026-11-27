"""Score generated peptides with TWO classifiers and keep only those both accept.

We do not train our own activity classifier. AntiCP 2.0 ships two, and we use
both as-is:

  model 1  SVM on DIPEPTIDE composition (400 features: adjacent residue pairs)
           trained to separate anticancer peptides from antimicrobial ones
  model 2  SVM on AMINO-ACID composition (20 features: residue counts)
           trained to separate anticancer peptides from random peptides

They are genuinely different opinions, not one model twice: different feature
spaces, different training negatives, and their scores correlate only 0.49 on
our output. A peptide only makes the final list if BOTH score it >= 0.8.

What each one contributes:
  model 1 is sensitive to ORDER, because dipeptide counts change when you
          shuffle a sequence
  model 2 is sensitive to COMPOSITION only. Amino-acid counts are
          permutation-invariant, so model 2 sees IDENTICAL features for a
          peptide and any shuffling of it. It cannot detect scrambling at all
          -- we measured this: it accepts 100% of scrambled real peptides.

So model 2 is not a check on structure; it is a check that the composition is
right. That is still worth having. Requiring both to agree cuts the pass rate
on random composition-matched peptides from 3.9% to 2.2%, while keeping 21.9%
of our generated peptides -- roughly a tenfold enrichment.

Honest limitations: both models come from the same lab and share the same
positive training set, so this is weaker independence than two unrelated
predictors. And because model 2 is order-blind, consensus does not fix the
fact that scrambled real peptides still pass at 29.1%.

Two awkward things about the standalone tool, both handled here:

1. It loads its model files by RELATIVE path, so it only works when the working
   directory is its own folder. We cd into it.
2. It cannot run on modern scikit-learn -- its pickles reference
   sklearn.ensemble.forest, a module renamed in scikit-learn 0.22. It needs its
   own Python 3.7 environment (see README).

We always hand it FASTA. Its plain-text reader measures each line including the
newline character, so a 50-residue peptide is counted as 51 and silently
dropped. FASTA avoids that bug entirely.

One honest caveat: AntiCP 2.0 was trained on this same dataset, so it is not an
independent judge of peptides drawn from this distribution. It is the standard
evaluator in this literature, and it is the right tool for ranking novel
candidates, but it is not external validation.

Run:
    python src/score_with_anticp.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "outputs"

DEFAULT_ANTICP_DIR = Path.home() / "Downloads" / "anticp2"
DEFAULT_ANTICP_PYTHON = Path("/opt/anaconda3/envs/anticp2/bin/python")


def run_anticp(fasta: Path, output: Path, anticp_dir: Path, python: Path,
               model: int = 1) -> pd.DataFrame:
    """Call the standalone and read its CSV back.

    model 1 = ACP vs AMP, which matches the 'main' dataset we trained on.
    -d 2 means report every peptide, not only the ones it calls active.
    """
    if not anticp_dir.is_dir():
        sys.exit(f"AntiCP 2.0 folder not found: {anticp_dir}")
    if not python.exists():
        sys.exit(
            f"AntiCP 2.0 Python not found: {python}\n"
            "Create it with:\n"
            '  CONDA_SUBDIR=osx-64 conda create -y -n anticp2 python=3.7 '
            '"scikit-learn=0.21.3" numpy scipy'
        )

    result = subprocess.run(
        [str(python), "anticp2.py", "-i", str(fasta.resolve()),
         "-o", str(output.resolve()), "-m", str(model), "-d", "2"],
        cwd=anticp_dir,          # it loads its models by relative path
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        sys.exit(f"AntiCP 2.0 failed:\n{result.stdout}\n{result.stderr}")

    scores = pd.read_csv(output)
    scores.columns = [c.strip().lstrip("# ") for c in scores.columns]
    scores["Sequence"] = scores["Sequence"].str.strip()
    scores["Prediction"] = scores["Prediction"].str.strip()
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path,
                        default=OUTPUTS / "generated_candidates.fasta")
    parser.add_argument("--candidates", type=Path,
                        default=OUTPUTS / "generated_candidates.csv")
    parser.add_argument("--anticp-dir", type=Path, default=DEFAULT_ANTICP_DIR)
    parser.add_argument("--anticp-python", type=Path, default=DEFAULT_ANTICP_PYTHON)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--with-esm", action="store_true",
                        help="also score with the frozen ESM-2 classifier "
                             "(train it first: python src/esm_classifier.py)")
    args = parser.parse_args()

    if not args.fasta.exists():
        sys.exit(f"No candidates found at {args.fasta}. Run src/generate.py first.")

    print("Scoring with BOTH AntiCP 2.0 models")
    print("  model 1: dipeptide composition, trained ACP vs AMP")
    print("  model 2: amino-acid composition, trained ACP vs random peptides")
    if args.with_esm:
        print("  model 3: frozen ESM-2 embeddings + logistic head (order-aware)")

    scores_1 = run_anticp(args.fasta, OUTPUTS / "anticp_raw_m1.csv",
                          args.anticp_dir, args.anticp_python, model=1)
    scores_2 = run_anticp(args.fasta, OUTPUTS / "anticp_raw_m2.csv",
                          args.anticp_dir, args.anticp_python, model=2)

    candidates = pd.read_csv(args.candidates)
    merged = (
        candidates
        .merge(scores_1[["Sequence", "Score"]].rename(columns={"Score": "score_m1"}),
               left_on="sequence", right_on="Sequence", how="left").drop(columns=["Sequence"])
        .merge(scores_2[["Sequence", "Score"]].rename(columns={"Score": "score_m2"}),
               left_on="sequence", right_on="Sequence", how="left").drop(columns=["Sequence"])
    )

    if args.with_esm:
        from esm_classifier import score as esm_score
        print("\n  running the ESM-2 classifier")
        merged = merged.merge(esm_score(args.fasta, quiet=True),
                              on="sequence", how="left")

    score_columns = ["score_m1", "score_m2"] + (["score_esm"] if args.with_esm else [])

    skipped = merged[score_columns].isna().any(axis=1).sum()
    if skipped:
        print(f"\n  {skipped} peptide(s) were not scored by every model "
              f"(AntiCP 2.0 skips anything under 5 residues)")
    merged = merged.dropna(subset=score_columns)

    # CONSENSUS. A candidate is only as good as its WEAKEST score, so we take the
    # minimum across models. Ranking by the minimum means a peptide cannot reach
    # the top of the list unless EVERY classifier likes it -- one enthusiastic
    # model cannot carry it. This is what the charter means by "at least two
    # different classifiers must agree".
    merged["consensus"] = merged[score_columns].min(axis=1)
    merged["agree"] = (merged[score_columns] >= 0.8).all(axis=1)

    merged = merged.sort_values("consensus", ascending=False).reset_index(drop=True)
    merged.insert(0, "rank", merged.index + 1)
    merged.to_csv(OUTPUTS / "ranked_candidates.csv", index=False)

    n = len(merged)
    all_half = int((merged[score_columns] >= 0.5).all(axis=1).sum())
    all_strong = int(merged["agree"].sum())

    print(f"\n  scored by every model   {n}")
    for column in score_columns:
        print(f"  mean, {column:<17} {merged[column].mean():.3f}"
              f"   (>= 0.8 alone: {int((merged[column] >= 0.8).sum())})")

    print("\n  pairwise correlation (low = genuinely different opinions)")
    for i, a in enumerate(score_columns):
        for b in score_columns[i + 1:]:
            print(f"    {a} vs {b:<12} {merged[a].corr(merged[b]):.3f}")

    label = "ALL THREE" if args.with_esm else "BOTH"
    print(f"\n  {label} >= 0.5           {all_half} "
          f"({100 * all_half / max(1, n):.1f}%)")
    print(f"  {label} >= 0.8  (final)  {all_strong} "
          f"({100 * all_strong / max(1, n):.1f}%)")

    print("\nTOP 15 BY CONSENSUS")
    print(merged.head(15)[["rank", "sequence", "length", "net_charge",
                           "max_similarity_to_train", *score_columns,
                           "consensus"]].to_string(index=False))

    print(f"\nWrote outputs/ranked_candidates.csv")
    print(f"FINAL ANSWER: {all_strong} novel peptides that all "
          f"{len(score_columns)} classifiers score >= 0.8")


if __name__ == "__main__":
    main()
