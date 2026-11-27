# Run log

Everything below was actually executed. The numbers are real.

## About the ranges in this document

The final pipeline was run **twice** with the same seed (42): once from the
command line, once end to end through `notebooks/pipeline.ipynb`. The two runs
do not agree exactly, because training runs on Apple's MPS backend, which does
not guarantee bit-identical floating-point reductions between runs. Same code,
same seed, slightly different weights.

We report both as a range rather than picking the flattering one. It is in
effect an accidental second seed, and it is the only variance estimate we have,
so it also tells us which differences are meaningful:

| Quantity | run 1 | run 2 | read |
|---|---|---|---|
| Conditioning gap | +0.118 | +0.131 | **robust** — large in both |
| Consensus candidates (both ≥ 0.8) | 115 | 97 | **±15%** — quote as "roughly 100" |
| Free-running reconstruction | 55.0% | 56.2% | stable |
| Adjusted Rand index | 0.052 | 0.079 | both ≈ 0; conclusion unchanged |
| Model 1 / model 2 correlation | 0.487 | 0.559 | ≈ 0.5 either way |

Anything that differs by less than roughly 15% between the two runs should not
be treated as a real effect. Single-seed differences smaller than that — for
example screening threshold 0.9 vs 0.99 — are not distinguishable from noise.

## Environment

| Step | Result |
|---|---|
| `python3 -m venv` with system Python | **Changed** — system Python is 3.9.6; used python.org 3.12.1 instead |
| `pip install -r requirements.txt` | Worked. torch 2.15.0, sklearn 1.9.1, pandas 3.1.1 |
| MPS (Apple GPU) | Available and used |
| `pip install anticp2` | **Failed** — PyPI package requires Python ≤ 3.7 |
| Standalone AntiCP 2.0 on modern sklearn | **Failed** — `ModuleNotFoundError: sklearn.ensemble.forest` (renamed in sklearn 0.22) |
| `conda create -n anticp2 python=3.7 scikit-learn=0.21.3` under Rosetta | Worked. AntiCP 2.0 runs |

## Data

All four files downloaded (HTTP 200, plain ASCII, not HTML, not FASTA).

| | pos_train | neg_train | pos_test | neg_test |
|---|---|---|---|---|
| sequences | 689 | 689 | 172 | 172 |
| median length | 18 | 25 | 18 | 27 |

Cleaning dropped **nothing**: no non-standard residues, no duplicates, no
label conflicts, no exact train/val overlap.

Two findings the brief did not ask for but that matter:

- **66 training sequences have near-duplicates in validation** (≥90% shared
  6-mers) despite zero exact overlap. Example: `FAKKFAKKFKKFAKKFAKFAFAF` in
  train vs `VAKKFAKKFKKFAKKFAKFAFAF` in val. Held-out numbers read slightly
  optimistic, and the novelty check must use similarity, not exact matching.
- **AntiCP 2.0 has an off-by-one bug in its plain-text reader.** It measures
  each line including the newline, so a 50-residue peptide counts as 51 and is
  silently dropped. Empirical window for plain text is 5–49; FASTA is correct
  at 5–50. We always use FASTA.

## Model

Conditional VAE, PyTorch, 269k parameters (latent 32, hidden 128, max_len 25).

Peptides longer than 25 are dropped, not truncated: 851 of 1378 training
sequences survive (502 active, 349 inactive).

### Training experiments, in order

| Change | Train acc | Val acc | Note |
|---|---|---|---|
| First version (latent 64) | 78.4% | 54.2% | worked, but overfitting |
| **+ positional embedding in decoder** | 91.0% | 56.3% | big train gain, val flat |
| latent 32, dropout 0.2, β=0.05 | 85.2% | 55.8% | KL 67 |
| latent 32, dropout 0.2, β=0.2 | 73.9% | 54.7% | KL 30, better prior fit |
| **+ activity classifier (λ=5)** | 73.8% | 56.2% | activity acc 77.3% |

No posterior collapse in any run: active units stayed at the full latent
dimension and KL never approached zero.

The positional embedding was added because the decoder reads the same `[z, y]`
at every position and otherwise has to infer "where am I" from GRU dynamics
alone.

The activity classifier was added back after measuring that conditioning did
nothing without it. It is the `λ·L_act` term in the literature review's
equation 8.

## Phase 5 — ESM-2, the pretrained protein language model

The literature review proposes this in section 5.1: replace a classifier trained
from scratch on ~1,700 peptides with one that inherits sequence understanding
from a model trained on millions. It was missing from the implementation. Added
as `src/esm_classifier.py`.

### How it is built

`esm2_t6_8M_UR50D`, the **smallest** ESM-2 (320 output dimensions), **frozen** —
its weights are never updated. ESM-2 returns one contextual vector per residue;
we mean-pool those into one vector per peptide and train a logistic-regression
head on top. Only the head (321 parameters) is trained, on our 851 peptides.

The smallest checkpoint is deliberate, following UniDL4BioPep: on a dataset this
size a wider embedding buys dimensionality faster than it buys signal.
Fine-tuning an 8M-parameter language model on 851 examples would overfit at once.

### Standalone performance

Held-out set: **204 peptides — 125 truly active, 79 truly inactive.**

**ROC-AUC = 0.824.** This is threshold-free: it is the probability that a
randomly chosen active peptide scores above a randomly chosen inactive one.
0.5 would be a coin flip. **It meets the project charter's "ROC-AUC ≥ 0.80"
criterion**, which we had previously recorded as not applicable after the scope
change.

Everything else depends on where the cutoff is put, so we report both the usual
0.5 and the stricter 0.8 we actually shortlist with:

| | cutoff 0.5 | cutoff 0.8 |
|---|---|---|
| accuracy | 0.789 | 0.696 |
| **precision** | 0.815 | **0.854** |
| **recall** | **0.848** | 0.608 |
| F1 | 0.831 | 0.710 |
| MCC | +0.551 | +0.436 |

Confusion matrix at cutoff 0.5:

| | truth: active | truth: inactive |
|---|---|---|
| **predicted active** | 106 (true positive) | 24 (false positive) |
| **predicted inactive** | 19 (false negative) | 55 (true negative) |

Reading these in plain terms:

- **Precision** — when it says "active", how often is that true. At 0.5 it is
  right 106 times out of 130, so 81.5%.
- **Recall** — of the peptides that really are active, how many it finds. At
  0.5 it catches 106 of 125, so 84.8%.
- **Accuracy** — how often it is right overall, 161 of 204.

### Why we accept the lower recall

Raising the cutoff from 0.5 to 0.8 makes a "yes" more trustworthy (precision
0.815 → 0.854) but the model now misses **49 of 125** real actives instead of
19 (recall 0.848 → 0.608).

That trade is deliberate. The shortlist exists to decide what a laboratory
should synthesise, and the two errors do not cost the same:

- a **false positive** means someone synthesises a dud — wasted money and time
- a **false negative** means one good peptide is missed — but the search space
  holds about 10²⁶ others

So precision is the metric that matters here, and this is the same reason we
require **all three** classifiers to agree: the consensus deliberately spends
recall to buy precision. It is also why the consensus rejects 31.5% of real
actives, reported above — that figure is this trade-off, measured.

Embedding 851 peptides takes 3 seconds; training the head is instant.

### It is order-aware, which the others are not

The scramble test — same peptides, residues shuffled:

| | real actives | scrambled | drop |
|---|---|---|---|
| AntiCP model 2 (amino-acid comp.) | 1.000 | 1.000 | **0.000** (impossible by construction) |
| AntiCP model 1 (dipeptide comp.) | 0.997 | 0.649 | 0.348 |
| **ESM-2 + head** | 0.837 | 0.669 | **0.168** |

ESM-2 responds to shuffling, unlike model 2 which mathematically cannot. Note
model 1's larger drop starts from a memorised 0.997 (those peptides are its own
training data), so the absolute numbers are not directly comparable.

### Three-way consensus

A candidate now needs all three models to score it ≥ 0.8. Pairwise correlations
on our output:

| pair | correlation |
|---|---|
| model 1 vs model 2 | 0.559 |
| model 1 vs ESM-2 | 0.518 |
| **model 2 vs ESM-2** | **0.379** |

ESM-2 is least correlated with model 2, as expected: one is composition-only,
the other order-aware.

Pass rate at all-three ≥ 0.8:

| Set | m1 | m2 | ESM | **all three** |
|---|---|---|---|---|
| random, same composition | 3.9% | 38.9% | 28.4% | **1.2%** |
| **our generated peptides** | 20.7% | 55.2% | 50.2% | **16.5%** |
| scrambled real actives | 29.1% | 100% | 46.9% | **24.0%** |
| real actives | 100% | 100% | 68.5% | **68.5%** |

**Result: 86 novel peptides accepted by all three classifiers** (charter asked
for at least 20, from at least two).

What this bought:

- **Enrichment over random improved from ~10× to ~14×** (1.2% of random passes,
  16.5% of ours).
- The scrambled blind spot is **reduced but not closed** — 29.1% → 24.0%. ESM-2
  accepts 46.9% of scrambled peptides at ≥ 0.8, so it is order-aware but not a
  clean discriminator.
- The consensus is **conservative**: it rejects 31.5% of genuinely real
  anticancer peptides, because ESM-2 is the binding constraint at 68.5%. That is
  a real false-negative rate and should be stated.

### Honest limits

- The head is trained on the **same positives** as AntiCP, so this is
  independence of *representation* (pretrained, order-aware, 320-dim) rather
  than independence of *training data*.
- ESM-2's 0.837 on real actives is measured on peptides the head was trained on,
  so it is an in-sample figure; the honest standalone number is the held-out
  ROC-AUC of 0.824.
- The decoder is still **not** pretrained. Transfer learning here applies only to
  the activity signal, exactly as the literature review describes — no
  pretrained peptide *generator* exists at this scale.

---

## Phase 4 — two attempts to raise reconstruction, both negative

Reconstruction sat at 55–56% free-running, well short of the charter's 85%
target. We tried the two changes most likely to help. **Neither worked**, and
both are reported here because the negative results are informative.

### Attempt 1 — restore the positional embedding

The earlier non-autoregressive decoder gained a lot from a learned position
embedding (train 78% → 91%). We added it back to the autoregressive decoder.

| max_len 25 | without | with |
|---|---|---|
| train | 96.4–96.6% | 97.6% |
| val, free-running | 55.0–56.2% | **53.2%** |
| active latent units | 27–28 / 32 | 25 / 32 |

**Worse.** Train accuracy rose while validation fell — the embedding was spare
capacity the model spent on memorising. An autoregressive decoder already knows
roughly where it is from the previous residue, so position information is
largely redundant. Reverted.

### Attempt 2 — raise max_len to 40 for 53% more data

851 → ~1,300 training peptides (502 → 659 actives).

| | max_len 25 | max_len 40 |
|---|---|---|
| val, free-running | 53.2% | 55.4% |
| active latent units | 25 / 32 | 31 / 32 |

Better *within* the positional-embedding arm, so more data did help a little.
But the comparison that matters is against the baselines, and **AntiCP scores
longer peptides lower across the board**, so the raw numbers are not comparable
between the two caps — the baselines moved too:

| | max_len 25 | max_len 40 |
|---|---|---|
| cVAE y=1 | 0.634 | 0.541 |
| random baseline | 0.552 | 0.468 |
| scrambled real | 0.649 | 0.582 |

Relative to the baselines, every gap got **worse**:

| | max_len 25 | max_len 40 |
|---|---|---|
| y=1 − random | +0.082 | +0.073 |
| y=1 − scrambled | −0.015 | −0.041 |
| conditioning gap | +0.131 | +0.105 |

So the extra data did not pay for the harder modelling problem. **We kept
max_len = 25**, which also means the original choice to follow HydrAMP was the
right one.

### What this tells us

Free-running reconstruction landed between **53% and 56% in every single
configuration** we tried — with and without positional embedding, at 25 and at
40 residues, across four training runs. That consistency says the ceiling is
not the architecture and not the length cap. It is most likely the **diversity
of 502 training peptides**.

The remaining options are therefore the expensive ones: a pretrained protein
language model encoder (ESM-2, as our literature review §4.6 recommends), free
bits, or scheduled sampling. None is a quick fix.

This also strengthens the main methodological finding: reconstruction accuracy
moved from 53% to 56% across these runs while the conditioning gap moved from
+0.105 to +0.131, and the two did not track each other. **Reconstruction
accuracy is a poor proxy for generation quality.**

---

## Phase 3 — two-classifier consensus

The charter requires candidates confirmed by "at least two different
classifiers". AntiCP 2.0 ships two, so we use both rather than training one:

| | features | negatives | mean on our output | ≥ 0.8 |
|---|---|---|---|---|
| model 1 | dipeptide composition (400) | antimicrobial peptides | 0.637–0.655 | 108–142 |
| model 2 | amino-acid composition (20) | random peptides | 0.773–0.786 | 288–306 |

Their scores correlate **0.49–0.56** — different opinions, not one model twice.
Candidates are ranked by the **minimum** of the two.

**Result: 97–115 novel peptides that both models score ≥ 0.8** (charter asked
for at least 20). Quote this as "roughly 100".

### Is the consensus discriminative?

Pass rate at both ≥ 0.8:

| Set | model 1 | model 2 | both |
|---|---|---|---|
| random, same composition | 3.9% | 38.9% | **2.2%** |
| our generated peptides | 20.7–27.1% | 55.2–58.4% | **18.6–21.9%** |
| scrambled real actives | 29.1% | **100%** | **29.1%** |
| real actives | 100% | 100% | 100% |

Consensus cuts the random pass rate from 3.9% to 2.2% while retaining about 20%
of our output — roughly a tenfold enrichment over random. (Baselines were scored
once; only the generated sets differ between runs.)

**But model 2 accepts 100% of scrambled real peptides, and that is structural.**
Amino-acid composition is permutation-invariant: shuffling a peptide does not
change its residue counts, so model 2 receives *identical* features for a
peptide and any shuffling of it. It is incapable of detecting scrambling. So
consensus does not close the scrambled-peptide gap — model 1 is the only one of
the two that sees order at all.

---

## Phase 2 — rebuilding the decoder (this is what fixed it)

The results in Phase 1 below were poor. The diagnosis was the decoder: it was
non-autoregressive, reading the same `[z, y]` at every position, so it could
never build the local motifs that carry activity. Four changes:

| Change | Why |
|---|---|
| **Autoregressive decoder** | each residue is written knowing the one before it |
| **Word dropout (0.3)** | an autoregressive decoder can predict each residue from the previous one and ignore `z` entirely. Randomly replacing inputs with UNK forces it to consult `z` |
| **Label embedding (16-wide)** | a bare 0.0/1.0 scalar beside 32 latent dimensions was being ignored; now it can compete for attention |
| **Latent screening** | sample `z` from the prior, keep only those the activity head rates as active. Needs no dataset, so generation stays self-contained |
| **Analogue mode** | HydrAMP's other mode: encode a real active, drift the latent, decode |

600 epochs, latent 32, hidden 256, β=0.2, λ=5, word dropout 0.3, 290–344 seconds.

Final, across both runs: train 96.4–96.6% (teacher-forced), val 58.7–59.9%
(teacher-forced), **val 55.0–56.2% (free-running)**, activity acc 76.0–77.6%,
KL 25.3–26.0, 27–28 of 32 active units.

Note that free-running reconstruction (55.0%) barely changed from the old
model's 56.2%. **Reconstruction was never the problem.** What changed was the
decoder's ability to produce locally coherent sequences, which is what the
scoring picks up.

### Results after the rebuild

Scored by AntiCP 2.0, all sets under identical conditions:

| Set | mean | % ≥ 0.8 |
|---|---|---|
| cVAE y=1 (prior) | 0.634–0.641 | 23.2–26.4% |
| cVAE y=1, screened | 0.661–0.675 | 26.8–34.8% |
| cVAE analogue (noise 0.5) | 0.830–0.834 | 64.8–66.2% |
| cVAE y=0 | 0.503–0.522 | 9.2–9.8% |
| random, same composition | 0.552 | 4.3% |
| scrambled real actives | 0.649 | 29.1% |
| real actives | 0.997 | 100% |

**Conditioning now works: +0.118 to +0.131** (was +0.020). Asking for active
rather than inactive peptides measurably changes what comes out, and `y=0`
output falls *below* the random baseline in both runs — which is exactly right.

### The novelty trap, and how we avoided it

The analogue score of 0.834 is **not** a real result. Checking novelty by noise
level showed why:

| noise | novel % | exact copies | mean similarity |
|---|---|---|---|
| 0.3 | 18.9% | **268** | 0.938 |
| 0.5 | 54.0% | **121** | 0.757 |
| 0.8 | 74.8% | 30 | 0.594 |
| 1.2 | 86.9% | 5 | 0.520 |
| 2.0 | 91.2% | 1 | 0.458 |

At noise 0.5, 121 of the 400 outputs were **exact copies of training peptides**.
The high score was memorisation.

So every number below scores **novel peptides only** — not an exact copy, and
under 90% 3-mer similarity to any training active:

| noise | novel % | mean (novel only) | usable (≥ 0.8) |
|---|---|---|---|
| 0.3 | 18.7–21.6% | 0.756–0.759 | 33–39 |
| 0.5 | 53.9–54.7% | 0.697–0.709 | 80–91 |
| 0.8 | 77.1–77.8% | 0.650–0.661 | **92–94** |
| 1.2 | 86.3–86.6% | 0.620–0.628 | 70–88 |
| 1.6 | 89.8–90.9% | 0.614–0.633 | **83–96** |
| 2.0 | 90.2–92.0% | 0.616–0.619 | 76–78 |

The best operating point was noise 1.6 in run 1 and noise 0.8 in run 2, with
usable counts of 96 and 92 respectively. Those are within noise of each other,
so the honest statement is that **anything between 0.8 and 1.6 gives roughly 90
usable candidates at 77–91% novelty** — there is no single sharp optimum.

And for prior sampling, which needs no template at all:

| mode | novel | novel % | mean (novel only) | ≥ 0.8 | usable |
|---|---|---|---|---|---|
| prior, y=1 | 529 | 88.3% | 0.614 | 17.8% | 94 |
| prior, screened 0.9 | 527 | 88.3% | 0.635 | 23.1% | 122 |
| **prior, screened 0.99** | **515** | **86.1%** | **0.647** | 25.4% | **131** |

**Where this lands.** Screened prior sampling produces peptides that are ~86%
novel and score ~0.647 on the novel ones — matching scrambled real peptides
(0.649) and clearly beating a composition-matched random baseline (0.552). The
final shortlist is **522–524 novel candidates, of which 97–115 are accepted by
both classifiers at ≥ 0.8**, generated with no template and no dataset at
generation time.

Honest caveat: the top candidates sit at 0.78–0.89 similarity to training
actives. They are below our novelty cutoff but are recognisably variations on
known motifs — the `FAKKLAKK…` family is clearly related to the KLAKLAK
peptides in the training set. That is reasonable for peptide design and it is
what analogue-style generation is *for*, but it should not be described as
inventing something unprecedented.

### Latent space, after the rebuild

ARI 0.052–0.079 (was 0.009), silhouette 0.062–0.065, label agreement 61.6–64.2%
(was 55.1%). Better, still weak — and both runs agree the clusters do not
correspond to activity.

Activity remains linearly decodable from `z` (the activity head reaches
76.0–77.6%) without being the dominant axis of variation, so PCA's leading
components and distance-based k-means do not recover it.

---

## Phase 1 — the original non-autoregressive model (kept for the record)

## Generation and evaluation

500 sampled with y=1: **92.4% valid, 100% unique, 98.3% novel, 0 exact copies**.
454 candidates written and scored.

### The headline experiment

All four sets scored by AntiCP 2.0 (model 1, ACP vs AMP) under identical conditions:

| Set | n | mean score | % ≥ 0.5 | % ≥ 0.8 |
|---|---|---|---|---|
| cVAE, y=1 (asked for active) | 399 | 0.577 | 62.7% | 13.8% |
| cVAE, y=0 (asked for inactive) | 398 | 0.556 | 60.6% | 10.3% |
| random, ACP composition | 397 | 0.552 | 64.2% | 6.0% |
| **scrambled real actives** | 499 | **0.654** | 71.5% | 30.1% |
| real actives, unmodified | 499 | 0.997 | 100% | 100% |

**What this says, honestly:**

1. **Conditioning is weak.** y=1 beats y=0 by only +0.020. The decoder largely
   ignores the label. Adding the activity classifier made `z` carry activity
   (77.3% accuracy) but did not make the *decoder* use `y`.
2. **The model has not clearly learned sequence order.** It beats a
   composition-matched random baseline by only +0.024.
3. **Our output scores below scrambled real peptides** (0.577 vs 0.654). That is
   the most damning number here and the one to take seriously.
4. **The evaluator is partly a memorisation test.** Real actives score 0.997
   because they are AntiCP 2.0's own training data. Scrambling them — identical
   composition, random order — drops them to 0.654, yet 71.5% are still called
   active. So for novel sequences AntiCP is substantially composition-driven,
   which compresses the range we are trying to measure differences in.

### Latent space

PCA + k-means (k=2) on the 32-dimensional space, 851 training peptides:

- PC1 9.2%, PC2 7.7% of variance (16.9% together)
- adjusted Rand index **0.009** — clusters do not correspond to activity
- silhouette **0.066**, label agreement 55.1%

Not a contradiction with the 77.3% activity classifier: activity *is* linearly
decodable from `z`, but it is not the dominant axis of variation, so PCA's top
components and unsupervised k-means do not find it.

## What is not done

- **Only two runs.** Both share seed 42 and differ only through MPS
  non-determinism, so this is a weak variance estimate, not a proper multi-seed
  study. A rigorous version would be 3–5 explicit seeds per configuration with
  mean ± standard deviation.
- **Hyperparameters are only partly tuned.** β, latent_dim, label_dim,
  screening threshold and analogue noise were compared directly; learning rate,
  batch size, λ, embed_dim, warmup and temperature are untuned defaults.
- **The charter's 85% reconstruction target was not met** (we reach 55–56%
  free-running). We also found that target was measuring the wrong thing:
  reconstruction barely moved when we rebuilt the decoder, while generation
  quality improved sharply.
- **Both classifiers come from the same lab** and share a positive training set,
  and model 2 is order-blind by construction, so consensus does not close the
  scrambled-peptide gap.
- No wet-lab validation; these are computational candidates only.
