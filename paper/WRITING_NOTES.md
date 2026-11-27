# Writing the final paper — everything you need, in order

The LaTeX file `SLgroup_20.tex` has the structure, every table and every
figure already in place, each with real numbers from our runs. What is
missing is the prose, marked `\TODO`. That part is yours — the instructions
require it and the Turnitin AI check enforces it.

**Target: 4000+ words excluding figures and tables.** The section targets
below add to roughly 4,800, which gives you margin.

---

## Submission checklist (20% of marks ride on this)

```
SLGroup_20/
├── Paper/
│   ├── SLgroup_20.PDF        ← exact capitalisation
│   └── turnitin_report.pdf
└── Data_Codes/
    ├── src/  data/  notebooks/  outputs/
    └── README.md
```

Then zip `SLGroup_20` and upload to Google Classroom under
Classwork > Evaluation > Final Paper. **Deadline 28 Nov 2026**; 20% of max
marks deducted per day late.

---

## Section-by-section

### Abstract — 200 words, write last
Problem → gap → what we built → how we judged it → headline numbers → one
honest limitation.

Numbers to include: conditioning gap +0.118 to +0.131; 99.8% valid, 87.8%
novel; ~80–90 candidates accepted by three classifiers; 14× enrichment.

### 1. Introduction — 600 words
The spine of the argument:

1. Chemotherapy does not discriminate between tumour and healthy tissue.
2. **Cancer cell membranes carry a net negative charge that healthy
   membranes largely do not.** A short cationic peptide is therefore drawn
   preferentially to the tumour and disrupts the membrane. Everything else
   in the paper follows from this one fact.
3. The search space: 20^L sequences, about 10^26 at L=20.
4. Existing computational work is predictive. A predictor needs a candidate
   list; it cannot invent one.
5. Generative work exists for *antimicrobial* peptides and has not crossed
   to anticancer.
6. Our contribution: a domain transfer. Say that plainly.

### 2. Problem Statement — 400 words
Equations 1 and 2 are already in the file. Make the point that these are
different tasks and one does not follow from the other. Then the research
question, then the coupling problem (generation needs a trustworthy judge,
and the judge must be built from ~1,700 examples).

### 3. Review of Methodology — 1,200 words
**Transfer this from the pre-midsem literature review.** Equations 3–6 and
Tables 1–2 are already set. Update anywhere the implementation diverged —
in particular, we *kept* the activity term and the autoregressive decoder,
which earlier drafts described as dropped.

### 4. Methods — 900 words
Walk through Figure 1. Things people forget to explain:

- **Why log-variance and not variance**: variance must be positive, and a
  log lets the network output any real number.
- **Why the label gets 16 dimensions**: a bare scalar beside 32 latent
  dimensions was ignored — we measured it.
- **Why peptides over 25 residues are dropped, not truncated**: a truncated
  peptide is a different molecule.
- **The near-duplicate finding**: 66 training sequences share ≥90% of their
  6-mers with a validation sequence, despite zero exact overlap. This is our
  own observation and it is why novelty is similarity-based.

### 5. Results and Discussion — 1,400 words across eight subsections
All tables and figures are in place. The three that carry the most marks:

- **5.2 Model experiments** → rubric C6
- **5.7 Validating the evaluator** → rubric C7 (innovation)
- **5.10 Limitations** → stating them yourself is worth marks

### 6. Conclusion — 300 words

---

## The numbers, all in one place

**Dataset.** 689+689 train, 172+172 validation. After the 25-residue cap:
851 training (502 active, 349 inactive), 204 validation (125 active).
Cleaning dropped nothing. 66 near-duplicates across the split.

**Model.** 833,720 parameters. Latent 32, hidden 256, embedding 64, label
embedding 16. 600 epochs, ~5 minutes.

**Training.** Train 96.4–96.7%; validation teacher-forced 57.1–59.9%;
**validation free-running 53.2–56.2%**; activity head 76.0–77.6%; KL
21.8–31.5; active units 25–31 of 32.

**ESM-2 classifier.** ROC-AUC **0.824**. At cutoff 0.5: accuracy 0.789,
precision 0.815, recall 0.848, F1 0.831, MCC +0.551. At cutoff 0.8:
precision 0.854, recall 0.608. Confusion matrix at 0.5 — TP 106, FP 24,
FN 19, TN 55.

**Generation.** 99.8% valid, 99.7% unique, 87.8% novel, 9 exact copies of
600. Shortlist 522–526.

**Scores (AntiCP model 1).** random 0.552 · y=0 0.503–0.522 · y=1
0.634–0.641 · y=1 screened 0.661–0.675 · scrambled real 0.649 · real
actives 0.997.

**Consensus pass rate (≥0.8, all three).** random 1.2% · ours 16.5% ·
scrambled 24.0% · real 68.5%. **86 candidates accepted** (81 in the second
run).

**Latent.** PC1 8.4%, PC2 8.0%; ARI 0.052–0.079; silhouette 0.062–0.065;
label agreement 61.6–64.2%.

**Two runs, same seed.** Differences come from MPS non-determinism. Treat
anything under ~15% as noise.

---

## Five things that make this paper stronger than most

Lead with these; they are what separates it from a tutorial write-up.

1. **We validated the evaluator.** AntiCP model 2 accepts 100% of scrambled
   peptides, and the reason is mathematical: amino-acid composition is
   permutation-invariant, so the model literally receives identical features
   for a peptide and any shuffling of it. Give the argument, not just the
   observation.

2. **We caught a memorisation trap.** Analogue generation at low noise
   scored 0.834 until we checked and found 121 of 400 outputs were exact
   copies of training peptides. Every number since is computed on novel
   peptides only.

3. **We report negative results.** The positional embedding made things
   worse; raising the length cap to 40 worsened every relative gap. Both are
   in the paper.

4. **Reconstruction is a poor proxy for generation quality.** Across four
   runs reconstruction moved 53–56% while the conditioning gap moved +0.105
   to +0.131, and the two did not track each other. This also explains why
   we missed the charter's 85% reconstruction target and why we think that
   target was the wrong quantity.

5. **We are explicit about what was not tuned.** β, latent dimension, label
   dimension, screening threshold and analogue noise were compared directly.
   Learning rate, batch size, λ, embedding dimension, warm-up and
   temperature are untuned defaults.

---

## Three things not to claim

- ❌ "These peptides could treat cancer." They are computational candidates.
- ❌ "We designed a novel architecture." We adapted HydrAMP.
- ❌ "Our peptides are better than existing ones." On the strongest scorer
  we roughly tie scrambled real peptides. Say so before someone asks.

---

## Building the PDF

```bash
cd paper
pdflatex SLgroup_20 && bibtex SLgroup_20 && pdflatex SLgroup_20 && pdflatex SLgroup_20
```

No LaTeX installed? Upload `SLgroup_20.tex`, `references.bib` and the
`figures/` folder to Overleaf — it compiles there unchanged.

Figures are regenerated with `python src/make_figures.py`, which writes both
PDF (for LaTeX) and PNG (for looking at).
