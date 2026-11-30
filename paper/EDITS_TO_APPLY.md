# Exact edits to apply in Overleaf

Seven changes. Each is a find-and-replace — search for the FIND text in your
`.tex` and swap in the REPLACE text. About ten minutes.

Every number below was recomputed from the current model and matches
`outputs/consensus_rates.csv` and `outputs/ranked_candidates.csv`.

---

## 1. Figure 14 — replace the figure entirely

The old figure labelled its groups "Real (Train)" and "Real (Validation)" with
98.8–100% novelty. **Real training peptides are 0% novel by definition** —
novelty is measured against them — so that figure contradicts Table 9 and is
logically impossible.

Upload `figures/generation_quality.pdf` from the new zip, then replace the old
figure block with:

```latex
\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{generation_quality.pdf}
\caption{Validity, uniqueness and similarity-based novelty for each group in
the 600-output generation experiment. Real training peptides sit at zero
novelty by construction, since novelty is measured as dissimilarity to that
same set; the annotation marks this.}
\label{fig:generation-quality}
\end{figure*}
```

---

## 2. The consensus percentages

**FIND** (in Section 5.7):

> The figure also records consensus acceptance of 1.2% for the random
> reference, 16.5% for generated candidates, 24.0% for the scrambled reference
> and 68.5% for real positives. These historical percentages are not recomputed
> from the latest comparative-score CSV: the plotting script contains the
> consensus values as constants. They are retained here as documented earlier
> results and should be traced to the original paired predictions before being
> presented as independently reproducible findings.

**REPLACE** with:

> Consensus acceptance was recomputed from the current model using
> `src/consensus_analysis.py`, which scores every control set with all three
> classifiers and writes the rates to `consensus_rates.csv`. Acceptance at the
> 0.8 threshold is 1.0\% for the composition-matched random reference, 15.4\%
> for novel generated candidates, 24.0\% for the scrambled reference and 68.5\%
> for real training positives. The generated figure is produced from that file
> rather than from constants, so the plotted values and the reported values
> cannot diverge.

---

## 3. "fourteen-fold"

**FIND:**

> The reported relative acceptance of generated versus random samples is
> approximately fourteen-fold, based on those earlier percentages.

**REPLACE:**

> Relative acceptance of novel generated samples against the random reference
> is 15.4-fold.

---

## 4. Figure 16 caption

**FIND:**

> Requiring consensus reduces the pass rate on composition-matched random
> peptides to 1.2\% while retaining 16.5\% of generated candidates in the
> documented run. Raw paired predictions must be verified.

**REPLACE:**

> Requiring consensus reduces the pass rate on composition-matched random
> peptides to 1.0\% while retaining 15.4\% of novel generated candidates.
> Values are computed from `consensus_rates.csv` for the current model.

Also re-upload `figures/consensus.pdf` — it has been regenerated from live data
and the bars have changed.

---

## 5. State the headline result — it is currently missing

The paper never says how many candidates passed all three classifiers. That is
the deliverable and the charter criterion.

**In the ABSTRACT**, find:

> Separate consensus experiments recorded in the project manuscript suggest
> enrichment over a composition-matched random baseline, but also reveal
> acceptance of scrambled sequences.

**REPLACE:**

> Requiring agreement from all three evaluators accepted 81 of 526 novel
> candidates, a 15.4-fold enrichment over a composition-matched random
> baseline, although the same criterion also accepted 24.0\% of
> order-scrambled reference peptides.

**In the CONCLUSION**, after the sentence ending "...on the held-out
benchmark.", insert:

> Requiring all three evaluators to agree accepted 81 of the 526 novel
> candidates.

---

## 6. Add a note about which denominator the headline uses

Worth one sentence in Section 5.7, because the two numbers differ and someone
will ask:

> Acceptance is reported on the novelty-filtered subset. Scoring all 600
> generated outputs instead gives 24.2\%, but that figure includes exact copies
> of training peptides, which the evaluators recognise; the novelty-filtered
> value of 15.4\% is therefore the appropriate one.

---

## 7. Remove the two stale hedges

**FIND:** `its public availability has not been verified`
**REPLACE:** `the repository is public`

**FIND:** `The historical consensus data in particular require verification
against paired raw predictions.`
**REPLACE:** `The consensus analysis has since been recomputed from the current
model and is reproducible from the supplied script.`

---

## Optional but worth doing

- **Table 5** lists free-running reconstruction as 55.0–56.2\% while Section
  5.1 reports 54.22\%. Add a footnote: *"Values from earlier runs; the final
  model is reported in Section 5.1."*
- **Table 6** (the $\beta$ sweep) predates the autoregressive decoder. Say so in
  the caption.
- **Figure 11** labels bars "Config 1–5" with no key. Name the configurations.

---

## After editing

Re-upload these two figures from the refreshed zip:

- `generation_quality.pdf` — new
- `consensus.pdf` — regenerated

Then recompile. Nothing else in the paper changes.
