# Praveen: slides 21-24

You close the talk: where the method can be reused, where the project stands, what we conclude, and where it is
being published. About 1-1.5 minutes per slide. Yatin's slide 20 ("Can we trust these numbers?") comes just
before you.

Code to open if asked: [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md). Numbers everyone should know: [README.md](README.md).

---

## Slide 21: Applicability to Other Domains

**What the table shows:** five other problems the same code can solve, what changes, and where the data comes from.

**Say:**
"The method is general: it ranks the missing link for any node in a knowledge graph, so it carries over with
small changes:
- **Other rare-disease areas:** same problem (few known drugs); only the set of hidden diseases changes.
- **Drug side effects:** predict unseen drug-side-effect links; we change the question (the query relation).
- **Drug-target discovery:** start from a drug instead of a disease.
- **Clinical decision support:** rank options *with* reasons, using the path explanations in a user interface.
- **Auditing other models:** our strict hold-out protocol and baselines can check any knowledge-graph model for
  leakage.

**Benefits:** it works for nodes it never saw in training, it explains itself with paths, and it runs on free
GPUs. **Feasibility:** only the question and the split change; the code does not depend on a specific relation.
**Limits:** it needs a curated knowledge graph, and incomplete labels make measured accuracy look lower than it
is."

**If asked "have you tried any of these?":** "No; these are applications of the same code, not results we claim.
The only extra setting we actually tested is few-shot (revealing 1 to 3 known drugs), which is in the journal
paper."

---

## Slide 22: Timeline: Update on Tasks

**What the slide shows:** a Gantt chart of the project phases (left) and current status (right).

**Say (walk the bars top to bottom, briefly):**
"We started from the earlier pipeline and its draft paper, audited it and found the leakage, rebuilt everything on
PrimeKG, then ran the experiments in Kaggle sessions: the main model, ablations and the no-autoimmune protocol;
the transfer curve and the selection-free test split; the head-to-head with TxGNN; validation and path
explanations; and finally the papers, report and slides.

Status: all planned experiments are complete (7 Kaggle sessions), the project report is complete (57 pages), the
SmartCom 2027 paper (Springer) is submitted and under review, and the IEEE conference paper and journal
manuscript are complete. What is still pending: clinician review of the candidates."

**Tip:** this is the slide to hold up the printed report if the panel wants to see it.

---

## Slide 23: Conclusion and Future Work

**Say:**
"Three answers, one per aim:
- **Aim 2, accuracy:** on diseases the model never saw, it beats every baseline: 76% vs 57% have a known drug in
  the top 10, and MRR 0.501 vs 0.392 (significant).
- **Aim 1, transfer:** data from related autoimmune diseases helps only when training data is scarce; at full
  scale it even lowers accuracy, and the broad pharmacological graph is the better source.
- **Aim 3, components:** path reasoning carries the accuracy; the prior channel adds stability across seeds; 72%
  of the edges can be dropped without losing accuracy.

**Future work:** clinician review of the top candidates (the review sheet is ready); running BioPathNet's official
code on our split (the knowledge-graph embedding baselines are already done); comparing with TxGNN on more disease
areas; and reducing the corticosteroid bias."

**Closing line:** "Rigorous evaluation turned an impressive but invalid result into a modest, trustworthy one."

---

## Slide 24: Papers and Target Venues

**Say:**
"Three papers come out of the project, all with every number generated from the run logs:
- **SmartCom 2027** (Springer, Lecture Notes in Networks and Systems, a Scopus-indexed series): submitted on
  13 November 2026, submission 228, under review.
- An **IEEE conference version** (6 pages) and a **journal manuscript** (11 pages), both complete; the journal
  is also formatted for IEEE Access.
- The college Turnitin check showed 0% similarity, and AI use is disclosed in every paper.

**Venues:** for conferences, IEEE CONECCT, IEEE INDICON, ICCCNT and InCoB 2027; for the journal, Computers in
Biology and Medicine, Journal of Biomedical Informatics, BMC Bioinformatics, IEEE Access and Scientific Reports.
The same paper goes to only one venue at a time."

**If asked "why not submit everywhere?":** "Submitting the same paper to two venues at once is not allowed; the
journal version will be submitted after the SmartCom decision, declaring the conference paper."

**If asked "what did AI tools do?":** "They helped with code, data analysis, and drafting and editing the text. We
designed the study, ran every experiment and checked every number against the run logs, and the papers say so in
the acknowledgements."
