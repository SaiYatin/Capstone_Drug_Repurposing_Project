# Srijan: slides 3 and 13-17

About 1-1.5 minutes per slide. Slide 3 opens the technical part; slides 13-17 are the main results. Charan
presents slides 11-12 just before you (where the numbers come from), so on slide 13 you can say "as Charan
showed".

Code to open if asked: [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md). Numbers everyone should know: [README.md](README.md).

---

## Slide 3: Abstract

**Say:**
"**Problem:** rare autoimmune diseases such as primary biliary cholangitis, systemic sclerosis, Sjögren's,
autoimmune hepatitis, myasthenia gravis and Crohn's disease have few approved drugs. We want to rank existing
drugs for a disease whose treatments the model has **never seen**: the zero-shot setting.

**Approach:** BioPathNet++, a path-based graph neural network on the PrimeKG knowledge graph, plus a channel of
four leakage-free hints, trained on free Kaggle GPUs.

**Rigour:** our first version looked near-perfect, but an audit showed it was leakage. We rebuilt everything:
strict hold-out, ranking all 7,957 drugs, six baselines, three seeds, paired statistical tests, a head-to-head
with TxGNN and five validation checks.

**Scope:** the output is a ranked list of hypotheses for experts, not treatment advice."

**Point at the three numbers on the right:** 76% of unseen test diseases have a known drug in our top 10 (best
baseline 57%, random 0.8%); MRR 0.501 vs 0.392 (p = 0.003, 3 seeds); 7,957 drugs ranked for every disease.

---

## Slide 13: Results: Accuracy on Unseen Diseases (Aim 2)

**What the charts show:** the same 68 test diseases, four methods. Left: share of diseases with a known drug in
the top 10. Right: mean reciprocal rank (MRR).

**Say:**
"These 68 test diseases were never used for training or for choosing when to stop. For **76%** of them a known
drug is in our top 10, against **57%** for the best baseline (disease kNN: copy the drugs of the 20 most similar
diseases), 19% for popularity and 0.8% by chance.

MRR is **0.501 vs 0.392**. The gain of +0.109 has a 95% confidence interval of +0.044 to +0.180 and p = 0.003
over 3 seeds, so it is not luck. The 68 validation diseases agree: 0.394 vs 0.281. The median known drug sits at
rank 2 of 7,957."

**If asked "why are test numbers higher than validation?":** "Different diseases. The test diseases are easier
for every method: kNN also scores higher on them (0.392 vs 0.281). We only compare methods on the same set."

**If asked "what is MRR?":** "For each known drug, 1 divided by its rank (rank 1 = 1.0, rank 2 = 0.5, rank
10 = 0.1), averaged. Charan's slide 12 works one disease out by hand."

---

## Slide 14: Results: Source of Transfer (Aim 1)

**What the figure shows:** MRR on two groups of hidden diseases (left: 12 autoimmune-area diseases, called E;
right: the 6 rare targets) when the model is trained on different data. Grey = disease kNN baseline, blue =
our model. Training sets:
- **A'**: 11 random non-autoimmune diseases, matched to A on number of known drugs (the control);
- **A**: only the RA, SLE and MS families (data-rich autoimmune diseases, 11 diseases);
- **D**: all 1,194 non-autoimmune diseases;
- **C_E**: all 1,185 diseases except E (includes the autoimmune ones).

**Say:**
"Aim 1 asked: should knowledge come from related autoimmune diseases, or does broad pharmacology suffice?

**Scarce data:** trained only on RA, SLE and MS, the model reaches 0.290 on E, against 0.126 with matched
non-autoimmune diseases, a significant difference (p = 0.016). But paths alone barely learn anything here
(0.007 vs 0.010), so the gain comes from a drug-class hint: the same corticosteroids ranked first everywhere.

**Full scale:** with the whole graph, adding the autoimmune diseases **lowers** MRR on E from 0.532 to 0.410
(p = 0.010). On the 6 targets, removing all autoimmune diseases changes nothing (0.487 vs 0.475).

So the answer: related autoimmune diseases help only when data is scarce; at full scale the broad
pharmacological graph is the better source."

**If asked "why does adding autoimmune data hurt?":** "Disease kNN, which has no training at all, drops the same
way (0.318 to 0.271), and both conditions stop on the same validation set, so it is a property of the data, not
a model bug. We have not proven the cause; we report it as a finding."

---

## Slide 15: Results: Component Analysis (Aim 3)

**What the chart shows:** validation MRR when parts of the model are removed or changed. Orange bars are versions
of our model; grey are references.

**Say:**
"Aim 3 asked what each part contributes. Reading the bars:
- **Paths carry the accuracy.** The prior channel alone reaches 0.306, close to the kNN baseline (0.281). The
  full model reaches 0.394, and paths alone 0.405: a statistical tie with the full model.
- **The prior channel adds stability, not accuracy.** The mean is unchanged (p = 0.15), but across seeds the
  spread on the rare targets shrinks from a standard deviation of 0.087 to 0.017.
- **The loss choice is a tie:** NBFNet's original BCE loss gives 0.378 vs our softmax loss 0.394 (p = 0.34).
- **72% of edges are redundant:** dropping tissue-expression and drug-drug edges (4.0 to 1.1 million edges)
  keeps the same MRR and runs 11% faster."

**If asked "so why keep the prior channel?":** "Because it makes results reproducible across seeds on the rare
targets, which matters for rare diseases. We say plainly that it does not raise the average."

---

## Slide 16: Results: Head-to-Head with TxGNN

**What the charts show:** TxGNN (dark) vs our model (orange) on **TxGNN's own split and code**, 13 autoimmune
test diseases, 3 seeds each. Left: ranking all 7,957 drugs. Right: TxGNN's own evaluation, which only ranks the
1,798 drugs that have at least one indication.

**Say:**
"TxGNN is the best-known model for this task (Nature Medicine 2024), so we ran *its own code* on *its own split*.
Our model only trained on edges TxGNN also trains on.

Ranking all drugs, we are significantly better: MRR 0.273 vs 0.048, Hits@100 0.618 vs 0.232, AUROC 0.936 vs
0.753. Under TxGNN's own protocol, no difference is significant: we are higher on Recall@100 and AUPRC, TxGNN on
AUROC.

Why the protocols disagree: only 23% of TxGNN's top-100 drugs have *any* known indication, against 99% of ours.
TxGNN's protocol filters those drugs out before scoring, so it hides that weakness."

**Be honest:** "One split, 13 diseases: a first data point, not a final ranking. We also checked that our
re-implementation of TxGNN's evaluation reproduces TxGNN's own numbers exactly."

---

## Slide 17: Results: Case Studies (Top 5 per Target)

**What the table shows:** the model's top 5 drugs for each rare target (rank averaged over 3 seeds). A star marks
a drug PrimeKG already lists for that disease; [A]/[B] mark a phase 3-4 / phase 2 trial that tests the drug in
the disease.

**Say:**
"Three examples:
- **PBC:** ursodeoxycholic acid, the first-line drug, is ranked first in every seed.
- **Myasthenia gravis:** the four cholinesterase inhibitors, the standard symptomatic treatment, are 1 to 4.
  Amifampridine at 7 has a phase-3 MG trial.
- **Autoimmune hepatitis** looks like a failure in the numbers (MRR near 0), but it is a **label gap**: the model's
  first choice, prednisolone, is standard therapy; PrimeKG simply lists only one other drug for AIH."

**Say the weakness before they ask:** "Corticosteroids appear for almost every disease. That is a popularity bias;
we measure it (41% of top-20 slots) and report it as a limitation."

**If asked "why benzoic acid / propylene glycol / povidone?":** "They are starred: PrimeKG itself lists them for
these diseases, so the model is correctly re-finding the database's labels. It also shows that our accuracy can
only be as good as the labels in the database."
