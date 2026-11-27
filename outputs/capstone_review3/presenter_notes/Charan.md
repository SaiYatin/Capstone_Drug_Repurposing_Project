# Charan: slides 11, 12, 18 and 19

These four slides answer the panel's questions from last review: what the numbers are built on, how one number is
computed, why the model suggests a drug, and how new suggestions were checked. Speak slowly and concretely.
About 1.5 minutes per slide.

Code to open if asked: [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md). Numbers everyone should know: [README.md](README.md).

---

## Slide 11: Where the Numbers Come From

**What the slide shows:** four steps (top) and what the numbers do and do not measure (bottom).

**Say:**
"Last time you asked what our numbers are built on. Four steps:
1. **Known facts.** PrimeKG, built at Harvard and published in 2023: 129,375 biomedical entities and 4 million
   links, including **9,388 curated drug-disease indications**, with standard DrugBank drug ids and MONDO
   disease ids. These are the 'correct answers'; we did not label anything ourselves.
2. **Hide the answers.** For each test disease we remove every drug link of that disease *and* of its related
   diseases. The model never sees them.
3. **Rank every drug.** Using only the rest of the graph, the model scores all 7,957 drugs.
4. **Check.** Where did the hidden known drugs land? Rank 1 is best. Every baseline gets exactly the same check.

So **76%** means: for 76% of the 68 hidden diseases, at least one known drug is in the top 10 (by chance:
0.8%). **MRR 0.501** means the hidden known drugs sit near the very top; the median one is at rank 2 of 7,957.

What the numbers do **not** measure: whether a drug works, is safe, its dose or side effects. A drug used in
clinics but missing from PrimeKG even counts as *wrong*. New candidates stay hypotheses until trials and
clinicians confirm them."

**If asked "who decides the correct answers?":** "PrimeKG's curated indication records. In the code, these are the
`indication` rows (`bpp/task.py:25`, positives from `bpp/kg.py:69-76`)."

---

## Slide 12: How One Number Is Computed: Myasthenia Gravis

**What the slide shows:** one real disease worked through by hand, from the model's ranks to its MRR.

**Say:**
"Here is the whole calculation for one disease, myasthenia gravis, with its drug links hidden during training.
PrimeKG lists 7 known drugs for it. The table shows where the model ranked each one among all 7,957 drugs.

**Filtered rank** (point at column 3): known drugs ranked above a drug are not counted as mistakes. Prednisolone
is 7th, but the 4 drugs above it are also known MG drugs, so it counts as 3rd.

Then 1 divided by each rank (column 4), and the average: 4.633 divided by 7 is **0.662**. That is the MRR for
myasthenia gravis.

The headline number is exactly the same calculation for each of the 68 test diseases, averaged: 0.494 for
seed 0, and **0.501** as the mean of 3 seeds. The baseline gets the same steps and scores **0.392**.

And not every disease works: for tenosynovial giant cell tumor, the only known drug ranked 988th, so its MRR is
0.001. Nothing is hand-picked; the bad diseases are averaged in too."

**Where the numbers come from (if asked):** the run file `outputs/bpp/kaggle_session1/runs/main_s0/results.json`,
key `targets` then `per_disease` then `Myasthenia Gravis` then `_ranks` = 10, 3, 5, 1, 1, 1, 1 (the same seven
ranks in the data's order). The code that computes them: `bpp/metrics.py:22-30` (filtered rank) and `44`
(MRR = mean of 1/rank).

**If asked "why filtered?":** "Without it, a disease with many known drugs would be punished: its 5th known drug
can never be at rank 1, because 4 known drugs are already above it. Filtering is the standard rule for
link-prediction benchmarks."

---

## Slide 18: Why the Model Ranks a Drug High

**What the slide shows:** the score is split into two parts, with three real examples (good, new candidate,
weak).

**Say:**
"Last time you asked how we can say a drug will work. **We don't.** Every score has two parts:
- **path evidence:** chains of known facts that link the disease to the drug in the graph;
- **prior:** how often the drug treats similar diseases.

A high score is a reason to look, not proof that the drug works. Three real examples from our model:

1. **Correct:** myasthenia gravis, to the **MUSK** gene, to neuromuscular junction disease, to
   **pyridostigmine**. Path 3.94, prior 4.06. This is the real mechanism link, and pyridostigmine is standard
   MG therapy.
2. **New candidate:** myasthenia gravis, to immune-mediated neuromuscular junction disease, to Lambert-Eaton
   syndrome, to **amifampridine**. Amifampridine is approved for Lambert-Eaton; for MG the trials are mixed: it
   helped in the MuSK-antibody subtype but not in the AChR-antibody subtype.
3. **Weak link:** Crohn's disease, to 'mouth disease', to maxillary sinusitis, to **ciprofloxacin**. That path is
   not a mechanism. And for Crohn's, the steroids rank high mostly because of the prior (about 5.3) rather than
   the path (about 1.5).

That is why every list needs a clinician, and why we show the reason next to every suggestion."

**How the paths are found (if asked):** "For one disease and drug, we compute how much each edge pushed the score
up (gradient times input), then search for the strongest chains (beam search, up to 4 steps). The code is
`bpp/explain.py:67-118`; a test checks that the explanation uses exactly the model's own computation."

**If asked "what are the score units?":** "They are the model's raw scores (logits), before the softmax. Only the
ranking matters; the split shows which part drives it."

---

## Slide 19: Validation of New Candidates

**What the chart shows:** for each rare target, the model's top-20 drugs that PrimeKG does *not* list (new
candidates), compared with the 20 most popular drugs and 20 random drugs: how many have a clinical trial testing
them, and what PubMed says.

**Say:**
"For the new candidates we checked outside sources automatically:
- **ClinicalTrials.gov:** 13% of our new candidates have a trial that actually *tests* the drug in that disease,
  against 8% for popular drugs and 0% for random drugs. 'Tests' means the drug is in the title or only in some
  arms of the trial, so steroids given as background treatment don't count.
- **PubMed:** 15% have published evidence of benefit (popular drugs 10%, random 0%), and 5% evidence of harm or
  no benefit (popular drugs 12%). The literature labels were classified with AI help and every benefit or harm
  label was checked against the abstract; a clinician has not reviewed them.

**Temporal check** (right): six drugs approved *after* PrimeKG was built rank at a median of 1,104 of 7,957,
about the top 14%. Risankizumab for Crohn's ranks 37. That is better than chance but not significant (p = 0.11).

**Honest reading:** the candidates are plausible, clearly better than random drugs, but only modestly ahead of
popular drugs. Clinician review is the next step."

**If asked "why not test them in a lab?":** "That is beyond a capstone; our output is a prioritised list with
reasons for experts to review. We prepared an expert-review sheet for that."

**Code if asked:** `bpp/validate.py` (trials `100-171`, PubMed `173-192`, temporal check `293-313`).
