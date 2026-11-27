# Yatin: slides 5-10 and 20

About 1-1.5 minutes per slide, roughly 10 minutes in total. Talk to the diagram, not the text on it.
Code to open if asked: [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md).

---

## Slide 5: Implementation Details: System Architecture

**What the diagram shows:** four layers, top to bottom. Data flows down; each box is one file in `bpp/`.

| Box | What happens there |
|---|---|
| PrimeKG (raw) | Harvard's knowledge graph: 8.1 million rows, 129,375 nodes (drugs, diseases, proteins, phenotypes, pathways). |
| KG builder (`build_primekg.py`) | Removes duplicate rows, fixes one direction per relation, keeps drug-disease pairs in a separate table, saves compact arrays. |
| CompactKG store | The cleaned graph on disk (9 MB): nodes, 4 million context edges, 42,631 drug-disease pairs. |
| TxGNN split (`build_txgnn.py`) | Converts TxGNN's own split into our format so both models can be compared on it (slide 16). |
| Split generator (`splits.py`) | Decides which diseases are hidden (targets, validation, test) **together with their families**. |
| Task & priors (`task.py`) | Defines the question (rank all drugs for a disease), the answers (known drugs) and the 4 leakage-free prior features. |
| Baselines | 6 simple methods (random ... disease kNN), scored on exactly the same split. |
| Message graph (`kg.py`) | One sparse matrix per relation; drug links of hidden diseases are never loaded. |
| BioPathNet++ (`model.py`) | The model: path channel + prior channel. |
| Trainer (`train.py`) | Training on Kaggle's 2 x T4 GPUs, early stopping, resumable across sessions. |
| Metrics, Analysis, Validation, Outputs | Rank every drug, run the statistics, check new candidates against trials and PubMed, produce papers and lists. |

**Say:**
"This is the system in four layers. The **data layer** turns PrimeKG into a compact graph. The **protocol
layer** decides what the model is not allowed to see, and that matters most, as the next slide shows. The
**learning layer** is the model and training. The **evaluation layer** ranks all drugs, runs the statistics and
generates every number in our papers directly from the run logs. No result is typed by hand."

**Point at:** the orange boxes (our protocol), then the technology list on the right.

**If asked:**
- *Why Kaggle?* "Training needs about 6 GB of GPU memory; our laptops have 4 GB. Kaggle gives two free T4s."
- *How big is the code?* "About 4,500 lines in the `bpp` package, with 9 automated tests."

---

## Slide 6: Implementation Details: Leakage-Free Protocol

**Say:**
"This is our most important design decision. Our first version gave near-perfect scores, so we audited it. **All
277 test pairs were already edges of the graph**: the model could see the answers. A rule with no learning at
all, just counting how many links a drug and a disease have, scored AUROC **0.972**, higher than our model's
0.941. So we withdrew those results and rebuilt everything.

Now a test disease is hidden **together with its whole family** of related diseases. Without that, all 16 of
Crohn's disease's drugs were still reachable through the node 'Crohn's colitis'."

**Point at:** left diagram (hide only the disease: the answer leaks through a sibling) vs right diagram (hide the
family: no path to the answer). Then the 277/277, 0.972 and 5/6 boxes.

**Key line:** "The evaluation, not the model, is what makes our numbers trustworthy."

**If asked "show it in code":** `bpp/build_primekg.py:166-187` (families), `bpp/kg.py:145-148` (hidden drug
links never loaded).

---

## Slide 7: Implementation Details: Model

**Say:**
"The model has three parts.
1. **Path channel.** It starts at the disease we ask about and passes messages through the graph for 6 steps.
   Each step multiplies by a learned vector for the relation type (DistMult), averages over neighbours, and goes
   through a small linear layer with LayerNorm and ReLU. At the end it scores **all 7,957 drugs in one pass**.
   It never needs an embedding of the disease itself, so it works on diseases it has never seen.
2. **Memory trick (RelSpMM).** The graph has 4 million edges. We keep one sparse matrix per relation and
   *recompute* the messages in the backward pass instead of storing them, so memory grows with nodes, not
   edges. The full graph then fits on a free T4 GPU, 5.8 GB peak.
3. **Prior (transfer) channel.** Four simple, leakage-free hints: popularity, similar diseases' drugs (kNN),
   shared protein targets and autoimmune frequency. A small network turns them into a second score that is
   added to the path score. The whole model has only **68,226 parameters**."

**If asked "what is new?":** "The path model is BioPathNet's design, and our papers say so. Our contributions are
the strict leakage-free protocol, the controlled transfer study, the memory-efficient implementation and an
honest head-to-head with TxGNN."

**If asked "activation functions?":** "ReLU after LayerNorm in each of the 6 layers, ReLU in the two small
output networks, no activation on the final score, and a softmax over all drugs in the loss."
(Details: README.md.)

---

## Slide 8: Implementation Details: Algorithm and Modules

**Say:**
"The code is one Python package; each module has one job (point down the table).

The training loop is the key point. Each batch takes 8 training diseases and **removes their own drug links, and
their relatives', before the model sees the graph** (point at `G_b <- graph without drug edges of
families(U)`). So every training step looks exactly like the real test: rank drugs for a disease whose answers
are hidden. Then 6 layers, score all drugs, softmax loss over all drugs, gradient clipping, Adam. After each
epoch we check validation MRR, keep the best checkpoint, and stop when it stops improving."

**Small correction if someone reads closely:** the pseudocode says "stop after 6 epochs without gain"; most runs
used patience 5 or 6. Say "5 to 6 epochs".

**Code:** `bpp/train.py:107-112` (batch drop), `115-141` (loop), `185-206` (early stopping).

---

## Slide 9: Project Demonstration

**Say:**
"Here is the model on **myasthenia gravis**, whose drug links it never saw in training. Its top five are
ambenonium, neostigmine, pyridostigmine, distigmine and prednisolone, all drugs already used for myasthenia
gravis. Number 7, amifampridine, is not listed for MG in the data, but it has a phase-3 MG trial.

And we can show why: myasthenia gravis, to the **MUSK** gene, to neuromuscular junction disease, to
pyridostigmine. That is a real biological link, not a black box."

**Live demo (your laptop, about 10 s per run):**

1. Open a terminal **in the project folder** `C:\D_Games\capstone\implementations` (VS Code: Terminal, then
   New Terminal; it opens in the project folder). Increase the font size so the panel can read it.
2. Run:
   ```
   python -m bpp.demo --disease "Myasthenia Gravis" --explain Pyridostigmine
   ```
   It loads the trained model (`demo/main_s0/best.pt`, kept only on your laptop), ranks all 7,957 drugs for
   myasthenia gravis, prints the top 10 marked "known drug" or "candidate", and prints the path for
   pyridostigmine: MG, then MUSK, then neuromuscular junction disease, then pyridostigmine, with the score split
   "path 3.94 + prior 4.06".
3. Second run if there is time (the new candidate):
   ```
   python -m bpp.demo --disease "Myasthenia Gravis" --explain Amifampridine
   ```
   Path: MG, then immune-mediated neuromuscular junction disease, then Lambert-Eaton syndrome, then amifampridine.
4. Other held-out diseases work too: `--disease "Primary Biliary Cholangitis" --explain "Ursodeoxycholic acid"`.
   The script refuses diseases that were used in training, so every demo is a genuine zero-shot prediction.

**Run it once the evening before** to make sure the GPU and Python environment work. **Backup** if the laptop
fails: `demo/backup_output_myasthenia_gravis.txt` has the same output saved.

**One difference to expect:** the demo uses one model (seed 0), so its order differs slightly from the slide's
table, which averages 3 seeds. In the demo, amifampridine is 5th and prednisolone 7th; on the slide it is the other
way round. If asked: "the slide averages three trained models; this is one of them."

"The laptop reproduces the Kaggle top-10 lists: 17 of 18 identical, and the one difference is an exact tie."

**If asked "does amifampridine work for MG?":** "Evidence is mixed: a phase-2b trial in the MuSK-antibody subtype
was positive, but a 2026 trial in the AChR-antibody subtype was negative. That is why we call these hypotheses
for doctors to review."

---

## Slide 10: Test Plan and Strategy

**Say:**
"A research model fails silently: leakage just gives you great numbers. So our tests target leakage and
statistics, not only code (walk the table):
- **9 unit tests**, including a gradient check of the custom sparse layer and a test that batch diseases lose
  their drug links;
- **leakage checks**: hidden diseases' drug links are never loaded into the graph, unit tests check our splits,
  and the TxGNN split builder stops with an error if any test pair is a training edge (`bpp/build_txgnn.py:160-167`);
- **reproducibility**: every Kaggle result was checked against the repository code before we used it;
- **statistics**: 3 seeds, bootstrap confidence intervals and Wilcoxon tests;
- a **selection-free test set** of 68 diseases, never used to choose anything;
- a **local rehearsal** of the whole TxGNN pipeline on a small PrimeKG before spending GPU hours;
- **external validation** against trials, PubMed and later approvals.

The honest drawback: rare diseases have few known drugs, so statistical power on them is low."

**Code if asked:** `tests/test_bpp.py` (9 tests, run `python -m pytest -q tests/test_bpp.py`).

---

## Slide 20: Can We Trust These Numbers?

This answers the panel's main question from last review. Slow down here.

**Open with:** "You've now seen the results; here is why we trust them, and where you should not."

**Left card:**
1. **Answers hidden:** each test disease and its relatives lose all drug links; their links are never loaded
   into the graph, and tests check that no test pair reaches training.
2. **No tuning on test:** the 68 test diseases were never used for training or choosing the epoch.
3. **Fair comparison:** 6 simple baselines and 3 knowledge-graph embedding models on the same split; random
   scores 0.001.
4. **Repeated and tested:** 3 seeds; significant only if the 95% CI excludes 0 *and* Wilcoxon p < 0.05.
5. **Reproducible:** every number is generated from run logs; the laptop reproduces the GPU results.
6. **Self-audited:** our own earlier AUPRC of 0.935-0.999 came from leakage; we withdrew it.

**Right card (be careful):**
- a drug used in clinics but missing from PrimeKG counts as wrong (autoimmune hepatitis: prednisolone);
- the 6 rare targets have 1 to 24 known drugs each, so they are case studies, not statistics;
- corticosteroids fill 41% and antibacterials 21% of top-20 slots;
- the numbers show the model **re-finds known treatments; they do not prove a new drug works**.

**Close with the orange line:** "The model is graded on answers it never saw, the grading is repeated and can be
re-run, and it shows re-finding of known treatments, not proof of new ones."
