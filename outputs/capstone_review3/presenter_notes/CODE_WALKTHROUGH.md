# Code walkthrough: "show us that in the code"

Open the repo in VS Code, press **Ctrl+G** and type the line number to jump. All line numbers are for branch
`bpp-v3` as of 23 Nov 2026. The whole package is `bpp/` (about 4,500 lines); the eight files below are the ones a
panel is likely to ask about.

| Panel question | Open |
|---|---|
| "Where do you stop the model from seeing the answer?" | `bpp/kg.py:167-199`, `bpp/train.py:101-112`, `bpp/build_primekg.py:166-187` |
| "Show the model." | `bpp/model.py:70-134` |
| "How does it fit in GPU memory?" | `bpp/model.py:33-67` |
| "What activation functions / loss?" | `bpp/model.py:84`, `99-103`, `137-142` |
| "What are the four priors?" | `bpp/task.py:155-164` |
| "How is MRR computed?" | `bpp/metrics.py:22-63` |
| "How do you decide something is significant?" | `bpp/analyze.py:120-133`, `bpp/metrics.py:66-83` |
| "How do you explain a prediction?" | `bpp/explain.py:36-118` |
| "What do your tests check?" | `tests/test_bpp.py` |

---

## 1. Data: from PrimeKG to a compact graph (`bpp/build_primekg.py`)

Runs once, about 35 s: `python -m bpp.build_primekg --kg datasets/raw/primekg/kg.csv.gz --txgnn-dir datasets/raw/txgnn_splits --out datasets/bpp_primekg`

| Lines | What happens |
|---|---|
| `41-78` `read_kg` | Reads the 8.1-million-row `kg.csv` in chunks. Drug-disease rows (indication, contraindication, off-label use) go into a separate **therapeutic** table (lines 57-62); everything else is a **context** edge. |
| `63-75` | PrimeKG lists every edge in both directions. Each relation gets one fixed direction, so duplicates collapse (`np.unique` at line 151; drug-disease pairs at 154). |
| `112-128` `target_family` | A target disease plus every node TxGNN's name-based grouping puts in the same group (catches numbered subtypes). |
| `166-187` strict families | Adds each disease's **disease-disease neighbours**. The comment at 166-169 records why: without it, all 16 Crohn's indications stayed reachable through "Crohn's colitis". |
| `200-202` | Builds the two split files (`splits.json`, `splits_noauto.json`) through `make_split`. |

**Say:** "This file turns the raw CSV into a compact graph and decides which diseases form one family. The family
rule is the key leakage protection."

---

## 2. Splits: who is held out (`bpp/splits.py`)

| Lines | What happens |
|---|---|
| `19-31` | MONDO ids of the 6 rare targets and the 3 data-rich autoimmune diseases (RA, SLE, MS). |
| `42-72` `make_split` | Picks 5% of labelled diseases as validation (seeded, line 53). Validation diseases are held out **with their neighbours** (lines 55-60), the same strict rule as the targets, so choosing the stopping epoch cannot reward copying a sibling. |
| `61` | `held_out_diseases`: every disease whose drug links must never enter the graph. |

The selection-free **test split** (68 diseases, seed 1) is built in `bpp/extra_splits.py:92-96`.

---

## 3. The graph the model sees: leakage rules in code (`bpp/kg.py`)

Read the docstring first: `bpp/kg.py:12-17` lists the three leakage rules, enforced in this file, not left to the
training script.

| Lines | What happens |
|---|---|
| `116-127` `MessageGraph` | Holds one sparse matrix per relation. 27 context relations + 3 therapeutic, each in two directions = 60 relation types. |
| `145-148` | **Rule 1:** only the drug links of *training* diseases are ever loaded (`allowed_ther_diseases`). Test and validation diseases' drug links are never in memory. |
| `160-163` | **Rule 3:** every relation also gets an inverse, so messages flow both ways. (The old pipeline only followed incoming edges, so 5 of 6 targets were unreachable.) |
| `167-199` `build` | Called once per batch. **Rule 2:** `drop_diseases` removes the drug links of the batch's own diseases (lines 176-179), so training looks exactly like testing. |
| `180-183` | `extra`: used only by the few-shot experiment to reveal k known drugs of a test disease. |

**Say:** "Even if the training code had a bug, the test answers cannot leak, because they are never loaded into
the graph object."

---

## 4. The model (`bpp/model.py`)

| Lines | What happens |
|---|---|
| `33-67` `RelSpMM` | **Memory trick.** One message-passing step over all 60 relation matrices. The forward pass (40-50) saves only the input, not the 4 million per-edge messages; the backward pass (52-67) **recomputes** them. Memory therefore grows with nodes (V x B x d), not edges. This is why the full graph fits on a 16 GB T4 (5.8 GB peak). |
| `70-85` `NBFLayer` | One layer: **DistMult** message (multiply by a learned relation vector, line 79-80), **mean** over neighbours (81), the query added back at the source disease (82, the "boundary condition"), **PNA-style log-degree scaling** (83), then Linear, LayerNorm, **ReLU** (84) and a **shortcut** `+ h` (85). |
| `88-103` `BioPathNetPP.__init__` | 6 layers of dimension 32; readout MLP 224 to 64 to 1 with ReLU and dropout 0.1 (99-100); prior MLP 4 to 16 to 1 with ReLU (103). |
| `118-120` | Degree terms: `1/deg` for the mean, `log(deg+1)/mean` for the amplification. |
| `123` | **Indicator start:** every node starts at zero except the query disease, which starts at the query vector. The model needs no embedding of the disease itself, which is why it works on diseases it never saw. |
| `125-130` | Run the 6 layers, keep each drug's state from every layer, concatenate them with the query (6 x 32 + 32 = 224 numbers) and score with the MLP. **All 7,957 drugs in one pass.** |
| `131-133` | **Prior channel:** score from the 4 prior features, **added** to the path score. That sum is the final score (slide 18's "path + prior"). |
| `137-142` `listwise_loss` | Softmax over all drugs; loss = average negative log-probability of the disease's known drugs. |
| `145-154` `bce_loss` | The ablation: binary cross-entropy with self-adversarial negative weights (NBFNet's original loss). |

Parameter count: `count_parameters` (157) prints **68,226** at the start of every run (`bpp/train.py:82`).

---

## 5. Labels, priors and baselines (`bpp/task.py`)

| Lines | What happens |
|---|---|
| `38-42` | Disease-disease neighbours, used for the exclusion rule. |
| `45-57` | Each disease as a TF-IDF vector over its proteins and phenotypes (for kNN similarity). |
| `100-101` `exclusion` | **Leakage rule for priors and baselines:** when scoring disease d, ignore d and its neighbours as sources of labels. |
| `130-135` `popularity` | How many training diseases each drug treats (excluding d's family). |
| `144-150` `knn` | Drugs of the 20 most similar training diseases, weighted by similarity. **This is the best baseline (disease kNN).** |
| `152-153` `shared_targets` | Number of the drug's protein targets that are also genes of the disease. |
| `155-164` `prior_features` | **The 4 prior features:** log-popularity, normalised kNN score, log shared targets, log autoimmune frequency. |
| `166-177` `baselines` | The 6 simple baselines, all scored on exactly the same split. |
| `103-107` `eval_labels` | Positives: indications; for the 6 rare targets, indications + off-label uses. |

---

## 6. Training (`bpp/train.py`)

Command: `python -m bpp.train --data datasets/bpp_primekg --split splits.json --out runs/main_s0 --prior`

| Lines | What happens |
|---|---|
| `44-57` | Defaults: dim 32, 6 layers, batch 8, 20 epochs, Adam lr 5e-3, patience 6 (the Kaggle runner set 5 for some runs). |
| `70` | Only training diseases' drug links may be in the graph. |
| `101-105` `drop_set` | For each batch disease: itself + its neighbours. |
| `107-112` `forward` | **During training, the batch's own drug links are removed** (`drop_diseases=...` at 110). At evaluation nothing needs removing, because held-out diseases were never loaded. |
| `115-141` `train_epoch` | Shuffle diseases, batch of 8, mark known drugs, forward, loss, **gradient clipping 1.0** (134), Adam step. |
| `185-206` `run` | After each epoch: validation MRR. Better: save `best.pt`. Not better for `patience` epochs: stop (203-204). Always saves `last.pt`, so a Kaggle run can resume (177-183). |
| `207-219` | Reloads the **best** checkpoint and evaluates every set (validation, targets, test) into `results.json`. |

---

## 7. Metrics (`bpp/metrics.py`)

| Lines | What happens |
|---|---|
| `22-30` `filtered_ranks` | Rank of each known drug among all drugs, **not counting the other known drugs** (filtered). Ties count half. |
| `40-63` `disease_metrics` | Per disease: MRR = mean of 1/rank (44), Hits@k (47-48), AUROC, AUPRC, AUROC vs hard negatives (drugs used for other autoimmune diseases, 49-50) and vs degree-matched drugs (51-61). |
| `66-83` `aggregate` | Average over diseases, plus a **bootstrap 95% CI** that resamples diseases 1,000 times (77-78). |

**Worked example (slide 12):** myasthenia gravis, seed 0, filtered ranks 1, 1, 1, 1, 3, 5, 10 (from
`outputs/bpp/kaggle_session1/runs/main_s0/results.json`, key `targets`/`per_disease`/`_ranks`).
MRR = (1 + 1 + 1 + 1 + 1/3 + 1/5 + 1/10) / 7 = 4.633 / 7 = **0.662**.

---

## 8. Statistics (`bpp/analyze.py`)

| Lines | What happens |
|---|---|
| `120-133` `compare` | Model vs baseline on the same diseases: mean difference, **bootstrap 95% CI** of the difference (5,000 resamples, 128-130), **Wilcoxon signed-rank p-value** (124), and wins/ties/losses. |
| rule | We call a result significant only if the CI excludes 0 **and** Wilcoxon p < 0.05. |
| whole file | Reads every `results.json` and writes `outputs/paper/v3/generated/numbers.tex`. **Every number in the papers and slides comes from here, none typed by hand.** |

---

## 9. Explanations (`bpp/explain.py`), used on slides 9 and 18

| Lines | What happens |
|---|---|
| `36-64` `forward_with_states` | An exact copy of the model's forward pass for one disease that keeps each layer's messages (a test checks it gives the same scores as the model). |
| `67-92` `edge_importance` | **Gradient x input** for every edge in every layer: how much that edge pushed this drug's score up. Keeps the top 3,000 per layer. |
| `95-118` `best_paths` | **Beam search** over the important edges for the strongest chains from the disease to the drug (up to 4 hops), e.g. myasthenia gravis to MUSK to neuromuscular junction disease to pyridostigmine. |

---

## 9b. Live demo (`bpp/demo.py`)

`python -m bpp.demo --disease "Myasthenia Gravis" --explain Pyridostigmine` (run from the project folder; the
checkpoint `demo/main_s0/best.pt` is extracted from `kaggle/bpp-runs-session1.zip` and kept out of git).
It builds the same `Runner` as training (`bpp/train.py`), loads the checkpoint, scores all drugs for one held-out
disease, prints the top 10, and calls `explain_query` from `bpp/explain.py` for one drug.

## 10. Tests (`tests/test_bpp.py`, 9 tests, run with `python -m pytest -q tests/test_bpp.py`)

| Line | Test | Checks |
|---|---|---|
| 37 | `test_relspmm_matches_dense_and_gradcheck` | the memory trick gives the same result and gradients as plain dense maths |
| 55 | `test_batch_diseases_lose_their_drug_edges` | leakage rule 2 |
| 69 | `test_inverse_edges_reach_diseases_without_out_edges` | rule 3 (the bug of the old pipeline) |
| 79 | `test_model_forward_and_learns_toy_task` | the model can learn at all |
| 105 | `test_extra_splits_never_train_on_evaluation_families` | transfer and test splits never train on evaluation families |
| 138 | `test_explain_replica_matches_model_and_paths_exist` | explanations use exactly the model's computation |
| 163 | `test_validation_helpers` | trial and PubMed matching rules |
| 218, 243 | `test_txgnn_conversion_and_protocol`, `test_txgnn_full_coverage` | the TxGNN head-to-head split has no test pair in training |

---

## What happens in each box of the architecture diagram (slide 5)

| Box | File | In one sentence |
|---|---|---|
| **PrimeKG (raw)** | `datasets/raw/primekg/kg.csv` | Harvard's knowledge graph: 8.1 million rows, 129,375 nodes (drugs, diseases, proteins, phenotypes, pathways...). |
| **KG builder** | `bpp/build_primekg.py` | Removes duplicate rows, fixes one direction per relation, separates drug-disease pairs, saves compact arrays. |
| **CompactKG store** | `datasets/bpp_primekg/*.npz` | The cleaned graph on disk: node list, 4 million context edges, 42,631 drug-disease pairs (9 MB, loads in seconds). |
| **TxGNN split** | `bpp/build_txgnn.py` | Converts TxGNN's own train/test split into our format, so both models can be compared on TxGNN's split (slide 16). |
| **Split generator** | `bpp/splits.py`, `bpp/extra_splits.py` | Decides which diseases are held out (targets, validation, test) **together with their families**, and builds the transfer conditions A, A', C_E, D. |
| **Task & priors** | `bpp/task.py` | Defines the question (rank all drugs for a disease), the correct answers (known drugs), the exclusion rule, and the 4 leakage-free prior features. |
| **Baselines** | `bpp/run_baselines.py` | Scores the 6 simple methods (random, drug degree, popularity, autoimmune frequency, shared targets, disease kNN) on the same split. |
| **Message graph** | `bpp/kg.py` | One sparse matrix per relation (60 incl. inverses); held-out drug links are never loaded; each batch also removes its own diseases' links. |
| **BioPathNet++** | `bpp/model.py` | Path channel (6 NBF layers starting from the disease) + prior channel; scores all 7,957 drugs; RelSpMM keeps memory low. |
| **Trainer** | `bpp/train.py` | Listwise loss, Adam, gradient clipping, early stopping on validation MRR, checkpoints so Kaggle runs can resume across sessions. |
| **Metrics** | `bpp/metrics.py` | Filtered rank of every known drug; MRR, Hits@k, AUROC, AUPRC; bootstrap CIs. |
| **Analysis** | `bpp/analyze.py` | Combines all runs and seeds, runs paired tests, writes every number, table and figure used in the papers. |
| **Validation** | `bpp/validate.py`, `bpp/explain.py` | Checks new candidates against ClinicalTrials.gov, PubMed and later approvals; extracts explanation paths. |
| **Outputs** | `outputs/` | Papers, the report, candidate lists for expert review. |
