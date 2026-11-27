# Review 3 presenter notes

Deck: `outputs/capstone_review3/BioPathNet++_Review3.pptx` (26 slides).

| Presenter | Slides | Guide |
|---|---|---|
| Yatin | 5-8, 9, 10, 20 | [Yatin.md](Yatin.md) |
| Srijan | 3, 13-17 | [Srijan.md](Srijan.md) |
| Charan | 11, 12, 18, 19 | [Charan.md](Charan.md) |
| Praveen | 21-24 | [Praveen.md](Praveen.md) |
| **Not assigned yet** | **1, 2, 4, 25, 26** | see below |

Slide 4 ("Suggestions from Last Review") answers the panel's questions from last time. Whoever takes it should
read the slide-4 notes at the end of this file. It is the bridge to slides 11, 12, 18 and 20.

Code walkthrough for "show us in the code" questions: [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md).

---

## Slide order and who hands over to whom

| # | Slide | Presenter |
|---|---|---|
| 1 | Title | ? |
| 2 | Outline | ? |
| 3 | Abstract | Srijan |
| 4 | Suggestions from last review | ? |
| 5 | Architecture | Yatin |
| 6 | Leakage-free protocol | Yatin |
| 7 | Model | Yatin |
| 8 | Algorithm and modules | Yatin |
| 9 | Demonstration | Yatin |
| 10 | Test plan | Yatin |
| 11 | Where the numbers come from | Charan |
| 12 | How one number is computed (myasthenia gravis) | Charan |
| 13 | Results: accuracy on unseen diseases | Srijan |
| 14 | Results: source of transfer (Aim 1) | Srijan |
| 15 | Results: component analysis (Aim 3) | Srijan |
| 16 | Results: head-to-head with TxGNN | Srijan |
| 17 | Results: case studies | Srijan |
| 18 | Why the model ranks a drug high | Charan |
| 19 | Validation of new candidates | Charan |
| 20 | Can we trust these numbers? | Yatin |
| 21 | Applicability to other domains | Praveen |
| 22 | Timeline | Praveen |
| 23 | Conclusion and future work | Praveen |
| 24 | Papers and target venues | Praveen |
| 25 | References | ? |
| 26 | Thank you | ? |

The order changes hands often: Srijan (3), Yatin (5-10), Charan (11-12), Srijan (13-17), Charan (18-19),
Yatin (20), Praveen (21-24). Practise the handovers once ("Charan will now show where these numbers come from").

---

## Numbers everyone should know

| What | Value |
|---|---|
| Drugs ranked for every disease | 7,957 |
| Knowledge graph | PrimeKG: 129,375 nodes, 4,007,433 context edges, 9,388 indications |
| Test diseases (never used for training or choosing the epoch) | 68 |
| Known drug in the top 10 (Any@10) | model 76%, best baseline (disease kNN) 57%, popularity 19%, random 0.8% |
| Mean reciprocal rank (MRR), test | 0.501 vs kNN 0.392; difference +0.109, 95% CI +0.044 to +0.180, p = 0.003 |
| Median rank of a known drug | 2 of 7,957 (43% ranked first) |
| Model size | 68,226 parameters, 6 layers, dimension 32 |
| Old pipeline audit | 277 of 277 test pairs were graph edges; a no-learning degree rule scored AUROC 0.972 (model 0.941) |
| Seeds | 3 for every result; significant only if the CI excludes 0 AND Wilcoxon p < 0.05 |

---

## Activation functions (likely question)

**Answer:** ReLU everywhere inside the network, no activation on the output, and a softmax over all drugs in
the loss.

| Where | What | Code |
|---|---|---|
| Each of the 6 NBF layers | Linear (96 to 32), then **LayerNorm**, then **ReLU**, then a shortcut (`+ h`) | `bpp/model.py:84-85` |
| Path readout MLP (224 to 64 to 1) | **ReLU** in the hidden layer, dropout 0.1, no activation on the output | `bpp/model.py:99-100` |
| Prior channel MLP (4 to 16 to 1) | **ReLU** in the hidden layer, no activation on the output | `bpp/model.py:103` |
| Messages | DistMult: element-wise multiply by a relation vector (no activation), then mean over neighbours and log-degree scaling | `bpp/model.py:79-83` |
| Final score | raw score (a logit): path score + prior score | `bpp/model.py:130-133` |
| Training loss | **softmax** over all 7,957 drugs (`log_softmax`), averaged over the disease's known drugs | `bpp/model.py:137-142` |
| BCE ablation only | **sigmoid** inside `binary_cross_entropy_with_logits` | `bpp/model.py:145-154` |

Why ReLU + LayerNorm + shortcut: this is the NBFNet design. LayerNorm keeps the 6 stacked layers numerically
stable, and the shortcut (adding the previous state) keeps information and gradients flowing through 6 layers.
Why no output activation: the scores only need to be ranked, and the softmax in the loss turns them into
probabilities during training.

---

## Slide 4: Suggestions from last review (for whoever presents it)

**Say:** "Last review you asked four things: can we trust the numbers, what are they built on, the reasoning
behind each number, and how we can say a drug will work. Here is each question, our short answer, and the slide
where we show it."

Walk the four rows, then: "The most important answer is the last row: **we do not claim any drug works.** The
model ranks candidates, every rank has a traceable reason, and the numbers measure whether it re-finds treatments
medicine already knows."

Pointers: slide 11 (what the numbers are built on), slide 12 (one number worked out by hand), slide 18 (why a
drug ranks high), slide 20 (can we trust them).
