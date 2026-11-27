# SmartCom 2027 camera-ready: Paper ID 228

Accepted 27 Nov 2026 (both reviews: score 2, accept). Deadline for registration + camera-ready copy (CRC): **3 Dec 2026**.

## What to send

| Item | File |
|---|---|
| CRC folder (rule C.1) | `228-SmartCom 2027/` (PDF + LaTeX source + class, bst, bib, figures, numbers) |
| Zip to email | `228-SmartCom 2027.zip` |
| Same PDF, old name | `BioPathNet++_SmartCom2027.pdf` |

- The PDF is named `228-SmartCom 2027.pdf`. The LaTeX main file is `228-SmartCom_2027.tex`: a space in a LaTeX file name breaks its auxiliary files, so the source file uses an underscore.
- The zip compiles on its own: extracted copy, 10 pages, text identical to the PDF.
- Email to support@smartcomconference.com, subject: `Final Submission SmartCom 2027 - 228, Goa, India`. Attach the zip and include the online-transfer reference number from registration.

## Format checks against the acceptance letter

| Rule | Status |
|---|---|
| A.1 Springer template, no page numbers, headers or footers | `svproc` with `norunningheads`: no text above or below the text block on any page (checked by script). A4, as in Springer's sample paper. |
| A.2 Author block: names, organisation, city, emails only | Names, "Department of CSE, PES University, Bengaluru, India", two corresponding emails. No designations, photos or biographies. |
| A.3 All reviewer comments incorporated | See the table below. |
| A.6 Every listed reference cited | BibTeX lists only cited entries; no undefined references; 33 references, numbered. |
| A.7 No author changes | Same five authors, same order as the submission. |
| B.2 INR 1,800 per page over 10 | **10 pages** including references (last page ~90% full). |
| Floats after their first mention | Fig. 1–2 and Tables 1–4 all print on or after the page of their first citation (checked by script). |

## Reviewer comments and changes

| # | Comment | Change (section in the CRC) |
|---|---|---|
| R1.1 | Extend to an independent KG | Limitation (v), Sect. 6: all results use one KG; testing on Hetionet or DRKG is future work. Not run: there was no time before 3 Dec. |
| R1.2 | Discuss BioPathNet++ vs TxGNN vs KG embeddings | Sect. 6, new paragraph on how each model represents an unseen disease. KG embeddings learn one vector per node, so a held-out disease without drug edges orders drugs only coarsely (AUROC 0.85–0.88, MRR ≤ 0.071). TxGNN borrows embeddings of similar diseases: good within its candidate set, but it ranks drugs without indications high. BioPathNet++ needs no disease vector. |
| R1.3 | Expert clinical assessment | Limitation (iv), Sect. 6: no clinician has yet rated the candidates or the literature labels; a rating sheet is prepared (`outputs/bpp/validation/expert_review_sheet.xlsx`). |
| R1.4 | Clarify the family-level exclusion, Sect. 3 | Sect. 3 "Leakage-free zero-shot protocol" now gives the procedure: (1) for a target, the subtypes in TxGNN's name grouping; (2) every disease joined to it or these subtypes by a PrimeKG disease–disease edge. Family members keep gene and phenotype edges, but no drug edge enters the graph or serves as a label. Matches `bpp/build_primekg.py` (`strict()`) and `bpp/splits.py`. |
| R2.1 | Why autoimmune sources help only when data is scarce | Sect. 5.1, after "Full scale": with 11 training diseases, related diseases are the only route to the drug classes E shares with them (mainly corticosteroids); at full scale many diseases supply those classes. Parameter-free kNN drops too, so the cause lies in the labels, not the model. **Stated as a likely reason, not tested.** |
| R2.2 | More examples of meaningful paths | Sect. 5.4 "Explanations": cholinesterase inhibitors to MG via the gene MUSK and neuromuscular-junction disease; ursodeoxycholic acid to PBC via ABCB4 and biliary tract diseases; amifampridine to MG via Lambert–Eaton syndrome; spurious ciprofloxacin–Crohn via "mouth disease". From `outputs/bpp/validation/explanations_main_s0.json`. |
| R2.3 | Seed stability and the prior channel's effect | Sect. 5.3: test MRR per seed 0.494 / 0.512 / 0.497 (from `test_main_s0-2/results.json`), validation sd 0.003. The prior channel cuts target seed sd (0.017 vs 0.087 paths only). Sect. 5.1 already shows that the prior channel carries the scarce-data transfer. |
| R2.4 | Distinguish known indications, off-label uses and new candidates, Sect. 3 | Sect. 3 "Knowledge graph and labels" adds: a top-ranked drug with neither label is a *candidate*, a hypothesis judged only by external evidence (Sect. 5.4). Indication and off-label definitions were already there. |

## Other CRC edits, made to stay at 10 pages

These change wording only; no result was dropped.
- The Evaluation paragraph moved from Method to the end of Sect. 3, unchanged. It fills the space the pinned architecture figure left on page 3.
- Abstract shortened from 173 to 158 words, with the same claims.
- Table 3: the Random rows of the validation and target blocks were removed. The random values are in Table 2.
- Table 3: shorter caption.
- Minor wording cuts.

## After sending

1. Register and pay at https://smartcomconference.com/registration.php: Paper ID 228, 10 pages, no extra pages. Keep the transaction reference for the email.
2. Wait for the Consent to Publish form. The first corresponding author in EasyChair signs for all authors. Save the signed scan as `CTP SmartCom 2027 – 228.pdf`. Email subject: `CTP - SmartCom 2027 – 228, Goa, India`.
3. Presentation: physical sessions 27 Jan 2027, Vivanta Goa, Panaji; Zoom sessions 28–30 Jan.
4. Springer proofs: 72-hour deadline, no extensions.
