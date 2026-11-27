# CLAUDE.md — BioPathNet++ (handoff, 15 Oct 2026)

Read this whole file before doing anything. It records what was done, what was verified,
what was wrong in earlier work, and exactly where to continue.

---

## 1. Project in one paragraph

**BioPathNet++**: path-based graph neural network (NBFNet / BioPathNet-style) for **zero-shot
drug repurposing in rare autoimmune diseases**. Final-year capstone + paper project of
**TVNS Yatin** (lead dev), PES University Bengaluru, mentor **Dr. Priyanka H.**
Goal: a 4–5 page conference paper (Indian IEEE venue) and a 10–11 page journal article
(Scopus/SCI). Six rare/sparse targets: Primary Biliary Cholangitis (PBC), Systemic Sclerosis
(SSc), Sjögren syndrome, Autoimmune Hepatitis (AIH), Myasthenia Gravis (MG), Crohn disease.
Data-rich autoimmune diseases: RA, SLE, MS.

**Working rule (user's research-engineer skill):** scientific integrity over impressive
numbers. Never fabricate results/citations. Verify every claim against code and logs.
Keep implemented vs planned clearly separate. Run tests before claiming anything works.

---

## 2. Current state at a glance

| Item | Status |
| --- | --- |
| Audit of old v1/v2 work | DONE — old results invalid (Section 3) |
| New code `bpp/` (v3) on PrimeKG | DONE, tested (4/4 pytest incl. gradcheck) |
| Leakage-free splits + baselines | DONE |
| Kaggle session 1 + 2 | DONE — main ×3 seeds, paths-only ×3, prior-only ×1, no-autoimmune ×1 finished |
| Kaggle session 3 | **DONE** 17 Oct → `outputs/bpp/kaggle_session3/`. All 13 planned runs finished |
| Kaggle session 4 | **DONE** 18 Oct → `outputs/bpp/kaggle_session4/`. Transfer curve complete (7 runs) + test_main_s0. test_main_s1/s2 stopped cleanly at epochs 12/8 (time budget) |
| Kaggle session 5 | **DONE 22 Oct** (old account, results (7).zip) → `outputs/bpp/kaggle_session5/` (8 new runs only). Papers updated, no `[pending]`/RECHECK left in either paper |
| TxGNN head-to-head | **DONE 21 Oct** (Kaggle, results (5).zip) → `outputs/bpp/txgnn_h2h/`; papers updated (journal §"Head-to-head with TxGNN" + abstract sentence, conf discussion); no TxGNN RECHECK left |
| TxGNN head-to-head run 2 (fair coverage, 3 seeds each) | **DONE 21 Oct** (Kaggle, results (6).zip) → `outputs/bpp/txgnn_h2h_full/`, verified; results in "RUN 2 RESULTS" below. Papers + analyze.py UPDATED 21 Oct (run 1 = coverage ablation); Claude Docs not |
| Paper rewrite (conference + journal) | **FINAL DRAFTS 19 Oct**: title/authors set, 3 aims, metrics table, validation section (V1–V8). Not compiled — upload `outputs/paper/v3_latest.zip` to Overleaf |
| Mentor revisions (conf paper) | **DONE 5 Nov** — see "Mentor revisions" below; page count unmeasured |
| Analysis/figures | `python -m bpp.analyze` → summary.json + `outputs/paper/v3/generated/` (all paper numbers/tables as macros); `python -m bpp.figures` → `outputs/paper/v3/figures/` |
| SmartCom 2027 (Paper 228) | **ACCEPTED 27 Nov** (2 reviews, both accept). CRC built 27 Nov: `outputs/paper/smartcom2027/228-SmartCom 2027.zip` (+ folder; tex = `228-SmartCom_2027.tex`, no space). All 8 reviewer points answered via `REVIEW` list in make_smartcom.py (SmartCom only; conf/journal untouched); `CRC_CUTS` + Evaluation paragraph moved to Sect. 3 keep it at 10 pp (A4, `norunningheads` = no page numbers/heads). Map: `outputs/paper/smartcom2027/CRC_reviewer_responses.md`. User must register/pay + email zip with transaction ref by **3 Dec 2026** |
| Reviewer/panel explainer | Claude Doc "BioPathNet++ — Results Explained & Reviewer Q&A": https://claude.ai/code/artifact/5c6b4b6b-abb7-4065-b185-22ecfb0ab894 |
| Old paper `outputs/paper/main.tex`, `main_2page.tex` | CONTAIN FALSE CLAIMS — superseded by v3, do not use |

**Session 3 results (17 Oct, verified; Kaggle code identical to repo, earlier runs byte-identical):**
- E2 with 3 seeds: targets MRR without autoimmune training 0.487±0.031 vs 0.475±0.017 with
  (paired with−without −0.013, CI −0.070..+0.055, Wilcoxon p = 0.81) → hypothesis NOT supported, confirmed.
- Area (21 dis., noauto 3 seeds): MRR 0.449±0.042 vs kNN 0.311; diff +0.138, CI +0.010..+0.280,
  Wilcoxon p = 0.147 → "suggestive" (was +0.174/p 0.085 with 1 seed — weakened; papers say so).
- noauto_paths_s0 area 0.393 vs noauto main 0.449: prior channel MAY help on area (+0.056,
  p = 0.073; seed-0 matched +0.092, p = 0.094) → not significant, stated as needing more seeds.
- BCE ablation: valid MRR 0.347 vs 0.394 → listwise better (+0.047, CI +0.004..+0.093, p = 0.005
  vs 3-seed mean; same-seed +0.048, CI −0.001..+0.100, p = 0.023 → "consistent, borderline").
- BRG ablation (drop anatomy_protein_* + drug_drug): 4,007,433 → 1,133,029 edges (−72%),
  valid MRR 0.397 (tie, p = 0.91), 7.49 vs 8.46 s/step (−11%), 5.52 vs 5.76 GB.
- noauto_main_s1 hit the 20-epoch cap (best epoch 19), so it was still improving slightly.
If more runs are ever added: copy to `outputs/bpp/kaggle_sessionN/runs/`, run
`python -m bpp.analyze && python -m bpp.figures`, and re-read sentences that interpret numbers.

**Validation + paper finalisation (19 Oct; user's pasted plan V1–V8; outputs/bpp/validation/):**
- Decisions applied: title "BioPathNet++ for Autoimmune Diseases: Path-Based Transfer Learning for Rare Disease
  Drug Repurposing" (journal adds "---A Leakage-Controlled Study"); authors TVNS Yatin, Srijan Jha, A Charan KR,
  Praveen Kumar Yadav; Dr. Priyanka H. = guide (author-block note / \thanks + acknowledgment), NOT co-author.
  Claim wording: "outperforms every baseline evaluated on the same leakage-free split"; tool for expert review.
- New code: `bpp/score.py` (full 7,957-drug scores; laptop GPU reproduces Kaggle top-10 for 17/18 lists, 1 exact tie
  swap), `bpp/validate.py` (V1–V5, V7, V8, E check; API responses cached in validation/cache/), `bpp/explain.py`
  (grad×input edge attribution + beam search; replica asserted equal to model), tests now 7/7.
- Corrections to the pasted plan: random any-hit@10 = 0.8% (not 1.5%); "MRR 0.49 ≈ first true drug at rank 2" is
  wrong → papers use median known-drug rank (test 3, 40% at rank 1).
- Metrics table (test, 1 seed): Any@10 75% vs kNN 57% vs pop 19% vs random 0.8%; AUPRC 0.554 vs prevalence ~0.001.
- V2 trials (ClinicalTrials.gov API v2, drug must be a NAMED intervention): unlabelled model top-20 (n=86) grade A–C
  19% vs popularity 15% vs random 1%; 13 grade A. Caveats in papers: PBC/AIH grades partly from overlap-syndrome
  trials; ustekinumab–Crohn is a PrimeKG label gap (FDA 2016-09-26, J&J release).
- V3 PubMed: any co-mention 63% (pop 72%, random 18%); titles classified (AI-assisted, 394 titles,
  literature_labels.csv, MUST be verified by authors): supports 24% (pop 16%, random 0%); against 4% (pop 12%).
  Model "against" = corticosteroids in SSc (renal crisis) + 1 AIH case; popularity "against" = antibiotics.
- V4 temporal (dates verified via manufacturer/FDA pages, temporal_sources.json): post-2022 approvals in PrimeKG:
  risankizumab 37, upadacitinib 550, ravulizumab 845, guselkumab 1,363, rozanolixizumab 2,278, elafibranor 5,825
  → median 1,104 (top 14%), 5/6 better than random median, sign test p = 0.11 (NOT significant); kNN better on 3/6.
  Absent from PrimeKG: seladelpar, efgartigimod, zilucoplan, nipocalimab, mirikizumab. Label gaps: tocilizumab-SSc
  rank 58, nintedanib 848, obeticholic acid 2,272.
- V5: ≥1 drug target among disease genes 17% (pop 16%, random 3%); immune-pathway enrichment null for all sets.
- V6 paths (main_s0): MG cholinesterase inhibitors via MUSK → NMJ disease; amifampridine via Lambert–Eaton;
  UDCA via biliary diseases; spurious ciprofloxacin–Crohn via "mouth disease → sinusitis".
- V7: corticosteroids 41%, antibacterials 21% of 120 top-20 slots (name heuristic; DRKG ATC covers only 50% and
  lists steroids under D07/S01/R01, not H02). Popularity-adjusted list (exploratory): amifampridine, guanidine (MG),
  lifitegrast (Sjögren), tildrakizumab (Crohn).
- E check (C_E model, 12 area diseases): 9/12 have a labelled drug in top-10; 21/74 unlabelled have trials.
- V8 `expert_review_sheet.xlsx` ready (empty rating column).
- NOT done / could not verify: no LaTeX compiler (tectonic/MiKTeX need a download → not installed; Overleaf zip
  `outputs/paper/v3_latest.zip` instead) → page counts unmeasured (conf ≈5 pp, journal may exceed 11 pp by word
  count); test split still 1 seed (session 5 optional); literature labels not human-verified.

**Session 5 RESULTS (22 Oct, verified):** test_main_s1/s2 resumed from epochs 12/8 (log "resumed from epoch") and ran
to the 20-epoch cap; Kaggle code = repo (only analyze.py differs, unused); restored session-4 results byte-identical.
- Test split, 3 seeds: MRR 0.501 vs kNN 0.392, +0.109, CI +0.044..+0.180, Wilcoxon p 0.003 (1 seed was +0.102, p 0.016);
  Any@10 76%, H@10 0.637, AUPRC 0.556, median known-drug rank 2 (43% at rank 1).
- Paths-only transfer (tr_A_paths ×3 vs tr_Actl{0,1,2}_paths): E MRR 0.007 vs 0.010, −0.003, CI −0.005..−0.001,
  p 0.034, A better on 3/12 → formally "significant" but negligible and both near the floor (random 0.001). Reading
  (in papers): paths alone learn almost nothing from 11 diseases; the scarce-data advantage (0.290 vs 0.126) comes
  from the transfer channel's drug-class prior. Conf sentence shortened (5-page limit; page count unmeasured).
- 22 Oct: college Turnitin reports on the conference PDF: similarity 0% (only a disease-name list matched, <1%), AI
  "*%" (<20%, not surfaced). That PDF still printed six "[pending]" — fixed by this session.

**Mentor revisions to the conference paper (5 Nov 2026; not committed):**
- Evidence CORRECTED: `bpp/validate.py` now matches drug names whole-word (old substring match let "prednisolone"
  hit methylprednisolone trials) and adds `grade_tested` (trial title names the drug, or drug in some-but-not-all
  arms; background/premedication/HSCT conditioning excluded). New: names-drug A–C 17% / pop 14% / random 0% (was
  19/15/1), 11 grade A (was 13); tests-drug A–C 13% / 8% / 0%, 9 grade A. Cited NCTs live-checked.
- Literature labels: abstracts of every supports/against label read; 17 relabels in `literature_labels.csv` (`note`
  column; animal-only, drug in all arms, inconclusive → mixed; negative trials → against). Supports 15% / pop 10% /
  random 0% (was 24/16/0); against 5% / 12% / 0%. Amifampridine–MG now mixed: phase-2b MuSK positive (Bonanno 2018)
  but 2026 Neurology RCT in AChR+ MG negative (Remijn-Nelissen, doi:10.1212/WNL.0000000000214715) — both cited.
- `bpp/analyze.py`: macros ValTrialTested*, ValTrialTestedAB*, ValGradeATested, ValLitSupCount, ValLitAgainstCount;
  tab_validation has names/tests rows. `bpp/figures.py::architecture` → `fig_architecture.pdf` (layer-level, sizes
  from model.py; 68,226 params verified from logs).
- Conf paper: abstract 237→149 words, "What is new relative to BioPathNet" (no new architecture claimed),
  related-work table, label types (targets: 26 indications + 24 off-label; valid/test = indications only; "approved"
  only for FDA approvals), metrics-definition table, reproducibility paragraph, 0.405 (paths-only, validation) vs
  0.501 (full model, test) explained, Preprocessing paragraph (both papers). Journal: trial + literature paragraphs
  updated. References verified (BioPathNet author list fixed). Priyanka H is now 5th CO-AUTHOR in both papers (user
  request 5 Nov; "under the guidance" line + guide acknowledgment removed) — supersedes the 19 Oct "guide, not author".
- LaTeX now compiles locally: tectonic 0.17.0 in the session scratchpad (not in repo; re-download from GitHub release
  if needed). Conf = EXACTLY 5 pages incl. references after condensing the body (transfer figure is now single-column);
  journal = 14 pages (over the 10-11 target; pre-existing). PDFs: outputs/paper/v3/bpp_v3_{conf,journal}.pdf.
  Capstone report + slides (outputs/capstone_review3) UPDATED 5 Nov to the corrected evidence (incl. top-10 trial
  grades, now "tests the drug" grades); report still 56 pages, deck 22 slides.

**Journal revision for the mentor (6 Nov 2026; IN PROGRESS):** mentor's 13 points: novelty vs BioPathNet, title,
recent (2025/26) refs, abstract <200 words without Aim labels, keywords (+PrimeKG), more baselines + 3 seeds for every
ablation, verify literature, "ref 10" (Brière: was cited; a bib `note` leaked into the reference list -> removed),
dataset+repo info, FEW-SHOT, float numbering/placement, architecture figure at start of Method, drop Discussion.
- Commits 21a9a3a (evidence + conf revisions) and 78329be (capstone report/slides) made 6 Nov (not pushed).
- `bpp/fewshot.py` (NEW): test diseases with >=4 indications (34/68); 3 draws; reveal k=0..3 drugs as graph edges of the
  query only (`MessageGraph.build(extra=...)`, NO retraining), same held-back positives for every k. Baselines: disease
  kNN, co-indication (item-based CF over training indication profiles, query family excluded), target Jaccard,
  kNN+co-ind; fusion bpp+co-ind by RRF (c=60). Seed 0: bpp 0.307->0.506 (k=0->3); co-ind 0.539, kNN+co-ind 0.574 at k=3
  -> CF beats the untrained-for-few-shot model at k>=2. Checkpoints from `Downloads/results (7).zip` (test_main_s0-2
  best.pt, results.json identical to repo) extracted to the session scratchpad. Output: outputs/bpp/fewshot/.
- `bpp/kge.py` (NEW): TransE/DistMult/RotatE on the test split's message graph (context + train-disease drug edges),
  dim 128, 256 shared negatives, self-adversarial, lr 1e-3, batch 1024, epoch by valid MRR; outputs/bpp/kge/
  kge_{model}_test_s{N}.json. A 1-epoch dim-256 smoke test gave valid MRR 0.023 (8 min/epoch while GPU shared).
- `bpp/analyze.py`: loads kge + fewshot -> macros Kge*, Fs*, table generated/tab_fewshot.tex, KGE rows in tab_metrics
  (test block); macro TrCESeeds.
- `kaggle/run_kaggle.py`: session-6 queue = seeds 1,2 of prioronly, bce_main, brg_main, noauto_paths, tr_CE (settings
  verified identical to each seed-0 run; ~39 GPU-h = 2 sessions). Existing Kaggle dataset version is sufficient.
  After download: copy runs to outputs/bpp/kaggle_session6/runs/, `python -m bpp.analyze`, then replace "seed(s)".
- references.bib: + wei2025kgreview, kumar2025scoping (PES Univ.), oguztuzun2025kgia, yang2024fewshot,
  bianchi2026negatives, papadimas2026neuromuscular, perdomo2026rdexplainer, cormack2009rrf, sarwar2001itemcf (all
  verified on OpenAlex 6 Nov). TxGNN abstract claim = "49.2% better indication prediction vs 8 methods" (old text's
  "0.5-59.3% relative AUPRC" was unverifiable -> removed). DREAMwalk "up to 16.8%" verified.
- Journal rewritten (backup of the old one in the scratchpad): new title (zero- and few-shot, transfer study),
  Table I novelty, Dataset and Code section, protocol incl. few-shot, Method opens with fig_architecture, Discussion
  merged into Conclusion, \usepackage{flafter}; pipeline/AUROC figures and audit/transfer tables removed for length.
  Few-shot DONE (3 seeds, 34 diseases): bpp 0.313/0.362/0.419/0.533 (k=0..3, gain significant every k); RRF fusion
  0.313/0.384/0.476/0.607 (fusion := model at k=0); best baseline kNN+co-ind 0.574 at k=3; fusion vs it +0.033, NOT
  significant; co-ind ties the model from k>=1 (n.s.). Text written. Journal compiles to 11 pp (refs on p.11), floats
  numbered in order; conf 5 pp. "prior channel" naming everywhere (figure label too). Macro values starting with '-'
  are emitted as '$-$'. KGE grid DONE 7 Nov 04:54 (9 runs, 20 epochs, valid MRR peaked ep 12-20, max 0.058): test MRR TransE 0.037, DistMult 0.047, RotatE 0.071 (3 seeds each) vs kNN 0.392, model 0.501 (diff +0.43..+0.46, p<0.001 each); AUROC 0.85-0.88 (model 0.959, kNN 0.907). Journal claims checked ("far below both", "AUROC high", abstract "incl. KG embeddings"); conf baseline sentence now names the 3 KGEs; conf captions shortened (conf 5 pp, 1.8 pt invisible overfull on p.3); journal 11 pp; v3_latest.zip rebuilt 7 Nov. Conf still hard-codes "C$_E$, one seed" -> use \TrCESeeds after session 6. Kaggle session 6 PART 1 DONE 7 Nov (Downloads/results (8).zip; code = repo except kg.py `extra=None` arg + analysis scripts; args match seed 0): prioronly_s1/s2, bce_main_s1/s2 finished -> outputs/bpp/kaggle_session6/runs/; brg_main_s1/s2 stopped at epoch 12 (budget). `kaggle/bpp-runs-session6.zip` (runs/ incl. last.pt) built for PART 2 upload (dataset bpp-runs-session6). Remaining: brg finish, noauto_paths_s1/s2, tr_CE_s1/s2 -> likely a PART 3 for tr_CE. FINDING CHANGED: BCE with 3 seeds 0.378+-0.028 vs full 0.394, +0.016, CI -0.005..+0.039, p 0.344 -> NOT significant (1 seed was +0.047, p 0.005; s0 early-stopped at ep 9, s1/s2 ran to the 20-ep cap). Both papers rewritten accordingly; capstone report/slides (outputs/capstone_review3/src: fill_ppt.py:508, report_content.py:324) STILL say listwise beats BCE -> fix after session 6. Prior only 3 seeds: valid 0.306+-0.003 (was 0.303). Kaggle session 6 PART 2 DONE (Downloads/results (9).zip; restored part-1 results byte-identical; brg resumed from ep 11): brg_main_s1/s2 + noauto_paths_s1/s2 finished -> kaggle_session6/runs/. BRG 3 seeds valid 0.404+-0.006 vs 0.394, p 0.299 (tie, unchanged). noauto prior on area 3 seeds: +0.033, CI -0.016..+0.084, p 0.227 -> NOT significant (1 seed was +0.056, p 0.073); clause added to the journal ablation paragraph. tr_CE_s1/s2 stopped at epochs 12/11 -> PART 3: `kaggle/bpp-runs-session6b.zip` (upload as a NEW VERSION of dataset bpp-runs-session6 or as a new dataset with the old one REMOVED -- restore copies the first last.pt it finds, so an old unfinished brg dir must not be attached). After part 3: tr_CE 3 seeds -> conf "C$_E$, one seed" text, capstone report/slides BCE claim, commit. Kaggle session 6 PART 3 DONE 8 Nov (Downloads/results (10).zip): tr_CE_s1/s2 resumed from ep 11/10, early-stopped (best 13/10), args = seed 0 -> kaggle_session6/runs/. The old part-1 input was still attached, so brg_main_s1/s2 were re-run from their epoch-12 checkpoints (duplicates DISCARDED; s1 identical valid MRR, s2 0.4055 vs 0.4047 = GPU nondeterminism); part-2 brg results kept. ALL ABLATIONS NOW 3 SEEDS. HEADLINE CHANGED: C_E (3 seeds) 0.410 vs D 0.532 on E, -0.122, CI -0.200..-0.052, Wilcoxon p 0.010, lower on 9/12 -> adding autoimmune diseases at full scale significantly LOWERS MRR on E (1 seed was 0.452, p 0.23 'no gain'). Same validation set in both; kNN drops too (0.318 -> 0.271). On targets C_E 0.539 vs D 0.487 (n=6, not tested). Papers (abstracts, Aim-1 paragraphs, conclusions), capstone report (57 pp) and slides (22) rewritten; BCE/prior/BRG numbers updated in report + slides (BCE bar now orange = tie). Journal abstract 193 words; conf 5 pp, journal 11 pp; v3_latest.zip rebuilt. Report/slides are built in the session scratchpad (tpl/, pylib/, ppt/structured.pptx; templates also in Downloads/capstone/) from the repo src/ files. REVIEW PASS 8 Nov (user: alignment, mentor list, mistakes, plagiarism/AI): floats were shrunk to 3.4-5 pt by 
esizebox -> tables now natural \scriptsize with short headers (analyze.py generators), wide ones table* (targets, TxGNN), journal Fig.2 figure*, transfer curve uses new compact fig_transfer_curve_col (conf + journal), journal Table 'transfer curve' removed (duplicated Fig.3). Fixed: conf said 'patience 6' for all runs (true: 5 for targets-protocol/noauto/ablations, 6 test+C_E, 10/60 ep transfer A/A'); report same fix; conf conclusion overclaimed 'later-approved drugs above chance' (sign test p 0.109); journal footnote URL broke 'ht tps' (removed, repo in Sec. III + availability); availability paragraph stretched. Conf 5 pp, journal 12 pp (last page ~1/4; user allows +-1). All 13 mentor points re-verified (check_mentor.py in scratchpad). Plagiarism proxy: 0% 8-gram overlap with 26 cited abstracts (OpenAlex) in both papers; journal vs conf 17% (mostly shared tables/figures, ~10% prose) -> disclose conf paper at journal submission. AI-detector % NOT measurable here; last Turnitin (22 Oct, conf) AI <20%. 12 NOV: (a) mentor on the IEEE conf paper: Table I now [!h] inside Related Work; Related Work expanded (4 run-in paragraphs, all cites already verified in the bib; 33 refs cited); architecture figure* defined at the start of Related Work so it lands top of p.2 before Method; conf now 6 pp (user allows +-1). (b) SmartCom 2027 (Springer LNNS, Goa; regular-track deadline 18 Nov 2026; easychair conf=smartcom2027): user-approved download of the official template (svproc.cls + spbasic.bst, copied into outputs/paper/v3). outputs/paper/v3/make_smartcom.py GENERATES bpp_v3_smartcom.tex from bpp_v3_conf.tex (edit the conf, rerun). Rules applied: abstract <=250 w, no cites/math/first person (186 w); 6 keywords; author-year natbib (spbasic, alphabetical, per SmartCom page); landscape pages for architecture figure + 12-col results table; compact transfer figure; title-case headings; run-in Acknowledgments; corresponding-author email = user's gmail (change if they prefer PES mail). 13 pages (Springer full paper 10-20; SmartCom needs >=10 pp OR >=3,500 words: ~3,300 words of text). Outputs: outputs/paper/smartcom2027/BioPathNet++_SmartCom2027.pdf + _source.zip (tex, bbl, cls, bst, bib, tables, figures; compiles standalone). Caution given: no simultaneous submission of the same paper to another conference. Kaggle session 6 steps given to the user. 12 NOV (later): LOCAL PDFs HAD NO BOLD/ITALIC (tectonic = XeTeX has no Type-1 Times; IEEEtran's ptm silently fell back to LM regular) -> common.tex loads fontspec + TeX Gyre Termes under \ifXeTeX only (Overleaf/pdfLaTeX unaffected); \mathbb{1} (broken glyph) -> \mathbf{1}. Conf: architecture now a cuted `strip` placed EXACTLY before \section{Method} (cuted.sty bug in \check@floats swaps #1/##1 -> corrected definition in the conf preamble), Table I [H] (float pkg) right after the first Related Work paragraph (mentioned there); conf 6 pp (refs spill ~1/5 page), journal 11 pp. SmartCom: user did not want rotated pages -> upright: new bpp/figures.py::architecture_tall (portrait layout of the same diagram at 12.2 cm, labels >= 6.2 pt), results table inlined by make_smartcom.py with set-label rows + 2-line headers (fits at \scriptsize, tabcolsep 2pt); still 13 pp; source zip re-verified standalone. 12 NOV (latest): SmartCom cut to EXACTLY 10 pp (user: every page over 10 costs; 10 also meets the >=10 pp minimum since text < 3,500 words) -- last page is full, so any added text spills to p.11. How (all in make_smartcom.py, conf untouched): references as svproc does them (\bibsection = \section*, \bibfont \small; natbib had used \chapter* = new page, normal size); Table 1 [H] after the first Related Work paragraph; architecture [H] right before \section{Method} + \predisplaypenalty=0 (Method opens with a display, which otherwise pushed the heading to the next page); flafter (Table 2 must not float above the Method heading); compact architecture_tall (3.8 in, 3 NBF step boxes); Fig. 2 + Table 4 side by side in one `table` float (new fig_transfer_curve_half drawn at printed width); CONDENSE list = SmartCom-only wording cuts (no result/table/figure dropped). Check true page fill with scratchpad fill.py (raggedbottom copy): flushbottom hides gaps. 13 NOV (mentor: floats "not referenced properly", references unnumbered): every float WAS cited, but Table 3/Fig 2/Table 4 printed above their first citation -> conf floats now defined right after the citing paragraph + flafter (+ Table IV [tb]); SmartCom pairs Table 2 + Fig 2 after Aim 1, Table 4 alone (two-block layout) after its paragraph; all floats print after (within a page of) first mention in both. SmartCom refs now NUMBERED (natbib numbers,sort&compress + spmpsci.bst, alphabetical, "1." labels; Springer LaTeX instructions: numbered "preferred", list "ideally alphabetical"); Table 1 cells cite again. Springer bst put thousands commas in article numbers (100,036): references.bib pages split with {} every 4 digits (prints unchanged). hyperref[hidelinks] in conf + SmartCom; \hyphenation for Table/Figure/drug names (common.tex + SmartCom head); equations (1)-(2) cited; American spelling (labeled, neighbors, stabilizes) in conf + SmartCom (journal untouched); language fixes from a full read (abstract "rises from" -> "higher than baseline", "Without this rule", Discussion sentence). SmartCom 10 pp (last page ~98%), conf 6 pp, journal 11 pp; source zip standalone-verified. 13 NOV (later): AUTHOR NAMES now in full, given names first, surname last (Springer indexes "surname, given"): "Venkata Naga Sai Yatin Tatikonda" (surname Tatikonda; was "TVNS Yatin", which Springer would index as Yatin), "Charan Kumar Reddy Arikeri" (surname Arikeri, user-confirmed; was "A Charan KR"), Priyanka H unchanged (user does not know her expansion). SmartCom running head "V. N. S. Y. Tatikonda et al."; journal running head "Tatikonda et al."; conf + journal author lines updated too. Pages unchanged (10/6/11). EasyChair: first name = given names, last name = surname. 13 NOV (latest): AI disclosure now names the tool and says drafting+editing of text (all 3 papers; was "language editing", which understated); user asked about AI humanizers (declined: disguises AI use, damages verified text) -- disclosure is the answer. SmartCom: Table 2 + Fig 2 minipages top-aligned ([t] + \vspace{0pt}; [b] left a gap above Table 2), Table 4 [t] (as bottom float it pushed "6 Discussion" off p.7), small extra condense cuts (temporal drug names -> "three for Crohn, two for MG, one for PBC"; ustekinumab = "PrimeKG label gap"). Still 10 pp, all floats after first mention. 17 NOV IEEE ACCESS version of the journal: outputs/paper/v3/make_access.py <template dir> GENERATES outputs/paper/ieee_access/ (bpp_v3_access.tex from bpp_v3_journal.tex + UNMODIFIED official template files, user-approved download ACCESS_latex_template_20260513-1-1.zip from ieeeaccess.ieee.org, copy in scratchpad access_dl/) + outputs/paper/BioPathNet++_IEEEAccess_source.zip. ieeeaccess.cls needs pdfLaTeX (spot colour \pdfobj, \pdfmapfile); local test builds use scratchpad access_xetex_patch.py (CMYK instead of spot colour + pdf:mapfile specials, build copy only) -> bpp_v3_access_preview.pdf, 12 pp; submit a PDF compiled with pdfLaTeX (Overleaf). Abstract rewritten without abbreviations (220 w; Access: 150-250, no abbreviations), 10 keywords alphabetical, no drop cap, Table I last column 3.7 cm (Access column 85.3 mm), single corresponding author (user, yatin.tvns@gmail.com), biographies = DRAFTS from known facts only (B.Tech. CSE / CSE-AIML; Priyanka H Associate Professor) -> each author must complete. Template header/\maketitle overfull warnings also occur in IEEE's own sample. IEEE Access facts (17 Nov): APC US$2,160 + taxes; ORCID of submitting author required; bios for ALL authors; LaTeX + PDF both required; no simultaneous submission; AI text disclosed in acknowledgements. Template fonts (TimesLTStd, Formata .pfb) are IEEE's: think twice before pushing them to the public repo. 13 Nov DECK (outputs/capstone_review3/BioPathNet++_Review3.pptx/.pdf, 26 slides): panel remarks ("can we trust the numbers, what are they built upon, how do you say this drug works, reasoning") answered by 4 new slides (11 Where the numbers come from; 12 MG worked example: filtered ranks 1,1,1,1,3,5,10 -> MRR 0.662 from main_s0 results.json; 18 Why the model ranks a drug high: path vs prior logits from explanations_main_s0.json; 20 Can we trust these numbers) + slide 4 remark->response->slide table. Template now has 26 frames: scratchpad ppt/structured.pptx (old 22-frame copy structured_22slides.pptx); fill_ppt.py fills S[22..25] and reorders at the end; assets = scratchpad assets/ (repo assets lacks fig_pipeline etc.). Slide 1 unchanged; Priyanka only as guide. Slide 10 "[Fill in each member's testing role]" still a placeholder (user to supply). 13 Nov (after submitting): corresponding authors in the SmartCom PDF = Tatikonda + Priyanka H (asterisks), emails yatin.tvns@gmail.com (user's EasyChair email; replaces the earlier gmail) and drpriyankahsachin@gmail.com; still 10 pp; EasyChair file must be re-uploaded (Update file) before 18 Nov. Fee non-refundable in any case -> pay only after acceptance. SUBMITTED 13 Nov 2026 11:47 to SmartCom 2027 on EasyChair: Submission 228 (= Paper ID for registration); PDF = commit 9b8a124. Next: wait for the decision email; register/pay (Indian author academia, 10 pp, no extra page) only after acceptance; camera-ready uses the source zip. Still for the AUTHORS: Priyanka H's full name if she wants it, ORCIDs, all emails (Springer recommends), copyright form at camera-ready, no dual submission of the IEEE version.

**TxGNN head-to-head RESULTS (21 Oct, verified; 1 seed each; Kaggle h2h.json reproduced locally byte-for-byte in summaries):**
- Run: DGL OK, TxGNN full pretrain epoch 1.27 h (cap NOT hit), finetune 500 ep 0.14 h (val AUROC still rising at
  ep 480); ours early-stopped (best ep 13, valid MRR 0.186). Test = 13 area diseases with indications, 75 pairs;
  TxGNN candidates 1,798 drugs. TxGNN official eval Recall@100 0.474 = our re-implementation (published 0.338,
  different split draw).
- Coverage handicap (coverage.json): split has 1,299 non-test diseases with indications; ours trained on 637 (+34
  valid) because build_txgnn holds out every disease with ANY TxGNN test edge (+families). Stated in papers.
- TxGNN protocol: R@100 0.475 vs 0.474 (tie, p 0.83); AUROC 0.746 vs 0.909 (TxGNN better, −0.163, CI −0.245..−0.080,
  p 0.003, 10/13); AUPRC 0.101 vs 0.147 (n.s., p 0.46).
- Full ranking (all 7,957): H@100 0.398 vs 0.155 (+0.243, CI +0.089..+0.414, p 0.031 → significant); AUROC 0.910
  vs 0.736 (+0.174, p 0.002 → significant); MRR 0.061 vs 0.026 (11/13 wins, p 0.033 but CI −0.034..+0.105 → NOT
  significant by our rule).
- Why: only 16% of TxGNN's full top-100 are drugs with any indication (ours 99%); TxGNN's protocol filters them out.
  Paper wording: "neither model dominates; first data point (1 seed, 13 diseases)".
- Follow-up PREPARED 21 Oct (second, fairer run; see next block). Paper numbers stay as above until it returns.

**TxGNN head-to-head RUN 2 RESULTS (21 Oct, verified; `outputs/bpp/txgnn_h2h_full/`; 3 seeds each, 13 diseases):**
- Checks: Kaggle code = commit 6ac644c (only CRLF differs); TxGNN split md5 + 75 test pairs + 13 eval diseases + 1,798
  candidates IDENTICAL to run 1 → only our coverage and the seed count changed. Re-ran align + txgnn_eval locally from
  the raw pkl / npz → h2h.json paired/seeds blocks identical. On the downloaded KG: 0 test pairs (eval + 3,248 dropped)
  visible to train/valid diseases or in the message graph; eval diseases not trained; area families (80) held out.
  TxGNN official summary = our protocol re-implementation (R@100/AUROC/AUPRC, 4 d.p.) for all 3 seeds.
  No PRETRAIN CAP (1.23–1.24 h), finetune 0.14 h; ours all early-stopped (best epochs 12, 4, 3), peak 5.70 GB.
- Coverage: ours 1,139 train + 63 valid diseases (run 1: 637 + 34); 411 held out, of which 127 have train
  indications (remaining handicap vs TxGNN); 851 diseases had 3,248 random test edges removed from our table.
- Seed means ± sd, TxGNN protocol: ours R@100 0.614±0.042, AUROC 0.777±0.010, AUPRC 0.343±0.008; TxGNN R@100
  0.536±0.068, AUROC 0.901±0.004, AUPRC 0.161±0.041. Full ranking: ours MRR 0.273±0.009, H@10 0.456, H@100 0.618,
  AUROC 0.936; TxGNN MRR 0.048±0.049 (s1 0.104, others 0.02), H@10 0.091, H@100 0.232, AUROC 0.753.
- Paired (per-disease seed means; significant = CI excludes 0 AND Wilcoxon p < 0.05):
  TxGNN protocol: R@100 +0.078 (CI −0.090..+0.246, p 0.39) n.s.; AUROC −0.124 (CI −0.259..−0.010, p 0.17, 6/13 wins)
  → TxGNN higher but NOT significant by our rule (run 1: −0.163, p 0.003 significant); AUPRC +0.182 (CI −0.003..+0.395,
  p 0.17, 8/13) n.s. Full ranking: MRR +0.226 (CI +0.055..+0.422, p 0.040, 10/13) SIGNIFICANT; H@10 +0.365 (p 0.027)
  SIGNIFICANT; H@100 +0.386 (p 0.002) SIGNIFICANT; AUROC +0.183 (p 0.0002, 13/13) SIGNIFICANT.
- Reading: with full coverage our model clearly wins full ranking and no longer loses significantly on TxGNN's
  own protocol; TxGNN still has the higher mean AUROC over its filtered candidates. Still only 13 diseases, 1 split.
  Our valid MRR (0.30–0.33) is a different valid set from run 1 (0.186) → not comparable.
- NOT "same edges" (found 21 Oct while writing): our MessageGraph holds drug–disease edges of TRAINING diseases only,
  so our graph has 20,744 drug–disease edges vs TxGNN's ~33.9k training ones. Missing: 10,206 contraindication/off-label
  edges of 667 diseases WITHOUT any indication (exact), 1,121 of the 63 validation diseases, ≤1,791 of held-out
  relatives (64 with indications; 127 held-out-with-indications includes the 63 valid). True for run 1 too and for our
  own protocol by design. Works AGAINST us → wins are conservative. Papers say "trained only on edges TxGNN also trains
  on" + "our model still sees less than TxGNN"; never write "same edges"/"matched training data". Numbers in
  txgnn_h2h_full/coverage.json (`edge_note`), computed from the KG in `kaggle/txgnn-h2h-run2-results.zip`.
- Coverage ablation (ours run 2 seed mean vs ours run 1, same 13 diseases): full MRR +0.213 (CI +0.073..+0.391, p 0.013),
  H@10 +0.339 (p 0.012), H@100 +0.220 (p 0.016), AUPRC +0.242 (p 0.013) significant; R@100 +0.139 (CI excl 0, p 0.062)
  suggestive; both AUROCs n.s. (+0.031, +0.026). TxGNN AUROC lead only shrank −0.163 → −0.124; lost significance
  mainly through consistency (TxGNN better on 7 vs 10 of 13). 3-seed mean vs 1 seed → includes seed noise.
- PAPERS UPDATED 21 Oct: `bpp/analyze.py` reads run 2 (`txgnn_h2h_full`, main: seed means/sd) and run 1 (`txgnn_h2h`,
  macros `TxhStrict*`) + `TxhCov*` (coverage ablation), `TxhHeldRel`, `TxhNoInd*`, `Txh*Sd`, `TxhSeeds*`;
  tab_txgnn has main + ablation blocks. Journal: abstract sentence, new contribution bullet, §Head-to-head rewritten
  (setup, results, coverage ablation), limitation (iii), conclusion. Conf: discussion paragraph. All 54 strict macros
  equal the previous Txh values; non-Txh macros unchanged; figures unaffected. `outputs/paper/v3_latest.zip` rebuilt.
  Claude Docs (explainer, audit/plan) NOT updated. Full download incl. checkpoints + KG: `kaggle/txgnn-h2h-run2-results.zip`.

**TxGNN head-to-head RUN 2 — preparation (21 Oct; code + notebook; tests 9/9):**
- `bpp.build_txgnn --coverage {strict,full}` (default strict = run 1, unchanged except new keys `coverage` in
  splits.json and `coverage/stats/dropped_test_pairs` in txgnn_protocol.json). TxGNN's test set = all drug edges of
  the area diseases + 5% random edges from the area's 2-hop neighbourhood (txgnn/data_splits/datasplit.py
  get_edge_group), which is why run 1 held out 873 diseases. `full`: area = diseases whose `rev_` therapeutic rows
  survive process_disease_area_split (TxGNN's area list) → held out WITH their disease-disease families (run 1 held
  out the area without family expansion, but most neighbours were held anyway via random test edges); every other
  disease trains normally and its random test edges are REMOVED from our therapeutic table (= message graph + labels)
  and only listed in txgnn_protocol.json `dropped_test_pairs`. New assert: no test pair of any disease is in the
  table of a train/valid disease (mutation-checked: fires when the removal is disabled). Stats include
  `held_out_with_train_indications` (= remaining coverage handicap vs TxGNN, report it).
- Mini real-ID rehearsal (21 Oct, earlier mini export): strict 64 train dis. / 48 held-out with indications →
  full 100 / 12; 191 random test edges dropped; eval set, candidates, test pairs identical in both modes; tiny
  ours (2 seeds) + align + eval ran. Full-size numbers unknown until Kaggle (expect ~1,260 train diseases).
- `bpp.txgnn_eval`: several npz per model = seeds; `paired`/`paired_full` now use per-disease means over seeds
  (verified: reproduces run-1 h2h.json paired blocks exactly with 1 seed); new `seeds` (mean ± sd over seeds),
  `n_seeds`.
- `kaggle/run_txgnn.py`: COVERAGE = "full", TX_SPLIT_SEED = 1 (one cached TxGNN split for all runs), TX_SEEDS =
  [0,1,2] (training seed set after txgnn's import-time torch.manual_seed(0); run 1 ≈ training seed 0), OUR_SEEDS =
  [0,1,2]. Job queue over both GPUs (order ours0, tx0, tx1, tx2, ours1, ours2; never two TxGNN at once — CPU RAM);
  each job scored right after training; jobs skipped if they no longer fit (TX_RUN_H 1.7 h, OUR_MIN_H 1 h); ours
  stops on the time budget and is scored from best.pt (settings.json `ours_finished` / `jobs` say which). Plan:
  ours ≤ ~4.4 h/seed (≈2× run 1's 6 min/epoch, 20 epochs), TxGNN ~1.6 h/seed → ~9.2 h + setup within SESSION_H 11.
  Per-seed outputs: results/ours_s{N}.npz, ours_s{N}_train_log.jsonl, txgnn_s{N}/ (raw pkl + official summary),
  txgnn_s{N}.npz, logs/ours_s{N}.log, logs/txgnn_s{N}.log. Verified by a stubbed dry run of main() (queue, GPUs,
  no TxGNN overlap, eval gets all 6 npz); TxGNN's training-seed lines were only compile-checked (no DGL env here).
- KAGGLE STEPS (user): (1) Datasets → biopathnet-pp-v3 → New Version → upload the rebuilt `kaggle/biopathnet-pp-v3.zip`
  (21 Oct; run-1 zip kept as `kaggle/biopathnet-pp-v3.txgnn-run1.zip`). (2) Open the TxGNN notebook, replace the
  cell with the new `kaggle/run_txgnn.py`, check the input uses the new dataset version. (3) Settings: GPU T4 ×2,
  Internet ON. (4) Save Version → Save & Run All (~10–11 h). (5) Download output; copy `txgnn_h2h/results/*` + logs to
  `outputs/bpp/txgnn_h2h_full/` (keep run 1 in `outputs/bpp/txgnn_h2h/`).
- AFTER results: `bpp/analyze.py::load_txgnn_h2h` still reads only run 1's layout (first run per model, files
  `ours_s0.npz` / `txgnn_s1.npz`) → extend it for run 2 (seed means, coverage stats) before touching paper text.

**TxGNN head-to-head design (20 Oct; `bpp/build_txgnn.py`, `bpp/txgnn_eval.py`, `kaggle/run_txgnn.py`, test 8/8):**
- TxGNN's own code (git commit 0e0203c, not pip) generates its `autoimmune` disease-area split; its random test edges
  use unseeded np.random → we seed (SPLIT_RANDOM_SEED 0, TX_SEED 1) → different draw from the published runs (say so).
  Its autoimmune area (data/disease_files/autoimmune.csv) INCLUDES Sjögren.
- `bpp.build_txgnn` converts TxGNN's train.csv (forward rows, homogeneous deduped) into a CompactKG → both models see
  the same training graph; test = area diseases' rev_indication rows of test_processed; TxGNN's valid edges dropped;
  ours carves 5% training diseases (+families) for early stopping. Asserts no test pair/disease leaks.
- Ids: TxGNN `convert2str` (numeric → float string); node names "<name> [<type>:<id>]" align predictions.
- TxGNN trained with reproduce/train.py settings (proto, 3 protos, all_nodes_profile, rarity; pretrain 1 ep lr 1e-3
  bs 1024 — capped at 3 h, logged "### PRETRAIN CAP"; finetune 500 ep lr 5e-4) on GPU0; ours (`--prior`) on GPU1.
- Compat shims: pandas DataFrame.append; DGL EdgeDataLoader → DataLoader+as_edge_prediction_sampler.
- 20 Oct first Kaggle attempt FAILED: Kaggle image is now Python 3.13 + torch 2.11/cu128; DGL's last wheels (2.4.0)
  stop at cp312 and torch 2.4.0 has no cp313 → no pip route. Also the git clone failed silently. Fix: TxGNN source
  from the GitHub tarball of the pinned commit (checked locally), and TxGNN runs in its own uv-made Python 3.11 env
  in /tmp/txgnn_h2h/txenv (torch 2.4.0+cu124, dgl 2.4.0+cu124, numpy<2, pandas<2.2) with a clean PYTHONPATH; our
  model stays on Kaggle's Python. Big files (TxGNN data, export CSVs, env) live in /tmp, not the notebook output.
  If DGL still fails: a dgl stub still lets TxGNN generate the split (tested locally), only ours runs.
- Later Kaggle failures, fixed: Jupyter's MPLBACKEND leaked into subprocesses (→ MPLBACKEND=Agg); a `#` comment
  inside the uv package list dropped scikit-learn/matplotlib/seaborn/tqdm/requests (→ fixed; all third-party
  imports of txgnn/ checked statically).
- LOCAL REHEARSAL PASSED (20 Oct, laptop CPU, scratch env Python 3.11 + torch 2.3.0 CPU + DGL 2.2.1 + pandas 1.5.3):
  mini real-ID PrimeKG (481k rows, all 55 autoimmune-area diseases) → the notebook's own split_export.py, TxGNN
  pretrain (cap path hit) + finetune + eval_disease_centric, bpp.build_txgnn, bpp.train/score, align.py,
  bpp.txgnn_eval all ran. On TxGNN's predictions our protocol re-implementation EQUALS TxGNN's official summary
  (AUROC, AUPRC, Recall@10/50/100, MRR@100 to 4 d.p.) → can be stated in the paper. Untested: full-graph GPU
  memory/time of TxGNN on a T4, DGL 2.4 vs 2.2 differences.
- Published (TxGNN reproduce/result_more_metrics.csv, autoimmune, indication, 5 seeds): Recall@100 0.338 ± 0.004.
  Its AUROC/AUPRC (0.875) use balanced sampled negatives → NOT comparable; papers quote only Recall@100.
- Eval: `bpp.txgnn_eval` = TxGNN disease-centric protocol (candidates = drugs with ≥1 indication in kg_directed;
  per-disease AUROC/AUPRC/Recall@k/MRR@k) + our full ranking; paired tests (Recall@100, AUROC, AUPRC).
- Paper macros `Txh*` (pending until results), table `generated/tab_txgnn.tex`.

**Session 4 RESULTS (18 Oct, verified; Kaggle code identical to repo; papers updated, no RECHECK left):**
- Aim 1, scarce data: model MRR on E — A (RA/SLE/MS, 3 seeds) 0.290 vs A′ (3 matched draws) 0.126;
  diff +0.164, CI +0.037..+0.316, Wilcoxon p = 0.016, 9/12 better → SIGNIFICANT. Targets +0.083, p = 0.062.
  Same with FINAL checkpoints (`bpp/evaluate_checkpoint.py`, laptop GPU, `kaggle_session4/last_ckpt_eval/`):
  0.223 vs 0.077, +0.146, CI +0.046..+0.263, p = 0.021. kNN shows same pattern (0.258 vs 0.086).
- CAVEAT (in papers): the A model ranks the SAME corticosteroids first for every target → the scarce-data
  transfer is a drug-class prior, not disease-specific reasoning; model ≈ kNN in this regime (0.290 vs 0.258).
  A/A′ early-stop on general valid (all MRR < 0.05) → tr_A_s1 best epoch 0; tr_A_s2 falls 0.29→0.09 by last epoch.
- Aim 1, full scale: D (non-autoimmune) 0.532 vs C_E (all, 1 seed) 0.452 on E; diff −0.081, p = 0.23 → no gain.
  Answer to Aim 1: transfer from autoimmune diseases matters when data is scarce; at scale the broad graph supplies it.
- Test split (1 seed): MRR 0.494 vs kNN 0.392, +0.102, CI +0.032..+0.179, p = 0.016 → significant; 75% vs 57% any-hit@10.
- `kaggle/bpp-runs-session4.zip` = all session-4 run dirs incl. checkpoints (for resuming s1/s2).

**Session 4 design (17 Oct; `bpp/extra_splits.py`, tests in tests/test_bpp.py, 5/5 pass):**
- Transfer test set E = 12 TxGNN-area diseases with indications that are NOT targets and NOT in
  RA/SLE/MS families; E + targets + valid held out (families) in every condition.
- A = RA/SLE/MS families (11 dis., 161 ind.); A′ = 3 draws of 11 non-autoimmune diseases matched
  disease-by-disease on #indications (160 each); C_E = all 1,185 except E; D = existing noauto runs.
- "B: all autoimmune" is impossible: beyond RA/SLE/MS, PrimeKG's autoimmune diseases ARE the area.
- Test split: 68 random NON-autoimmune diseases (seed 1) + families held out; 1,065 train.
- Graph only contains therapeutic edges of train diseases → each condition also limits drug knowledge.
- Baselines already computed locally (outputs/bpp/baselines_tr_*.json, baselines_test.json):
  kNN on E: A pool 0.258 vs controls 0.086 (better on 12/12, p<0.001) → autoimmune data helps
  the baseline when data is scarce. kNN test-split MRR 0.392 (test diseases easier than valid).
- Runner fix: per-run `--time-budget-h` is now the time LEFT in the session (was 11 h per run →
  a late-starting run could outlive Kaggle's 12 h limit and lose the whole session's output).
- After results: copy to `outputs/bpp/kaggle_session4/runs/`, run analyze + figures, then fix every
  `RECHECK` comment (abstracts, Aim 1 paragraphs, test-split paragraph, journal conclusion).
- Brière et al. 2026 VERIFIED (user opened it): Bioinformatics 42(8) btag608, doi:10.1093/bioinformatics/btag608;
  cited for redundancy/split-realism; NOTE they found degree NOT a driver in KGE models (cited accordingly).

**Statistics correction (15 Oct):** the "targets p = 0.043" quoted earlier is a ONE-sided
paired bootstrap. Two-sided Wilcoxon gives p = 0.188 (n = 6) and the diff CI crosses 0 →
targets gain is NOT significant; papers say so. Rule used in papers: significant only if
bootstrap CI excludes 0 AND Wilcoxon p < 0.05. Area (noauto vs kNN): CI excludes 0 but
Wilcoxon p = 0.085 → "suggestive". Valid (68): significant under both.

**Facts checked for the papers (don't re-derive):** amifampridine is approved for LEMS, not MG,
but has a completed phase-3 MG RCT (NCT03304054); no lifitegrast–Sjögren or limaprost–SSc trial;
ciprofloxacin–Crohn phase-2 RCTs NCT00609973, NCT01783106; prednisone comparator in AIH
NCT00838214. BioPathNet reports indication MRR ≈0.2–0.8 by TxGNN area, Recall@20 0.619 vs
TxGNN 0.539 (cell proliferation); TxGNN AUPRC uses 1:1 sampled negatives. "Brière et al.,
Bioinformatics 2026" was missing from OpenAlex on 15 Oct but IS real (verified 17 Oct, now cited). Commits: user only, no Claude
co-author trailer (user request).

Planning/audit doc (Claude Docs, user can share it):
https://claude.ai/code/artifact/786aaa16-1565-43e1-8fc0-27f6b3926d6c
("BioPathNet++ — Audit & Revised Research Plan": findings F1–F12, literature check, plan,
session-1/2 results). Keep it in sync if you can; otherwise this file is authoritative.

---

## 3. Why the old (v1/v2) results are invalid — verified, do NOT reuse them

Old code: `models/biopathnet*.py`, `models/nbfnet.py`, `training/kaggle_retrain.py`,
`transfer_learning/predict_drugs_v2_retrained.py`, `validation/metrics_v2.py`,
`validation/ablation_study.py`, DRKG data in `datasets/processed/`. Left untouched on purpose.
Reproduce the audit: `python validation/audit_leakage.py` (CPU, numpy/pandas/scipy/sklearn).

- **F1 target leakage**: `scripts/create_pyg_data.py` built the message graph from the full
  enriched DRKG, so all 277 unique test drug–disease pairs were edges of the graph. Every
  "zero-shot success" (Fenofibrate/Prednisolone/Thalidomide→PBC etc.) was a test edge.
- **F2 trivial negatives** (random drug × random disease): a zero-parameter heuristic
  log(drug degree)+log(disease degree) gets test AUROC **0.972** > model's 0.941.
  Under hard negatives the model was ~chance (AUROC 0.47–0.62 per disease).
- **F3** `k_hop_subgraph` default flow followed incoming edges only and there were no inverse
  edges → SSc, MG, AIH, Crohn, Sjögren have out-degree 0 → zero representation → ranking
  depended on the drug only (why Desmopressin was #1 everywhere).
- **F5** "BioBERT/ChemBERTa" features were BioBERT encodings of ID strings
  ("Compound DB00035"); ChemBERTa never used. The "−0.332 without BioBERT" ablation is invalid.
- **F6** 90% of labels were text-mined GNBR edges; Thalidomide–PBC is a GNBR "treats" edge
  but the only RCT was negative (McCormick 1994, J Hepatol, doi:10.1016/s0168-8278(94)80092-8).
- **F7** Orphanet/HPO enrichment added 0 edges to the 9 autoimmune diseases; expansion was
  53% over a 1.25M-edge DRKG extract, not "33%".
- **F8** ablation script loaded v1 not v2; "single NBF layer"/"no BRG" switches did nothing.
- **F9** SOTA table (TransE 0.65, TxGNN 0.92 …) was hard-coded, never run.
- **F10** "BRG" in v2 was just 1-hop disease-neighbour averaging. **F11** HPO parser created
  2,325 spurious relation types (`HPO::has_phenotype_freq_*`). **F12** duplicates, wrong
  counts, claimed RepoDB negatives that don't exist in code.
- Literature: **BioPathNet already exists** (Hu et al., *Nat Biomed Eng* 2026,
  doi:10.1038/s41551-025-01598-z) with BRG, type-aware/SANS negatives and TxGNN zero-shot
  splits → "hard negatives" and "BRG" are NOT novel. TxGNN: Huang et al., *Nat Med* 2024,
  doi:10.1038/s41591-024-03233-x. Leakage benchmark: Brière et al., *Bioinformatics* 2026.

---

## 4. The new system (v3) — `bpp/`

### Data: PrimeKG (Chandak et al., Sci Data 2023, doi:10.1038/s41597-023-01960-3)
- Raw: `datasets/raw/primekg/kg.csv` (940 MB) and `kg.csv.gz` (94 MB). Source:
  Harvard Dataverse doi:10.7910/DVN/IXA7BM (blocked from the sandbox; user downloaded it).
- TxGNN area files (from github mims-harvard/TxGNN `txgnn/data_splits/`):
  `datasets/raw/txgnn_splits/{HumanDO.obo, mondo_references.csv, kg_grouped_diseases_bert_map.csv}`.
- Compact build (9 MB): `datasets/bpp_primekg/` (meta.json, nodes.npz/json, edges.npz,
  therapeutic.npz, splits.json, splits_noauto.json). Rebuild in ~35 s:
  `python -m bpp.build_primekg --kg datasets/raw/primekg/kg.csv.gz --txgnn-dir datasets/raw/txgnn_splits --out datasets/bpp_primekg`
- Stats: 129,375 nodes, 7,957 drugs, 17,080 diseases, 4,007,433 context edges (27 relation
  types, ×2 with inverses + 3 therapeutic ×2 = 60), 42,631 therapeutic pairs
  (indication 9,388; contraindication 30,675; off-label 2,568).

### Splits (leakage rules live in `bpp/kg.py` + `bpp/splits.py`)
- Therapeutic (drug–disease) edges of any held-out disease are NEVER in the message graph.
- Each training batch also removes all drug edges of its query diseases AND their
  disease–disease neighbours (mirrors zero-shot inference).
- **Strict families**: each target is held out together with all disease–disease neighbours.
  Verified necessary: without it all 16 Crohn indications stayed reachable via "Crohn's colitis";
  MG via "adult-onset myasthenia gravis"; SSc via "scleroderma (disease)".
  Validation diseases are held out the same way.
- `splits.json` (protocol **targets**): 6 target families held out; 1,206 train query
  diseases; 68 zero-shot validation diseases.
- `splits_noauto.json` (protocol **no_autoimmune**): additionally holds out the TxGNN
  autoimmune area (DOID:417 → 70 nodes) + all 9 autoimmune strict families = 123 nodes;
  1,194 train, 66 valid. Also gives the `area` eval set (21 area diseases with indications,
  147 positives). Note: TxGNN's DOID:417 area does NOT contain PBC, SSc or Crohn.
- Target labels = PrimeKG indications ∪ off-label of the target node: PBC 1, SSc 5,
  Sjögren 12, AIH 1, MG 7, Crohn 24 (50 total). Labels are inherently sparse → the 6 targets
  are **case studies**; quantitative claims rest on the 68 valid diseases and 21 area diseases.

### Model (`bpp/model.py`)
- NBFNet core: query = (disease, indication); indicator boundary condition on the source
  disease; DistMult messages; mean aggregation + PNA-style log-degree amplification;
  6 layers, dim 32, shortcut + LayerNorm; scores ALL drugs in one pass.
- `RelSpMM`: custom autograd over per-relation sparse CSR matrices, recomputes A_r·X in
  backward → memory O(V·B·d). Measured: graph 0.32 GB, ~0.62 GB activations per query;
  Kaggle T4 peak 5.76 GB at batch 8; ~8.4–8.9 s/step; 151 steps/epoch.
- "++" transfer channel (`--prior`): 4 leakage-free prior features per (disease, drug):
  popularity, disease-similarity kNN (TF-IDF over disease proteins+phenotypes, k=20),
  shared drug-target/disease-gene count, autoimmune frequency — each computed excluding the
  query's own strict family (`bpp/task.py`). Learned MLP added to the path logit.
- Loss: listwise multi-positive softmax over all drugs (default) or self-adversarial BCE.
- ~68k parameters (not 8M as the old paper said).

### Evaluation (`bpp/metrics.py`)
Full ranking over all 7,957 drugs, filtered ranks. MRR, Hits@1/10/50/100, mean rank, AUROC,
AUPRC, AUROC vs hard negatives (drugs indicated for autoimmune diseases), AUROC vs
degree-matched negatives. Macro mean over diseases with bootstrap 95% CI (resampling
diseases); `paired_bootstrap` for model-vs-baseline p-values.

### Commands
```
python -m pytest -q tests/test_bpp.py
python -m bpp.run_baselines --data datasets/bpp_primekg --split splits.json --out outputs/bpp/baselines_targets.json
python -m bpp.train --data datasets/bpp_primekg --split splits.json --out outputs/bpp/main_s0 --prior   # needs GPU
python -m bpp.build_drkg --tsv datasets/processed/enriched_drkg.tsv --out datasets/bpp_drkg            # secondary/dev dataset
```
Local laptop: RTX 3050 4 GB — too small for full training (needs ~6 GB). Use Kaggle.

---

## 5. Kaggle workflow (T4 ×2, 30 GPU-h/week; user has used ~2 sessions)

- Dataset `biopathnet-pp-v3` = `kaggle/biopathnet-pp-v3.zip` (bpp/ + datasets/bpp_primekg/).
  Mounted at `/kaggle/input/datasets/slizzy/biopathnet-pp-v3/` (Kaggle user `slizzy`).
- Notebook = paste `kaggle/run_kaggle.py` into one cell; run with **Save Version → Save & Run
  All** (interactive runs are not saved). It: runs baselines → smoke test → experiment queue
  on both GPUs → `summary.md`. Stops itself at 11 h (`--time-budget-h`).
- Resume between sessions: Kaggle's input picker does not show the notebook's own output, so
  the user zips `runs/` from the downloaded output and uploads it as a new dataset
  (`kaggle/bpp-runs-session1.zip`, `kaggle/bpp-runs-session2.zip` exist). The script restores
  every `runs/*/last.pt` found under /kaggle/input and skips runs that have results.json.
- Settings used: EPOCHS = 20, patience 6 (in the repo file; the user may have set 5 in the
  notebook copy). Runs usually early-stop at 10–18 epochs.
- Session 3 instructions given to the user: upload `bpp-runs-session2.zip` as dataset
  `bpp-runs-session2`, replace the session-1 input, Save & Run All. Expected ~8–10 h.
- Downloaded results land in `C:\Users\Sai Yatin\Downloads\results (N)\`; copies are kept in
  `outputs/bpp/kaggle_session1/` and `outputs/bpp/kaggle_session2/`. When session 3 output
  arrives: copy json/log files to `outputs/bpp/kaggle_session3/` and re-run the analysis.

---

## 6. Results so far (verified from results.json files)

Baselines (CPU, same split). Targets protocol:

| Method | Valid MRR | Valid H@10 | Targets MRR | Targets H@10 |
| --- | --- | --- | --- | --- |
| random | 0.001 | 0.002 | 0.001 | 0.000 |
| drug degree | 0.004 | 0.003 | 0.003 | 0.000 |
| popularity | 0.046 | 0.049 | 0.099 | 0.148 |
| autoimmune frequency | 0.038 | 0.040 | 0.094 | 0.169 |
| shared targets | 0.057 | 0.105 | 0.008 | 0.000 |
| **disease kNN (best baseline)** | 0.281 | 0.350 | 0.296 | 0.424 |

Models (mean ± sd over seeds; session 1+2):

| Model | Seeds | Valid MRR | Valid H@10 | Targets MRR | Targets H@10 | Targets AUROC-hard |
| --- | --- | --- | --- | --- | --- | --- |
| **BioPathNet++ (paths + prior)** | 3 | **0.394 ± 0.003** | 0.456 ± 0.015 | **0.475 ± 0.014** | 0.648 ± 0.027 | 0.892 ± 0.016 |
| Paths only | 3 | 0.405 ± 0.010 | 0.479 ± 0.021 | 0.463 ± 0.071 | 0.657 ± 0.021 | 0.907 ± 0.006 |
| Prior/transfer only | 1 | 0.303 | 0.353 | 0.322 | 0.483 | 0.782 |
| No-autoimmune training (paths+prior) | 3 | 0.445* | 0.554* | 0.487 ± 0.031 | 0.615 ± 0.022 | — |
| No-autoimmune, `area` set (21 diseases) | 1 | — | — | area MRR 0.485 (kNN 0.311, p = 0.005) | area H@10 0.608 | 0.816 |

*different validation set (noauto protocol), not comparable to the 0.394 row.

Significance (paired bootstrap over diseases, seed-averaged): main vs kNN valid +0.113,
p < 0.001; targets +0.179, p = 0.043. Main vs paths-only: valid −0.010 (p = 0.75),
targets +0.011 (p = 0.36) → **tied**.

**Interpretation (honest, already corrected once):**
1. BioPathNet++ beats the best baseline significantly; seeds very stable.
2. The NBFNet path reasoning carries the signal. The transfer channel does NOT improve the
   mean; it reduces seed variance on targets (sd 0.014 vs 0.071). A session-1 claim that the
   transfer channel helps rare targets (from one paths-only seed) was WITHDRAWN.
3. **E2 / autoimmune-specific transfer hypothesis NOT supported**: removing all 123
   autoimmune diseases from training barely changes target MRR (0.473 vs 0.493 for seed 0,
   p = 0.30). Transfer comes from the whole pharmacological KG. Paper must say so
   (pending noauto seeds 1–2 from session 3).
4. Case studies (main_s0, leakage-free): PBC → ursodeoxycholic acid #1; MG → ambenonium,
   neostigmine, pyridostigmine, distigmine #1–4, amifampridine #5; SSc → bosentan #2;
   Sjögren → prednisolone #1, cyclosporine/lifitegrast in top 10; Crohn → corticosteroids,
   mesalazine #6, ciprofloxacin #4 (used in perianal Crohn). AIH MRR ≈ 0.001 is a LABEL GAP:
   PrimeKG lists one off-label drug for AIH while the model's #1 is prednisolone (clinical
   first-line). Corticosteroid dominance across diseases = popularity bias → limitation.
   Per-seed target MRR: PBC 1.0 all seeds; SSc 0.42–0.50; Sjögren 0.40–0.61; MG 0.66–0.68;
   Crohn 0.18–0.25; AIH ~0.001.

---

## 7. What to do next (in order)

1. **When session 3 results arrive**: stage json/logs, copy to `outputs/bpp/kaggle_session3/`,
   recompute the tables above (3-seed noauto E2, noauto_paths_s0, BRG ablation, BCE ablation).
   Update this file + the Claude Doc.
2. **Figures** (matplotlib, saved to `outputs/bpp/figures/`): (a) architecture/pipeline
   diagram of v3 (replace old architecture PNGs — they depict the invalid design);
   (b) MRR/Hits bar chart with CIs: baselines vs paths vs full; (c) per-target top-10 table;
   (d) one path explanation per case study — NOT implemented yet: needs an NBFNet
   path-extraction routine (gradient/beam search over edges, as in NBFNet paper) in a new
   `bpp/explain.py`.
3. **External validation of novel candidates**: for each target's top-20 non-label drugs,
   check ClinicalTrials.gov and PubMed; report as evidence grades, not accuracy.
4. **Conference paper (4–5 pp, IEEEtran)**: new file e.g. `outputs/paper/bpp_v3_conf.tex`.
   Framing: *leakage-controlled path-based zero-shot repurposing for rare autoimmune
   diseases built on BioPathNet*; contributions = (i) leakage audit showing degree heuristics
   match naive pipelines, (ii) strict-family zero-shot protocol on PrimeKG, (iii) BioPathNet++
   with memory-efficient full-graph NBFNet on a T4 + transfer channel, (iv) honest negative
   finding on autoimmune-specific transfer, (v) case studies. Cite BioPathNet as the base
   model; do NOT claim to beat TxGNN (not run on our split).
5. **Journal version (10–11 pp)**: adds the full audit (F1–F12 + degree baselines),
   ablations (BRG, BCE, prior-only), sparsity/degree-stratified analysis, external
   validation, limitations (label sparsity, steroid bias, no head-to-head TxGNN).
6. Optional for stronger journal: run TxGNN's own code and BioPathNet's code on our split;
   clinician review of candidates (via Dr. Priyanka).
7. Venues (verify CFPs/indexing before submitting): IEEE CONECCT, IEEE INDICON, ICCCNT,
   InCoB/ISCB-APAC 2027; journals: Computers in Biology and Medicine, J Biomed Informatics,
   BMC Bioinformatics, IEEE Access, Scientific Reports, J Biosciences.
8. Consider renaming (e.g. a distinct name) to avoid implying an official BioPathNet
   successor — ask the user.

---

## 8. File map (new work)

```
bpp/                 v3 package: kg.py, model.py, task.py, metrics.py, splits.py,
                     build_primekg.py, build_drkg.py, run_baselines.py, train.py, README.md
tests/test_bpp.py    4 tests (RelSpMM gradcheck, batch-edge removal, inverse reachability, learning)
kaggle/run_kaggle.py Kaggle runner (queue, resume, summary)
kaggle/*.zip         dataset zip + runs zips for resuming
validation/audit_leakage.py   reproduces the v1/v2 audit numbers
datasets/bpp_primekg/         compact PrimeKG build + splits
datasets/raw/primekg/         kg.csv(.gz)
datasets/raw/txgnn_splits/    TxGNN DOID/MONDO files
outputs/bpp/                  baselines_*.json, cpu_prioronly_*, kaggle_session1/, kaggle_session2/
```
Git: all v3 work is committed on branch **`bpp-v3`** (pushed to origin; commits authored as
Sai Yatin <sumakkiyatin@gmail.com>, which GitHub maps to @SaiYatin). `main` is deliberately
untouched until the v3 paper exists; then open a PR bpp-v3 → main. Not committed on purpose:
`kaggle/*.zip` (gitignored; runs zips hold the best.pt checkpoints, keep them locally),
`checkpoints/best_model_v2.pt` (66 MB, invalid), `Tatikonda_Joshika_CV.tex` + `resume.cls`
(unrelated personal CV). Do not delete v1/v2 files or checkpoints.

## 8b. Evaluation caveat found 15 Oct 2026 (must go in the paper)
The 68 `valid` diseases are ALSO the early-stopping/model-selection set, so "Valid MRR" is
optimistic. Measured from train_log.jsonl (best-epoch MRR minus last-epoch MRR):
main 0.002–0.016, paths-only 0.022–0.031, noauto_main 0.002–0.044 (s1,s2 unfinished). The margin over kNN
(+0.11) is far larger, so the main claim survives, but the paths-only "0.405 > 0.394" is
within selection noise. Untouched by selection: `targets` (6) and noauto `area` (21) — treat
these as the true test sets. Hyperparameters were fixed defaults (not tuned on valid);
say so. A clean fix for the journal: carve a separate test split and retrain (~16 GPU-h).

## 9. Gotchas learned
- Windows paths with spaces (`results (1)`) — quote them.
- Don't use `pkill -f <pattern>` matching your own shell command.
- CPU training of the full model needs >7 GB RAM; even dim-16 CPU runs take ~17–27 s/step.
- PyTorch sparse CSR emits "beta" warnings — harmless.
- Kaggle "Debugger warning: frozen modules" lines — harmless.
- PrimeKG node ids for MONDO drop leading zeros; grouped nodes have `_`-joined ids.
