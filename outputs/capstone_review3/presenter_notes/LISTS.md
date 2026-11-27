# Lists: drugs, disease sets and baselines

Generated from the project files (`datasets/bpp_primekg/*.json`, `outputs/bpp/validation/trial_evidence.csv`, `outputs/bpp/baselines_test.json`, `outputs/bpp/kge/`). Nothing here is typed by hand.

## 1. New candidates that a clinical trial actually tests

For each of the 6 rare targets we took the model's top-20 drugs that PrimeKG does **not** already list (86 new candidates in total) and searched ClinicalTrials.gov. A trial counts only if it **tests** the drug: the drug is named in the title, or is in some but not all arms (so background steroids, premedication and transplant conditioning do not count).

Grades: **A** = phase 3 or 4, **B** = phase 2, **C** = phase 1 or observational (best trial found).

| Grade | Target | Drug | Model rank (mean of 3 seeds) | Trials testing it | Example trial ids |
|---|---|---|---|---|---|
| A | Autoimmune Hepatitis | Methylprednisolone | 6.0 | 1 | NCT04617561 |
| A | Autoimmune Hepatitis | Prednisone | 9.7 | 1 | NCT00838214 |
| A | Crohn Disease | Ciprofloxacin | 6.3 | 4 | NCT00736983; NCT00609973; NCT01783106 |
| A | Crohn Disease | Clarithromycin | 17.7 | 1 | NCT00269386 |
| A | Crohn Disease | Ustekinumab | 22.0 | 57 | NCT05725876; NCT03464136; NCT07263464 |
| A | Myasthenia Gravis | Amifampridine | 7.0 | 6 | NCT01377922; NCT03579966; NCT02189720 |
| A | Primary Biliary Cholangitis | Methylprednisolone | 16.3 | 1 | NCT04617561 |
| A | Primary Biliary Cholangitis | Prednisone | 17.0 | 1 | NCT06591468 |
| A | Systemic Sclerosis | Acetylcysteine | 19.0 | 1 | NCT00428883 |
| B | Systemic Sclerosis | Prednisolone | 4.0 | 1 | NCT03708718 |
| C | Systemic Sclerosis | Methylprednisolone | 8.0 | 2 | NCT03059979; NCT03742466 |

**11 of 86 new candidates (13%)** have such a trial: 9 grade A, 1 grade B, 1 grade C.

Reference, 20 most popular drugs per target (n = 120): **10 (8%)** tested: Methylprednisolone for Autoimmune Hepatitis (A); Prednisone for Autoimmune Hepatitis (A); Ciprofloxacin for Crohn Disease (A); Methotrexate for Crohn Disease (A); Methylprednisolone for Primary Biliary Cholangitis (A); Prednisone for Primary Biliary Cholangitis (A); Amphotericin B for Crohn Disease (B); Doxycycline for Crohn Disease (B); Prednisolone for Systemic Sclerosis (B); Methylprednisolone for Systemic Sclerosis (C).

Reference, 20 random drugs per target (n = 120): **0 (0%)** tested.

**Say it honestly:** several of our trial-tested candidates are the same drugs the popularity baseline finds (corticosteroids, ciprofloxacin). The clearly disease-specific ones are amifampridine (myasthenia gravis), ustekinumab (Crohn's: approved in 2016 but missing from PrimeKG, so it is a database gap, not a discovery), clarithromycin (Crohn's) and acetylcysteine (systemic sclerosis). A trial is not proof that the drug works.

## 2. The 6 rare targets (case studies)

Each is held out with its whole family. Positives = indications + off-label uses of the target node.

| Target | Family size (nodes held out) | Indications | Off-label | Total known drugs |
|---|---|---|---|---|
| Primary Biliary Cholangitis | 3 | 1 | 0 | 1 |
| Systemic Sclerosis | 14 | 3 | 2 | 5 |
| Sjogren Syndrome | 6 | 2 | 10 | 12 |
| Autoimmune Hepatitis | 6 | 0 | 1 | 1 |
| Myasthenia Gravis | 10 | 4 | 3 | 7 |
| Crohn Disease | 7 | 16 | 8 | 24 |

## 3. Transfer study (Aim 1): training sets A, A', D, C_E and test set E

Every condition is tested on the **same** held-out set E, and E, the 6 targets and the validation diseases are hidden (with families) in every condition. Only the **training** diseases change.

| Set | What it is | Training diseases |
|---|---|---|
| **E** (test) | autoimmune-area diseases with indications that are neither targets nor RA/SLE/MS relatives | 12 (evaluated, never trained) |
| **A** | RA, SLE and MS families only (data-rich autoimmune) | 11 |
| **A'** (3 draws) | 11 random NON-autoimmune diseases, matched to A disease by disease on number of indications (the control) | 11 each |
| **D** | all non-autoimmune diseases (autoimmune area + 9 autoimmune families removed) | 1194 |
| **C_E** | all diseases except E (so autoimmune diseases included) | 1185 |

There is no 'B' (all autoimmune diseases) condition: beyond RA, SLE and MS, PrimeKG's autoimmune diseases with known drugs ARE the area, which is held out as E.

Results (MRR on E, 3 seeds): A 0.290 vs A' 0.126 (p = 0.016): autoimmune data helps when data is scarce. D 0.532 vs C_E 0.410 (p = 0.010): at full scale, adding autoimmune diseases lowers accuracy.

### E: the 12 test diseases of the transfer study

| # | Disease | Known drugs (indications) |
|---|---|---|
| 1 | autoimmune thrombocytopenic | 11 |
| 2 | pemphigus | 11 |
| 3 | autoimmune hemolytic anemia | 9 |
| 4 | autoimmune disease | 8 |
| 5 | Balo concentric sclerosis | 8 |
| 6 | Graves disease | 4 |
| 7 | thrombocytopenia | 3 |
| 8 | familial Mediterranean fever | 2 |
| 9 | vitiligo | 2 |
| 10 | alopecia areata | 1 |
| 11 | CINCA syndrome | 1 |
| 12 | Hashimoto thyroiditis | 1 |

### A: RA / SLE / MS families (11 training diseases)

| # | Disease | Known drugs (indications) |
|---|---|---|
| 1 | rheumatoid arthritis | 68 |
| 2 | ankylosing spondylitis | 23 |
| 3 | psoriatic arthritis | 17 |
| 4 | multiple sclerosis | 13 |
| 5 | pediatric systemic lupus erythematosus | 13 |
| 6 | systemic lupus erythematosus (disease) | 13 |
| 7 | relapsing-remitting multiple sclerosis | 9 |
| 8 | arthritic joint disease | 2 |
| 9 | neuromyelitis optica | 1 |
| 10 | progressive multiple sclerosis | 1 |
| 11 | rheumatologic disorder | 1 |

### A' draw 1: matched non-autoimmune controls (11 training diseases)

| # | Disease | Known drugs (indications) |
|---|---|---|
| 1 | common cold | 67 |
| 2 | chronic hepatitis C virus infection | 23 |
| 3 | acute myeloid leukemia with NPM1 somatic mutations | 17 |
| 4 | eosinophilic pneumonia | 13 |
| 5 | hypertriglyceridemia (disease) | 13 |
| 6 | peritonitis | 13 |
| 7 | spotted fever | 9 |
| 8 | Treponema infectious disease | 2 |
| 9 | disseminated sporotrichosis | 1 |
| 10 | epidermodysplasia verruciformis | 1 |
| 11 | familial hypertrophic cardiomyopathy | 1 |

### A' draw 2: matched non-autoimmune controls (11 training diseases)

| # | Disease | Known drugs (indications) |
|---|---|---|
| 1 | common cold | 67 |
| 2 | tinea corporis | 23 |
| 3 | chancroid | 17 |
| 4 | eosinophilic pneumonia | 13 |
| 5 | otitis externa | 13 |
| 6 | pulmonary eosinophilia | 13 |
| 7 | myocardial infarction | 9 |
| 8 | infectious meningitis | 2 |
| 9 | constitutional neutropenia | 1 |
| 10 | Lyme disease | 1 |
| 11 | sickle cell disease and related diseases | 1 |

### A' draw 3: matched non-autoimmune controls (11 training diseases)

| # | Disease | Known drugs (indications) |
|---|---|---|
| 1 | common cold | 67 |
| 2 | tinea corporis | 23 |
| 3 | follicular lymphoma | 17 |
| 4 | hypertriglyceridemia (disease) | 13 |
| 5 | peritonitis | 13 |
| 6 | trypanosomiasis | 13 |
| 7 | viral meningitis | 9 |
| 8 | Chagas disease | 2 |
| 9 | Cushing disease due to pituitary adenoma | 1 |
| 10 | dermatofibrosarcoma protuberans | 1 |
| 11 | hypogonadotropic hypogonadism-frontoparietal alopecia syndrome | 1 |

D (1,194 diseases) and C_E (1,185 diseases) are too long to list; they are in `datasets/bpp_primekg/splits_noauto.json` and `splits_tr_CE.json`, key `train_diseases`.

## 4. The 68 test diseases (headline results, Aim 2)

Random non-autoimmune diseases with indications (seed 1), held out with their families, never used for training or for choosing the epoch. The 76% / MRR 0.501 results are on these.

| # | Disease | Known drugs (indications) |
|---|---|---|
| 1 | atopic eczema | 32 |
| 2 | primary cutaneous T-cell non-Hodgkin lymphoma | 26 |
| 3 | juvenile arthritis due to defect in LACC1 | 24 |
| 4 | major depressive disorder | 24 |
| 5 | hereditary late onset Parkinson disease | 22 |
| 6 | parkinsonian-pyramidal syndrome | 22 |
| 7 | monogenic obesity | 20 |
| 8 | obesity disorder | 20 |
| 9 | rhinoscleroma | 19 |
| 10 | maligant granulosa cell tumor of ovary | 15 |
| 11 | pityriasis versicolor | 15 |
| 12 | hypochromic anemia | 12 |
| 13 | iridocyclitis (disease) | 12 |
| 14 | pneumonitis | 12 |
| 15 | dermatitis herpetiformis | 11 |
| 16 | syphilis | 11 |
| 17 | erythrasma | 10 |
| 18 | coronary thrombosis | 9 |
| 19 | Q fever | 9 |
| 20 | X-linked adrenal hypoplasia congenita | 8 |
| 21 | acquired purpura fulminans | 7 |
| 22 | candidiasis | 7 |
| 23 | lung neoplasm | 6 |
| 24 | sclerosing cholangitis | 6 |
| 25 | tinea unguium | 6 |
| 26 | beriberi | 5 |
| 27 | malignant colon neoplasm | 5 |
| 28 | Norwegian scabies | 5 |
| 29 | phobic disorder | 5 |
| 30 | Burkitt lymphoma | 4 |
| 31 | Escherichia coli meningitis | 4 |
| 32 | gastrointestinal stromal tumor | 4 |
| 33 | primary peritoneal serous/papillary carcinoma | 4 |
| 34 | seminoma | 4 |
| 35 | beta thalassemia | 3 |
| 36 | beta-thalassemia HBB/LCRB | 3 |
| 37 | duodenum cancer | 3 |
| 38 | hepatic coma | 3 |
| 39 | hyperparathyroidism | 3 |
| 40 | undifferentiated carcinoma of liver and intrahepatic biliary tract | 3 |
| 41 | diabetic macular edema | 2 |
| 42 | endomyometritis | 2 |
| 43 | idiopathic pulmonary fibrosis | 2 |
| 44 | meningitis (disease) | 2 |
| 45 | thyroid gland disease | 2 |
| 46 | undifferentiated carcinoma of the corpus uteri | 2 |
| 47 | amnestic disorder | 1 |
| 48 | anorexia nervosa | 1 |
| 49 | breast fibrocystic disease | 1 |
| 50 | creeping myiasis | 1 |
| 51 | endocrine pancreas disease | 1 |
| 52 | eumycotic mycetoma | 1 |
| 53 | exercise-induced malignant hyperthermia | 1 |
| 54 | glossopharyngeal neuralgia | 1 |
| 55 | hypertrophic cardiomyopathy | 1 |
| 56 | inappropriate ADH syndrome | 1 |
| 57 | invasive ductal breast carcinoma | 1 |
| 58 | mycetoma | 1 |
| 59 | mycotic endocarditis | 1 |
| 60 | pilomyxoid astrocytoma | 1 |
| 61 | placental hemangioma | 1 |
| 62 | refractory anemia | 1 |
| 63 | retinal capillary malformation | 1 |
| 64 | severe congenital neutropenia | 1 |
| 65 | situs inversus | 1 |
| 66 | tenosynovial giant cell tumor | 1 |
| 67 | tenosynovial giant cell tumor, localized type | 1 |
| 68 | thymus gland disease | 1 |

## 5. Baselines (all on the same 68-disease test split)

| Method | How it ranks drugs | MRR | Hits@10 | AUROC | Code |
|---|---|---|---|---|---|
| random | random order of all drugs | 0.001 | 0.005 | 0.453 | `bpp/task.py:166-177` |
| drug degree | drugs with the most links in the graph first (the rule that 'won' in the old leaky pipeline) | 0.005 | 0.015 | 0.776 | `bpp/task.py:166-177` |
| popularity | drugs that treat the most training diseases first | 0.062 | 0.070 | 0.885 | `bpp/task.py:166-177` |
| autoimmune frequency | drugs used most for autoimmune training diseases first | 0.053 | 0.058 | 0.878 | `bpp/task.py:166-177` |
| shared targets | drugs whose protein targets overlap the disease's genes | 0.056 | 0.077 | 0.890 | `bpp/task.py:166-177` |
| disease knn | drugs of the 20 most similar training diseases (similarity of proteins + phenotypes), weighted by similarity; the **best baseline** | 0.392 | 0.459 | 0.907 | `bpp/task.py:166-177` |
| TransE (KG embedding) | learns one vector per node from the training graph, scores (disease, drug) pairs; mean of 3 seeds | 0.037 | 0.061 | 0.880 | `bpp/kge.py` |
| DistMult (KG embedding) | learns one vector per node from the training graph, scores (disease, drug) pairs; mean of 3 seeds | 0.047 | 0.089 | 0.852 | `bpp/kge.py` |
| RotatE (KG embedding) | learns one vector per node from the training graph, scores (disease, drug) pairs; mean of 3 seeds | 0.071 | 0.094 | 0.878 | `bpp/kge.py` |
| **BioPathNet++** | path channel + prior channel; mean of 3 seeds | **0.501** | **0.637** | **0.959** | `bpp/model.py` |

Note how AUROC looks high even for popularity (0.885): with 7,957 drugs and a handful of correct ones, AUROC rewards pushing obviously wrong drugs down, not getting the right ones to the top. That is why MRR and Hits@10 are the headline metrics.
