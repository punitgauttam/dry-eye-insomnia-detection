# Dry Eye AI — clinical ML baselines + cited-evidence RAG (research prototype)

An end-to-end research prototype on a public 99-participant dry-eye dataset. It covers reproducible data download and EDA, a participant-level image-to-label mapping audit, and cross-validated clinical, image-feature and ResNet-18 baselines. The baselines include a **label-leakage analysis**: the dataset's DED label is defined from symptom scores and tear-film tests, so models that use them partly re-derive the label. The project also includes a small **retrieval-augmented evidence assistant** over NEI and MedlinePlus pages. It compares three chunking strategies and BM25, LSA and hybrid RRF retrieval, evaluates them with Recall@5, MRR and nDCG, and cites sources or abstains. A Streamlit app ties these together. Every number below was produced by the scripts in this repo (see [`reports/`](reports/)). **This is not a diagnostic tool.**

![Measurements tab: eight clinical inputs and the exploratory model output](docs/screenshots/02_measurements_tab.png)

## Architecture

```mermaid
flowchart LR
  subgraph Data["Data (RepOD doi:10.18150/TT8JVD)"]
    R[Results.tab<br/>99 participants × 24 cols]
    IMG[Images: meibography 198,<br/>ocular redness 99, tear meniscus 99]
  end
  subgraph Pipeline["Analysis pipeline (scripts/)"]
    F[fetch_dataset.py<br/>download + MD5 + unzip] --> E[eda.py / eda_clinical_deep.py<br/>eda_images.py]
    E --> V[validate_image_mapping.py<br/>396/396 images ↔ participant + label]
    V --> CB[compare_models.py<br/>5 tabular/image feature sets ×<br/>LR / RF / GB, shared 5-fold CV]
    V --> CNN[train_image_cnn.py<br/>ResNet-18, participant-grouped 5-fold]
  end
  subgraph RAG["Evidence RAG (scripts/rag_core.py)"]
    W[NEI + MedlinePlus pages<br/>robots.txt-checked fetch] --> CH[fixed / heading-aware /<br/>sentence chunking]
    CH --> BM[BM25] & LSA[TF-IDF + SVD LSA]
    BM & LSA --> RRF[hybrid RRF]
    RRF --> ANS[extractive answer +<br/>citations / abstention]
    ANS --> EV[evaluate_rag.py<br/>Recall@5, MRR, nDCG]
  end
  R --> F
  IMG --> F
  CB --> APP[Streamlit app.py]
  CNN -. optional checkpoints .-> APP
  ANS --> APP
  Q[User questionnaire<br/>context only] --> APP
```

The app has five tabs: **image** (upload or camera; basic quality checks); **questionnaire** (self-reported context, never a model input); **clinical measurements** (the 8-feature random forest refit on all 99 records); **evidence chat** (retrieval with citations, or abstention); and **summary**. Outputs are kept separate and are never fused into one "risk score". Personal phone photos are never sent to the CNN. Only a user-confirmed standardized clinical image of a trained modality is, and only when the checkpoints exist locally.

## Dataset and licence

**Garaszczuk, I. (2025). *Dry eye disease diagnosis based on criteria recommended in Dry Eye Workshop II report*. RepOD, Wrocław University of Science and Technology. [doi:10.18150/TT8JVD](https://doi.org/10.18150/TT8JVD).** The RepOD landing page lists the licence as **CC BY 4.0**; the deposited `Readme.txt` states CC0 1.0. This repo attributes under CC BY 4.0. Funding: NCN MINIATURA 2023/07/X/NZ7/00311.

- 99 participants (63 DED / 36 control), one eye each; 24 tabular columns: OSDI, DEQ-5, tear osmolarity, first and mean NIKBUT, tear-meniscus height, four ocular-redness scores, corneal and conjunctival staining, meiboscale, lipid layer, blink rate, age, sex, and lab temperature and humidity.
- Images used here: 198 meibography BMPs (upper + lower lid), 99 ocular-redness PNGs, 99 tear-meniscus PNGs = **396 images**. All 396 map to a clinical participant, and the filename group (DED/CNTRL) agrees with the table label for every image ([`reports/image_mapping_summary.json`](reports/image_mapping_summary.json)).
- **The dataset is not committed.** `scripts/fetch_dataset.py` downloads it from RepOD, verifies MD5s and extracts the archives into `data/raw/`.
- **Label definition:** according to the dataset README, groups were assigned with the TFOS DEWS II protocol: a symptom score (OSDI/DEQ-5) plus a homeostasis marker (NIKBUT, osmolarity or ocular-surface staining). See the leakage analysis below.

RAG corpus: four public pages from the [National Eye Institute](https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/dry-eye) ([causes](https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/dry-eye/causes-dry-eye)) and MedlinePlus ([dry eye syndrome](https://medlineplus.gov/ency/article/000426.htm), [Schirmer test](https://medlineplus.gov/ency/article/003501.htm)), with provenance in [`data/processed/rag_document_manifest.csv`](data/processed/rag_document_manifest.csv). Five TFOS DEWS II pages were also requested; their `robots.txt` disallows fetching, so they were skipped and recorded as failures. The page text itself is not committed and is re-fetched by the script.

## How to run

Python 3.11 (tested with 3.11.9 on Windows 11). From the repo root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # core pipeline + app
pip install -r requirements-cnn.txt      # optional: ResNet-18 (torch / torchvision)
```

| Stage | Command | Main outputs |
|---|---|---|
| 1. Fetch data | `python scripts/fetch_dataset.py --include-images` | `data/raw/`, [`reports/download_manifest.json`](reports/download_manifest.json) |
| 2a. Tabular EDA | `python scripts/eda.py --input data/raw/Results.tab` then `python scripts/eda_clinical_deep.py` | [`reports/eda_report.html`](reports/eda_report.html), [`reports/eda_plots/`](reports/eda_plots/), [`reports/clinical_deep_eda_plots/`](reports/clinical_deep_eda_plots/) |
| 2b. Image EDA + mapping audit | `python scripts/eda_images.py` then `python scripts/validate_image_mapping.py` | [`reports/image_eda_report.html`](reports/image_eda_report.html), [`reports/image_mapping_summary.json`](reports/image_mapping_summary.json) |
| 3a. Baselines | `python scripts/train_clinical_baseline.py` → `python scripts/train_image_baseline.py` → `python scripts/compare_models.py` | [`reports/model_comparison/`](reports/model_comparison/) |
| 3b. ResNet-18 (optional, ~1 h on CPU) | `python scripts/train_image_cnn.py` | [`reports/image_cnn/final_metrics.json`](reports/image_cnn/final_metrics.json), checkpoints (git-ignored) |
| 3c. Results table | `python scripts/make_results_table.py` | [`reports/results_tables.md`](reports/results_tables.md) |
| 4. RAG build + eval | `python scripts/fetch_rag_documents.py` → `python scripts/ingest_rag_documents.py` → `python scripts/evaluate_rag.py --top-k 5` | [`reports/rag/`](reports/rag/) |
| 5. App | `streamlit run app.py` | http://localhost:8501 |
| Tests | `python -m unittest discover -s tests -v` | 13 tests |

Optional image-feature audits: `scripts/diagnose_image_features.py` and `scripts/inspect_rgb_channels.py`. One-off question: `python scripts/ask_rag.py "What does the Schirmer test measure?"`.

## Results

**n = 99 participants (63 DED / 36 control).** Classification uses one fixed **stratified 5-fold CV split (seed 42)** shared by all tabular and image-feature models. Imputation and scaling are fitted inside each training fold. The metrics are pooled **out-of-fold** predictions, with per-fold mean ± SD alongside. The ResNet-18 uses **StratifiedGroupKFold (5 folds, grouped by participant)**; its image probabilities are averaged per participant, and it is evaluated after a fixed 8 epochs (the validation fold is not used to pick the epoch). All values are copied from [`reports/results_tables.md`](reports/results_tables.md), truncated to 3 decimals and never rounded up. No hyper-parameters were tuned.

### Classification and label leakage

| Feature set | Leakage status | Model | ROC-AUC (pooled OOF) | Fold mean ± SD | Balanced acc. |
|---|---|---|---:|---:|---:|
| All 19 clinical + symptom variables (excl. lab temperature / humidity) | **leaky**: includes the DEWS II criteria | Random forest | 0.909 | 0.908 ± 0.056 | 0.823 |
| OSDI + DEQ-5 only | **leaky**: part of the label definition | Gradient boosting | 0.820 | 0.820 ± 0.072 | 0.785 |
| Clinical-8 (blink rate, TMH, 4× redness, 2× osmolarity), used by the app | partly leaky (osmolarity is a DEWS II marker) | Random forest | 0.688 | 0.689 ± 0.148 | 0.642 |
| Non-criteria clinical (11 vars: age, sex, blink rate, TMH, 4× redness, 2× meiboscale, lipid layer) | excludes every DEWS II variable | Logistic regression | 0.684 | 0.694 ± 0.167 | 0.644 |
| 24 colour/texture statistics from the 4 image slots | image-only | Logistic regression | 0.579 | 0.559 ± 0.139 | 0.587 |
| 396 images, 3 modalities | image-only | ResNet-18 (ImageNet init; layer4 + head fine-tuned) | 0.583 | 0.595 ± 0.110 | 0.511 |
| — | — | Prior-only dummy | 0.479 | — | 0.500 |

All three models (logistic regression, random forest, gradient boosting) for every feature set are in [`reports/results_tables.md`](reports/results_tables.md) and [`reports/model_comparison/metrics.csv`](reports/model_comparison/metrics.csv), along with confusion counts, precision, recall and F1.

**Reading this honestly:**

- High scores with symptom scores or DEWS II signs (0.82–0.91) largely reflect how the label was constructed. They are not evidence of a useful predictor.
- Without any label-defining variables, the best tabular model reaches ROC-AUC 0.684. Fold SDs are about 0.10–0.17 with n = 99, so the differences between the non-leaky models are within noise.
- Simple image statistics and the ResNet-18 are close to chance. An earlier unpublished run reported ResNet-18 ROC-AUC 0.693, but it chose each fold's epoch on that same validation fold. With the fixed 8-epoch protocol, the ResNet-18 scores 0.583. Image EDA also found 5 exact-duplicate image groups and 353 near-duplicate candidate pairs ([`reports/image_eda_summary.json`](reports/image_eda_summary.json)).

### RAG retrieval

The corpus has 4 documents. Chunking produced **fixed** chunks (1,000 chars with 150 overlap → 50 chunks), **heading-aware recursive** chunks (≤1,000 chars on section and paragraph boundaries → 51 chunks) and **sentence-group** chunks (≤1,000 chars → 51 chunks). The evaluation uses **10 project-authored questions**: 8 answerable, each with author-assigned relevant document IDs, and 2 deliberately unanswerable. Relevance is judged at document level at top-5.

`rag_core.retrieve` can append hand-written domain keywords to test, symptom, treatment and screen questions. Those keywords overlap the evaluation questions, so **the fair numbers are the ones with expansion off**:

| Retrieval (query expansion **off**) | Chunking | Recall@5 | Precision@5 | MRR | nDCG@5 | Abstention acc. |
|---|---|---:|---:|---:|---:|---:|
| BM25 | fixed / heading-aware / sentence | 0.8958 / 0.8958 / 0.8958 | 0.825 / 0.825 / 0.825 | 0.9375 / 1.0 / 1.0 | 0.9597 / 0.9835 / 0.9835 | 0.9 |
| LSA (TF-IDF + SVD) | fixed / heading-aware / sentence | 0.8333 / 0.8333 / 0.8333 | 0.825 / 0.825 / 0.825 | 0.9375 / 0.9375 / 0.9375 | 0.9423 / 0.9541 / 0.9541 | 0.9 |
| Hybrid RRF (k = 60) | fixed / heading-aware / sentence | 0.8958 / 0.8333 / 0.8333 | 0.875 / 0.85 / 0.85 | 1.0 / 1.0 / 1.0 | 0.9859 / 0.9859 / 0.9859 | 0.9 |

With expansion on, Recall@5 is 0.8958–0.9583 and abstention accuracy is 1.0 for all nine combinations ([full table](reports/results_tables.md)).

**What the RAG design is and is not:**

- **Retrieval.** BM25 (k1 = 1.5, b = 0.75) is implemented directly. "Dense" retrieval is TF-IDF (1–2-grams) reduced with truncated SVD (LSA, ≤96 dims), not a neural embedding model. Hybrid fuses the two rankings with reciprocal-rank fusion (k = 60).
- **Answering.** It is extractive: query-term overlap selects 1–3 source sentences, and each carries a citation (title, URL, section). **No LLM is used.**
- **Abstention.** Abstention is rule-based: a low-score threshold, a sentence-overlap threshold, and two regex guards (individual screen-time "dose" questions and photo-based diagnosis). Those guards match the two unanswerable evaluation questions, so abstention accuracy here is not evidence of general abstention ability.
- **Known failure.** With expansion off, "How can dry eye be managed?" wrongly abstains in all nine chunking × retrieval combinations.

## App screenshots

Captured by driving the running app with headless Chrome. The measurement values are participant 1's from the public dataset.

| Image tab | Evidence chat (cited answer + abstention) | Summary |
|---|---|---|
| ![Image tab](docs/screenshots/01_image_tab.png) | ![Evidence chat](docs/screenshots/04_evidence_chat_abstain.png) | ![Summary tab](docs/screenshots/05_summary_tab.png) |

## Limitations

- **Small n.** There are 99 participants from one site and one device (Oculus Keratograph 5M). All estimates come from internal cross-validation; there is no external or prospective validation, and fold-to-fold variance is large.
- **Label leakage.** The label is defined from symptom scores and tear-film tests, so models using them are partly circular (see above). Even the "non-criteria" set may correlate with the label through clinical pathways.
- **Not a diagnostic tool.** This is educational research software. Outputs are uncalibrated and must not be used to diagnose, triage or choose treatment. The app's clinical model is refit on all 99 records for demonstration only.
- **Phone photos are not clinical images.** The image models were trained on standardized Keratograph captures. The app only reports brightness, contrast and red-pixel summaries for personal photos; these are not redness scores or disease measures.
- **Image audit.** The image-to-participant mapping is derived from filenames and is internally consistent. Exact and near-duplicate images across participants remain an unresolved generalization risk.
- **Tiny RAG evaluation.** There are 4 source pages and 10 self-authored questions, and the abstention rules and query expansion were written alongside them. No human or clinician review of answer faithfulness has been done.

## Future work

- External validation on an independent cohort. Nested CV or bootstrap confidence intervals for every metric.
- Evaluate the CNN per modality, add duplicate-aware grouping, and try stronger augmentation or self-supervised pre-training on meibography.
- A larger, permissively licensed RAG corpus. A neural embedding model and cross-encoder re-ranker, compared against BM25 and LSA. An independently written question set with graded relevance, and clinician review of answers.
- Learned or calibrated abstention in place of hand-written guards. An optional LLM generator that is held to cited spans.

## Repository layout

```
app.py                     Streamlit app (5 tabs)
scripts/                   pipeline stages (see "How to run")
  rag_core.py              chunking, BM25 / LSA / RRF retrieval, extractive answers
  user_journey.py          input validation and model inference used by the app
tests/                     unittest suite (pipeline, RAG, Streamlit AppTest)
reports/                   generated metrics, plots and audits (committed)
data/processed/            RAG manifest + evaluation questions (dataset itself git-ignored)
docs/screenshots/          app screenshots
```

## Licence

Code: [MIT](LICENSE). Dataset: see [Dataset and licence](#dataset-and-licence). Its own terms apply, and the data is not redistributed here. Public-source page text belongs to NEI and MedlinePlus.
