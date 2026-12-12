<p align="center">
  <img src="docs/assets/banner.svg" alt="Dry Eye and Insomnia Detection banner" width="100%">
</p>

# Dry Eye and Insomnia Detection

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

An end-to-end research prototype on a public 99-participant dry-eye dataset. It downloads and audits the data, then maps all 396 clinical images to participants and labels. It benchmarks tabular, image-embedding, CNN and fused models under **nested, participant-grouped cross-validation**, with a **label-leakage analysis**: the dataset's label is defined from symptom scores and tear-film tests, so models that use those variables partly re-derive the label. A small **retrieval-augmented evidence assistant** answers dry-eye questions from NEI and MedlinePlus pages and cites its sources or abstains. A Streamlit app ties these together. Every number below was produced by the scripts in this repo (see [`reports/`](reports/)). The dry-eye part is implemented; insomnia detection is planned and not yet built (see [Limitations and next steps](#limitations-and-next-steps)). **This is a research prototype, not a diagnostic tool.**

## Results at a glance

n = 99 participants (63 DED / 36 control). All values are ROC-AUC, truncated to 3 decimals and never rounded up.

| Setting | Leakage status | Result |
|---|---|---:|
| **Nested CV, best non-leaky tabular model** (inner loop chooses among 38 configurations) | excludes every label-defining variable | **0.660 ± 0.124** |
| Fixed baseline: logistic regression on the 11 non-criteria variables, same 25 outer folds | excludes every label-defining variable | 0.695 ± 0.105 |
| Nested CV, best image model (inner loop chooses among 54 configurations) | image-only | 0.545 ± 0.122 |
| Nested CV, tabular + image late fusion (average / stacked) | non-leaky | 0.592 ± 0.110 / 0.581 ± 0.112 |
| Earlier single 5-fold CV: all 19 clinical + symptom variables, random forest | **leaky**: includes the label criteria | 0.909 (pooled out-of-fold) |

Nested values are mean ± SD over 25 outer folds (5 repeats × 5 participant-grouped folds).

- **Nothing beat the simple baseline beyond noise.** The nested tabular model scores −0.0346 versus the baseline (95% CI −0.124 to 0.054, corrected paired t-test p = 0.433).
- **The leaky models are not evidence of a useful predictor.** Their 0.82–0.91 scores largely reflect how the label was defined.
- **Image models stayed near chance.** That covers frozen DINOv2, CLIP and EfficientNet embeddings as well as a fine-tuned ResNet-18.

## Demo

<p align="center">
  <img src="docs/assets/app_demo.gif" alt="Streamlit app demo: clinical measurements, cited evidence chat, abstention and summary" width="85%">
</p>

| Clinical measurements | Evidence chat (cited answer and abstention) | Summary |
|---|---|---|
| ![Measurements tab](docs/screenshots/02_measurements_tab.png) | ![Evidence chat](docs/screenshots/04_evidence_chat_abstain.png) | ![Summary tab](docs/screenshots/05_summary_tab.png) |

The screenshots and GIF were captured from the running app with headless Chrome. The measurement values are participant 1's from the public dataset. More: [image tab](docs/screenshots/01_image_tab.png).

## Architecture

```mermaid
flowchart LR
  subgraph Data["Data: RepOD doi:10.18150/TT8JVD"]
    R["Results.tab<br/>99 participants x 24 columns"]
    IMG["Images: meibography 198,<br/>ocular redness 99, tear meniscus 99"]
  end
  subgraph Pipeline["Analysis pipeline (scripts/)"]
    F["fetch_dataset.py<br/>download, MD5 check, unzip"] --> E["EDA and image audit<br/>396/396 images mapped"]
    E --> CB["compare_models.py<br/>leakage feature sets, 5-fold CV"]
    E --> CNN["train_image_cnn.py<br/>ResNet-18, grouped 5-fold"]
    E --> EMB["extract_image_embeddings.py<br/>DINOv2 / CLIP / EfficientNet"]
    CB --> NCV["nested_cv_experiments.py<br/>92 configs, 5x5 outer, 5-fold inner"]
    EMB --> NCV
  end
  subgraph RAG["Evidence RAG (scripts/rag_core.py)"]
    W["NEI and MedlinePlus pages<br/>robots.txt-checked fetch"] --> CH["3 chunking strategies"]
    CH --> BM["BM25"]
    CH --> LSA["TF-IDF + SVD (LSA)"]
    BM --> RRF["hybrid RRF"]
    LSA --> RRF
    RRF --> ANS["extractive answer<br/>with citations or abstention"]
  end
  R --> F
  IMG --> F
  CB --> APP["Streamlit app.py"]
  CNN -. optional checkpoints .-> APP
  ANS --> APP
  Q["User questionnaire<br/>context only"] --> APP
```

The app has five tabs:

- **Image:** upload or camera capture, with basic quality checks.
- **Questionnaire:** self-reported context only; it is never a model input.
- **Clinical measurements:** the 8-feature random forest refit on all 99 records.
- **Evidence chat:** retrieval with citations, or abstention.
- **Summary.**

Outputs stay separate and are never fused into a single "risk score". Personal phone photos are never sent to the CNN.

## Highlights

- **Nested, participant-grouped CV.** The outer loop is 5 repeats × StratifiedGroupKFold(5), and all model, feature and hyper-parameter selection happens in an inner 5-fold loop. All 92 configurations and the 4 nested procedures are logged in [`reports/experiments.csv`](reports/experiments.csv). Per-configuration outer scores are recorded for transparency, never used for selection.
- **Explicit label-leakage audit.** The 8 variables that define the DEWS II label are excluded from every non-leaky model. The leaky results are kept and labelled rather than hidden.
- **Honest statistics.** Paired comparisons use the Nadeau–Bengio corrected resampled t-test. The README also reports the winner's-curse gap: the selected tabular configuration averaged 0.749 AUC in the inner loop but 0.660 on the outer folds.
- **A broad model search.** It covers TabPFN v2, CatBoost, LightGBM, L1, L2 and elastic-net logistic regression, RBF SVM, engineered features, frozen DINOv2-small, CLIP ViT-B/32 and EfficientNet-B0 embeddings with in-fold PCA, handcrafted meibography texture features, and late fusion.
- **Data audit.** All 396 images map to a clinical participant, and every filename group matches its table label. The audit also surfaced 5 exact-duplicate image groups and 353 near-duplicate candidate pairs.
- **A cited-evidence assistant.** It compares BM25, LSA and hybrid RRF retrieval over three chunking strategies, measured by Recall@5, MRR and nDCG. Answers are extractive with citations, and it abstains when the evidence is weak. **No LLM is used.**

## Quickstart

Python 3.11 (tested with 3.11.9 on Windows 11).

```bash
git clone https://github.com/punitgauttam/dry-eye-insomnia-detection.git
cd dry-eye-insomnia-detection
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_dataset.py --include-images     # public dataset into data/raw/ (MD5-checked, retries)
python scripts/eda.py --input data/raw/Results.tab   # parsed clinical table used by the app and tests
python scripts/fetch_rag_documents.py                # NEI / MedlinePlus pages for the evidence chat
python scripts/ingest_rag_documents.py
python -m unittest discover -s tests -v              # 13 tests
streamlit run app.py                                 # http://localhost:8501
```

These commands were run from a fresh clone on Windows 11 with Python 3.11.9, and all 13 tests passed.

Full pipeline:

| Stage | Command | Main outputs |
|---|---|---|
| 1. Fetch data | `python scripts/fetch_dataset.py --include-images` | `data/raw/`, [`reports/download_manifest.json`](reports/download_manifest.json) |
| 2a. Tabular EDA | `python scripts/eda.py --input data/raw/Results.tab` then `python scripts/eda_clinical_deep.py` | [`reports/eda_report.html`](reports/eda_report.html), [`reports/eda_plots/`](reports/eda_plots/) |
| 2b. Image EDA + mapping audit | `python scripts/eda_images.py` then `python scripts/validate_image_mapping.py` | [`reports/image_eda_report.html`](reports/image_eda_report.html), [`reports/image_mapping_summary.json`](reports/image_mapping_summary.json) |
| 3a. Single-split baselines | `python scripts/train_clinical_baseline.py` → `python scripts/train_image_baseline.py` → `python scripts/compare_models.py` | [`reports/model_comparison/`](reports/model_comparison/) |
| 3b. ResNet-18 (optional, ~1 h on CPU) | `pip install -r requirements-cnn.txt` then `python scripts/train_image_cnn.py` | [`reports/image_cnn/final_metrics.json`](reports/image_cnn/final_metrics.json) |
| 3c. Nested CV | `pip install -r requirements-cnn.txt -r requirements-experiments.txt` → `python scripts/extract_image_embeddings.py` → `python scripts/nested_cv_experiments.py` | [`reports/experiments.csv`](reports/experiments.csv), [`reports/nested_cv/`](reports/nested_cv/) |
| 3d. Results table | `python scripts/make_results_table.py` | [`reports/results_tables.md`](reports/results_tables.md) |
| 4. RAG build + eval | `python scripts/fetch_rag_documents.py` → `python scripts/ingest_rag_documents.py` → `python scripts/evaluate_rag.py --top-k 5` | [`reports/rag/`](reports/rag/) |

### Full results

#### Nested cross-validation (final protocol)

- **Outer loop:** 5 repeats × StratifiedGroupKFold(5) grouped by participant, seeds 2026–2030, giving 25 outer test folds.
- **Inner loop:** StratifiedKFold(5) on the outer training data only, selecting by mean inner ROC-AUC.
- **Excluded label-defining variables:** OSDI, DEQ-5, first and mean NIKBUT, both osmolarities, and corneal and conjunctival staining.
- **Search space:** 92 configurations: 38 tabular and 54 image.
- **Source:** [`reports/nested_cv/nested_summary.json`](reports/nested_cv/nested_summary.json).

| Nested procedure | Outer ROC-AUC mean ± SD | vs. fixed LR baseline (0.695 ± 0.105), paired | 95% CI | p (corrected) |
|---|---:|---:|---|---:|
| Tabular (38 configs, incl. TabPFN v2, CatBoost, LightGBM, SVM, penalised LR) | 0.660 ± 0.124 | −0.0346 | −0.124 to 0.054 | 0.433 |
| Image (54 configs: frozen embeddings, texture and colour statistics) | 0.545 ± 0.122 | −0.1495 | −0.334 to 0.035 | 0.107 |
| Late fusion, average | 0.592 ± 0.110 | −0.1026 | −0.256 to 0.050 | 0.180 |
| Late fusion, stacked | 0.581 ± 0.112 | −0.1136 | −0.281 to 0.054 | 0.175 |

**Other paired comparisons:**

- Nested image vs. image-statistics LR (0.590 ± 0.113): −0.0444, p = 0.555.
- Nested image vs. ResNet-18, re-run on the ResNet's own 5 participant folds: +0.0325 (95% CI −0.238 to 0.303, p = 0.755, 5 folds).

**What helped and what did not:**

- **Strongest tabular families, descriptive only.** TabPFN v2 averaged 0.723 across its outer folds, and the best L2 logistic regression configuration (C = 0.01) reached 0.725. Because the inner loop chooses among many close configurations, the selected model scored 0.660 on the outer folds, below its 0.749 inner score.
- **Feature engineering did not help.** Adding nine engineered features (redness means and asymmetries, meibography aggregates, a meniscus × blink interaction) gave no gain.
- **Frozen image embeddings did not help.** DINOv2, CLIP and EfficientNet embeddings with PCA did not exceed simple colour statistics.
- **Fusion lowered the score.** Adding the weak image signal to the tabular model reduced AUC.

#### Single 5-fold CV and label leakage (earlier protocol, kept for reference)

These results use one fixed stratified 5-fold split (seed 42) with no tuning. They report pooled out-of-fold AUC, with the per-fold mean ± SD alongside. The ResNet-18 uses StratifiedGroupKFold(5) with a fixed 8 epochs. Source: [`reports/results_tables.md`](reports/results_tables.md).

| Feature set | Leakage status | Model | ROC-AUC (pooled OOF) | Fold mean ± SD | Balanced acc. |
|---|---|---|---:|---:|---:|
| All 19 clinical + symptom variables | **leaky**: includes the DEWS II criteria | Random forest | 0.909 | 0.908 ± 0.056 | 0.823 |
| OSDI + DEQ-5 only | **leaky**: part of the label definition | Gradient boosting | 0.820 | 0.820 ± 0.072 | 0.785 |
| Clinical-8 (used by the app) | partly leaky (osmolarity is a DEWS II marker) | Random forest | 0.688 | 0.689 ± 0.148 | 0.642 |
| Non-criteria clinical (11 variables) | excludes every DEWS II variable | Logistic regression | 0.684 | 0.694 ± 0.167 | 0.644 |
| 24 colour/texture statistics from 4 image slots | image-only | Logistic regression | 0.579 | 0.559 ± 0.139 | 0.587 |
| 396 images, 3 modalities | image-only | ResNet-18 (ImageNet init; layer4 + head fine-tuned) | 0.583 | 0.595 ± 0.110 | 0.511 |
| — | — | Prior-only dummy | 0.479 | — | 0.500 |

An earlier unpublished run reported ResNet-18 ROC-AUC 0.693, but it chose each fold's epoch on that same validation fold. The fixed-epoch protocol above scores 0.583.

#### RAG retrieval

- **Corpus:** 4 documents, chunked three ways: fixed (50 chunks), heading-aware (51 chunks) and sentence-group (51 chunks).
- **Evaluation set:** 10 project-authored questions, 8 answerable and 2 deliberately unanswerable.
- **Query expansion:** hand-written keywords overlap the evaluation questions, so the fair numbers are those with expansion **off**:

| Retrieval (expansion off) | Chunking | Recall@5 | MRR | nDCG@5 | Abstention acc. |
|---|---|---:|---:|---:|---:|
| BM25 | fixed / heading-aware / sentence | 0.8958 / 0.8958 / 0.8958 | 0.9375 / 1.0 / 1.0 | 0.9597 / 0.9835 / 0.9835 | 0.9 |
| LSA (TF-IDF + SVD) | fixed / heading-aware / sentence | 0.8333 / 0.8333 / 0.8333 | 0.9375 / 0.9375 / 0.9375 | 0.9423 / 0.9541 / 0.9541 | 0.9 |
| Hybrid RRF (k = 60) | fixed / heading-aware / sentence | 0.8958 / 0.8333 / 0.8333 | 1.0 / 1.0 / 1.0 | 0.9859 / 0.9859 / 0.9859 | 0.9 |

**Notes on the RAG evaluation:**

- **Abstention is rule-based.** The regex guards match the two unanswerable evaluation questions, so 0.9 abstention accuracy is not evidence of general abstention ability.
- **Known failure.** With expansion off, "How can dry eye be managed?" wrongly abstains in all nine chunking × retrieval combinations.

### Dataset and licence

**Garaszczuk, I. (2025). *Dry eye disease diagnosis based on criteria recommended in Dry Eye Workshop II report*. RepOD, Wrocław University of Science and Technology. [doi:10.18150/TT8JVD](https://doi.org/10.18150/TT8JVD).**

- **Licence.** The RepOD landing page lists CC BY 4.0, while the deposited `Readme.txt` states CC0 1.0. This repo attributes under CC BY 4.0.
- **Contents.** 99 participants, one eye each, with 24 tabular columns. Images: 198 meibography, 99 ocular-redness and 99 tear-meniscus images.
- **Label definition.** Groups were assigned with the TFOS DEWS II protocol: a symptom score (OSDI or DEQ-5) plus a homeostasis marker (NIKBUT, osmolarity or ocular-surface staining).
- **The dataset is not committed.** `scripts/fetch_dataset.py` downloads it and verifies the MD5 checksums.
- **RAG corpus.** Public pages from the [National Eye Institute](https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/dry-eye) and [MedlinePlus](https://medlineplus.gov/ency/article/000426.htm). Their text is re-fetched by the script, not committed. TFOS pages were skipped because their `robots.txt` disallows fetching.

## Repository layout

```
app.py                          Streamlit app (5 tabs)
scripts/
  fetch_dataset.py              download + MD5 verification + extraction
  eda*.py, validate_image_mapping.py   EDA and image-to-participant audit
  compare_models.py             single-split baselines and leakage feature sets
  train_image_cnn.py            ResNet-18, participant-grouped CV
  extract_image_embeddings.py   frozen DINOv2 / CLIP / EfficientNet embeddings
  nested_cv_experiments.py      nested CV, config log, paired tests
  rag_core.py                   chunking, BM25 / LSA / RRF retrieval, extractive answers
  user_journey.py               input validation and inference used by the app
tests/                          unittest suite (pipeline, RAG, Streamlit AppTest)
reports/                        generated metrics, plots and audits (committed)
data/processed/                 RAG manifest + evaluation questions (dataset git-ignored)
docs/assets/, docs/screenshots/ banner, demo GIF, screenshots
requirements*.txt               pinned core, CNN and experiment dependencies
```

## Limitations and next steps

**This is a research prototype, not a diagnostic tool.** Its outputs are uncalibrated and must not be used to diagnose, triage or choose treatment.

**Limitations:**

- **Small n.** There are 99 participants from one site and one device (Oculus Keratograph 5M). There is no external or prospective validation, and fold-to-fold variance is large: outer-fold SDs are about 0.11–0.12.
- **Label leakage.** The label is defined from symptom scores and tear-film tests. Even the non-criteria variables may correlate with the label through clinical pathways.
- **Phone photos are not clinical images.** For personal photos, the app reports only brightness, contrast and red-pixel summaries.
- **Duplicate images.** Exact and near-duplicate images across participants remain an unresolved generalization risk.
- **Tiny RAG evaluation.** There are 4 source pages and 10 self-authored questions, and no clinician review of answers.

**Next steps:**

- **Insomnia detection (future work, not yet implemented).** Add a sleep-quality questionnaire branch (for example, validated insomnia severity scales) and study its relationship with dry-eye symptoms. This needs a dataset that has both measurements.
- **External validation** on an independent cohort, plus duplicate-aware grouping of images.
- **Self-supervised pre-training** on meibography and per-modality CNN evaluation.
- **A better RAG corpus and retriever.** Use a larger, permissively licensed corpus, neural embeddings with a cross-encoder re-ranker, an independently written question set, and learned or calibrated abstention.

## Author

**Punit Kumar Gautam**, MS in Artificial Intelligence, Plaksha University. [![LinkedIn](https://img.shields.io/badge/LinkedIn-Punit%20Gautam-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/punit-gautam-a24575251)

Code is released under the [MIT licence](LICENSE). The dataset has its own terms and is not redistributed here. Public-source page text belongs to NEI and MedlinePlus.
