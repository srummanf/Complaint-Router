<div align="center">

# 📮 Complaint Router NLP

**Read a real consumer-complaint narrative → route it to the right team → attach the insight (sentiment + theme).**

An end-to-end, notebook-driven NLP + ML pipeline over the U.S. Consumer Financial Protection Bureau
complaint database — from raw API pull to a two-stage router with an error analysis and an
ops-facing insight dashboard.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.10-154f5b)
![Jupyter](https://img.shields.io/badge/Jupyter-6%20notebooks-F37626?logo=jupyter&logoColor=white)
![Stage-1 accuracy](https://img.shields.io/badge/stage--1%20accuracy-0.836-2ea44f)
![Data](https://img.shields.io/badge/CFPB%20CCDB-public%20API-informational)

</div>

---

## Table of contents

- [Why this project](#why-this-project)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Running the pipeline](#running-the-pipeline)
- [Using the trained router](#using-the-trained-router)
- [Data](#data)
- [Configuration knobs](#configuration-knobs)
- [Results](#results)
- [Design decisions (developer FAQ)](#design-decisions-developer-faq)
- [Model card](#model-card)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Acknowledgements & data attribution](#acknowledgements--data-attribution)
- [License](#license)

---

## Why this project

Complaint triage in a financial institution is a routing problem: a free-text grievance comes
in, and someone (or something) has to send it to Mortgage Servicing, or Card Services, or the
credit-bureau disputes desk — fast, and correctly, because a misrouted complaint is a
regulatory clock still ticking in the wrong inbox.

The modelling is deliberately not the interesting part. The interesting part is the **data**:
real people writing under stress, with typos (`morgage`, `forclosure`), run-on sentences, and
CFPB's own `XXXX` / `XX/XX/XXXX` PII redactions baked into the text. That is what production
text actually looks like, and it is why this repo leans on **per-lane recall**, honest
**error analysis**, and a frank section on the **accuracy ceiling** rather than a single
leaderboard number.

Everything is built on the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
via the free, public [CCDB5 API](https://cfpb.github.io/ccdb5-api/) — no key, 13.8M+
complaints back to 2011, updated daily.

---

## Highlights

- **Two-stage hierarchical router** — a coarse *lane* classifier, plus a *department*
  sub-router that fires only inside the `Loans` lane (mirrors how real triage escalates).
- **Cursor-paginated ingest** — `search_after` chaining against the CCDB5 API, with a
  documented note on the `frm`-offset trap that silently returns page 1 forever.
- **Full classical NLP preprocessing** — cleaning → NLTK tokenization → stop-word removal →
  **POS-aware WordNet lemmatization**, plus near-duplicate collapse to stop train/test leakage.
- **Word ⊕ character n-gram TF-IDF** — `char_wb` 3–5-grams absorb the corpus's constant
  misspellings that break a pure word model.
- **Model bake-off** — C-tuned Linear SVM vs. Logistic Regression (OvR) vs. ComplementNB vs.
  Random Forest (LSA-reduced), scored on a held-out split; the winner is persisted as prod.
- **Sentiment (VADER)** and **topic modelling (LDA, 10 topics)** as first-class *insight*
  outputs — surfaced in a per-lane dashboard, deliberately **not** used as classifier features.
- **`route_complaint()`** — a single call: `raw text → lane → (department) → confidence +
  sentiment + dominant theme`.
- **Reproducible** — fixed `RANDOM_SEED = 42` everywhere; every stage caches its artifacts so
  downstream notebooks don't recompute.

---

## Architecture

```
                     ┌──────────────────────────────┐
   raw complaint ───▶│  clean · collapse redactions │
      narrative      └──────────────┬───────────────┘
                                    │
                        word ⊕ char TF-IDF (fitted, 140k dims)
                                    │
                     ┌──────────────▼───────────────┐
       STAGE 1       │   Linear SVM  (C = 0.1)       │
    lane classifier  │   6 classes                  │
                     └──────────────┬───────────────┘
                                    │
              ┌─────────────────────┼───────────────────────────┐
              │                     │                           │
        lane = "Loans"        lane ∈ {Mortgage,           (done — lane is
              │                Cards, Deposits,            the routing target)
              │                Money Movement,
              ▼                Reporting & Collections}
   ┌────────────────────┐
   │   STAGE 2           │   Student Loan Servicing · Auto Finance
   │  Loans sub-router   │   Short-Term Lending · Consumer Lending
   │  Linear SVM, 4-way  │
   └────────────────────┘

  side channels (insight, not features):
    VADER sentiment  ──▶ per-lane "how angry is this queue" signal
    LDA topic weights ──▶ dominant theme label per complaint
```

**Lanes (stage 1, 6 classes):** `Reporting & Collections`, `Cards`, `Deposits`, `Mortgage`,
`Money Movement`, `Loans`.

`product → lane / department` is a first-match-wins keyword config (`LANE_RULES` /
`DEPARTMENT_RULES` in `01`), not a hard-coded product list — CFPB has renamed its `product`
taxonomy several times and a keyword router tolerates that, the way a real config has to.

Credit-reporting and debt-collection narratives overlap too much to separate reliably
(a collection account *is* the thing people dispute on their report), so they are one lane
by default (`MERGE_REPORTING_COLLECTIONS = True`).

---

## Pipeline

```
00  fetch        CCDB5 API ──cursor-paginated (search_after)──▶ data/raw/<product>.csv
01  preprocess   clean · tokenize · stop-word · POS-aware lemmatize · near-dup dedupe
                 · product→lane+department labels · stratified 70/15/15 split
                                                    ──▶ data/processed/{train,val,test}.csv
02  features     EDA by lane (balance · length · redaction density · word clouds)
                 TF-IDF: word 1–2 gram (80k) ⊕ char_wb 3–5 gram (60k), fit on train
                                                    ──▶ models/tfidf_vectorizer.joblib
                                                    ──▶ data/processed/tfidf_{split}.npz
03  sentiment    VADER compound/pos/neu/neg per complaint (on narrative_clean)
                                                    ──▶ data/processed/sentiment_{split}.csv
04  topics       LatentDirichletAllocation(10) over the lemma corpus
                 top terms per topic · topic×lane heatmap · dominant topic per complaint
                                                    ──▶ models/lda_model.joblib (+ count vec)
                                                    ──▶ data/processed/doctopic_{split}.npy
05  classify     bake-off: Linear SVM (C-tuned) · LogReg (OvR) · ComplementNB · Random Forest
                 confusion matrix · per-lane recall · misrouted-example error analysis
                 stage-2 Loans sub-router · end-to-end held-out test score
                 route_complaint() demo · per-lane insight dashboard
                                                    ──▶ models/complaint_router*.joblib
```

Notebooks `02`–`05` read the artifacts written by earlier stages, so **`01` must run first**.

---

## Repository layout

```
complaint router nlp/
├── notebooks/
│   ├── 00_fetch_data.ipynb          # CFPB API  → data/raw/*.csv
│   ├── 01_preprocessing.ipynb       # clean · lemmatize · label · split
│   ├── 02_features_eda.ipynb        # EDA + word⊕char TF-IDF
│   ├── 03_sentiment.ipynb           # VADER sentiment
│   ├── 04_topic_modeling_lda.ipynb  # LDA (10 topics)
│   └── 05_classification.ipynb      # bake-off · 2-stage router · demo · dashboard
├── data/
│   ├── raw/                         # per-product CFPB pulls        (git-ignored, ~140 MB)
│   └── processed/                   # splits + cached features      (git-ignored, ~490 MB)
├── models/                          # fitted estimators             (*.joblib git-ignored)
│   └── distilbert_checkpoints/      # reserved for the transformer stretch goal
├── requirements.txt
└── README.md
```

`data/` and `models/*.joblib` are git-ignored — they are all regenerable by running the
notebooks. Only source (`notebooks/`, `requirements.txt`, `README.md`) is tracked.

---

## Quickstart

**Prerequisites:** Python 3.12, ~2–3 GB free RAM for the modelling notebooks, an internet
connection for the first data pull.

```bash
# 1. environment
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt

# 2. NLTK corpora (one-off)
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 \
    averaged_perceptron_tagger averaged_perceptron_tagger_eng vader_lexicon

# 3. register the venv as a Jupyter kernel  (the notebooks expect this exact name)
python -m ipykernel install --user --name complaint-router-venv --display-name complaint-router-venv

# 4. launch
jupyter notebook            # or: jupyter lab
```

Then open `notebooks/00_fetch_data.ipynb` and **Run All**, top to bottom, `00` → `05`.
Select the **`complaint-router-venv`** kernel in each notebook (the default `python3` kernel
will not have `nltk` / `wordcloud`).

### Headless (CI / batch)

```bash
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name=complaint-router-venv "$nb"
done
```

On a memory-constrained machine, run them **one at a time** rather than in a single loop
(see [Troubleshooting](#troubleshooting)).

---

## Running the pipeline

| # | Notebook | ~Runtime\* | Produces |
|---|---|---|---|
| 00 | `00_fetch_data` | ~10–15 min (network) | `data/raw/<product>.csv` — ~105k complaints, `MAX_PER_CLASS = 6000` per product |
| 01 | `01_preprocessing` | ~15–20 min (lemmatization) | `data/processed/{train,val,test}.csv` — ~32k / 6.8k / 6.8k rows, 6 balanced lanes |
| 02 | `02_features_eda` | ~3–5 min | `models/tfidf_vectorizer.joblib`, `data/processed/tfidf_{split}.npz` |
| 03 | `03_sentiment` | ~2 min | `data/processed/sentiment_{split}.csv` |
| 04 | `04_topic_modeling_lda` | ~5–10 min | `models/lda_model.joblib`, `models/lda_count_vectorizer.joblib`, `data/processed/doctopic_{split}.npy`, `data/processed/lda_topic_terms.csv` |
| 05 | `05_classification` | ~10–15 min | `models/complaint_router*.joblib` + all reports/plots inline |

\* Wall-clock on a mid-range laptop CPU with the venv kernel. The lemmatization pass in `01`
and the SVM `C` grid in `05` dominate.

After the first successful `00`, set `FORCE_REFETCH = False` in that notebook to reuse the
`data/raw/` cache instead of re-pulling from the API.

---

## Using the trained router

The notebooks define `route_complaint()` inline. To use the persisted model outside Jupyter,
load the three artifacts and reproduce the ~20 lines of inference:

```python
import re
import numpy as np
import joblib

vectorizer = joblib.load("models/tfidf_vectorizer.joblib")   # word ⊕ char FeatureUnion
lane_svm   = joblib.load("models/complaint_router.joblib")    # stage 1 (tuned Linear SVM)
loan_svm   = joblib.load("models/complaint_router_loans.joblib")  # stage 2

_REDACT = re.compile(r"X{2,}", re.IGNORECASE)

def _clean(text: str) -> str:
    text = _REDACT.sub(" __REDACTED__ ", str(text))
    return re.sub(r"\s+", " ", text).strip()

def _softmax_margin(model, X):
    m = np.atleast_1d(model.decision_function(X)[0])
    e = np.exp(m - m.max())
    return e / e.sum()

def route(text: str) -> dict:
    X = vectorizer.transform([_clean(text)])
    p = _softmax_margin(lane_svm, X)
    lane = lane_svm.classes_[int(p.argmax())]
    out = {"lane": lane, "confidence": round(float(p.max()), 3), "department": lane}
    if lane == "Loans":
        q = _softmax_margin(loan_svm, X)
        out["department"] = loan_svm.classes_[int(q.argmax())]
        out["confidence"] = round(float(q.max()), 3)
    return out

route("the dealership added gap insurance to my auto loan without telling me and my payment is higher")
# {'lane': 'Loans', 'department': 'Auto Finance', 'confidence': 0.79}
```

> **Note on `confidence`:** `LinearSVC` does not emit calibrated probabilities. The value
> above is a softmax over one-vs-rest decision-function margins — a useful *ordering* signal
> for review queues, not a true probability. Wrap the estimator in
> `CalibratedClassifierCV` if you need real probabilities.

---

## Data

### Source

CFPB Consumer Complaint Database, via the CCDB5 search API
(`GET https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/`).
Only complaints **with a consumer narrative** (`has_narrative=true`) are pulled — the
free-text field is the whole point. `00_fetch_data` discovers the current product categories
from an aggregation query, then pulls a capped, stratified sample per category with
`search_after` cursor pagination, caching each product to its own CSV.

> ⚠️ **The `frm` pagination trap.** The API's `frm` offset is a no-op past page 1 on its own
> — every request just returns page 1 again unless paired with the `search_after` cursor from
> the previous response's `_meta.break_points`. A naive `frm += size` loop silently produces
> thousands of duplicate rows. `00` does this correctly and asserts the resulting
> duplicate-narrative ratio is < 50%.

### `data/processed/{train,val,test}.csv` schema

| Column | Type | Notes |
|---|---|---|
| `complaint_id` | int | CFPB primary key |
| `product`, `sub_product`, `issue` | str | CFPB taxonomy (source of the labels) |
| `date_received`, `state`, `company` | str | metadata, not used by the model |
| `lane` | str | **stage-1 target** — 1 of 6 |
| `department` | str | **stage-2 target** — fine team (only used within `Loans`) |
| `narrative` | str | original complaint text |
| `narrative_clean` | str | light normalization only — redaction runs collapsed to `__REDACTED__` / `__REDACTED_DATE__`, whitespace collapsed; **case & punctuation kept**. Feeds TF-IDF and VADER. |
| `lemmas` | str | fully processed — lowercase, non-alpha stripped, stop-words removed, POS-aware WordNet lemmas, space-joined. Feeds **LDA only**. |
| `word_count`, `char_count`, `redaction_count` | int | derived features for EDA |

### Intermediate artifacts

| File | Written by | Read by | Contents |
|---|---|---|---|
| `data/processed/{split}.csv` | 01 | 02–05 | labelled + preprocessed splits |
| `models/tfidf_vectorizer.joblib` | 02 | 05 | fitted word ⊕ char `FeatureUnion` |
| `data/processed/tfidf_{split}.npz` | 02 | 05 | sparse TF-IDF matrices (`float32`, ~140k cols) |
| `data/processed/sentiment_{split}.csv` | 03 | 05 | VADER scores, **row-aligned** with the split CSV |
| `models/lda_model.joblib`, `models/lda_count_vectorizer.joblib` | 04 | 05 | LDA + its `CountVectorizer` |
| `data/processed/doctopic_{split}.npy` | 04 | 05 | dense doc–topic weight matrices (N × 10) |
| `data/processed/lda_topic_terms.csv` | 04 | 05 | top 12 terms per topic |
| `models/complaint_router.joblib` | 05 | you | **prod model** — the bake-off winner (currently the tuned Linear SVM, stage 1) |
| `models/complaint_router_loans.joblib` | 05 | you | stage-2 `Loans` sub-router |
| `models/complaint_router_{svm,logreg,rf}.joblib` | 05 | — | individual bake-off contestants, for inspection |

---

## Configuration knobs

| Knob | Notebook | Default | Effect |
|---|---|---|---|
| `MAX_PER_CLASS` | `00` | `6000` | rows pulled per CFPB `product` (API hard-caps at 10k) |
| `FORCE_REFETCH` | `00` | `True` | re-pull from the API vs. reuse the `data/raw/` cache |
| `MAX_PER_LANE` | `01` | `8000` | down-sample cap per lane, applied **before** lemmatization |
| `MERGE_REPORTING_COLLECTIONS` | `01` | `True` | fold `Credit Reporting` + `Debt Collection` into one lane |
| `MIN_NARRATIVE_CHARS` | `01` | `20` | drop near-empty narratives |
| `USE_CHAR_NGRAMS` | `02` | `True` | add the `char_wb` 3–5-gram block to the TF-IDF union (~2× peak memory) |
| `N_TOPICS` | `04` | `10` | LDA topic count |
| `C` grid | `05` | `[0.02 … 1.0]` | Linear SVM regularization search (chosen on val macro-F1) |
| `RANDOM_SEED` | all | `42` | reproducibility |

---

## Results

Dataset: 6 lanes, `MAX_PER_LANE = 8000` → **31,829 train / 6,820 val / 6,821 test**,
near-balanced (~5,600 rows/lane; `Mortgage` 4,199). Features: TF-IDF word 1–2-grams (80k) ⊕
`char_wb` 3–5-grams (60k), fit on train only.

_Validation split (6,820 rows) unless noted, from `05_classification.ipynb`.
`C` chosen on val over the grid `[0.02 … 1.0]`; best `C = 0.1`._

| Model (stage 1) | Accuracy | Macro F1 | Weighted F1 | Notes |
|---|---|---|---|---|
| **TF-IDF + Linear SVM** | **0.833** | **0.837** | **0.833** | goes to prod; **test: 0.836 acc / 0.84 macro-F1** |
| TF-IDF + Logistic Regression (OvR) | 0.827 | 0.831 | 0.827 | `liblinear`, one-vs-rest |
| TF-IDF + ComplementNB | 0.773 | 0.776 | 0.771 | cheap baseline |
| TF-IDF (LSA-160) + Random Forest | 0.763 | 0.769 | 0.764 | SVD reduction; weakest on sparse text |
| Loans sub-router (stage 2, 4-way) | 0.846 | 0.84 | 0.846 | within the `Loans` lane only |
| **End-to-end (stage 1 → stage 2)** | **0.816** | — | — | composed label vs. true fine label, held-out test |

**Per-lane recall (SVM, val):** Mortgage `0.94` · Reporting & Collections `0.86` ·
Loans `0.84` · Money Movement `0.83` · **Cards `0.79` · Deposits `0.76`**.

### On the accuracy ceiling

Stage 1 tops out around **0.84** because the `Cards` / `Deposits` / `Money Movement` cluster
is not cleanly separable — a Cash App dispute, a debit-card problem on a checking account, a
prepaid-card issue all get filed by consumers under whichever CFPB `product` felt right, so
the **labels themselves disagree**, not just the model. `Mortgage`, `Loans` and
`Reporting & Collections` each clear 0.84–0.94.

Getting the headline number to **≥ 0.90** means one of:

1. **Collapse the cluster** — `Cards` + `Deposits` + `Money Movement` → one `Banking &
   Payments` lane (→ 4 lanes). Projected ~0.91–0.93. Still a useful router, just coarser at
   the top. One line in `LANE_RULES` + a re-run.
2. **Transformer fine-tune** — DistilBERT / RoBERTa on the 6 lanes → ~0.88–0.91, at the cost
   of hours of CPU (or a GPU) and ≥ 4 GB RAM. Checkpoint dir reserved at
   `models/distilbert_checkpoints/`.

### Progression

| Setup | Stage-1 accuracy |
|---|---|
| 11 fine departments · word-only · lemma features | 0.77 |
| 7 coarse lanes · word-only | 0.82 |
| **6 lanes** (reporting + collections merged) · **word ⊕ char n-grams** · tuned `C` | **0.836** |

### Insight dashboard (`05`)

Mean VADER sentiment and dominant LDA theme per lane. `Money Movement` fields the angriest
narratives (mean compound ≈ −0.35). Themes line up with lanes without ever seeing the label:
mortgage → escrow / foreclosure / servicer; reporting → dispute / FCRA / inaccurate;
deposits → check / fee / overdraft.

---

## Design decisions (developer FAQ)

**Why TF-IDF on `narrative_clean` and not the `lemmas`?**
Lemmatization plus non-alpha stripping throws away signal a linear classifier leans on —
`$2,700`, `APR`, `co-signer`, `chapter 7`, and the *density* of redaction tokens (which
varies by product). Lemmatization rarely helps linear text models and usually hurts. The
`lemmas` column exists only to keep LDA topics readable.

**Why character n-grams?**
The corpus is full of misspellings — `morgage`, `forclosure`, `reposession`, `refinanace`.
A pure word model treats each as an OOV token. `char_wb` 3–5-grams match the shared subword
skeleton and are robust to it. Worth ~1–2 points here; the cost is roughly doubled peak
memory during `fit`, hence the `USE_CHAR_NGRAMS` switch.

**Why two stages instead of one flat classifier over all departments?**
The coarse lanes are separable (~0.84); the fine departments are not, from a single flat
model — an 11-way classifier scored 0.77 and its macro-F1 was dragged down by tiny,
ambiguous classes. Hierarchy lets stage 1 be accurate and lets stage 2 specialize on a
homogeneous subset (`Loans`), and it matches how a real triage desk escalates.

**Why Linear SVM over Random Forest (the brief asked for both)?**
Text features are high-dimensional and sparse — exactly where linear models shine and where
tree ensembles struggle. Random Forest needs dense, low-dimensional input, so its TF-IDF is
first LSA-reduced to 160 components (only ~19% variance retained). It trails the SVM by
~7 points and is kept purely as a documented contrast.

**Why aren't sentiment and LDA topics used as features?**
They were tried — `sent_compound` plus 10 topic weights stacked onto the TF-IDF matrix.
Eleven dense columns beside 140k sparse dimensions moved validation accuracy by < 0.1 point,
and the topic weights are collinear with the labels in a way that would not generalize.
They earn their place as **insight outputs**, not inputs.

**Why report per-lane recall so prominently?**
A router that silently never predicts one lane can still post high overall accuracy on an
imbalanced set. Per-lane recall is the actual SLA — "what fraction of Mortgage complaints
reach the Mortgage desk" — so it is the headline chart in `05`, sorted worst-first.

**Why a keyword `product → lane` map instead of a lookup table?**
CFPB has restructured its `product` taxonomy repeatedly since 2011 (e.g. *Credit reporting*
→ *Credit reporting, credit repair services, or other personal consumer reports*). A
first-match-wins keyword config tolerates renames and reads like a real router config that
has to survive upstream churn.

**Why cap per lane / per product?**
Raw category volumes span three orders of magnitude (credit reporting has ~1.7M narratives,
*Other financial service* has ~290). Uncapped, one lane dominates and the classifier learns
the prior instead of the language. Capping + `class_weight="balanced"` keeps every lane
learnable.

---

## Model card

| | |
|---|---|
| **Task** | Multiclass text classification — 6 routing lanes (stage 1) + conditional 4-way department classification within `Loans` (stage 2). |
| **Input** | A single consumer-complaint narrative, English free text. |
| **Output** | `lane`, optional `department`, an uncalibrated confidence, plus attached VADER sentiment and dominant LDA theme. |
| **Training data** | ~32k CFPB complaints (2011–2026) that have a consumer narrative; stratified by lane; exact and near-duplicate narratives removed. |
| **Metrics** | Stage-1 held-out test: accuracy **0.836**, macro-F1 **0.84**. End-to-end (with stage 2): **0.816**. |
| **Known limitations** | (1) Label noise in the `Cards` / `Deposits` / `Money Movement` cluster caps stage-1 accuracy near 0.84. (2) English only. (3) Trained on complaints that *have* narratives — a self-selected sub-population. (4) The department taxonomy is a plausible simulation, not a real CFPB org chart. (5) Confidence is a margin softmax, not a probability. |
| **Intended use** | Triage assistance and complaint analytics — surfacing a suggested lane and a batch-level view. **Not** for automated decisions that affect a consumer without human review. |
| **Out of scope** | Legal/eligibility determinations; PII extraction; anything treating the `confidence` score as a calibrated probability. |

---

## Troubleshooting

| Symptom | Cause & fix |
|---|---|
| `ModuleNotFoundError: No module named 'nltk'` when a cell runs | Wrong kernel. Select **`complaint-router-venv`** (Kernel ▸ Change Kernel). The global `python3` kernel does not have the project deps. |
| Kernel dies at the **import cell** / a notebook run is killed with no traceback | Out of RAM. The modelling notebooks need ~2–3 GB free; a kernel needs ~0.4–1 GB just to import `pandas`/`sklearn`. Close other memory-heavy apps and retry. The notebooks are already written lean (`float32` matrices, `usecols` on CSV reads, capped `n_jobs`, `compress=3` dumps). |
| Running **all six notebooks in one shell loop** gets killed ~30 min in | Some environments cap long-lived background jobs. Run notebooks **one at a time**; `01` alone is ~15–20 min. |
| `04` / LDA is very slow | Reduce `N_TOPICS`, or lower `MAX_PER_LANE` in `01` and re-run from there. |
| `route_complaint()` returns low confidence (0.2–0.5) | Expected. `LinearSVC` margins are not probabilities; the softmax is a rough proxy. Use `CalibratedClassifierCV` for real probabilities. |
| I need the fine department for a **non-`Loans`** lane | Not modelled — only `Loans` is sub-routed. Add entries to `DEPARTMENT_RULES` and a sibling sub-router in `05`. |
| `00` produces mostly duplicate rows | The `search_after` cursor chain broke for a category. Inspect one raw API response; check `_meta.break_points`. The built-in assertion should have caught this. |
| First `00` run is slow / rate-limited | Normal — it is a live API pull of ~105k records with a polite `time.sleep(0.15)` between pages. Set `FORCE_REFETCH = False` afterwards. |

---

## Roadmap

- [ ] **4-lane merge** (`Banking & Payments`) as a config flag → clears the 0.90 target.
- [ ] **DistilBERT fine-tune** path (`models/distilbert_checkpoints/` reserved) with a
      SVM-baseline comparison table.
- [ ] **Calibrated probabilities** — wrap the prod estimator in `CalibratedClassifierCV` and
      expose a real `p(lane)`.
- [ ] **Sub-routers for `Cards` / `Deposits` / `Reporting & Collections`** so every lane has
      a fine department.
- [ ] **Package `route_complaint()`** as an importable module + a small CLI (`python -m
      complaint_router "<text>"`).
- [ ] **Date-windowed fetch** to break the API's 10k-per-product `frm` ceiling and pull a
      larger, time-balanced sample.
- [ ] **`pyLDAvis`** interactive topic view in `04`.
- [ ] **CI** — `nbconvert --execute` smoke test on a tiny fixture sample.

---

## Contributing

The **notebooks are the source of truth**. When changing the pipeline:

1. Keep cells **idempotent** and ordered — a clean "Restart & Run All" on the
   `complaint-router-venv` kernel must succeed end-to-end.
2. Respect the artifact contract — if you change what a notebook *writes*, update every
   downstream reader and the [Intermediate artifacts](#intermediate-artifacts) table.
3. Preserve `RANDOM_SEED = 42` and the stratified-split logic so results stay comparable.
4. Before committing, restart and run the notebook so outputs match the code. Large binary
   outputs (plots) are fine to keep; multi-MB embedded data is not.
5. `data/` and `models/*.joblib` stay git-ignored — never commit regenerable artifacts.

---

## Acknowledgements & data attribution

Complaint data © **Consumer Financial Protection Bureau**, retrieved via the public
[Consumer Complaint Database API](https://cfpb.github.io/ccdb5-api/). This project is not
affiliated with, sponsored by, or endorsed by the CFPB. The internal "department" taxonomy
is a simulation for demonstration and does not represent any real organization.

Built with [scikit-learn](https://scikit-learn.org/), [NLTK](https://www.nltk.org/)
(incl. the VADER sentiment lexicon), [pandas](https://pandas.pydata.org/),
[matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/), and
[wordcloud](https://github.com/amueller/word_cloud).

---

## License

No license is set on the code yet — treat it as "all rights reserved" until a `LICENSE` file
is added (MIT is the intended choice). The underlying complaint data is U.S. Government work
in the public domain, subject to the CFPB attribution above.
