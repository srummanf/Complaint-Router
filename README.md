# Complaint Router NLP

An end-to-end NLP + ML system that reads a real consumer-complaint narrative and (a) routes
it to the right internal team and (b) attaches analytic insight — sentiment and theme.

Built on the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
via the free, public [CCDB5 API](https://cfpb.github.io/ccdb5-api/) (no key required,
13.8M+ complaints back to 2011, updated daily). The interesting part isn't the model — it's
the data: real people writing under stress, with typos, run-ons, and CFPB's own `XXXX` /
`XX/XX/XXXX` redactions. That's what production text actually looks like.

## Routing design — two stages

Real complaint triage is hierarchical, and a linear model is only *accurate* at the coarse
level, so the router is two stages:

1. **Stage 1 — lane.** One of 6 coarse lanes: `Reporting & Collections`, `Cards`,
   `Deposits`, `Mortgage`, `Money Movement`, `Loans`. (Credit-reporting and debt-collection
   narratives overlap too much to separate reliably — collection accounts *are* what people
   dispute on their reports — so they're one lane.)
2. **Stage 2 — department.** Only for the `Loans` lane, a second SVM splits it into
   `Student Loan Servicing`, `Auto Finance`, `Short-Term Lending`, `Consumer Lending`.

`product` → lane/department is a keyword-match config (`LANE_RULES` / `DEPARTMENT_RULES` in
`01`), so it tolerates CFPB's periodic taxonomy renames.

## Pipeline

```
00 fetch      CFPB API  ──cursor-paginated (search_after)──▶  data/raw/*.csv
01 preprocess clean · tokenize · stop-word · POS-aware lemmatize · dedupe · lane+dept labels
                                                              ──▶ data/processed/{train,val,test}.csv
02 features   EDA by lane  +  TF-IDF word(1–2) ⊕ char_wb(3–5) union on narrative_clean
                                                              ──▶ models/tfidf_vectorizer.joblib
03 sentiment  VADER compound score per complaint (insight only) ──▶ data/processed/sentiment_*.csv
04 topics     LDA (10 topics) over the lemma corpus (insight only) ──▶ models/lda_model.joblib
05 classify   bake-off: Linear SVM (C-tuned) · LogReg · ComplementNB · Random Forest
              → confusion matrix · per-lane recall · error analysis
              → Loans sub-router · end-to-end test score
              → route_complaint()  ·  per-lane insight dashboard
```

Feature notes: the TF-IDF is built on `narrative_clean` (light cleaning), **not** the
lemmas — lemmatization strips signal a linear model wants (`$2,700`, `APR`, redaction
density). The `char_wb` 3–5-gram block absorbs the corpus's constant misspellings
(`morgage`, `forclosure`). Lemmas are used only by the LDA in `04`. Sentiment and topic
weights are **insight outputs**, not classifier features — a few dense columns next to tens
of thousands of TF-IDF dims moved the needle by nothing.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 \
    averaged_perceptron_tagger averaged_perceptron_tagger_eng vader_lexicon
```

Run the notebooks in order, `00` → `05`, on the `complaint-router-venv` Jupyter kernel.
`00_fetch_data.ipynb` pulls a capped, stratified sample (`MAX_PER_CLASS = 6000` per product,
~105k complaints) into `data/raw/` — a few minutes against the live API; set
`FORCE_REFETCH = False` afterward to reuse the cache. `02`–`05` read artifacts written by
earlier stages, so `01` must run first. `01`'s lemmatization pass is the slow step (~15–20
min); everything else is a few minutes each.

Key knobs: `MERGE_REPORTING_COLLECTIONS` and `MAX_PER_LANE` in `01`; `USE_CHAR_NGRAMS` in
`02`; the `C` grid in `05`.

## Results

Dataset: 6 lanes, `MAX_PER_LANE = 8000` → 31,829 train / 6,820 val / 6,821 test, near-balanced
(~5,600 rows/lane; Mortgage 4,199). Features: TF-IDF word 1–2-grams (80k) ⊕ char_wb 3–5-grams
(60k), fit on train.

_Validation split (6,820 rows) unless noted, from `05_classification.ipynb`. `C` chosen on
val over the grid `[0.02 … 1.0]`; best `C = 0.1`._

| Model (stage 1) | Accuracy | Macro F1 | Weighted F1 | Notes |
|---|---|---|---|---|
| **TF-IDF + Linear SVM** | **0.833** | **0.837** | **0.833** | goes to prod; **test: 0.836 acc / 0.84 macro-F1** |
| TF-IDF + Logistic Regression (OvR) | 0.827 | 0.831 | 0.827 | liblinear, one-vs-rest |
| TF-IDF + ComplementNB | 0.773 | 0.776 | 0.771 | cheap baseline |
| TF-IDF (LSA-160) + Random Forest | 0.763 | 0.769 | 0.764 | SVD reduction; weakest on sparse text |
| Loans sub-router (stage 2, 4-way) | 0.846 | 0.84 | 0.846 | within the `Loans` lane only |
| **End-to-end (stage 1 → stage 2)** | **0.816** | — | — | composed label vs. true fine label, held-out test |

Per-lane recall (SVM, val): Mortgage 0.94 · Reporting & Collections 0.86 · Loans 0.84 ·
Money Movement 0.83 · **Cards 0.79 · Deposits 0.76**.

**On the accuracy ceiling.** Stage-1 tops out around 0.84 because the `Cards` / `Deposits` /
`Money Movement` cluster is not cleanly separable — a Cash App dispute, a debit-card problem
on a checking account, a prepaid-card issue all get filed by consumers under whichever CFPB
product felt right, so the *labels* disagree, not just the model. Mortgage, Loans and
Reporting & Collections each clear 0.84–0.94. Getting the headline number to ≥ 0.90 means
either collapsing that cluster into one `Banking & Payments` lane (→ 4 lanes, ~0.91–0.93) or
a transformer fine-tune (~0.88–0.91 on the 6 lanes).

Progression: 11 fine departments, word-only, lemma features → **0.77**; 7 coarse lanes,
word-only → **0.82**; 6 lanes (reporting+collections merged), word + char n-grams, tuned `C`
→ **0.836**.

Insight side (`05` dashboard): mean VADER sentiment and dominant LDA theme per lane —
`Money Movement` fields the angriest narratives (−0.35); themes line up with lanes (mortgage
→ escrow/foreclosure, reporting → dispute/FCRA/inaccurate, deposits → check/fee/overdraft).

## Data attribution

Complaint data © Consumer Financial Protection Bureau, via the public
[Consumer Complaint Database API](https://cfpb.github.io/ccdb5-api/). This project is not
affiliated with or endorsed by the CFPB.
