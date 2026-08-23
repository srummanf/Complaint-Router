# Complaint Router NLP

Read a real consumer complaint narrative and predict which product category / internal
department it should route to.

Trained on the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
via the free, public [CCDB5 API](https://cfpb.github.io/ccdb5-api/) (no key required,
13.8M+ complaints back to 2011, updated daily). The interesting part isn't the model —
it's the data: real people writing under stress, with typos, run-ons, and CFPB's own
`XXXX` / `XX/XX/XXXX` redactions. That's what production text actually looks like, and
it's why per-class recall (not overall accuracy) is the metric that matters on an
imbalanced label set like this.

## Stack

`requests` (data fetch) → TF-IDF + Linear SVM (baseline) → DistilBERT (optional stretch
goal) → per-class recall as the headline metric.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
jupyter notebook
```

Then open `notebooks/complaint_router.ipynb` and run top to bottom.

The first run fetches and caches a stratified sample (~100k–200k complaints with
narratives) from the CFPB API into `data/raw/`. This can take a while — subsequent runs
reuse the cache instead of re-fetching. Fetching a small sample first (drop
`TARGET_SAMPLE_SIZE` down) is a good way to sanity-check the API call shape before
committing to the full pull.

## What's in the notebook

1. **Setup & config** — API constants, sample size, `PRODUCT_TO_DEPARTMENT` routing map.
2. **Fetch** — pulls complaints with narratives from the CFPB API, stratified across
   product categories, cached to disk.
3. **Clean & label** — drops empty narratives, normalizes redaction tokens, maps each
   complaint's `product` to a simulated internal department, stratified train/val/test
   split.
4. **Baseline model** — TF-IDF + Linear SVM, evaluated with a full classification report,
   confusion matrix, and a per-class recall bar chart.
5. **Error analysis** — real misrouted narratives for the worst-performing categories.
6. **Stretch (optional)** — DistilBERT fine-tune on a smaller subset, compared against
   the SVM baseline. Skippable; the rest of the notebook doesn't depend on it.
7. **Routing demo** — `route_complaint(text)` on a handful of hand-written messy example
   complaints.

## Results

_Fill in after training:_

| Model | Macro F1 | Worst-class recall | Notes |
|---|---|---|---|
| TF-IDF + Linear SVM | — | — | |
| DistilBERT (stretch) | — | — | |

## Data attribution

Complaint data © Consumer Financial Protection Bureau, via the public
[Consumer Complaint Database API](https://cfpb.github.io/ccdb5-api/). This project is
not affiliated with or endorsed by the CFPB.
