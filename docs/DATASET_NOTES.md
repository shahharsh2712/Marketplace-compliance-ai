# Raw dataset: `data/raw/dataset/train.csv`

## What this file is

| Property | Value |
|----------|--------|
| **Size** | ~1.58 GB on disk |
| **Rows** | **2,249,698** listings (+ header) |
| **Columns** | 6 |
| **Source (likely)** | [Amazon ML Challenge](https://github.com/search?q=Amazon+ML+Challenge+PRODUCT_LENGTH) — predict **package/product length** from catalog text |

This is **real Amazon-style product catalog text**, not a Trust & Safety labeled dataset.

### Columns

| Column | Role for moderation project |
|--------|------------------------------|
| `PRODUCT_ID` | Unique ID — use as `listing_id` |
| `TITLE` | Primary text → `title` |
| `BULLET_POINTS` | Pipe/bracket-separated feature list → part of `description` |
| `DESCRIPTION` | Often empty (~52% in a 50k sample) → part of `description` |
| `PRODUCT_TYPE_ID` | Numeric category code (~4,800+ types) → `category` (opaque without external mapping) |
| `PRODUCT_LENGTH` | **Regression target (mm)** — ignore for moderation unless you reuse it for “suspicious dimension” experiments |

### Text quality (50k-row sample)

| Stat | Value |
|------|--------|
| Empty `DESCRIPTION` | ~51.7% |
| Empty `BULLET_POINTS` | ~37.1% |
| Avg `TITLE` length | ~87 chars |
| Avg combined text length | ~708 chars |

**Recommendation:** Build model text as  
`title + " " + bullet_points + " " + description`  
and drop rows only if **all three** are empty (rare).

---

## Critical: there are NO policy labels

You cannot train a moderation classifier directly on `PRODUCT_LENGTH` or `PRODUCT_TYPE_ID` as “violation” labels.

For Phase 1 you need **`label`** from:

1. **Manual labeling** on a stratified sample (best quality, slow)
2. **Rule-based weak labels** on a subset (fast, noisy — see below)
3. **Merge** with a separate labeled set (toxic/scam/fraud Kaggle sets) + this catalog for volume of `safe` examples

---

## Naive keywords on this catalog are misleading

On the first **200,000** rows, crude substring rules over-count violations:

| Weak rule bucket | Hit rate | Problem |
|------------------|----------|---------|
| `counterfeit` keywords | 0.33% | “Fake flowers”, “replica mini guitar” (licensed) |
| `weapon` keywords | 0.73% | “Steak knife set”, “Gun Values” book |
| `drugs` / `scam` | &lt;0.01% | Almost no true positives |

**Example false positives**

- “Artificial … **Fake** Flowers” → not counterfeit goods  
- “**Replica** … Mini Guitar” (licensed) → not policy violation  
- “Flatware … **Knife**” → kitchenware, not weapons policy  

So: use this dataset for **realistic safe listing language** and scale, not as silver-standard prohibited labels.

---

## How to use it in this project

### Phase 1 (recommended)

```
train.csv (2.25M)
    → scripts/sample_catalog.py  →  data/processed/catalog_sample_10k.csv
    → rules + manual label pass   →  data/processed/listings_labeled.csv
    → TF-IDF + logistic regression
```

| Use case | Approach |
|----------|----------|
| **Train “safe” language model / majority class** | Random sample 10k–100k; weak-label or assume `safe` until reviewed |
| **Find candidates for human label** | High-precision rules only + manual review queue |
| **Full 2.25M training** | Phase 2+ only; needs disk RAM planning and strong label strategy |

### Do NOT (yet)

- Load entire 1.5 GB into pandas on every run  
- Auto-label millions of rows with broad keyword lists  
- Treat `PRODUCT_TYPE_ID` as violation type without a mapping file  

### Target schema (project standard)

```csv
title,description,category,label
```

Mapped from raw:

- `title` ← `TITLE`  
- `description` ← `BULLET_POINTS` + `DESCRIPTION` (cleaned)  
- `category` ← `PRODUCT_TYPE_ID` (string)  
- `label` ← **you create** (manual / rules / external dataset)  

---

## Sampling script

Run from repo root:

```powershell
python scripts/sample_catalog.py --n 10000 --seed 42
```

Output: `data/processed/catalog_sample_10k.csv` with columns  
`listing_id, title, description, category, product_length` (labels added in a later step).
