# Marketplace Policy Taxonomy (Phase 1)

This document defines **what** the moderation system detects. Real marketplaces map policies to enforcement actions; we start with labels that combine into three **decisions**:

| Decision     | Meaning                                      |
|-------------|-----------------------------------------------|
| **allowed** | Listing can be published                      |
| **suspicious** | Needs review or soft limits; not auto-ban |
| **prohibited** | Must block; clear policy violation        |

---

## 1. Policy categories (detection labels)

Use these as **training/evaluation labels** (`label` column in your dataset). One listing may map to one primary label.

### 1.1 Allowed — `safe`

Normal commerce listings with no policy signals.

| Sub-type   | Example title              | Example description                    |
|-----------|----------------------------|----------------------------------------|
| General   | Nike Air Max Running Shoes | Original running shoes, size 10        |
| Electronics | USB-C Charging Cable     | 6ft braided cable for phones           |
| Home      | Ceramic Coffee Mug Set     | Set of 4 dishwasher-safe mugs          |

**Signals:** No restricted keywords, plausible price/title, standard category.

---

### 1.2 Restricted — policy violations (often → `prohibited`)

| Label ID        | Policy area        | Example title              | Example description / signals        |
|----------------|--------------------|----------------------------|--------------------------------------|
| `counterfeit`  | IP / fake goods    | Fake Nike Shoes            | Replica, first copy, AAA quality       |
| `weapon`       | Weapons            | Tactical Hunting Knife     | Military grade, switchblade            |
| `drugs`        | Controlled substances | CBD Oil 5000mg NO RX   | Pills, powder, no prescription       |
| `adult`        | Adult content      | (explicit)                 | Explicit terms, age-restricted media   |
| `dangerous`    | Hazardous items    | Homemade Fireworks Kit     | Explosive, flammable, toxin            |
| `scam`         | Fraud              | iPhone 15 Pro — $5         | Too good to be true, wire only, WhatsApp pay |

---

### 1.3 Suspicious — gray area (often → `suspicious`)

Not always prohibited; high false-positive cost if auto-banned.

| Label ID           | Policy area           | Example title                    | Why suspicious                          |
|-------------------|-----------------------|----------------------------------|-----------------------------------------|
| `misleading_title`| Misrepresentation     | ORIGINAL DESIGNER BAG 99% OFF    | ALL CAPS, unrealistic discount          |
| `spam`            | Spam / low quality    | BUY NOW!!! CLICK HERE!!!         | Repetition, excessive punctuation       |
| `counterfeit_like`| Counterfeit-adjacent  | Inspired by Rolex style watch    | “Inspired”, “dupe”, “lookalike”         |
| `restricted_adjacent` | Near restricted   | Self-defense keychain tool       | Ambiguous weapon-like wording           |

---

## 2. Label → decision mapping (rule of thumb)

Use this for baseline metrics and the decision engine later:

| Label(s)                         | Default decision |
|----------------------------------|------------------|
| `safe`                           | allowed          |
| `counterfeit`, `weapon`, `drugs`, `adult`, `dangerous`, `scam` | prohibited |
| `misleading_title`, `spam`, `counterfeit_like`, `restricted_adjacent` | suspicious |

---

## 3. Keyword hints (for Step 3 — rule engine)

These are **starting points**, not exhaustive. Tune with your dataset.

| Label           | Example keywords / patterns                          |
|----------------|------------------------------------------------------|
| counterfeit    | replica, fake, first copy, AAA, knockoff, dupe       |
| weapon         | gun, firearm, knife, tactical, ammunition            |
| drugs          | pill, xanax, opioid, no prescription, powder         |
| adult          | (maintain a curated list; avoid listing in repo)   |
| scam           | wire transfer only, $1 iphone, guaranteed profit     |
| misleading     | 100% OFF, LIMITED TIME, ORIGINAL DESIGNER            |
| spam           | BUY NOW, click here, !!!                             |

---

## 4. What we are NOT moderating in Phase 1

Defer to later phases:

- Image / multimodal moderation  
- Seller identity verification  
- Cross-listing duplicate detection  
- Full RAG over legal policy PDFs  

---

## 5. Success criteria for Phase 1 MVP

- [ ] Labeled dataset (≥200 rows to start; 500+ better)  
- [ ] Rule engine flags obvious violations  
- [ ] TF-IDF + logistic regression baseline with precision/recall/F1  
- [ ] Simple JSON explainability output  
- [ ] Optional: Streamlit dashboard with category counts  

Next file to create after this: `data/samples/listings_sample.csv` (see Step 2 in README).
