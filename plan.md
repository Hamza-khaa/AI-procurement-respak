# Project Plan: Intelligent Construction Material Price Comparison & Vendor Ranking System (Respak)

## 1. Project Overview & Objective
Build an end-to-end, AI-powered procurement web application for **Respak**, a construction material company. When a user selects any material from Respak's **390-item internal taxonomy** and clicks **"Check Live Prices"**, the system asynchronously scrapes live vendor prices across the web, resolves inconsistent product titles and units using **NLP & Machine Learning**, filters outliers, and ranks vendors to surface the best deal.

### Strategic Dual Purpose
1. **Business Goal (Respak):** Prevent overpayment by providing real-time, normalized vendor price comparisons across 13 construction categories.
2. **Portfolio/Interview Goal (Data Science & ML Research):** Demonstrate production-grade **Web Scraping, NLP Entity Resolution, ML Classification, Outlier Detection, and Multi-Factor Ranking** behind a clean REST API.

---

## 2. System Architecture

```text
[Streamlit Web UI]
       │  (User selects item from 390-item taxonomy & clicks "Compare Prices")
       ▼
[FastAPI Backend REST API]  ◄──► [SQLite / In-Memory TTL Cache (15-30 min)]
       │
       ├──► 1. Async Multi-Vendor Scraper (httpx + BeautifulSoup / Playwright)
       ├──► 2. NLP Entity Resolution & ML Classifier (Sentence-Transformers / TF-IDF + LinearSVC)
       ├──► 3. Unit Normalizer & Price Outlier Detector (Regex + Median Deviation / IQR)
       └──► 4. Weighted Vendor Ranking Engine (Price + Match Confidence + Freshness)
```

---

## 3. Tech Stack
* **Language:** Python 3.10+
* **Backend API:** `FastAPI`, `Uvicorn`, `Pydantic`
* **Frontend Web App:** `Streamlit`, `Pandas`
* **Web Scraping:** `httpx` (async HTTP), `BeautifulSoup4`, `Playwright` (fallback for JS-rendered sites)
* **NLP & Machine Learning:**
  * `sentence-transformers` (`all-MiniLM-L6-v2` for semantic product title matching)
  * `scikit-learn` (`TfidfVectorizer` + `LinearSVC` for category/sub-category classification; statistical outlier detection)
  * `rapidfuzz` (fast fuzzy token matching boost for brand/spec codes like `Grade 60`, `50kg`, `PN-20`)
* **Caching & Storage:** `SQLite` (or JSON/in-memory TTL cache for fast demo responses)

---

## 4. Data Schema (390-Item Taxonomy)
Parse the raw taxonomy text (`data/raw_taxonomy.txt`) into a structured JSON file (`data/taxonomy.json`) with the following schema:

```json
{
  "item_id": "CEM-OPC-001",
  "category": "cement",
  "sub_category": "opc_cement",
  "name": "Cement OPC - Bestway Cement (50kg Bag)",
  "unit": "bag",
  "pack_size": {"value": 50.0, "unit": "kg"},
  "keywords": ["Bestway", "OPC", "Cement", "50kg"],
  "brand": "Bestway"
}
```
* Note: `brand` and `pack_size` are nullable (`null` when an item is generic or has no explicit pack weight/volume).
* **Categories covered (13 total, 58 sub-categories, 390 items):** `adhesives_sealants` (5), `cement` (25), `earthwork` (4), `electrical` (54), `fasteners_hardware` (29), `finishing_carpentry` (46), `finishing_surfaces` (40), `masonry` (13), `plumbing` (101), `roofing` (3), `scaffolding_shuttering` (5), `steel` (61), `waterproofing_insulation` (4).
* **Units covered (13 total):** `piece` (76), `kg` (74), `meter` (67), `sqft` (48), `foot` (33), `cft` (30), `liter` (24), `bag` (18), `100_pcs` (9), `1000_bricks` (8), `can` (1), `cartridge` (1), `box` (1).

---

## 5. Folder Structure

```text
respak/
├── data/
│   ├── raw_taxonomy.txt          # Original 390-item taxonomy file
│   ├── taxonomy.json             # Parsed structured catalog (auto-generated)
│   └── cache.db                  # SQLite cache for scraped vendor quotes
├── backend/
│   ├── __init__.py
│   ├── main.py                   # FastAPI entry point & endpoints
│   ├── models.py                 # Pydantic request/response schemas
│   ├── taxonomy_parser.py        # Parses raw_taxonomy.txt -> taxonomy.json
│   ├── scraper.py                # Async multi-vendor scrapers + mock/fallback simulator
│   ├── nlp_matcher.py            # Embeddings + Fuzzy matching + ML category classifier
│   ├── normalizer.py             # Unit conversion (e.g., Ton -> Kg, Coil -> Meter) & outlier filter
│   ├── ranker.py                 # Weighted deal-scoring algorithm
│   └── cache.py                  # TTL cache manager
├── frontend/
│   └── app.py                    # Streamlit interactive dashboard
├── tests/
│   └── test_pipeline.py          # Unit tests for NLP matching, unit conversion & ranking
├── requirements.txt
└── README.md
```

---

## 6. Core Modules & Implementation Specs

### Module 1: Taxonomy Parser (`backend/taxonomy_parser.py`)
* Parse `## category`, `-- sub_category`, and `• Item Name [unit]` lines.
* Assign deterministic IDs (e.g., `STEEL-REB-001`) and pre-compute text embeddings for all 390 items on startup so live queries run in `<50ms`.

### Module 2: Async Web Scraper (`backend/scraper.py`)
* Implement modular scraper classes inheriting from a `BaseVendorScraper` interface so new Pakistani construction portals/vendors can be added easily.
* **Target Sources (Initial MVP):**
  * 2–3 Pakistani construction material rate portals / hardware e-commerce stores (focusing first on high-impact categories: `cement`, `steel`, `electrical`, `plumbing`; note that service items like `earthwork` rely on construction-rate portals or reference fixtures).
  * Include a **resilient fallback/demo provider** (realistic scraped HTML fixtures) so the app works reliably offline or if a vendor site blocks requests during a live interview demo.
* Use `asyncio.gather()` to query all vendors concurrently, keeping total response time under **3–5 seconds** (relying primarily on fast async `httpx` + cached/static HTML, reserving `Playwright` for offline/async refresh so live requests stay within SLA).
* Include polite scraping practices: custom `User-Agent`, request timeouts (`8s`), exponential backoff retries, and error isolation (one failing vendor does not crash the pipeline).

### Module 3: NLP Entity Resolution & ML Classification (`backend/nlp_matcher.py`)
* **Problem:** Vendors list `"Bestway Ordinary Portland Cement 50 KG"` or `"3 Soot Saria Grade 60 per Ton"`, while Respak's catalog lists `"Cement OPC - Bestway Cement (50kg Bag)"` or `"3/8\" Dia Steel Deformed Bars Grade 60"`.
* **Hybrid Matching Pipeline:**
  1. **Semantic Similarity:** Compute cosine similarity between scraped title embedding and target taxonomy item embedding (`all-MiniLM-L6-v2`).
  2. **Specification Guardrails (Regex/Fuzzy):** Verify critical attributes match (e.g., `Grade 40` vs `Grade 60`, `1/2"` vs `3/4"`, brand names like `Amreli` vs `Mughal`) to prevent false-positive matches.
  3. **ML Category & Noise Classifier:** Train a `TfidfVectorizer + LinearSVC` (with negative/out-of-domain examples or decision-margin thresholding + negative keyword exclusions) across the 13 categories to filter out irrelevant search noise (e.g., filtering out `"cement mixer"` or `"rental"` when searching for `"cement"`).
* **Output:** `match_confidence` score (`0.0` to `1.0`). Discard matches below `0.65`.

### Module 4: Unit Normalization & Outlier Detection (`backend/normalizer.py`)
* **Unit Conversion Rules:** Convert raw vendor prices into Respak's exact `[unit]` (rejecting incompatible units rather than comparing raw):
  * `Steel`: Metric Ton (`1000 kg`) or Maund (`40 kg`) $\rightarrow$ `per kg`
  * `Bagged Goods`: Parse item-specific bag weight (`50kg` cement vs `20kg` tile adhesive) to convert between `kg`, `ton`, and `bag`
  * `Wire / Pipe`: Coil (`90 m` / `100 yd`) or Length (`20 ft` / `10 ft`) $\rightarrow$ exact target `meter` or `foot` (`1 m = 3.28084 ft`)
  * `Bricks & Fasteners`: `per brick` $\rightarrow$ `per 1000_bricks`; `per piece` / `box` $\rightarrow$ `per 100_pcs` or `piece`
  * `Area / Volume / Liquids`: `sq m` $\leftrightarrow$ `sqft` (`10.7639 sqft`), `m³` $\leftrightarrow$ `cft` (`35.3147 cft`), `gallon` (`3.7854 L`) / `quarter` $\rightarrow$ `liter`
* **ML/Statistical Outlier Detection:**
  * Flag scraped prices that deviate by more than `±30%` from the median across vendors (or fall outside IQR/sanity bounds when $n \ge 4$, with safe fallback when $n < 3$).
  * **Important:** Exclude flagged outliers *before* computing `min_price`, `S_price`, and market-average savings so broken scrapes cannot claim `S_price = 100`.

### Module 5: Multi-Factor Vendor Ranking (`backend/ranker.py`)
* Compute a composite **Deal Score (0–100)** for each valid (non-outlier) vendor quote:
  $$\text{Deal Score} = 0.60 \times S_{\text{price}} + 0.25 \times S_{\text{match}} + 0.15 \times S_{\text{reliability}}$$
  * $S_{\text{price}} = (\text{min\_valid\_price} / \text{unit\_price}) \times 100$ (lowest valid unit price = 100, ratio-scaled).
  * $S_{\text{match}}$: NLP entity match confidence (`0–100`).
  * $S_{\text{reliability}}$: Weighted vendor trust tier (`0–100`) and cache freshness decay (e.g., live/recent `<15 min` = 100, older cached quotes decay smoothly).
* Highlight the **#1 Best Deal** and calculate **Estimated Savings** vs. the average market rate.

---

## 7. API Endpoints (`backend/main.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/items` | Returns all 390 taxonomy items grouped by category & sub-category. |
| `POST` | `/api/compare` | Accepts `{"item_id": "...", "force_refresh": false}`. Runs cache check $\rightarrow$ async scrape $\rightarrow$ NLP match $\rightarrow$ unit normalization $\rightarrow$ ranked vendor list. |
| `GET` | `/api/health` | Health check & loaded ML model status. |

---

## 8. Frontend Dashboard (`frontend/app.py`)
Build a clean, responsive **Streamlit** interface:
1. **Sidebar:** Filter by **Category** (13 options) and **Sub-Category**, plus a toggle for *"Force Live Scrape (Bypass Cache)"*.
2. **Main Control Bar:** Searchable dropdown of the **390 items** showing its standardized `[unit]`, paired with a primary **"🔍 Check Live Vendor Prices"** button.
3. **KPI Summary Cards:**
   * Best Unit Price Found (PKR)
   * Potential Savings vs. Market Average (%)
   * Vendors Scanned & Valid Matches Found
4. **Ranked Vendor Table:** Displays Rank, Vendor Name, Raw Scraped Title, Raw Price & Unit, **Normalized Price per Respak Unit**, NLP Match Confidence %, Outlier Flag, Deal Score, and Source Link.
5. **Visual Chart:** Horizontal bar chart comparing normalized unit prices across vendors.

---

## 9. Step-by-Step Build Roadmap (For Coding Agent Execution)

* **Phase 1: Data & Taxonomy Setup**
  * Create `taxonomy_parser.py` to convert `raw_taxonomy.txt` into `data/taxonomy.json` and verify all 390 items parse cleanly with units.
* **Phase 2: NLP & ML Engine**
  * Build `nlp_matcher.py` (embeddings + spec regex + `LinearSVC` category filter) and `normalizer.py` (unit conversions + outlier flags). Test with messy sample vendor titles.
* **Phase 3: Async Scraper & Cache**
  * Build `scraper.py` with async `httpx` + `BeautifulSoup` scrapers for 2–3 real Pakistani construction portals plus a resilient fallback dataset, wired into `cache.py` (SQLite TTL cache).
* **Phase 4: FastAPI Backend**
  * Expose `/api/items` and `/api/compare` in `backend/main.py` using Pydantic models.
* **Phase 5: Streamlit Frontend**
  * Build `frontend/app.py` with category/sub-category filters, searchable 390-item selector, KPI summary cards, ranked vendor table, and normalized price comparison bar chart calling the FastAPI backend.
* **Phase 6: Testing & Verification**
  * Expand `tests/test_pipeline.py` across all phases: taxonomy parser integrity (390 items / 13 categories / 58 sub-categories), NLP matching & guardrails, unit conversions & outlier exclusion, ranking math, and FastAPI endpoint tests.
