# Respak — Construction Material Price Intelligence & Vendor Ranking

End-to-end AI-powered procurement comparison system for **Respak** covering a **390-item construction material taxonomy** across **13 categories**, **58 sub-categories**, and **13 standardized units**.

## Architecture

```text
[Streamlit Web UI (frontend/app.py)]
       │
       ▼
[FastAPI REST API (backend/main.py)] ◄──► [SQLite TTL Cache (data/cache.db)]
       │
       ├──► 1. Async Multi-Vendor Scraper (backend/scraper.py)
       ├──► 2. Hybrid NLP Matcher & ML Noise Filter (backend/nlp_matcher.py)
       ├──► 3. Unit Normalizer & Outlier Detector (backend/normalizer.py)
       └──► 4. Weighted Deal-Scoring Ranker (backend/ranker.py)
```

## Quick Start

### 1. Parse / Rebuild the 390-Item Catalog
```powershell
.\.venv\Scripts\python.exe -m backend.taxonomy_parser
```

### 2. Start the FastAPI Backend
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload
```
API docs will be available at `http://127.0.0.1:8000/docs`.

### 3. Start the Streamlit Dashboard
In a second terminal:
```powershell
.\.venv\Scripts\streamlit.exe run frontend/app.py
```

### 4. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## API Endpoints
| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, loaded item count, and ML model readiness |
| `GET` | `/api/items` | Full 390-item catalog grouped by category & sub-category |
| `POST` | `/api/compare` | Run cache lookup / async scrape, NLP match, normalization, and ranking |
