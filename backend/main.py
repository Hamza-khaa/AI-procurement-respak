"""FastAPI backend for Respak Price Intelligence & Vendor Ranking."""

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request

from backend.cache import DEFAULT_CACHE_DB_PATH, QuoteCache
from backend.models import (
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ItemsResponse,
    TaxonomyItemSchema,
)
from backend.nlp_matcher import NLPMatcher
from backend.ranker import rank_quotes
from backend.scraper import RawVendorQuote, scrape_all_vendors
from backend.taxonomy_parser import DEFAULT_OUTPUT_PATH


def create_app(
    taxonomy_path: Path = DEFAULT_OUTPUT_PATH,
    cache_db_path: Path = DEFAULT_CACHE_DB_PATH,
    use_semantic_model: Optional[bool] = None,
) -> FastAPI:
    """Application factory so production and tests share the same FastAPI wiring."""
    if use_semantic_model is None:
        use_semantic_model = os.getenv("RESPAK_USE_SEMANTIC", "1") == "1"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.matcher = NLPMatcher(
            taxonomy_path=taxonomy_path,
            use_semantic_model=use_semantic_model,
        )
        application.state.cache = QuoteCache(db_path=cache_db_path)
        yield

    application = FastAPI(
        title="Respak Construction Material Price Intelligence API",
        version="1.0.0",
        description="Async scraping, NLP entity resolution, unit normalization, and vendor ranking.",
        lifespan=lifespan,
    )

    @application.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        matcher: NLPMatcher = request.app.state.matcher
        cache: QuoteCache = request.app.state.cache
        return HealthResponse(
            status="ok",
            items_loaded=len(matcher.items),
            semantic_model_loaded=matcher._embedder is not None,
            classifier_loaded=matcher._classifier is not None,
            cache_db_path=str(cache.db_path),
        )

    @application.get("/api/items", response_model=ItemsResponse)
    async def list_items(request: Request) -> ItemsResponse:
        matcher: NLPMatcher = request.app.state.matcher
        grouped: dict[str, dict[str, list[TaxonomyItemSchema]]] = defaultdict(
            lambda: defaultdict(list)
        )
        flat_items: list[TaxonomyItemSchema] = []

        for raw in matcher.items:
            schema = TaxonomyItemSchema(**raw)
            flat_items.append(schema)
            grouped[schema.category][schema.sub_category].append(schema)

        categories = {cat: dict(subs) for cat, subs in grouped.items()}
        return ItemsResponse(
            total_items=len(flat_items),
            categories=categories,
            items=flat_items,
        )

    @application.post("/api/compare", response_model=CompareResponse)
    async def compare_prices(payload: CompareRequest, request: Request) -> CompareResponse:
        matcher: NLPMatcher = request.app.state.matcher
        cache: QuoteCache = request.app.state.cache

        item = matcher.items_by_id.get(payload.item_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Unknown item_id: {payload.item_id}")

        warnings: list[str] = []
        cache_hit = False
        cached_at: Optional[str] = None
        raw_quotes: list[RawVendorQuote] = []
        vendors_scanned = 0

        if not payload.force_refresh:
            cached_bundle = cache.get(payload.item_id)
            if cached_bundle is not None:
                cache_hit = True
                cached_at = cached_bundle["scraped_at_iso"]
                vendors_scanned = cached_bundle["vendors_scanned"]
                raw_quotes = [RawVendorQuote(**q) for q in cached_bundle["quotes"]]

        if not cache_hit:
            raw_quotes, vendors_scanned, scrape_warnings = await scrape_all_vendors(item)
            warnings.extend(scrape_warnings)
            cached_at = cache.set(
                payload.item_id,
                [asdict(q) for q in raw_quotes],
                vendors_scanned,
            )

        (
            ranked_quotes,
            rejected_quotes,
            best_deal,
            market_avg,
            savings_pct,
            savings_amount,
        ) = rank_quotes(
            item=item,
            raw_quotes=raw_quotes,
            matcher=matcher,
            source_override="cached" if cache_hit else None,
        )

        valid_count = sum(1 for q in ranked_quotes if not q.is_outlier)
        outliers_count = sum(1 for q in ranked_quotes if q.is_outlier)

        return CompareResponse(
            item=TaxonomyItemSchema(**item),
            cache_hit=cache_hit,
            cached_at=cached_at,
            vendors_scanned=vendors_scanned,
            valid_matches_count=valid_count,
            outliers_count=outliers_count,
            best_deal=best_deal,
            market_average_price=market_avg,
            estimated_savings_pct=savings_pct,
            estimated_savings_amount=savings_amount,
            ranked_quotes=ranked_quotes,
            rejected_quotes=rejected_quotes,
            warnings=warnings,
        )

    return application


app = create_app()
