"""Pydantic request and response schemas for the Respak Price Intelligence API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class PackSizeSchema(BaseModel):
    """Explicit pack weight or volume extracted from an item title."""

    value: float
    unit: str


class TaxonomyItemSchema(BaseModel):
    """Standardized construction material item from Respak's 390-item catalog."""

    item_id: str
    category: str
    sub_category: str
    name: str
    unit: str
    pack_size: Optional[PackSizeSchema] = None
    keywords: list[str]
    brand: Optional[str] = None


class ItemsResponse(BaseModel):
    """Catalog payload grouped by category and sub-category plus a flat item list."""

    total_items: int
    categories: dict[str, dict[str, list[TaxonomyItemSchema]]]
    items: list[TaxonomyItemSchema]


class CompareRequest(BaseModel):
    """Request payload for running a vendor price comparison."""

    item_id: str = Field(..., description="Catalog ID such as CEM-OPCE-001")
    force_refresh: bool = Field(
        default=False,
        description="Bypass SQLite TTL cache and run a fresh vendor scrape",
    )


class VendorQuoteSchema(BaseModel):
    """Normalized, scored, and outlier-checked vendor quote."""

    rank: Optional[int] = None
    vendor_name: str
    raw_title: str
    raw_price: float
    raw_unit: str
    normalized_price: float
    target_unit: str
    conversion_note: str
    match_confidence: float
    is_outlier: bool = False
    outlier_reason: Optional[str] = None
    deal_score: Optional[float] = None
    reliability_score: float
    source_url: str
    source_type: str
    scraped_at: str


class RejectedQuoteSchema(BaseModel):
    """Listing rejected by NLP noise filtering, spec guardrails, or unit conversion."""

    vendor_name: str
    raw_title: str
    raw_price: float
    raw_unit: str
    reason: str
    match_confidence: float
    source_url: str


class CompareResponse(BaseModel):
    """Full comparison result returned to the Streamlit dashboard or API caller."""

    item: TaxonomyItemSchema
    cache_hit: bool
    cached_at: Optional[str] = None
    vendors_scanned: int
    valid_matches_count: int
    outliers_count: int
    best_deal: Optional[VendorQuoteSchema] = None
    market_average_price: Optional[float] = None
    estimated_savings_pct: Optional[float] = None
    estimated_savings_amount: Optional[float] = None
    ranked_quotes: list[VendorQuoteSchema]
    rejected_quotes: list[RejectedQuoteSchema] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service readiness and loaded ML component diagnostics."""

    status: str
    items_loaded: int
    semantic_model_loaded: bool
    classifier_loaded: bool
    cache_db_path: str
