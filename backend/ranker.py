"""Multi-factor vendor deal ranking engine."""

from __future__ import annotations

import statistics
from datetime import datetime, timezone
from typing import Optional

from backend.models import RejectedQuoteSchema, VendorQuoteSchema
from backend.nlp_matcher import NLPMatcher
from backend.normalizer import detect_outliers, normalize_price
from backend.scraper import RawVendorQuote

WEIGHT_PRICE = 0.60
WEIGHT_MATCH = 0.25
WEIGHT_RELIABILITY = 0.15


def compute_reliability_score(trust_score: float, scraped_at_iso: str) -> float:
    """Combine vendor trust (70%) and data freshness (30%) into a 0-100 score."""
    clamped_trust = max(0.0, min(100.0, float(trust_score)))

    try:
        scraped_dt = datetime.fromisoformat(scraped_at_iso)
        if scraped_dt.tzinfo is None:
            scraped_dt = scraped_dt.replace(tzinfo=timezone.utc)
        age_minutes = max(0.0, (datetime.now(tz=timezone.utc) - scraped_dt).total_seconds() / 60.0)
    except ValueError:
        age_minutes = 0.0

    # Full freshness up to 15 min, then smooth decay down to 40 at 24h
    if age_minutes <= 15.0:
        freshness = 100.0
    else:
        decay = min(60.0, ((age_minutes - 15.0) / (24 * 60 - 15)) * 60.0)
        freshness = 100.0 - decay

    return round(0.70 * clamped_trust + 0.30 * freshness, 2)


def rank_quotes(
    item: dict,
    raw_quotes: list[RawVendorQuote],
    matcher: NLPMatcher,
    source_override: Optional[str] = None,
) -> tuple[
    list[VendorQuoteSchema],
    list[RejectedQuoteSchema],
    Optional[VendorQuoteSchema],
    Optional[float],
    Optional[float],
    Optional[float],
]:
    """Resolve entities, normalize units, exclude outliers, and compute Deal Scores."""
    candidates: list[dict] = []
    rejected: list[RejectedQuoteSchema] = []

    for quote in raw_quotes:
        match_res = matcher.score_match(item["item_id"], quote.raw_title)
        if not match_res.is_match:
            rejected.append(
                RejectedQuoteSchema(
                    vendor_name=quote.vendor_name,
                    raw_title=quote.raw_title,
                    raw_price=quote.raw_price,
                    raw_unit=quote.raw_unit,
                    reason=match_res.rejection_reason or "Low NLP match confidence",
                    match_confidence=match_res.confidence,
                    source_url=quote.source_url,
                )
            )
            continue

        norm_res = normalize_price(
            raw_price=quote.raw_price,
            raw_unit=quote.raw_unit,
            target_unit=item["unit"],
            raw_title=quote.raw_title,
            target_pack_size=item.get("pack_size"),
        )
        if not norm_res.success or norm_res.normalized_price is None:
            rejected.append(
                RejectedQuoteSchema(
                    vendor_name=quote.vendor_name,
                    raw_title=quote.raw_title,
                    raw_price=quote.raw_price,
                    raw_unit=quote.raw_unit,
                    reason=norm_res.conversion_note,
                    match_confidence=match_res.confidence,
                    source_url=quote.source_url,
                )
            )
            continue

        candidates.append(
            {
                "quote": quote,
                "match_confidence": match_res.confidence,
                "normalized_price": norm_res.normalized_price,
                "conversion_note": norm_res.conversion_note,
            }
        )

    if not candidates:
        return [], rejected, None, None, None, None

    outlier_flags = detect_outliers([c["normalized_price"] for c in candidates])

    valid_candidates: list[dict] = []
    outlier_schemas: list[VendorQuoteSchema] = []

    for cand, out_res in zip(candidates, outlier_flags):
        q: RawVendorQuote = cand["quote"]
        rel_score = compute_reliability_score(q.trust_score, q.scraped_at)
        source_type = source_override or q.source_type

        if out_res.is_outlier:
            outlier_schemas.append(
                VendorQuoteSchema(
                    rank=None,
                    vendor_name=q.vendor_name,
                    raw_title=q.raw_title,
                    raw_price=q.raw_price,
                    raw_unit=q.raw_unit,
                    normalized_price=cand["normalized_price"],
                    target_unit=item["unit"],
                    conversion_note=cand["conversion_note"],
                    match_confidence=cand["match_confidence"],
                    is_outlier=True,
                    outlier_reason=out_res.reason,
                    deal_score=None,
                    reliability_score=rel_score,
                    source_url=q.source_url,
                    source_type=source_type,
                    scraped_at=q.scraped_at,
                )
            )
        else:
            cand["reliability_score"] = rel_score
            cand["source_type"] = source_type
            valid_candidates.append(cand)

    if not valid_candidates:
        return outlier_schemas, rejected, None, None, None, None

    min_valid_price = min(c["normalized_price"] for c in valid_candidates)
    market_avg = round(statistics.mean(c["normalized_price"] for c in valid_candidates), 2)

    scored_valid: list[VendorQuoteSchema] = []
    for cand in valid_candidates:
        q = cand["quote"]
        norm_price = cand["normalized_price"]
        s_price = (min_valid_price / norm_price) * 100.0
        s_match = cand["match_confidence"] * 100.0
        s_rel = cand["reliability_score"]

        deal_score = round(
            WEIGHT_PRICE * s_price + WEIGHT_MATCH * s_match + WEIGHT_RELIABILITY * s_rel,
            2,
        )
        scored_valid.append(
            VendorQuoteSchema(
                rank=None,
                vendor_name=q.vendor_name,
                raw_title=q.raw_title,
                raw_price=q.raw_price,
                raw_unit=q.raw_unit,
                normalized_price=norm_price,
                target_unit=item["unit"],
                conversion_note=cand["conversion_note"],
                match_confidence=cand["match_confidence"],
                is_outlier=False,
                outlier_reason=None,
                deal_score=deal_score,
                reliability_score=s_rel,
                source_url=q.source_url,
                source_type=cand["source_type"],
                scraped_at=q.scraped_at,
            )
        )

    scored_valid.sort(key=lambda row: (-(row.deal_score or 0.0), row.normalized_price))

    ranked_valid: list[VendorQuoteSchema] = []
    for idx, schema in enumerate(scored_valid, start=1):
        ranked_valid.append(schema.model_copy(update={"rank": idx}))

    best_deal = ranked_valid[0]
    savings_amount = round(market_avg - best_deal.normalized_price, 2)
    savings_pct = round((savings_amount / market_avg) * 100.0, 2) if market_avg > 0 else 0.0

    return (
        ranked_valid + outlier_schemas,
        rejected,
        best_deal,
        market_avg,
        savings_pct,
        savings_amount,
    )
