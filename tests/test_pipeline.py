"""Unit tests for Phase 1 taxonomy parsing and catalog validation."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.cache import QuoteCache
from backend.main import create_app
from backend.nlp_matcher import (
    NLPMatcher,
    check_spec_guardrails,
    normalize_construction_text,
)
from backend.normalizer import detect_outliers, normalize_price
from backend.ranker import rank_quotes
from backend.scraper import BaseVendorScraper, RawVendorQuote, default_scrapers, scrape_all_vendors
from backend.taxonomy_parser import (
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_PATH,
    build_taxonomy_json,
    extract_brand,
    extract_keywords,
    extract_pack_size,
    parse_taxonomy_file,
)


def test_parse_taxonomy_counts_and_uniqueness() -> None:
    items = parse_taxonomy_file(DEFAULT_INPUT_PATH)

    assert len(items) == 390
    assert len({item.item_id for item in items}) == 390
    assert len({item.category for item in items}) == 13
    assert len({(item.category, item.sub_category) for item in items}) == 58
    assert len({item.unit for item in items}) == 13
    assert all(item.name and item.unit and item.keywords for item in items)


def test_deterministic_ids_and_json_output() -> None:
    first_run = build_taxonomy_json(DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_PATH)
    second_run = build_taxonomy_json(DEFAULT_INPUT_PATH, DEFAULT_OUTPUT_PATH)

    assert first_run == second_run
    loaded = json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))
    assert len(loaded) == 390


def test_brand_and_pack_size_extraction() -> None:
    items = {item.name: item for item in parse_taxonomy_file(DEFAULT_INPUT_PATH)}

    bestway = items["Cement OPC - Bestway Cement (50kg Bag)"]
    assert bestway.brand == "Bestway"
    assert bestway.pack_size is not None
    assert bestway.pack_size.value == 50.0
    assert bestway.pack_size.unit == "kg"
    assert "50kg" in bestway.keywords

    tile_fix = items["Tile Adhesive/Tile Fix (per 20kg Bag)"]
    assert tile_fix.brand is None
    assert tile_fix.pack_size is not None
    assert tile_fix.pack_size.value == 20.0
    assert tile_fix.pack_size.unit == "kg"
    assert "20kg" in tile_fix.keywords
    assert "Adhesive" in tile_fix.keywords
    assert "Tile" in tile_fix.keywords

    rebar = items['3/8" Dia Steel Deformed Bars Grade 60']
    assert rebar.brand is None
    assert '3/8"' in rebar.keywords
    assert "Grade" in rebar.keywords
    assert "60" in rebar.keywords


def test_keyword_splits_word_slashes_but_preserves_codes() -> None:
    pack = extract_pack_size("Wall Putty - Berger (per 20kg Bag)")
    kw_cable = extract_keywords("1.5mm Sq 2/C PVC/PVC/Cu", None)
    assert "2/C" in kw_cable
    assert "1.5mm" in kw_cable
    assert "PVC" in kw_cable
    assert "Cu" in kw_cable
    assert pack is not None and pack.value == 20.0
    assert extract_brand("Paint - Brighto Paints Interior Emulsion (per Liter)") == "Brighto"


def test_parser_fails_on_count_mismatch(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_taxonomy.txt"
    bad_file.write_text(
        "## cement  (2 items)\n"
        "  -- opc_cement (2)\n"
        "     • Cement OPC - Bestway Cement (50kg Bag)  [bag]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected 2 items, found 1"):
        parse_taxonomy_file(bad_file)


def test_unit_normalization_across_categories() -> None:
    # Steel: metric ton & maund -> kg
    ton_res = normalize_price(260000, "metric ton", "kg")
    assert ton_res.success and ton_res.normalized_price == 260.0

    maund_res = normalize_price(10400, "maund", "kg")
    assert maund_res.success and maund_res.normalized_price == 260.0

    # Bagged goods: 50kg cement bag vs 20kg tile adhesive bag
    cem_res = normalize_price(29.0, "kg", "bag", target_pack_size={"value": 50.0, "unit": "kg"})
    assert cem_res.success and cem_res.normalized_price == 1450.0

    tile_res = normalize_price(40.0, "kg", "bag", target_pack_size={"value": 20.0, "unit": "kg"})
    assert tile_res.success and tile_res.normalized_price == 800.0

    # Wire coil -> meter, pipe length -> foot
    coil_res = normalize_price(8100, "coil", "meter", raw_title="2.5mm Electric Wire 90m Coil")
    assert coil_res.success and coil_res.normalized_price == 90.0

    pipe_res = normalize_price(600, "length", "foot", raw_title='1/2" PVC Conduit Pipe 20ft Length')
    assert pipe_res.success and pipe_res.normalized_price == 30.0

    # Bricks, fasteners, area, volume, liquid
    brick_res = normalize_price(16.5, "per brick", "1000_bricks")
    assert brick_res.success and brick_res.normalized_price == 16500.0

    screw_res = normalize_price(2.5, "piece", "100_pcs")
    assert screw_res.success and screw_res.normalized_price == 250.0

    tile_area = normalize_price(2152.78, "sqm", "sqft")
    assert tile_area.success and tile_area.normalized_price == 200.0

    paint_res = normalize_price(3785.41, "gallon", "liter")
    assert paint_res.success and paint_res.normalized_price == 1000.0

    # Incompatible dimension & invalid price rejection
    bad_dim = normalize_price(500, "kg", "meter")
    assert not bad_dim.success and bad_dim.normalized_price is None

    bad_price = normalize_price(-50, "kg", "kg")
    assert not bad_price.success and bad_price.normalized_price is None


def test_outlier_detection() -> None:
    outliers = detect_outliers([1420.0, 1450.0, 1480.0, 150.0])
    assert [o.is_outlier for o in outliers] == [False, False, False, True]
    assert outliers[3].reason is not None and "below" in outliers[3].reason

    # Two slightly differing normal quotes should both remain valid
    pair_ok = detect_outliers([1400.0, 1550.0])
    assert [o.is_outlier for o in pair_ok] == [False, False]


def test_nlp_aliases_guardrails_and_noise_filter() -> None:
    assert '3/8"' in normalize_construction_text("3 Soot Saria Grade 60")

    matcher = NLPMatcher(use_semantic_model=False, match_threshold=0.55)

    # Positive matches
    cem_match = matcher.score_match("CEM-OPCE-001", "Bestway Ordinary Portland Cement 50 KG")
    assert cem_match.is_match and cem_match.confidence >= 0.55

    saria_match = matcher.score_match("STL-REBA-002", "3 Soot Saria Grade 60 per Ton")
    assert saria_match.is_match and saria_match.confidence >= 0.55

    # Brand guardrail rejection (Lucky != Bestway)
    wrong_brand = matcher.score_match("CEM-OPCE-001", "Lucky Cement OPC 50kg Bag")
    assert not wrong_brand.is_match and wrong_brand.rejection_reason is not None
    assert "Brand mismatch" in wrong_brand.rejection_reason

    # Spec guardrail rejections (Grade 40 != Grade 60, 25mm != 20mm)
    wrong_grade = matcher.score_match("STL-REBA-002", '3/8" Dia Steel Deformed Bars Grade 40')
    assert not wrong_grade.is_match and "grade" in (wrong_grade.rejection_reason or "").lower()

    wrong_size = matcher.score_match("PLB-PPPI-002", "25mm Dia PPRC Pipe PN-20")
    assert not wrong_size.is_match and "mm_size" in (wrong_size.rejection_reason or "")

    # Noise filtering (cement mixer != cement)
    noise = matcher.score_match("CEM-OPCE-001", "Cement Mixer Machine 5HP Diesel")
    assert not noise.is_match and noise.is_noise


def test_semantic_matcher_with_minilm() -> None:
    matcher = NLPMatcher(use_semantic_model=True)

    cem = matcher.score_match("CEM-OPCE-001", "Bestway Ordinary Portland Cement 50 KG")
    assert cem.is_match and cem.confidence >= 0.65 and cem.semantic_score >= 0.70

    saria = matcher.score_match("STL-REBA-002", "3 Soot Saria Grade 60 per Ton")
    assert saria.is_match and saria.confidence >= 0.65 and saria.predicted_category == "steel"

    pprc = matcher.score_match("PLB-PPPI-002", "20mm PPRC Pipe PN20 Hot and Cold Water")
    assert pprc.is_match and pprc.confidence >= 0.65 and pprc.predicted_category == "plumbing"

    # Unrelated product in same brand/category style should fall below 0.65
    unrelated = matcher.score_match("PLB-PPPI-002", "Kitchen Sink Single Bowl Stainless Steel")
    assert not unrelated.is_match and unrelated.confidence < 0.65


def test_sqlite_cache_ttl_and_invalidation(tmp_path: Path) -> None:
    cache = QuoteCache(db_path=tmp_path / "test_cache.db", ttl_seconds=60)
    assert cache.get("CEM-OPCE-001") is None

    cache.set("CEM-OPCE-001", [{"vendor_name": "V1", "raw_price": 1440.0}], vendors_scanned=4)
    hit = cache.get("CEM-OPCE-001")
    assert hit is not None
    assert hit["vendors_scanned"] == 4
    assert hit["quotes"][0]["raw_price"] == 1440.0

    cache.invalidate("CEM-OPCE-001")
    assert cache.get("CEM-OPCE-001") is None

    expired_cache = QuoteCache(db_path=tmp_path / "expired.db", ttl_seconds=-1)
    expired_cache.set("CEM-OPCE-001", [], vendors_scanned=1)
    assert expired_cache.get("CEM-OPCE-001") is None


def test_async_scraper_error_isolation() -> None:
    class FailingScraper(BaseVendorScraper):
        vendor_name = "BrokenPortal"

        async def fetch_quotes(
            self,
            item: dict,
            client: httpx.AsyncClient,
            allow_live_http: bool = False,
        ) -> list[RawVendorQuote]:
            raise RuntimeError("Simulated 503 outage")

    sample_item = json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))[0]
    scrapers = [FailingScraper()] + default_scrapers()
    quotes, scanned, warnings = asyncio.run(
        scrape_all_vendors(sample_item, scrapers=scrapers, allow_live_http=False)
    )

    assert scanned == 5
    assert len(warnings) == 1 and "BrokenPortal failed" in warnings[0]
    assert len(quotes) >= 4


def test_ranker_excludes_outliers_before_scoring() -> None:
    matcher = NLPMatcher(use_semantic_model=False, match_threshold=0.55)
    item = matcher.items_by_id["CEM-OPCE-001"]
    now_iso = datetime.now(tz=timezone.utc).isoformat()

    raw_quotes = [
        RawVendorQuote("V1", "Bestway Cement OPC 50kg", 1420.0, "bag", "https://v1.pk", 90.0, "fixture", now_iso),
        RawVendorQuote("V2", "Bestway Cement OPC 50kg", 1460.0, "bag", "https://v2.pk", 85.0, "fixture", now_iso),
        RawVendorQuote("V3", "Bestway Cement OPC 50kg", 1480.0, "bag", "https://v3.pk", 80.0, "fixture", now_iso),
        RawVendorQuote("V4-Broken", "Bestway Cement OPC 50kg", 120.0, "bag", "https://v4.pk", 95.0, "fixture", now_iso),
    ]

    ranked, rejected, best, market_avg, savings_pct, savings_amt = rank_quotes(item, raw_quotes, matcher)
    assert len(rejected) == 0
    assert best is not None and best.vendor_name == "V1"
    assert best.rank == 1 and not best.is_outlier
    assert market_avg == round((1420.0 + 1460.0 + 1480.0) / 3, 2)
    assert savings_amt is not None and savings_amt > 0
    assert savings_pct is not None and savings_pct > 0

    outliers = [q for q in ranked if q.is_outlier]
    assert len(outliers) == 1 and outliers[0].vendor_name == "V4-Broken"
    assert outliers[0].rank is None and outliers[0].deal_score is None


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    app = create_app(
        taxonomy_path=DEFAULT_OUTPUT_PATH,
        cache_db_path=tmp_path / "api_cache.db",
        use_semantic_model=False,
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["items_loaded"] == 390
        assert health_data["classifier_loaded"] is True

        items_resp = client.get("/api/items")
        assert items_resp.status_code == 200
        items_data = items_resp.json()
        assert items_data["total_items"] == 390
        assert len(items_data["categories"]) == 13

        # 1. Compare cement (tests cache miss -> populate, plus noise rejection of cement mixer)
        cmp_cem = client.post("/api/compare", json={"item_id": "CEM-OPCE-001", "force_refresh": False})
        assert cmp_cem.status_code == 200
        cem_data = cmp_cem.json()
        assert cem_data["cache_hit"] is False
        assert cem_data["vendors_scanned"] == 4
        assert cem_data["best_deal"] is not None
        assert any("Mixer" in r["raw_title"] for r in cem_data["rejected_quotes"])

        # 2. Repeat request -> cache hit
        cmp_cached = client.post("/api/compare", json={"item_id": "CEM-OPCE-001", "force_refresh": False})
        assert cmp_cached.status_code == 200
        assert cmp_cached.json()["cache_hit"] is True

        # 3. Force refresh -> bypasses cache
        cmp_fresh = client.post("/api/compare", json={"item_id": "CEM-OPCE-001", "force_refresh": True})
        assert cmp_fresh.status_code == 200
        assert cmp_fresh.json()["cache_hit"] is False

        # 4. Compare 3/8" Grade 60 steel rebar -> verifies Ton/Maund normalization & Grade 40 rejection
        cmp_steel = client.post("/api/compare", json={"item_id": "STL-REBA-002", "force_refresh": True})
        assert cmp_steel.status_code == 200
        steel_data = cmp_steel.json()
        assert steel_data["valid_matches_count"] >= 3
        assert any("Grade 40" in r["raw_title"] for r in steel_data["rejected_quotes"])

        # 5. Unknown item_id -> 404
        missing = client.post("/api/compare", json={"item_id": "UNKNOWN-999"})
        assert missing.status_code == 404



