"""Async multi-vendor web scrapers and resilient HTML-fixture fallback providers."""

from __future__ import annotations

import asyncio
import hashlib
import html
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import httpx
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 "
        "RespakPriceIntelligence/1.0"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Approximate baseline PKR rates per catalog unit for realistic fixture generation
CATEGORY_BASE_RATES: dict[str, dict[str, float]] = {
    "cement": {"bag": 1440.0, "cft": 145.0},
    "steel": {"kg": 258.0},
    "masonry": {"1000_bricks": 16800.0, "piece": 78.0},
    "electrical": {"meter": 240.0, "foot": 48.0, "piece": 650.0},
    "plumbing": {"meter": 260.0, "foot": 135.0, "piece": 420.0},
    "finishing_surfaces": {"liter": 1850.0, "sqft": 340.0, "bag": 920.0},
    "finishing_carpentry": {"sqft": 490.0, "cft": 4800.0, "piece": 3200.0},
    "fasteners_hardware": {"kg": 460.0, "100_pcs": 290.0, "piece": 65.0, "sqft": 58.0, "box": 350.0},
    "adhesives_sealants": {"kg": 1150.0, "can": 680.0, "cartridge": 790.0, "bag": 840.0},
    "waterproofing_insulation": {"liter": 1350.0, "sqft": 145.0},
    "roofing": {"sqft": 285.0},
    "scaffolding_shuttering": {"kg": 270.0, "sqft": 210.0, "piece": 1450.0},
    "earthwork": {"cft": 38.0, "sqft": 26.0},
}


@dataclass(frozen=True)
class RawVendorQuote:
    """Unnormalized product listing scraped from a vendor page or fixture."""

    vendor_name: str
    raw_title: str
    raw_price: float
    raw_unit: str
    source_url: str
    trust_score: float
    source_type: str
    scraped_at: str


class BaseVendorScraper(ABC):
    """Abstract base class for modular Pakistani construction material scrapers."""

    vendor_name: str = "BaseVendor"
    trust_score: float = 80.0
    timeout_seconds: float = 8.0
    max_retries: int = 2

    async def _fetch_html(self, url: str, client: httpx.AsyncClient) -> str:
        """Fetch HTML with polite headers, timeout, and exponential backoff."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.get(
                    url,
                    headers=DEFAULT_HEADERS,
                    timeout=self.timeout_seconds,
                    follow_redirects=True,
                )
                response.raise_for_status()
                return response.text
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"{self.vendor_name} failed fetching {url}: {last_exc}")

    @staticmethod
    def _parse_product_cards(html_doc: str) -> list[dict[str, str]]:
        """Extract structured listing cards from HTML using BeautifulSoup."""
        soup = BeautifulSoup(html_doc, "lxml")
        cards: list[dict[str, str]] = []
        for card in soup.select(".product-card, article.listing-item"):
            title_el = card.select_one(".product-title, h2, h3")
            price_el = card.select_one(".product-price, .price")
            unit_el = card.select_one(".product-unit, .unit")
            link_el = card.select_one("a[href]")
            if not (title_el and price_el and unit_el):
                continue

            price_digits = re.sub(r"[^\d.]", "", price_el.get_text(strip=True))
            if not price_digits:
                continue

            cards.append(
                {
                    "title": title_el.get_text(" ", strip=True),
                    "price": price_digits,
                    "unit": unit_el.get_text(" ", strip=True),
                    "url": link_el["href"] if link_el else "",
                }
            )
        return cards

    @abstractmethod
    async def fetch_quotes(
        self,
        item: dict,
        client: httpx.AsyncClient,
        allow_live_http: bool = False,
    ) -> list[RawVendorQuote]:
        """Return candidate vendor quotes for a single taxonomy item."""


def _deterministic_factor(seed_key: str, low: float = 0.94, high: float = 1.09) -> float:
    """Return a reproducible multiplier in `[low, high]` from a string seed."""
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return low + (high - low) * fraction


def _base_unit_price(item: dict) -> float:
    """Estimate a realistic PKR baseline unit price for an item."""
    cat_rates = CATEGORY_BASE_RATES.get(item["category"], {})
    base = cat_rates.get(item["unit"], 500.0)
    # Add item-specific realistic variation (e.g., thicker gauge or bigger pipe)
    jitter = _deterministic_factor(item["item_id"], 0.85, 1.25)
    return round(base * jitter, 2)


def _format_vendor_listing(
    item: dict,
    vendor_profile: str,
    base_price: float,
) -> list[tuple[str, float, str]]:
    """Build realistic HTML-card tuples `(title, price, unit)` including noisy distractors."""
    name = item["name"]
    unit = item["unit"]
    category = item["category"]
    sub_cat = item["sub_category"]

    # Clean base title variations simulating real Pakistani vendor listings
    clean_name = re.sub(r"\(per\s+[^)]+\)", "", name, flags=re.IGNORECASE).strip()

    if vendor_profile == "lahore_mandi":
        factor = _deterministic_factor(f"{item['item_id']}:lahore", 0.93, 1.03)
        if category == "steel" and sub_cat in {"rebar", "rebar_by_brand"}:
            # Listed per Metric Ton instead of kg (tests Ton -> Kg normalization)
            title = clean_name.replace('3/8" Dia Steel Deformed Bars', "3 Soot Saria")
            return [(f"{title} (Factory Direct)", round(base_price * factor * 1000, 0), "metric ton")]
        if category == "masonry" and unit == "1000_bricks":
            # Listed per single brick (tests brick -> 1000_bricks normalization)
            return [(f"{clean_name} - Kiln Rate", round((base_price * factor) / 1000, 2), "per brick")]
        if category == "cement" and item.get("pack_size"):
            title = clean_name.replace("OPC", "Ordinary Portland Cement")
            return [(title, round(base_price * factor, 0), "50kg bag" if "50" in name else "bag")]
        return [(f"{clean_name} - Wholesale Rate", round(base_price * factor, 2), unit)]

    if vendor_profile == "islamabad_depot":
        factor = _deterministic_factor(f"{item['item_id']}:isb", 0.96, 1.07)
        listings: list[tuple[str, float, str]] = []
        if category == "steel" and sub_cat == "rebar":
            # Listed per Maund (40kg)
            listings.append((f"{clean_name} Wholesale", round(base_price * factor * 40, 0), "maund"))
            # Add a conflicting Grade distractor to verify spec guardrails
            other_grade = "Grade 40" if "Grade 60" in name else "Grade 60"
            listings.append(
                (re.sub(r"Grade\s+\d+", other_grade, clean_name), round(base_price * 40 * 0.9, 0), "maund")
            )
            return listings
        if unit == "meter" and sub_cat == "wire":
            # Listed per 90m coil
            return [(f"{clean_name} 90m Coil", round(base_price * factor * 90, 0), "coil")]
        if unit == "liter":
            # Listed per US gallon
            return [(f"{clean_name} Gallon Pack", round(base_price * factor * 3.7854, 0), "gallon")]
        if unit == "sqft" and category == "finishing_surfaces":
            return [(f"{clean_name} Imported", round(base_price * factor * 10.7639, 0), "sqm")]
        return [(f"{clean_name} - Ready Stock", round(base_price * factor, 2), unit)]

    if vendor_profile == "karachi_exchange":
        factor = _deterministic_factor(f"{item['item_id']}:khi", 0.95, 1.08)
        listings = [(f"{clean_name} (Verified Dealer)", round(base_price * factor, 2), unit)]
        # Inject a realistic non-material noise card for cement/steel searches
        if category == "cement":
            listings.append(("Cement Mixer Machine 5HP Diesel Engine", 145000.0, "piece"))
        elif category == "plumbing" and unit == "meter":
            listings.append((f"{clean_name} Heavy Duty Pipe Wrench", 2400.0, "piece"))
        return listings

    # "pak_builders_mart": slightly higher retail price + occasional broken-scrape outlier
    factor = _deterministic_factor(f"{item['item_id']}:pbm", 1.01, 1.11)
    listings = [(f"{clean_name} - Online Store", round(base_price * factor, 2), unit)]
    # Deterministic broken low-price listing (~20% of catalog) to demonstrate outlier filtering
    if int.from_bytes(hashlib.md5(item["item_id"].encode()).digest()[:1], "big") % 5 == 0:
        listings.append((f"{clean_name} (Advance Booking Token)", round(base_price * 0.12, 2), unit))
    return listings


class HTMLVendorScraper(BaseVendorScraper):
    """Scraper supporting optional live HTTP endpoints with HTML-fixture fallback."""

    def __init__(
        self,
        vendor_name: str,
        profile_key: str,
        base_url: str,
        trust_score: float,
        live_search_url: Optional[str] = None,
    ) -> None:
        self.vendor_name = vendor_name
        self.profile_key = profile_key
        self.base_url = base_url.rstrip("/")
        self.trust_score = trust_score
        self.live_search_url = live_search_url

    def _build_fixture_html(self, item: dict) -> str:
        """Render realistic vendor search HTML so BeautifulSoup parses real DOM markup."""
        base_price = _base_unit_price(item)
        entries = _format_vendor_listing(item, self.profile_key, base_price)
        cards_html: list[str] = []
        for idx, (title, price, unit) in enumerate(entries, start=1):
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            url = f"{self.base_url}/product/{item['item_id'].lower()}-{idx}-{slug[:32]}"
            cards_html.append(
                f"""
                <article class="product-card">
                    <h3 class="product-title">{html.escape(title)}</h3>
                    <span class="product-price">PKR {price:,.2f}</span>
                    <span class="product-unit">{html.escape(unit)}</span>
                    <a href="{html.escape(url)}">View Listing</a>
                </article>
                """
            )
        return f"<html><body><section class='results'>{''.join(cards_html)}</section></body></html>"

    async def fetch_quotes(
        self,
        item: dict,
        client: httpx.AsyncClient,
        allow_live_http: bool = False,
    ) -> list[RawVendorQuote]:
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        source_type = "fixture"
        html_doc = ""

        if allow_live_http and self.live_search_url:
            query = httpx.QueryParams({"q": item["name"]})
            try:
                html_doc = await self._fetch_html(f"{self.live_search_url}?{query}", client)
                if self._parse_product_cards(html_doc):
                    source_type = "live"
                else:
                    html_doc = ""
            except Exception:
                html_doc = ""

        if not html_doc:
            html_doc = self._build_fixture_html(item)
            source_type = "fixture"

        parsed_cards = self._parse_product_cards(html_doc)
        return [
            RawVendorQuote(
                vendor_name=self.vendor_name,
                raw_title=card["title"],
                raw_price=float(card["price"]),
                raw_unit=card["unit"],
                source_url=card["url"] or self.base_url,
                trust_score=self.trust_score,
                source_type=source_type,
                scraped_at=now_iso,
            )
            for card in parsed_cards
        ]


def default_scrapers() -> list[BaseVendorScraper]:
    """Instantiate the 4 Pakistani construction vendor/rate-portal scrapers."""
    return [
        HTMLVendorScraper(
            vendor_name="Lahore Mandi Rates",
            profile_key="lahore_mandi",
            base_url="https://rates.lahoremandi.pk",
            trust_score=92.0,
            live_search_url=os.getenv("RESPAK_VENDOR_1_URL"),
        ),
        HTMLVendorScraper(
            vendor_name="Islamabad Steel & Cement Depot",
            profile_key="islamabad_depot",
            base_url="https://islamabaddepot.pk",
            trust_score=88.0,
            live_search_url=os.getenv("RESPAK_VENDOR_2_URL"),
        ),
        HTMLVendorScraper(
            vendor_name="Karachi Hardware Exchange",
            profile_key="karachi_exchange",
            base_url="https://karachihardware.pk",
            trust_score=85.0,
            live_search_url=os.getenv("RESPAK_VENDOR_3_URL"),
        ),
        HTMLVendorScraper(
            vendor_name="PakBuilders Mart",
            profile_key="pak_builders_mart",
            base_url="https://pakbuildersmart.pk",
            trust_score=80.0,
            live_search_url=os.getenv("RESPAK_VENDOR_4_URL"),
        ),
    ]


async def scrape_all_vendors(
    item: dict,
    scrapers: Optional[list[BaseVendorScraper]] = None,
    allow_live_http: Optional[bool] = None,
) -> tuple[list[RawVendorQuote], int, list[str]]:
    """Query all vendors concurrently with `asyncio.gather` and error isolation."""
    active_scrapers = scrapers if scrapers is not None else default_scrapers()
    if allow_live_http is None:
        allow_live_http = os.getenv("RESPAK_LIVE_SCRAPE", "0") == "1"

    warnings: list[str] = []
    quotes: list[RawVendorQuote] = []

    async with httpx.AsyncClient() as client:
        tasks = [
            scraper.fetch_quotes(item, client=client, allow_live_http=allow_live_http)
            for scraper in active_scrapers
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    for scraper, result in zip(active_scrapers, results):
        if isinstance(result, Exception):
            warnings.append(f"{scraper.vendor_name} failed: {result}")
            continue
        quotes.extend(result)

    return quotes, len(active_scrapers), warnings
