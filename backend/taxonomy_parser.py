"""Parse raw Respak taxonomy text into a validated, structured JSON catalog."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

DEFAULT_INPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_taxonomy.txt"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "taxonomy.json"

CATEGORY_CODES: dict[str, str] = {
    "adhesives_sealants": "ADH",
    "cement": "CEM",
    "earthwork": "ERT",
    "electrical": "ELC",
    "fasteners_hardware": "FST",
    "finishing_carpentry": "FNC",
    "finishing_surfaces": "FNS",
    "masonry": "MSN",
    "plumbing": "PLB",
    "roofing": "ROF",
    "scaffolding_shuttering": "SCF",
    "steel": "STL",
    "waterproofing_insulation": "WTP",
}

# Ordered longest-first so compound brands (e.g. "Pakcem", "FF Steel") match cleanly.
KNOWN_BRANDS: tuple[str, ...] = (
    "Bestway Pakcem",
    "Five Star Steel",
    "Brighto Paints",
    "Berger Paints",
    "Dulux Paints",
    "Diamond Paints",
    "Master Paints",
    "Amreli Steels",
    "Ittehad Steel",
    "Mughal Steel",
    "Naveena Steel",
    "Maple Leaf",
    "Agha Steel",
    "Moiz Steel",
    "Union Steel",
    "DG Khan",
    "FF Steel",
    "AF Steel",
    "Gharibwal",
    "Bestway",
    "Pakcem",
    "Fauji",
    "Lucky",
    "Cherat",
    "Pioneer",
    "Kohat",
    "Flying",
    "Falcon",
    "Attock",
    "Askari",
    "Paidar",
    "Brighto",
    "Berger",
    "Dulux",
    "Diamond",
    "Master",
    "Fevicol",
    "ICI",
)

STOP_WORDS: frozenset[str] = frozenset({
    "per",
    "and",
    "for",
    "the",
    "bag",
    "kg",
    "sqft",
    "cft",
    "liter",
    "meter",
    "foot",
    "piece",
    "pcs",
    "box",
    "can",
    "cartridge",
    "100",
    "1000",
})

CATEGORY_RE = re.compile(r"^##\s+([a-z0-9_]+)\s+\((\d+)\s+items?\)$")
SUBCATEGORY_RE = re.compile(r"^--\s+([a-z0-9_]+)\s+\((\d+)\)$")
ITEM_RE = re.compile(r"^•\s+(.+?)\s+\[([a-z0-9_]+)\]$")
PACK_SIZE_RE = re.compile(r"\((?:per\s+)?(\d+(?:\.\d+)?)\s*(kg|g|ml|l|liter)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PackSize:
    """Explicit pack weight or volume parsed from an item's title."""

    value: float
    unit: str


@dataclass(frozen=True)
class TaxonomyItem:
    """Single standardized item in Respak's 390-item construction catalog."""

    item_id: str
    category: str
    sub_category: str
    name: str
    unit: str
    pack_size: Optional[PackSize]
    keywords: list[str]
    brand: Optional[str]


def _make_sub_code(sub_category: str) -> str:
    """Build a short, deterministic code from a snake_case sub-category name."""
    parts = [p for p in sub_category.split("_") if p]
    if len(parts) == 1:
        return parts[0][:4].upper()
    # Combine first 2 chars of first two words (e.g. pvc_fittings -> PVFI, pvc_pipe -> PVPI)
    return (parts[0][:2] + parts[1][:2]).upper()


def extract_pack_size(name: str) -> Optional[PackSize]:
    """Extract pack weight/volume like `(50kg Bag)` or `(per 20kg Bag)` if present."""
    match = PACK_SIZE_RE.search(name)
    if not match:
        return None
    unit = match.group(2).lower()
    if unit == "l":
        unit = "liter"
    return PackSize(value=float(match.group(1)), unit=unit)


def extract_brand(name: str) -> Optional[str]:
    """Return the canonical brand mentioned in `name`, or None for generic items."""
    for brand in KNOWN_BRANDS:
        if re.search(rf"(?<!\w){re.escape(brand)}(?!\w)", name, re.IGNORECASE):
            # Normalize e.g. "Brighto Paints" -> "Brighto", "Bestway Pakcem" -> "Pakcem"
            if brand == "Bestway Pakcem":
                return "Pakcem"
            if brand.endswith(" Paints"):
                return brand[: -len(" Paints")]
            return brand
    return None


def extract_keywords(
    name: str,
    brand: Optional[str],
    pack_size: Optional[PackSize] = None,
) -> list[str]:
    """Extract deduplicated search/specification tokens from an item name."""
    # Strip trailing `(per ...)` unit hint before tokenizing
    cleaned = re.sub(r"\(per\s+[^)]+\)", "", name, flags=re.IGNORECASE)
    # Keep numeric fractions/codes like `3/8"`, `2/C`, `PN-20`, `1.5mm`, but split word/word slashes
    raw_tokens = re.findall(
        r'\d+(?:\.\d+)?/\d+"?|\d+/[A-Za-z]+|[A-Za-z0-9]+(?:[."-][A-Za-z0-9"]+)*"?',
        cleaned,
    )

    seen: set[str] = set()
    keywords: list[str] = []

    def _add(token: str) -> None:
        stripped = token.strip("-.")
        low = stripped.lower()
        if not stripped or low in STOP_WORDS or low in seen:
            return
        seen.add(low)
        keywords.append(stripped)

    if brand:
        for part in brand.split():
            _add(part)

    for token in raw_tokens:
        _add(token)

    if pack_size is not None:
        val = int(pack_size.value) if pack_size.value.is_integer() else pack_size.value
        _add(f"{val}{pack_size.unit}")

    return keywords


def parse_taxonomy_file(input_path: Path = DEFAULT_INPUT_PATH) -> list[TaxonomyItem]:
    """Parse `raw_taxonomy.txt` and validate category/sub-category counts."""
    lines = input_path.read_text(encoding="utf-8").splitlines()

    items: list[TaxonomyItem] = []
    seen_ids: set[str] = set()

    current_cat: Optional[str] = None
    expected_cat_count = 0
    actual_cat_count = 0

    current_sub: Optional[str] = None
    expected_sub_count = 0
    actual_sub_count = 0
    sub_counters: dict[tuple[str, str], int] = {}

    def _flush_subcategory() -> None:
        if current_sub is not None and actual_sub_count != expected_sub_count:
            raise ValueError(
                f"Sub-category '{current_cat}/{current_sub}' expected {expected_sub_count} items, "
                f"found {actual_sub_count}"
            )

    def _flush_category() -> None:
        _flush_subcategory()
        if current_cat is not None and actual_cat_count != expected_cat_count:
            raise ValueError(
                f"Category '{current_cat}' expected {expected_cat_count} items, "
                f"found {actual_cat_count}"
            )

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("FULL ITEM TAXONOMY") or set(line) == {"="}:
            continue

        if cat_match := CATEGORY_RE.match(line):
            _flush_category()
            current_cat = cat_match.group(1)
            if current_cat not in CATEGORY_CODES:
                raise ValueError(f"Line {line_no}: unknown category '{current_cat}'")
            expected_cat_count = int(cat_match.group(2))
            actual_cat_count = 0
            current_sub = None
            expected_sub_count = 0
            actual_sub_count = 0
            continue

        if sub_match := SUBCATEGORY_RE.match(line):
            if current_cat is None:
                raise ValueError(f"Line {line_no}: sub-category '{line}' before any category")
            _flush_subcategory()
            current_sub = sub_match.group(1)
            expected_sub_count = int(sub_match.group(2))
            actual_sub_count = 0
            continue

        if item_match := ITEM_RE.match(line):
            if current_cat is None or current_sub is None:
                raise ValueError(f"Line {line_no}: item '{line}' outside category/sub-category")

            name = item_match.group(1).strip()
            unit = item_match.group(2).strip()
            if not name or not unit:
                raise ValueError(f"Line {line_no}: empty name or unit in '{line}'")

            key = (current_cat, current_sub)
            idx = sub_counters.get(key, 0) + 1
            sub_counters[key] = idx

            item_id = f"{CATEGORY_CODES[current_cat]}-{_make_sub_code(current_sub)}-{idx:03d}"
            if item_id in seen_ids:
                raise ValueError(f"Line {line_no}: duplicate generated item_id '{item_id}'")
            seen_ids.add(item_id)

            brand = extract_brand(name)
            pack_size = extract_pack_size(name)
            keywords = extract_keywords(name, brand, pack_size)

            items.append(
                TaxonomyItem(
                    item_id=item_id,
                    category=current_cat,
                    sub_category=current_sub,
                    name=name,
                    unit=unit,
                    pack_size=pack_size,
                    keywords=keywords,
                    brand=brand,
                )
            )
            actual_cat_count += 1
            actual_sub_count += 1
            continue

        raise ValueError(f"Line {line_no}: unrecognized taxonomy format: {line!r}")

    _flush_category()
    return items


def build_taxonomy_json(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> list[dict]:
    """Parse raw taxonomy, write structured JSON to `output_path`, and return records."""
    items = parse_taxonomy_file(input_path)
    records = [asdict(item) for item in items]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return records


if __name__ == "__main__":
    catalog = build_taxonomy_json()
    categories = {row["category"] for row in catalog}
    sub_categories = {(row["category"], row["sub_category"]) for row in catalog}
    units = {row["unit"] for row in catalog}
    print(
        f"Generated {DEFAULT_OUTPUT_PATH} with {len(catalog)} items "
        f"across {len(categories)} categories, {len(sub_categories)} sub-categories, "
        f"and {len(units)} units."
    )
