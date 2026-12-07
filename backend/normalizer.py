"""Unit normalization and statistical price outlier detection for Respak."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Optional

# Canonical base dimensions for convertible unit families.
# Each entry maps a normalized unit alias -> (dimension, factor_to_base_unit).
# Base units:
#   mass   -> kg
#   length -> meter
#   area   -> sqft
#   volume -> cft
#   liquid -> liter
#   count  -> piece
UNIT_SPECS: dict[str, tuple[str, float]] = {
    # Mass (base: kg)
    "kg": ("mass", 1.0),
    "kgs": ("mass", 1.0),
    "kilogram": ("mass", 1.0),
    "kilograms": ("mass", 1.0),
    "g": ("mass", 0.001),
    "gram": ("mass", 0.001),
    "grams": ("mass", 0.001),
    "ton": ("mass", 1000.0),
    "tons": ("mass", 1000.0),
    "tonne": ("mass", 1000.0),
    "tonnes": ("mass", 1000.0),
    "metric ton": ("mass", 1000.0),
    "metric tonne": ("mass", 1000.0),
    "mt": ("mass", 1000.0),
    "maund": ("mass", 40.0),
    "mann": ("mass", 40.0),
    # Length (base: meter)
    "meter": ("length", 1.0),
    "meters": ("length", 1.0),
    "metre": ("length", 1.0),
    "metres": ("length", 1.0),
    "m": ("length", 1.0),
    "mtr": ("length", 1.0),
    "mtrs": ("length", 1.0),
    "foot": ("length", 0.3048),
    "feet": ("length", 0.3048),
    "ft": ("length", 0.3048),
    "rft": ("length", 0.3048),
    "yard": ("length", 0.9144),
    "yards": ("length", 0.9144),
    "yd": ("length", 0.9144),
    "yds": ("length", 0.9144),
    "coil": ("length", 90.0),  # Standard Pakistan wire coil = 90 meters unless specified
    # Area (base: sqft)
    "sqft": ("area", 1.0),
    "sq ft": ("area", 1.0),
    "sq.ft": ("area", 1.0),
    "sft": ("area", 1.0),
    "square foot": ("area", 1.0),
    "square feet": ("area", 1.0),
    "sqm": ("area", 10.7639104167),
    "sq m": ("area", 10.7639104167),
    "sq.m": ("area", 10.7639104167),
    "m2": ("area", 10.7639104167),
    "square meter": ("area", 10.7639104167),
    "square meters": ("area", 10.7639104167),
    # Volume (base: cft)
    "cft": ("volume", 1.0),
    "cu ft": ("volume", 1.0),
    "cu.ft": ("volume", 1.0),
    "cubic foot": ("volume", 1.0),
    "cubic feet": ("volume", 1.0),
    "cum": ("volume", 35.3146667215),
    "m3": ("volume", 35.3146667215),
    "cubic meter": ("volume", 35.3146667215),
    "cubic meters": ("volume", 35.3146667215),
    "brass": ("volume", 100.0),
    "100 cft": ("volume", 100.0),
    # Liquid (base: liter)
    "liter": ("liquid", 1.0),
    "liters": ("liquid", 1.0),
    "litre": ("liquid", 1.0),
    "litres": ("liquid", 1.0),
    "l": ("liquid", 1.0),
    "ltr": ("liquid", 1.0),
    "ltrs": ("liquid", 1.0),
    "ml": ("liquid", 0.001),
    "milliliter": ("liquid", 0.001),
    "gallon": ("liquid", 3.785411784),
    "gallons": ("liquid", 3.785411784),
    "gal": ("liquid", 3.785411784),
    "quarter": ("liquid", 0.946352946),
    # Count (base: piece)
    "piece": ("count", 1.0),
    "pieces": ("count", 1.0),
    "pc": ("count", 1.0),
    "pcs": ("count", 1.0),
    "each": ("count", 1.0),
    "unit": ("count", 1.0),
    "nos": ("count", 1.0),
    "no": ("count", 1.0),
    "brick": ("count", 1.0),
    "bricks": ("count", 1.0),
    "pair": ("count", 2.0),
    "dozen": ("count", 12.0),
    "100_pcs": ("count", 100.0),
    "100 pcs": ("count", 100.0),
    "100pcs": ("count", 100.0),
    "1000_bricks": ("count", 1000.0),
    "1000 bricks": ("count", 1000.0),
    "1000pcs": ("count", 1000.0),
    "thousand": ("count", 1000.0),
    # Discrete container units (compatible within same container type)
    "can": ("can", 1.0),
    "cans": ("can", 1.0),
    "tin": ("can", 1.0),
    "cartridge": ("cartridge", 1.0),
    "cartridges": ("cartridge", 1.0),
    "tube": ("cartridge", 1.0),
    "box": ("box", 1.0),
    "boxes": ("box", 1.0),
}

EXPLICIT_MULTIPLIER_RE = re.compile(
    r"(?:^|\b)(\d+(?:\.\d+)?)\s*"
    r"(kg|kgs|g|gram|grams|m|mtr|meter|meters|metre|ft|feet|foot|yd|yard|yards|"
    r"l|ltr|liter|liters|litre|sqft|sqm|cft|pcs|pieces|bricks)\b"
    r"(?:\s*(?:bag|coil|length|pipe|box|pack|packet|drum|bucket|gallon|can|trolley))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NormalizationResult:
    """Result of normalizing a raw vendor price into the target taxonomy unit."""

    success: bool
    normalized_price: Optional[float]
    target_unit: str
    conversion_note: str


@dataclass(frozen=True)
class OutlierResult:
    """Outlier assessment for a single normalized vendor price."""

    is_outlier: bool
    deviation_pct: Optional[float]
    reason: Optional[str]


def _clean_unit_text(unit_text: str) -> str:
    """Normalize raw unit strings such as `'per Kg'` or `'PKR / 50kg Bag'`."""
    cleaned = unit_text.strip().lower()
    cleaned = re.sub(r"^(?:per|pkr|rs\.?)\s*/?\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _resolve_pack_spec(
    raw_unit: str,
    raw_title: str,
    target_pack_size: Optional[dict] = None,
) -> Optional[tuple[str, float]]:
    """Determine `(dimension, factor_to_base)` from `raw_unit` and title context."""
    cleaned = _clean_unit_text(raw_unit)

    # 1. Explicit quantity inside raw_unit first (e.g. "50kg bag", "90m coil", "20ft length")
    if match := EXPLICIT_MULTIPLIER_RE.search(cleaned):
        qty = float(match.group(1))
        inner_unit = match.group(2).lower()
        if inner_unit in UNIT_SPECS:
            dim, factor = UNIT_SPECS[inner_unit]
            return dim, qty * factor

    # 2. Direct lookup (e.g. "ton", "maund", "sqft", "1000 bricks")
    if cleaned in UNIT_SPECS:
        # For generic "coil" / "length" / "bag" / "box", check if raw_title gives exact pack size
        if cleaned in {"coil", "length", "pipe", "drum", "bucket", "box", "packet", "trolley"}:
            if title_match := EXPLICIT_MULTIPLIER_RE.search(raw_title):
                qty = float(title_match.group(1))
                inner_unit = title_match.group(2).lower()
                if inner_unit in UNIT_SPECS:
                    dim, factor = UNIT_SPECS[inner_unit]
                    return dim, qty * factor
        return UNIT_SPECS[cleaned]

    # 3. Bagged goods (use item-specific pack_size or explicit weight in vendor title)
    if "bag" in cleaned:
        if title_match := EXPLICIT_MULTIPLIER_RE.search(raw_title):
            qty = float(title_match.group(1))
            inner_unit = title_match.group(2).lower()
            if inner_unit in UNIT_SPECS:
                dim, factor = UNIT_SPECS[inner_unit]
                return dim, qty * factor
        if target_pack_size and target_pack_size.get("unit") in UNIT_SPECS:
            dim, factor = UNIT_SPECS[target_pack_size["unit"]]
            return dim, float(target_pack_size["value"]) * factor
        return ("bag", 1.0)

    # 4. Generic length/pipe/roll/sheet containers with dimensions in title (e.g., "20ft length")
    if cleaned in {"length", "pipe", "bar", "sheet", "drum", "bucket", "packet", "pack", "trolley"}:
        if title_match := EXPLICIT_MULTIPLIER_RE.search(raw_title):
            qty = float(title_match.group(1))
            inner_unit = title_match.group(2).lower()
            if inner_unit in UNIT_SPECS:
                dim, factor = UNIT_SPECS[inner_unit]
                return dim, qty * factor

    return None


def normalize_price(
    raw_price: float,
    raw_unit: str,
    target_unit: str,
    raw_title: str = "",
    target_pack_size: Optional[dict] = None,
) -> NormalizationResult:
    """Convert `raw_price` (in `raw_unit`) into `target_unit`.

    Rejects zero/negative prices and incompatible physical dimensions so raw
    prices with mismatched units are never silently compared.
    """
    if raw_price <= 0:
        return NormalizationResult(
            success=False,
            normalized_price=None,
            target_unit=target_unit,
            conversion_note=f"Invalid non-positive price: {raw_price}",
        )

    cleaned_raw = _clean_unit_text(raw_unit)
    cleaned_target = _clean_unit_text(target_unit)

    # Exact string match (handles container units like bag->bag, can->can, cartridge->cartridge)
    if cleaned_raw == cleaned_target:
        return NormalizationResult(
            success=True,
            normalized_price=round(float(raw_price), 2),
            target_unit=target_unit,
            conversion_note=f"Direct unit match ({target_unit})",
        )

    # Resolve target dimension & factor
    if cleaned_target == "bag":
        if target_pack_size and target_pack_size.get("unit") in UNIT_SPECS:
            dim, factor = UNIT_SPECS[target_pack_size["unit"]]
            target_spec: Optional[tuple[str, float]] = (dim, float(target_pack_size["value"]) * factor)
        else:
            target_spec = ("bag", 1.0)
    else:
        target_spec = UNIT_SPECS.get(cleaned_target)

    raw_spec = _resolve_pack_spec(raw_unit, raw_title, target_pack_size)

    if target_spec is None or raw_spec is None:
        return NormalizationResult(
            success=False,
            normalized_price=None,
            target_unit=target_unit,
            conversion_note=f"Unsupported unit conversion: '{raw_unit}' -> '{target_unit}'",
        )

    raw_dim, raw_factor = raw_spec
    target_dim, target_factor = target_spec

    if raw_dim != target_dim:
        return NormalizationResult(
            success=False,
            normalized_price=None,
            target_unit=target_unit,
            conversion_note=f"Incompatible dimensions: '{raw_unit}' ({raw_dim}) vs '{target_unit}' ({target_dim})",
        )

    # Price per base unit = raw_price / raw_factor; Price per target unit = base_price * target_factor
    normalized = (float(raw_price) / raw_factor) * target_factor
    return NormalizationResult(
        success=True,
        normalized_price=round(normalized, 2),
        target_unit=target_unit,
        conversion_note=f"Converted {raw_unit} -> {target_unit} (factor={target_factor / raw_factor:.4g})",
    )


def detect_outliers(
    prices: list[float],
    max_deviation_ratio: float = 0.30,
) -> list[OutlierResult]:
    """Flag statistical price outliers relative to the peer median.

    For `n >= 3`, flags quotes deviating beyond `±max_deviation_ratio` (default ±30%)
    from the median. For `n == 2`, only flags extreme spread (`> 3x` apart) so two
    slightly different valid quotes do not cancel each other out.
    """
    n = len(prices)
    if n == 0:
        return []
    if n == 1:
        p = prices[0]
        if p <= 0:
            return [OutlierResult(True, None, "Non-positive price")]
        return [OutlierResult(False, 0.0, None)]

    if n == 2:
        low, high = min(prices), max(prices)
        if low <= 0:
            return [
                OutlierResult(p <= 0, None, "Non-positive price" if p <= 0 else None)
                for p in prices
            ]
        if high / low > 3.0:
            median = statistics.median(prices)
            return [
                OutlierResult(
                    True,
                    round(((p - median) / median) * 100, 1),
                    f"Extreme 2-vendor price spread ({high / low:.1f}x)",
                )
                for p in prices
            ]
        median = statistics.median(prices)
        return [
            OutlierResult(False, round(((p - median) / median) * 100, 1), None)
            for p in prices
        ]

    valid_positive = [p for p in prices if p > 0]
    if not valid_positive:
        return [OutlierResult(True, None, "Non-positive price") for _ in prices]

    median = statistics.median(valid_positive)
    results: list[OutlierResult] = []
    for price in prices:
        if price <= 0:
            results.append(OutlierResult(True, None, "Non-positive price"))
            continue
        ratio_diff = (price - median) / median
        pct = round(ratio_diff * 100, 1)
        if abs(ratio_diff) > max_deviation_ratio:
            direction = "above" if ratio_diff > 0 else "below"
            results.append(
                OutlierResult(
                    is_outlier=True,
                    deviation_pct=pct,
                    reason=f"{abs(pct):.1f}% {direction} market median ({median:.2f})",
                )
            )
        else:
            results.append(OutlierResult(is_outlier=False, deviation_pct=pct, reason=None))
    return results
