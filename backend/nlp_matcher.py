"""Hybrid NLP entity resolution, specification guardrails, and ML noise filtering."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

from backend.taxonomy_parser import DEFAULT_OUTPUT_PATH, extract_brand

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_MATCH_THRESHOLD = 0.65

# Pakistani market aliases -> canonical English construction specs
DOMAIN_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b3[\s-]*soot\b", re.IGNORECASE), '3/8" 3 soot'),
    (re.compile(r"\b4[\s-]*soot\b", re.IGNORECASE), '1/2" 4 soot'),
    (re.compile(r"\b5[\s-]*soot\b", re.IGNORECASE), '5/8" 5 soot'),
    (re.compile(r"\b6[\s-]*soot\b", re.IGNORECASE), '3/4" 6 soot'),
    (re.compile(r"\b8[\s-]*soot\b", re.IGNORECASE), '1" 8 soot'),
    (re.compile(r"\b10[\s-]*soot\b", re.IGNORECASE), '1.25" 10 soot'),
    (re.compile(r"\bsariy?a\b", re.IGNORECASE), "steel deformed bars"),
    (re.compile(r"\brebar\b", re.IGNORECASE), "steel deformed bars"),
    (re.compile(r"\bbajri\b", re.IGNORECASE), "crush aggregate"),
    (re.compile(r"\brait\b|\brete\b", re.IGNORECASE), "sand"),
    (re.compile(r"\bawwal\b", re.IGNORECASE), "A-Class first class"),
    (re.compile(r"\bdoem\b", re.IGNORECASE), "B-Class second class"),
    (re.compile(r"\bkhangar\b", re.IGNORECASE), "C-Class"),
    (re.compile(r"\bordinary portland cement\b", re.IGNORECASE), "OPC cement"),
    (re.compile(r"\bgr(?:ade)?[\s-]*60\b|\bg[\s-]*60\b", re.IGNORECASE), "Grade 60"),
    (re.compile(r"\bgr(?:ade)?[\s-]*40\b|\bg[\s-]*40\b", re.IGNORECASE), "Grade 40"),
    (re.compile(r"\bpn[\s-]*(\d+)\b", re.IGNORECASE), r"PN-\1"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:inch|inches|in)\b", re.IGNORECASE), r'\1"'),
)

# Out-of-domain hardware tools/machinery/services that frequently pollute search results
NOISE_TRAINING_SAMPLES: tuple[str, ...] = (
    "cement mixer machine 5HP diesel engine",
    "concrete mixer drum electric motor",
    "steel bar bending and cutting machine",
    "angle grinder machine 4 inch power tool",
    "electric hammer drill machine Bosch",
    "pipe wrench heavy duty plumbing tool",
    "paint brush and roller set 9 inch",
    "excavator rental charges per hour",
    "scaffolding rental service monthly hire",
    "brick making automatic machine",
    "water pump 1HP centrifugal motor",
    "welding inverter machine 250 amp",
)

# Negative keywords that indicate machinery/tools/rentals unless the catalog item itself uses them
NEGATIVE_NOISE_RE = re.compile(
    r"\b(?:mixer|grinder|drill|wrench|welding|inverter|rental|hire|excavator|cutter)\b",
    re.IGNORECASE,
)

# Structured technical specification extractors for hard conflict guardrails
SPEC_PATTERNS: dict[str, re.Pattern[str]] = {
    "grade": re.compile(r"\bgrade\s*(\d+)\b", re.IGNORECASE),
    "pn": re.compile(r"\bpn-(\d+)\b", re.IGNORECASE),
    "psi": re.compile(r"\b(\d{3,4})\s*psi\b", re.IGNORECASE),
    "amps": re.compile(r"\b(\d+)\s*a\b", re.IGNORECASE),
    "cores": re.compile(r"\b(\d+)/c\b", re.IGNORECASE),
    "mm_size": re.compile(r"\b(\d+(?:\.\d+)?)\s*mm\b", re.IGNORECASE),
    "inch_size": re.compile(r'(?<!\w)(\d+(?:\.\d+)?(?:/\d+)?)\s*"'),
    "gauge": re.compile(r"\b(\d+)\s*(?:gauge|swg)\b", re.IGNORECASE),
    "brick_class": re.compile(r"\b([abc]-class)\b", re.IGNORECASE),
}


@dataclass(frozen=True)
class MatchResult:
    """Entity resolution output comparing a vendor listing against a taxonomy item."""

    is_match: bool
    confidence: float
    semantic_score: float
    fuzzy_score: float
    keyword_score: float
    predicted_category: str
    is_noise: bool
    rejection_reason: Optional[str]


def normalize_construction_text(text: str) -> str:
    """Expand Pakistani construction abbreviations and standardize spec punctuation."""
    expanded = text.strip()
    for pattern, replacement in DOMAIN_ALIASES:
        expanded = pattern.sub(replacement, expanded)
    expanded = re.sub(r"\s+", " ", expanded).strip()
    return expanded


def extract_specs(text: str) -> dict[str, set[str]]:
    """Extract normalized specification slots (grades, diameters, PN ratings, etc.)."""
    normalized = normalize_construction_text(text)
    specs: dict[str, set[str]] = {}
    for slot, pattern in SPEC_PATTERNS.items():
        values = {m.lower() for m in pattern.findall(normalized)}
        if values:
            specs[slot] = values
    return specs


def check_spec_guardrails(target_item: dict, vendor_title: str) -> Optional[str]:
    """Return a rejection reason if brand or technical specifications directly conflict."""
    target_brand = target_item.get("brand")
    vendor_brand = extract_brand(vendor_title)
    if target_brand and vendor_brand and target_brand.lower() != vendor_brand.lower():
        return f"Brand mismatch: expected '{target_brand}', found '{vendor_brand}'"

    target_specs = extract_specs(target_item["name"])
    vendor_specs = extract_specs(vendor_title)

    for slot, target_vals in target_specs.items():
        vendor_vals = vendor_specs.get(slot)
        if vendor_vals and not (target_vals & vendor_vals):
            return (
                f"Spec mismatch on {slot}: expected {sorted(target_vals)}, "
                f"found {sorted(vendor_vals)}"
            )
    return None


class NLPMatcher:
    """Hybrid matcher combining Sentence-Transformers, RapidFuzz, LinearSVC, and guardrails."""

    def __init__(
        self,
        taxonomy_path: Path = DEFAULT_OUTPUT_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        use_semantic_model: bool = True,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> None:
        self.items: list[dict] = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
        self.items_by_id: dict[str, dict] = {item["item_id"]: item for item in self.items}
        self.match_threshold = match_threshold

        # Build canonical text representations once
        self._item_texts: list[str] = [
            normalize_construction_text(f"{item['name']} {' '.join(item['keywords'])}")
            for item in self.items
        ]

        # Stage A: TF-IDF + LinearSVC category & noise classifier (trained on 390 items + noise)
        train_texts = [normalize_construction_text(item["name"]) for item in self.items] + list(
            NOISE_TRAINING_SAMPLES
        )
        train_labels = [item["category"] for item in self.items] + ["noise"] * len(
            NOISE_TRAINING_SAMPLES
        )
        self._clf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X_train = self._clf_vectorizer.fit_transform(train_texts)
        self._classifier = LinearSVC(class_weight="balanced", random_state=42)
        self._classifier.fit(X_train, train_labels)

        # Fallback lexical TF-IDF matrix (also used when semantic embeddings are disabled)
        self._lex_vectorizer = TfidfVectorizer(ngram_range=(1, 2), analyzer="word")
        self._lex_matrix = self._lex_vectorizer.fit_transform(self._item_texts)

        # Stage B: Sentence-Transformers dense semantic embeddings (pre-computed at startup)
        self._embedder = None
        self._item_embeddings: Optional[np.ndarray] = None
        if use_semantic_model:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(model_name)
            self._item_embeddings = self._embedder.encode(
                self._item_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def classify_listing(self, raw_title: str) -> tuple[str, bool]:
        """Predict category (or `'noise'`) using `LinearSVC` + negative keyword guardrails."""
        expanded = normalize_construction_text(raw_title)
        if NEGATIVE_NOISE_RE.search(expanded):
            return "noise", True

        vec = self._clf_vectorizer.transform([expanded])
        predicted = str(self._classifier.predict(vec)[0])
        return predicted, (predicted == "noise")

    def _semantic_similarity(self, item_index: int, expanded_title: str) -> float:
        """Compute semantic cosine similarity (falls back to TF-IDF cosine if offline)."""
        if self._embedder is not None and self._item_embeddings is not None:
            query_vec = self._embedder.encode(
                [expanded_title],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            score = float(np.dot(self._item_embeddings[item_index], query_vec))
            return max(0.0, min(1.0, score))

        query_tfidf = self._lex_vectorizer.transform([expanded_title])
        score = float(cosine_similarity(self._lex_matrix[item_index], query_tfidf)[0, 0])
        return max(0.0, min(1.0, score))

    def score_match(self, item_id: str, raw_title: str) -> MatchResult:
        """Evaluate how confidently `raw_title` matches the catalog item `item_id`."""
        if item_id not in self.items_by_id:
            raise KeyError(f"Unknown item_id: {item_id}")

        item = self.items_by_id[item_id]
        item_index = next(i for i, row in enumerate(self.items) if row["item_id"] == item_id)
        expanded_title = normalize_construction_text(raw_title)

        predicted_cat, is_noise = self.classify_listing(raw_title)
        if is_noise:
            return MatchResult(
                is_match=False,
                confidence=0.0,
                semantic_score=0.0,
                fuzzy_score=0.0,
                keyword_score=0.0,
                predicted_category=predicted_cat,
                is_noise=True,
                rejection_reason="Filtered as non-material tool/machinery/rental noise",
            )

        guardrail_err = check_spec_guardrails(item, raw_title)
        if guardrail_err is not None:
            return MatchResult(
                is_match=False,
                confidence=0.0,
                semantic_score=0.0,
                fuzzy_score=0.0,
                keyword_score=0.0,
                predicted_category=predicted_cat,
                is_noise=False,
                rejection_reason=guardrail_err,
            )

        semantic_score = self._semantic_similarity(item_index, expanded_title)

        target_expanded = normalize_construction_text(item["name"])
        fuzzy_score = fuzz.token_set_ratio(target_expanded.lower(), expanded_title.lower()) / 100.0

        kw_tokens = {kw.lower() for kw in item["keywords"] if len(kw) > 1}
        title_lower = expanded_title.lower()
        hits = sum(1 for kw in kw_tokens if kw in title_lower)
        keyword_score = hits / len(kw_tokens) if kw_tokens else 0.0

        # Blend dense semantics + fuzzy lexical match + catalog keyword coverage
        confidence = 0.55 * semantic_score + 0.30 * fuzzy_score + 0.15 * keyword_score

        # Small boost when LinearSVC agrees with the target item's category
        if predicted_cat == item["category"]:
            confidence = min(1.0, confidence + 0.05)

        confidence = round(max(0.0, min(1.0, confidence)), 4)
        is_match = confidence >= self.match_threshold
        rejection_reason = (
            None
            if is_match
            else f"Confidence {confidence:.2f} below threshold {self.match_threshold:.2f}"
        )

        return MatchResult(
            is_match=is_match,
            confidence=confidence,
            semantic_score=round(semantic_score, 4),
            fuzzy_score=round(fuzzy_score, 4),
            keyword_score=round(keyword_score, 4),
            predicted_category=predicted_cat,
            is_noise=False,
            rejection_reason=rejection_reason,
        )
