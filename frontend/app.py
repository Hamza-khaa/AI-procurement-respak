"""Streamlit interactive procurement dashboard for Respak Price Intelligence."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("RESPAK_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Respak Material Price Intelligence",
    page_icon="🏗️",
    layout="wide",
)


@st.cache_data(ttl=300)
def fetch_catalog(api_url: str) -> dict[str, Any]:
    """Fetch the 390-item catalog grouped by category and sub-category."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{api_url}/api/items")
        resp.raise_for_status()
        return resp.json()


def compare_item(api_url: str, item_id: str, force_refresh: bool) -> dict[str, Any]:
    """Call POST /api/compare to retrieve ranked vendor prices."""
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{api_url}/api/compare",
            json={"item_id": item_id, "force_refresh": force_refresh},
        )
        resp.raise_for_status()
        return resp.json()


def main() -> None:
    st.title("🏗️ Respak Construction Material Price Intelligence")
    st.caption(
        "AI-powered procurement comparison across Respak's 390-item taxonomy "
        "(Async Scraping • NLP Entity Resolution • Unit Normalization • Deal Ranking)"
    )

    with st.sidebar:
        st.header("Filters & Settings")
        api_url = st.text_input("FastAPI Backend URL", value=API_BASE_URL).rstrip("/")
        force_refresh = st.checkbox("Force Live Scrape (Bypass Cache)", value=False)

    try:
        catalog = fetch_catalog(api_url)
    except Exception as exc:
        st.error(
            f"Could not connect to FastAPI backend at `{api_url}`. "
            f"Start it with `uvicorn backend.main:app --reload`.\n\nDetails: {exc}"
        )
        return

    categories_map: dict[str, dict[str, list[dict[str, Any]]]] = catalog["categories"]
    all_items: list[dict[str, Any]] = catalog["items"]

    with st.sidebar:
        category_options = ["All Categories"] + sorted(categories_map.keys())
        selected_cat = st.selectbox(
            "Category (13)",
            options=category_options,
            format_func=lambda c: c.replace("_", " ").title() if c != "All Categories" else c,
        )

        if selected_cat == "All Categories":
            sub_options = ["All Sub-Categories"]
        else:
            sub_options = ["All Sub-Categories"] + sorted(categories_map[selected_cat].keys())

        selected_sub = st.selectbox(
            "Sub-Category",
            options=sub_options,
            format_func=lambda s: s.replace("_", " ").title() if s != "All Sub-Categories" else s,
        )

        st.divider()
        st.metric("Catalog Size", f"{catalog['total_items']} items")

    filtered_items = [
        item
        for item in all_items
        if (selected_cat == "All Categories" or item["category"] == selected_cat)
        and (selected_sub == "All Sub-Categories" or item["sub_category"] == selected_sub)
    ]

    if not filtered_items:
        st.warning("No items match the selected category filter.")
        return

    col_select, col_btn = st.columns([4, 1.4], vertical_alignment="bottom")
    with col_select:
        selected_item = st.selectbox(
            f"Select Construction Material ({len(filtered_items)} available)",
            options=filtered_items,
            format_func=lambda it: f"{it['name']}  [{it['unit']}]  ({it['item_id']})",
        )
    with col_btn:
        run_clicked = st.button("🔍 Check Live Vendor Prices", type="primary", use_container_width=True)

    if run_clicked:
        with st.spinner(f"Scanning vendors & resolving units for {selected_item['name']}..."):
            try:
                result = compare_item(api_url, selected_item["item_id"], force_refresh)
                st.session_state["last_result"] = result
            except Exception as exc:
                st.error(f"Comparison request failed: {exc}")
                return

    result = st.session_state.get("last_result")
    if not result or result["item"]["item_id"] != selected_item["item_id"]:
        st.info("Select a material above and click **Check Live Vendor Prices** to compare vendors.")
        return

    best_deal = result.get("best_deal")
    unit = result["item"]["unit"]

    # KPI Summary Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        val = f"PKR {best_deal['normalized_price']:,.2f} / {unit}" if best_deal else "N/A"
        st.metric("Best Unit Price", val, delta=best_deal["vendor_name"] if best_deal else None)
    with kpi2:
        pct = result.get("estimated_savings_pct")
        amt = result.get("estimated_savings_amount")
        st.metric(
            "Savings vs. Market Avg",
            f"{pct:.1f}%" if pct is not None else "N/A",
            delta=f"PKR {amt:,.2f} / {unit}" if amt is not None else None,
        )
    with kpi3:
        st.metric(
            "Vendors Scanned / Valid",
            f"{result['vendors_scanned']} / {result['valid_matches_count']}",
            delta=f"{result['outliers_count']} outlier(s)" if result["outliers_count"] else "0 outliers",
        )
    with kpi4:
        cache_label = "Cache Hit" if result["cache_hit"] else "Fresh Scrape"
        st.metric("Data Freshness", cache_label, delta=result.get("cached_at", "")[:19].replace("T", " "))

    if result.get("warnings"):
        st.warning(" | ".join(result["warnings"]))

    quotes = result.get("ranked_quotes", [])
    if quotes:
        st.subheader("Ranked Vendor Comparison")
        df = pd.DataFrame(
            [
                {
                    "Rank": q["rank"] if q["rank"] is not None else "Outlier",
                    "Vendor": q["vendor_name"],
                    "Scraped Title": q["raw_title"],
                    "Raw Quote": f"PKR {q['raw_price']:,.2f} / {q['raw_unit']}",
                    f"Normalized (PKR / {unit})": q["normalized_price"],
                    "Match %": round(q["match_confidence"] * 100, 1),
                    "Outlier": f"⚠️ {q['outlier_reason']}" if q["is_outlier"] else "✅ Valid",
                    "Deal Score": q["deal_score"] if q["deal_score"] is not None else 0.0,
                    "Source": q["source_url"],
                }
                for q in quotes
            ]
        )
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Source": st.column_config.LinkColumn("Source Link"),
                f"Normalized (PKR / {unit})": st.column_config.NumberColumn(format="PKR %.2f"),
                "Deal Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            },
        )

        valid_df = df[df["Rank"] != "Outlier"].copy()
        if not valid_df.empty:
            st.subheader(f"Normalized Unit Price Comparison (PKR / {unit})")
            chart_df = valid_df.set_index("Vendor")[[f"Normalized (PKR / {unit})"]]
            st.bar_chart(chart_df, horizontal=True)
    else:
        st.warning("No valid matching vendor quotes were found for this item.")

    rejected = result.get("rejected_quotes", [])
    if rejected:
        with st.expander(f"Filtered Distractors & Rejected Listings ({len(rejected)})"):
            rej_df = pd.DataFrame(
                [
                    {
                        "Vendor": r["vendor_name"],
                        "Raw Title": r["raw_title"],
                        "Raw Quote": f"PKR {r['raw_price']:,.2f} / {r['raw_unit']}",
                        "Confidence %": round(r["match_confidence"] * 100, 1),
                        "Rejection Reason": r["reason"],
                    }
                    for r in rejected
                ]
            )
            st.dataframe(rej_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
