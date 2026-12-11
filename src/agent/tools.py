"""LangChain @tool for Adzuna Jobs API plus deduplication and resilience."""

from __future__ import annotations

import os
import time
from typing import Any
import httpx
from langchain_core.tools import tool

from src.agent.salary import COUNTRY_TO_CURRENCY


def _normalize_adzuna_item(item: dict[str, Any], country: str) -> dict[str, Any]:
    """Extract a clean, uniform posting dictionary from an Adzuna result."""
    company_obj = item.get("company") or {}
    loc_obj = item.get("location") or {}
    company_name = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else str(company_obj)
    ) or "Unknown"
    location_name = (
        loc_obj.get("display_name")
        if isinstance(loc_obj, dict)
        else str(loc_obj)
    ) or ""

    return {
        "id": str(item.get("id", "")),
        "title": (item.get("title") or "").strip(),
        "company": company_name.strip(),
        "location": location_name.strip(),
        "created": item.get("created"),
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": item.get("salary_is_predicted", "0"),
        "salary_currency": COUNTRY_TO_CURRENCY.get(country.lower(), "USD"),
        "description": (item.get("description") or "").strip(),
        "redirect_url": item.get("redirect_url", ""),
    }


def fetch_adzuna_raw(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query Adzuna API with timeout & backoff on rate limits (429)."""
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return {
            "ok": False,
            "error": "ADZUNA_APP_ID or ADZUNA_APP_KEY is missing in environment.",
            "postings": [],
            "total_available": 0,
        }

    country_clean = country.lower().strip() or "us"
    url = f"https://api.adzuna.com/v1/api/jobs/{country_clean}/search/{max(1, page)}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "results_per_page": min(max(1, results_per_page), 50),
        "max_days_old": max(1, max_days_old),
        "content-type": "application/json",
    }
    if where and where.strip().lower() not in ("any", "all", "nationwide", "countrywide"):
        params["where"] = where.strip()

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    last_err = ""

    try:
        for attempt in range(3):
            try:
                resp = http.get(url, params=params)
                if resp.status_code == 429:
                    last_err = "Adzuna API rate limit (HTTP 429)."
                    time.sleep(0.5 * (attempt + 1))
                    continue
                if resp.status_code >= 500:
                    last_err = f"Adzuna server error (HTTP {resp.status_code})."
                    time.sleep(0.3 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    return {
                        "ok": False,
                        "error": f"Adzuna API error HTTP {resp.status_code}: {resp.text[:200]}",
                        "postings": [],
                        "total_available": 0,
                    }
                data = resp.json()
                results = data.get("results") or []
                postings = [_normalize_adzuna_item(r, country_clean) for r in results]
                return {
                    "ok": True,
                    "error": None,
                    "postings": postings,
                    "total_available": int(data.get("count") or len(postings)),
                }
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_err = f"Adzuna request failed: {exc}"
                time.sleep(0.3 * (attempt + 1))

        return {
            "ok": False,
            "error": last_err or "Adzuna API failed after retries.",
            "postings": [],
            "total_available": 0,
        }
    finally:
        if owns_client:
            http.close()


@tool
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> dict[str, Any]:
    """Search real job postings on Adzuna for a role ('what') and location ('where').

    Args:
        what: Job title or keywords (e.g. 'Data Analyst', 'Software Engineer').
        where: City, state, or region (e.g. 'Austin', 'Bangalore'). Leave empty for nationwide.
        country: 2-letter Adzuna country code ('us', 'in', 'gb', 'ca', 'au').
        max_days_old: Maximum age of postings in days (e.g. 30, 60).
        results_per_page: Number of postings per page (1-50).
        page: 1-based page number.
    """
    return fetch_adzuna_raw(
        what=what,
        where=where,
        country=country,
        max_days_old=max_days_old,
        results_per_page=results_per_page,
        page=page,
    )


def dedupe_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate postings by Adzuna ID or normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_tuples: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []

    for p in postings:
        pid = str(p.get("id") or "").strip()
        key = (
            (p.get("title") or "").strip().lower(),
            (p.get("company") or "").strip().lower(),
            (p.get("location") or "").strip().lower(),
        )
        if pid and pid in seen_ids:
            continue
        if key in seen_tuples:
            continue
        if pid:
            seen_ids.add(pid)
        seen_tuples.add(key)
        unique.append(p)

    return unique
