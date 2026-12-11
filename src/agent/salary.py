"""Deterministic salary normalization, percentile math, and market statistics."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import re
from typing import Any, Optional

from src.agent.schemas import ConfidenceLevel, SalaryBand

COUNTRY_TO_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
}

# Approximate FX rates relative to USD for cross-currency normalization when needed
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.012,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
}

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "sql": "SQL",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "excel": "Excel",
    "ms excel": "Excel",
    "tableau": "Tableau",
    "docker": "Docker",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
}


def canonicalize_skill(raw: str) -> str:
    """Normalize common skill spelling variants into a single canonical label."""
    cleaned = re.sub(r"\s+", " ", raw.strip())
    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert amount between supported currencies using static reference FX rates."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount
    if src not in FX_TO_USD or dst not in FX_TO_USD:
        return amount
    usd_val = amount * FX_TO_USD[src]
    return usd_val / FX_TO_USD[dst]


def infer_annual_multiplier(
    amount: float,
    period_hint: Optional[str] = None,
    currency: str = "USD",
) -> float:
    """Return multiplier to annualize a salary value based on explicit period or magnitude."""
    if period_hint:
        hint = period_hint.lower().strip()
        if any(tok in hint for tok in ("hour", "hr")):
            return 2080.0
        if any(tok in hint for tok in ("day", "daily")):
            return 260.0
        if any(tok in hint for tok in ("week", "wk")):
            return 52.0
        if any(tok in hint for tok in ("month", "mo")):
            return 12.0
        if any(tok in hint for tok in ("year", "annual", "yr", "annum")):
            return 1.0

    # Heuristic fallback when API doesn't specify period
    if currency.upper() == "INR":
        if amount < 2_500:
            return 2080.0
        if amount < 150_000:
            return 12.0
        return 1.0

    # USD / GBP / EUR / CAD / AUD
    if amount <= 250:
        return 2080.0
    if amount <= 2_500:
        return 52.0
    if amount <= 15_000:
        return 12.0
    return 1.0


def normalize_posting_salary(
    posting: dict[str, Any], target_currency: str = "USD"
) -> Optional[float]:
    """Extract and normalize a posting's midpoint salary to annual target_currency."""
    sal_min = posting.get("salary_min")
    sal_max = posting.get("salary_max")

    vals = [float(v) for v in (sal_min, sal_max) if v is not None and float(v) > 0]
    if not vals:
        return None

    midpoint = sum(vals) / len(vals)
    src_currency = str(
        posting.get("salary_currency") or target_currency
    ).upper()
    period_hint = posting.get("salary_period")

    # Also check description/title for hourly/monthly hints if period_hint is missing
    if not period_hint:
        text = f"{posting.get('title', '')} {posting.get('description', '')}".lower()
        if re.search(r"(/hr|/hour|per hour|hourly)", text) and midpoint <= 350:
            period_hint = "hourly"
        elif re.search(r"(/mo|/month|per month|monthly)", text) and midpoint <= 200_000:
            period_hint = "monthly"

    multiplier = infer_annual_multiplier(midpoint, period_hint, src_currency)
    annual_src = midpoint * multiplier
    return convert_currency(annual_src, src_currency, target_currency)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile for a sorted non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_salary_stats(
    postings: list[dict[str, Any]], target_currency: str = "USD"
) -> SalaryBand:
    """Compute exact min, P25, median, P75, max, and disclosure rate."""
    normalized: list[float] = []
    for p in postings:
        val = normalize_posting_salary(p, target_currency=target_currency)
        if val is not None and val > 0:
            normalized.append(val)

    total = len(postings)
    disclosed = len(normalized)
    rate = (disclosed / total * 100.0) if total > 0 else 0.0

    if not normalized:
        return SalaryBand(
            currency=target_currency.upper(),
            period="annual",
            disclosed_count=0,
            total_postings=total,
            disclosure_rate_pct=0.0,
        )

    normalized.sort()
    return SalaryBand(
        currency=target_currency.upper(),
        period="annual",
        min_annual=round(normalized[0], 2),
        p25_annual=round(_percentile(normalized, 0.25), 2),
        median_annual=round(_percentile(normalized, 0.50), 2),
        p75_annual=round(_percentile(normalized, 0.75), 2),
        max_annual=round(normalized[-1], 2),
        disclosed_count=disclosed,
        total_postings=total,
        disclosure_rate_pct=round(rate, 1),
    )


def compute_demand_stats(postings: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute volume, recency breakdown, and top hiring employers."""
    employers: Counter[str] = Counter()
    within_7d = 0
    within_30d = 0
    now = datetime.now(timezone.utc)

    for p in postings:
        comp = (p.get("company") or "Unknown").strip() or "Unknown"
        if comp.lower() not in ("unknown", "confidential", ""):
            employers[comp] += 1

        created_raw = p.get("created")
        if created_raw:
            try:
                dt = datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age_days = (now - dt).days
                if age_days <= 7:
                    within_7d += 1
                if age_days <= 30:
                    within_30d += 1
            except ValueError:
                pass

    top_employers = [
        {"company": name, "count": cnt} for name, cnt in employers.most_common(8)
    ]
    return {
        "total_postings": len(postings),
        "posted_last_7_days": within_7d,
        "posted_last_30_days": within_30d,
        "top_employers": top_employers,
    }


def merge_batch_skills(batch_analyses: list[dict[str, Any]]) -> list[dict[str, int | str]]:
    """Merge canonicalized skill counts across parallel Send batches."""
    merged: Counter[str] = Counter()
    for batch in batch_analyses:
        for raw_skill, count in (batch.get("skill_counts") or {}).items():
            canon = canonicalize_skill(raw_skill)
            if canon:
                merged[canon] += int(count)
    return [{"skill": s, "count": c} for s, c in merged.most_common(15)]


def confidence_from_count(count: int, is_salary: bool = False) -> ConfidenceLevel:
    """Explicit, justified confidence thresholds."""
    if is_salary:
        if count >= 10:
            return "High"
        if count >= 3:
            return "Medium"
        return "Low"

    if count >= 30:
        return "High"
    if count >= 10:
        return "Medium"
    return "Low"
