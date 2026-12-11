"""Pydantic schemas for structured LLM outputs, search plans, memory, and the final Market Brief."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class UserPreferences(BaseModel):
    """Long-term user preferences stored across runs in LangGraph Store."""

    preferred_currency: Optional[str] = Field(
        default=None, description="Preferred currency code, e.g. USD, INR, GBP"
    )
    default_country: Optional[str] = Field(
        default=None, description="Preferred Adzuna country code, e.g. us, in, gb"
    )
    preferred_work_mode: Optional[str] = Field(
        default=None, description="Preferred work mode, e.g. remote, hybrid, on-site"
    )
    salary_period: str = Field(
        default="annual", description="Normalized salary period (annual)"
    )


class IntakeAssessment(BaseModel):
    """Structured evaluation of whether a hiring request is clear enough to search."""

    role: Optional[str] = Field(
        default=None, description="Specific job role if identifiable, else None or broad term"
    )
    location: Optional[str] = Field(
        default=None, description="Target city, metro, or explicit remote/state location"
    )
    country_code: Optional[str] = Field(
        default=None,
        description="2-letter Adzuna country code ONLY if explicitly inferable (e.g. 'us', 'in', 'gb'), else None",
    )
    seniority: Optional[str] = Field(
        default=None, description="Seniority level if provided (e.g. Junior, Mid, Senior, Lead)"
    )
    work_mode: Optional[str] = Field(
        default=None, description="Work mode if provided (remote, hybrid, on-site)"
    )
    currency: Optional[str] = Field(
        default=None, description="Target currency code if provided (e.g. USD, INR, GBP)"
    )
    is_clear: bool = Field(
        description=(
            "True ONLY if both role (specific discipline, not generic like 'Engineer' or 'Manager') "
            "and location (specific city/metro or explicit remote/countrywide) are unambiguous."
        )
    )
    ambiguity_reasons: Optional[list[str]] = Field(
        default_factory=list,
        description="Short list of reasons why the request is ambiguous, if any.",
    )
    clarifying_questions: Optional[list[str]] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )


class ClarifiedDetails(BaseModel):
    """Structured extraction of the user's answers to clarifying questions."""

    role: str = Field(description="Clarified specific job role")
    location: str = Field(description="Clarified target location")
    country_code: str = Field(default="us", description="2-letter Adzuna country code")
    seniority: Optional[str] = Field(default=None, description="Clarified seniority if given")
    work_mode: Optional[str] = Field(default=None, description="Clarified work mode if given")
    currency: Optional[str] = Field(default=None, description="Clarified currency if given")
    assumptions: Optional[list[str]] = Field(
        default_factory=list,
        description="Any assumptions made if the user's answer was still partial or 'any'.",
    )


class SearchPlan(BaseModel):
    """Plan for querying the jobs API."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=4,
        description="1 to 4 realistic job title search variants",
    )
    location: str = Field(description="Location string to pass to the jobs API")
    country_code: str = Field(default="us", description="2-letter Adzuna country code")
    max_days_old: int = Field(
        default=30, ge=7, le=90, description="Maximum posting age in days"
    )
    target_count: int = Field(
        default=50, ge=10, le=250, description="Target number of postings to gather"
    )
    rationale: str = Field(description="Brief explanation of the search plan")


class SkillCount(BaseModel):
    """A single canonical skill and the number of postings mentioning it."""

    skill: str = Field(description="Canonical skill name, e.g. 'PostgreSQL', 'Python', 'SQL'")
    count: int = Field(ge=1, description="Number of postings in this batch mentioning the skill")


class BatchSkillExtraction(BaseModel):
    """Skills extracted from a single batch of postings."""

    skills: Optional[list[SkillCount]] = Field(
        default_factory=list,
        description=(
            "Top 15 canonical skills in THIS batch with exact posting counts "
            "(counted at most once per posting; merge variants like Postgres/PostgreSQL)."
        ),
    )
    batch_observations: Optional[list[str]] = Field(
        default_factory=list,
        description="1 to 3 concise observations from this batch.",
    )


class MarketInsight(BaseModel):
    """A single evidence-backed market insight with a confidence tag."""

    category: Literal["Demand", "Compensation", "Skills", "Competition"]
    finding: str = Field(description="Specific, data-backed finding")
    confidence: ConfidenceLevel
    posting_count: int = Field(
        ge=0, description="Exact number of postings supporting this insight"
    )


class SalaryBand(BaseModel):
    """Normalized annual compensation statistics."""

    currency: str
    period: str = "annual"
    min_annual: Optional[float] = None
    p25_annual: Optional[float] = None
    median_annual: Optional[float] = None
    p75_annual: Optional[float] = None
    max_annual: Optional[float] = None
    disclosed_count: int = 0
    total_postings: int = 0
    disclosure_rate_pct: float = 0.0


class Recommendations(BaseModel):
    """Actionable campaign recommendations for a CSM / client."""

    suggested_title: str = Field(description="Recommended job title for the ad")
    salary_band_text: str = Field(description="Recommended pay band or guidance")
    top_skills: list[str] = Field(
        description="Top 5-8 skills to lead the job description with"
    )
    rationale: str = Field(description="Brief justification grounded in the data")


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment."""

    label: HiringOutlookLabel
    reason: str = Field(description="One-line reason for the outlook label")


class RunNotes(BaseModel):
    """Audit trail of the agent run."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: Optional[str] = None
    postings_analyzed: int = 0
    search_retries: int = 0
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief."""

    role: str
    location: str
    summary: str = Field(description="2-3 sentences summarizing the market")
    insights: list[MarketInsight] = Field(min_length=3)
    salary_stats: Optional[SalaryBand] = None
    top_employers: list[dict[str, int | str]] = Field(default_factory=list)
    top_skills: list[dict[str, int | str]] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


def format_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief Pydantic object into clean, client-ready Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.label}` — {brief.hiring_outlook.reason}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Key Insights",
    ]

    for ins in brief.insights:
        lines.append(
            f"- **[{ins.category} | Confidence: {ins.confidence} | n={ins.posting_count}]** {ins.finding}"
        )

    if brief.salary_stats:
        s = brief.salary_stats
        lines.extend(["", "## Compensation Snapshot"])
        if s.disclosed_count > 0 and s.median_annual is not None:
            lines.extend(
                [
                    f"- **Currency / Period:** {s.currency} ({s.period})",
                    f"- **Disclosed Pay:** {s.disclosed_count}/{s.total_postings} postings ({s.disclosure_rate_pct:.1f}%)",
                    f"- **Median:** {s.currency} {s.median_annual:,.0f}",
                    f"- **Middle 50% (P25–P75):** {s.currency} {s.p25_annual:,.0f} – {s.currency} {s.p75_annual:,.0f}",
                ]
            )
        else:
            lines.append(
                f"- **Disclosed Pay:** 0/{s.total_postings} postings (0.0%) — no reliable salary data disclosed."
            )

    if brief.top_employers:
        lines.extend(["", "## Top Hiring Employers"])
        for emp in brief.top_employers[:5]:
            lines.append(f"- {emp.get('company', 'Unknown')}: {emp.get('count', 0)} postings")

    if brief.top_skills:
        lines.extend(["", "## Top Requested Skills"])
        for sk in brief.top_skills[:10]:
            lines.append(f"- {sk.get('skill', '')}: {sk.get('count', 0)} postings")

    rec = brief.recommendations
    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {rec.suggested_title}",
            f"- **Recommended Salary Band:** {rec.salary_band_text}",
            f"- **Lead Skills:** {', '.join(rec.top_skills)}",
            f"- **Rationale:** {rec.rationale}",
            "",
            "## Run Notes",
            f"- **Postings Analyzed:** {brief.run_notes.postings_analyzed}",
            f"- **Search Retries Used:** {brief.run_notes.search_retries}",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Questions Asked:**")
        for q in brief.run_notes.questions_asked:
            lines.append(f"  - {q}")
        lines.append(f"- **User Answers:** {brief.run_notes.answers_given or 'N/A'}")
    else:
        lines.append("- **Clarifying Questions Asked:** None (request was clear)")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions & Caveats:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines) + "\n"
