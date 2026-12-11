"""Typed LangGraph state schemas for the main workflow and parallel Send workers."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict

from src.agent.schemas import MarketBrief, SearchPlan


class AgentState(TypedDict):
    """Explicit typed state for the Talent Market Scout StateGraph."""

    # Identity & Long-Term Memory key
    user_id: str

    # Raw and parsed hiring request fields
    raw_request: str
    role: Optional[str]
    location: Optional[str]
    country_code: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: str

    # Step 2: Human-in-the-Loop clarification
    is_clear: bool
    clarifying_questions: list[str]
    clarifying_answers: Optional[str]

    # Step 3: Search planning, fetching & retry loop
    search_plan: Optional[SearchPlan]
    postings: list[dict[str, Any]]
    retry_count: int
    search_notes: Annotated[list[str], operator.add]

    # Step 4: Parallel batch analysis (Send API outputs)
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]

    # Step 5: Final outputs
    market_brief: Optional[MarketBrief]
    markdown_brief: Optional[str]


class BatchWorkerState(TypedDict):
    """State passed to each parallel analyze_batch worker via LangGraph Send."""

    batch_index: int
    postings_batch: list[dict[str, Any]]
    role: str
    location: str
