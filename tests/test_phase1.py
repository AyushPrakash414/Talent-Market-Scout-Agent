"""Phase 1 Verification Suite mapped to the Joveo Talent Market Scout PDF (T1.1 - T1.11)."""

from __future__ import annotations

import os
from unittest.mock import patch
import httpx
import pytest
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.agent.graph import build_graph
from src.agent.nodes import intake_request
from src.agent.salary import (
    canonicalize_skill,
    compute_salary_stats,
    confidence_from_count,
    merge_batch_skills,
)
from src.agent.schemas import MarketBrief, UserPreferences
from src.agent.tools import dedupe_postings, fetch_adzuna_raw

load_dotenv()

HAS_GROQ = bool(os.getenv("GROQ_API_KEY", "").strip())
HAS_ADZUNA = bool(
    os.getenv("ADZUNA_APP_ID", "").strip() and os.getenv("ADZUNA_APP_KEY", "").strip()
)


def _make_sample_postings(count: int, with_salary: bool = True) -> list[dict]:
    """Generate realistic Adzuna-shaped postings for deterministic graph/math tests."""
    companies = ["Acme Corp", "Beta Systems", "CloudScale", "DataFlow", "FinTech Labs"]
    out = []
    for i in range(count):
        out.append(
            {
                "id": f"job_{i}",
                "title": "Software Engineer" if i % 2 == 0 else "Backend Engineer",
                "company": f"{companies[i % len(companies)]} #{i}",
                "location": "Austin, Texas",
                "created": "2026-12-10T10:00:00Z",
                "salary_min": 110000 + (i % 5) * 5000 if with_salary else None,
                "salary_max": 140000 + (i % 5) * 5000 if with_salary else None,
                "salary_currency": "USD",
                "description": (
                    "Seeking engineer skilled in Python, PostgreSQL, Docker, AWS, and Kubernetes."
                ),
            }
        )
    return out


# T1.1 — Typed StateGraph & Conditional Routing
def test_t1_1_graph_compiles_with_checkpointer_and_store():
    cp = MemorySaver()
    st = InMemoryStore()
    graph = build_graph(checkpointer=cp, store=st)
    drawable = graph.get_graph()
    node_names = set(drawable.nodes.keys())
    assert {
        "intake_request",
        "clarify_user",
        "plan_search",
        "fetch_postings",
        "broaden_search",
        "analyze_batch",
        "write_brief",
        "update_memory",
    }.issubset(node_names)


# T1.2 — Clear Request Skips Pause (Real Groq LLM)
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_2_clear_request_skips_clarify_pause():
    graph = build_graph()
    fake_postings = _make_sample_postings(25)
    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": fake_postings,
            "total_available": 25,
        }
        result = graph.invoke(
            {"raw_request": "Data Analyst, Bangalore", "user_id": "test_clear"},
            config={"configurable": {"thread_id": "t1_2_clear"}},
        )

    assert "__interrupt__" not in result
    assert result["is_clear"] is True
    assert isinstance(result["market_brief"], MarketBrief)
    assert result["market_brief"].run_notes.postings_analyzed == 25
    assert result["market_brief"].run_notes.questions_asked == []


# T1.3 — Ambiguous Request Pauses via interrupt() & Resumes via Command(resume=...) (Real Groq LLM)
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_3_ambiguous_request_pauses_and_resumes():
    graph = build_graph()
    config = {"configurable": {"thread_id": "t1_3_ambiguous"}}

    # Step 1: Invoke ambiguous request -> must pause
    paused = graph.invoke(
        {"raw_request": "Engineer, Texas", "user_id": "test_hitl"},
        config=config,
    )
    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    questions = interrupt_payload["questions"]
    assert 1 <= len(questions) <= 3

    # Step 2: Resume with Command(resume=...) on same thread_id
    fake_postings = _make_sample_postings(20)
    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": fake_postings,
            "total_available": 20,
        }
        resumed = graph.invoke(
            Command(resume="Software Engineer, Austin, Senior, USD"),
            config=config,
        )

    assert "__interrupt__" not in resumed
    brief: MarketBrief = resumed["market_brief"]
    assert isinstance(brief, MarketBrief)
    assert "austin" in brief.location.lower()
    assert len(brief.run_notes.questions_asked) == len(questions)
    assert brief.run_notes.answers_given is not None


# T1.4 — Vague Answer to Clarifying Question Degrades Gracefully
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_4_vague_clarification_answer_does_not_loop():
    graph = build_graph()
    config = {"configurable": {"thread_id": "t1_4_vague"}}
    paused = graph.invoke({"raw_request": "Engineer, Texas", "user_id": "t_vague"}, config=config)
    assert "__interrupt__" in paused

    fake_postings = _make_sample_postings(18)
    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": fake_postings,
            "total_available": 18,
        }
        resumed = graph.invoke(Command(resume="any"), config=config)

    assert "__interrupt__" not in resumed
    assert isinstance(resumed["market_brief"], MarketBrief)


# T1.5 — Deduplication + Optional Live Adzuna Tool Check
def test_t1_5_dedupe_postings_removes_id_and_tuple_duplicates():
    postings = [
        {"id": "101", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "101", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"id": "999", "title": " data analyst ", "company": "acme", "location": "bangalore"},
        {"id": "102", "title": "BI Analyst", "company": "Beta", "location": "Bangalore"},
    ]
    deduped = dedupe_postings(postings)
    assert len(deduped) == 2
    assert {d["id"] for d in deduped} == {"101", "102"}


@pytest.mark.skipif(not HAS_ADZUNA, reason="ADZUNA_APP_ID and ADZUNA_APP_KEY not set")
def test_t1_5_live_adzuna_fetch():
    res = fetch_adzuna_raw(what="Data Analyst", where="Bangalore", country="in", results_per_page=10)
    assert res["ok"] is True
    assert len(res["postings"]) > 0


# T1.6 — Broaden & Retry Loop Stops at Max 2 Retries
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_6_broaden_and_retry_caps_at_two():
    graph = build_graph()
    thin_postings = _make_sample_postings(3)  # < 15 threshold
    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": thin_postings,
            "total_available": 3,
        }
        result = graph.invoke(
            {"raw_request": "COBOL Mainframe Architect, Austin TX", "user_id": "t_retry"},
            config={"configurable": {"thread_id": "t1_6_retry"}},
        )

    assert result["retry_count"] == 2
    assert result["market_brief"].run_notes.search_retries == 2
    assert any(ins.confidence == "Low" for ins in result["market_brief"].insights)


# T1.7 — Adzuna Rate Limit (429) & Timeout Resilience
def test_t1_7_adzuna_rate_limit_and_timeout_resilience(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "dummy_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "dummy_key")

    class Fake429Client:
        def get(self, *args, **kwargs):
            return httpx.Response(429, text="Rate limit exceeded")

    res_429 = fetch_adzuna_raw(what="Data Analyst", client=Fake429Client())
    assert res_429["ok"] is False
    assert "429" in res_429["error"]

    class FakeTimeoutClient:
        def get(self, *args, **kwargs):
            raise httpx.TimeoutException("Timed out")

    res_to = fetch_adzuna_raw(what="Data Analyst", client=FakeTimeoutClient())
    assert res_to["ok"] is False
    assert "failed" in res_to["error"].lower()


# T1.8 — Messy Salary Normalization (Hourly, Monthly, Annual, Missing)
def test_t1_8_messy_salary_normalization_and_percentiles():
    postings = [
        {"salary_min": 50, "salary_max": 50, "salary_currency": "USD", "salary_period": "hourly"},       # 104,000
        {"salary_min": 10000, "salary_max": 10000, "salary_currency": "USD", "salary_period": "monthly"}, # 120,000
        {"salary_min": 130000, "salary_max": 150000, "salary_currency": "USD"},                           # 140,000
        {"salary_min": None, "salary_max": None, "salary_currency": "USD"},                               # missing
    ]
    stats = compute_salary_stats(postings, target_currency="USD")
    assert stats.disclosed_count == 3
    assert stats.total_postings == 4
    assert stats.disclosure_rate_pct == 75.0
    assert stats.min_annual == 104000.0
    assert stats.median_annual == 120000.0
    assert stats.max_annual == 140000.0
    assert stats.p25_annual == 112000.0
    assert stats.p75_annual == 130000.0


# T1.9 — >200 Postings Parallel Send Batching + Skill Canonicalization
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_9_over_200_postings_send_batching_and_skill_merge():
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("postgresql") == "PostgreSQL"
    merged = merge_batch_skills(
        [{"skill_counts": {"Postgres": 5}}, {"skill_counts": {"PostgreSQL": 7}}]
    )
    assert merged[0] == {"skill": "PostgreSQL", "count": 12}

    graph = build_graph()
    large_postings = _make_sample_postings(210)
    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": large_postings,
            "total_available": 210,
        }
        result = graph.invoke(
            {
                "raw_request": "Senior Backend Software Engineer, Austin, TX, on-site, USD",
                "user_id": "t_large",
            },
            config={"configurable": {"thread_id": "t1_9_large"}},
        )

    assert "__interrupt__" not in result
    # 210 postings / 40 per batch = 6 parallel Send workers
    assert len(result["batch_analyses"]) == 6
    assert result["market_brief"].run_notes.postings_analyzed == 210


# T1.10 — Confidence Thresholds & Structured Output Traceability
def test_t1_10_confidence_thresholds():
    assert confidence_from_count(30, is_salary=False) == "High"
    assert confidence_from_count(15, is_salary=False) == "Medium"
    assert confidence_from_count(5, is_salary=False) == "Low"
    assert confidence_from_count(10, is_salary=True) == "High"
    assert confidence_from_count(5, is_salary=True) == "Medium"
    assert confidence_from_count(2, is_salary=True) == "Low"


# T1.11 — Long-Term Memory (InMemoryStore) Across Separate Threads
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_11_long_term_memory_persists_across_threads():
    store = InMemoryStore()
    store.put(
        ("user_preferences", "recruiter_42"),
        "prefs",
        UserPreferences(preferred_currency="INR", default_country="in").model_dump(),
    )
    out = intake_request(
        {"raw_request": "Data Analyst, Remote", "user_id": "recruiter_42"},
        store=store,
    )
    assert out["currency"] == "INR"
    assert out["country_code"] == "in"
    assert any("Loaded long-term preferences" in n for n in out["search_notes"])


# T1.12 — Zero Postings Returned After 2 Retries Degrades Gracefully
@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t1_12_zero_postings_graceful_brief():
    graph = build_graph()
    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": [],
            "total_available": 0,
        }
        result = graph.invoke(
            {"raw_request": "COBOL Mainframe Architect, Austin, Texas", "user_id": "t_zero"},
            config={"configurable": {"thread_id": "t1_12_zero"}},
        )

    assert "__interrupt__" not in result
    assert result["retry_count"] == 2
    brief: MarketBrief = result["market_brief"]
    assert isinstance(brief, MarketBrief)
    assert brief.run_notes.postings_analyzed == 0
    assert all(ins.posting_count == 0 and ins.confidence == "Low" for ins in brief.insights)
