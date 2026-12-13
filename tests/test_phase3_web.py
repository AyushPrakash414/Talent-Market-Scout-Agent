"""Phase 3 Web UI & FastAPI end-to-end tests (0 Adzuna API calls)."""

from __future__ import annotations

import os
from unittest.mock import patch
from fastapi.testclient import TestClient
import pytest

from src.web.app import app

HAS_GROQ = bool(os.getenv("GROQ_API_KEY", "").strip())
client = TestClient(app)


def test_t3_1_index_and_samples_endpoints():
    assert client.head("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.head("/health").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.head("/api/health").status_code == 200

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Talent Market Scout" in resp.text
    assert "themeToggle" in resp.text

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    ids = {s["id"] for s in samples_resp.json()["samples"]}
    assert "clear_data_analyst_bangalore" in ids
    assert "ambiguous_engineer_texas" in ids

    s1 = client.get("/api/samples/clear_data_analyst_bangalore")
    assert s1.status_code == 200
    data = s1.json()
    assert data["status"] == "completed"
    assert data["brief"]["role"] == "Data Analyst"
    assert "# Talent Market Brief:" in data["markdown"]


@pytest.mark.skipif(not HAS_GROQ, reason="GROQ_API_KEY required")
def test_t3_2_web_hitl_pause_resume_and_memory():
    # Step 1: Start with ambiguous request -> must pause
    start_resp = client.post(
        "/api/scout/start",
        json={"raw_request": "Engineer, Texas", "user_id": "web_user_99"},
    )
    assert start_resp.status_code == 200
    start_data = start_resp.json()
    assert start_data["status"] == "paused"
    assert 1 <= len(start_data["questions"]) <= 3
    thread_id = start_data["thread_id"]

    # Step 2: Resume via /api/scout/resume (mocking Adzuna HTTP to use 0 quota)
    fake_postings = [
        {
            "id": f"web_{i}",
            "title": "Software Engineer",
            "company": f"TechCo #{i}",
            "location": "Austin, TX",
            "created": "2026-12-10T10:00:00Z",
            "salary_min": 130000,
            "salary_max": 160000,
            "salary_currency": "USD",
            "description": "Python, AWS, PostgreSQL, Docker, Kubernetes",
        }
        for i in range(18)
    ]

    with patch("src.agent.tools.fetch_adzuna_raw") as mock_fetch:
        mock_fetch.return_value = {
            "ok": True,
            "error": None,
            "postings": fake_postings,
            "total_available": 18,
        }
        resume_resp = client.post(
            "/api/scout/resume",
            json={
                "thread_id": thread_id,
                "answer": "Software Engineer, Austin, Senior, USD",
                "user_id": "web_user_99",
            },
        )

    assert resume_resp.status_code == 200
    res_data = resume_resp.json()
    assert res_data["status"] == "completed"
    assert res_data["brief"]["run_notes"]["postings_analyzed"] == 18
    assert "austin" in res_data["brief"]["location"].lower()

    # Step 3: Verify Long-Term Memory persisted for web_user_99
    mem_resp = client.get("/api/memory/web_user_99")
    assert mem_resp.status_code == 200
    prefs = mem_resp.json()["preferences"]
    assert prefs["preferred_currency"] == "USD"
    assert prefs["default_country"] == "us"
