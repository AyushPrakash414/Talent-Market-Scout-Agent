"""FastAPI backend integrating the LangGraph Talent Market Scout Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agent.graph import build_graph

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = ROOT_DIR / "samples"

# Singleton checkpointer & store so threads pause/resume and preferences persist across runs
CHECKPOINTER = MemorySaver()
STORE = InMemoryStore()
GRAPH = build_graph(checkpointer=CHECKPOINTER, store=STORE)

app = FastAPI(title="Talent Market Scout", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class StartScoutRequest(BaseModel):
    raw_request: str = Field(min_length=2, description="Hiring request, e.g. 'Data Analyst, Bangalore'")
    user_id: str = Field(default="default", description="User ID for long-term memory")


class ResumeScoutRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    user_id: str = Field(default="default")


def _get_user_prefs(user_id: str) -> dict[str, Any]:
    item = STORE.get(("user_preferences", user_id or "default"), "prefs")
    return dict(item.value) if item else {}


def _format_graph_response(result: dict[str, Any], thread_id: str, user_id: str) -> dict[str, Any]:
    if "__interrupt__" in result and result["__interrupt__"]:
        payload = result["__interrupt__"][0].value or {}
        return {
            "status": "paused",
            "thread_id": thread_id,
            "questions": payload.get("questions") or [],
            "message": payload.get("message") or "Please clarify your hiring request:",
            "current_role": payload.get("current_role"),
            "current_location": payload.get("current_location"),
            "preferences": _get_user_prefs(user_id),
        }

    brief = result.get("market_brief")
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief": brief.model_dump() if brief is not None else None,
        "markdown": result.get("markdown_brief") or "",
        "search_notes": result.get("search_notes") or [],
        "preferences": _get_user_prefs(user_id),
    }


@app.api_route("/", methods=["GET", "HEAD"])
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.api_route("/health", methods=["GET", "HEAD"])
@app.api_route("/api/health", methods=["GET", "HEAD"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/scout/start")
def start_scout(req: StartScoutRequest) -> dict[str, Any]:
    raw = req.raw_request.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Hiring request cannot be empty.")

    user_id = req.user_id.strip() or "default"
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = GRAPH.invoke({"raw_request": raw, "user_id": user_id}, config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    return _format_graph_response(result, thread_id=thread_id, user_id=user_id)


@app.post("/api/scout/resume")
def resume_scout(req: ResumeScoutRequest) -> dict[str, Any]:
    answer = req.answer.strip()
    if not answer:
        raise HTTPException(status_code=400, detail="Clarification answer cannot be empty.")

    user_id = req.user_id.strip() or "default"
    config = {"configurable": {"thread_id": req.thread_id}}

    try:
        result = GRAPH.invoke(Command(resume=answer), config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to resume thread: {exc}") from exc

    return _format_graph_response(result, thread_id=req.thread_id, user_id=user_id)


@app.get("/api/memory/{user_id}")
def get_memory(user_id: str) -> dict[str, Any]:
    return {"user_id": user_id, "preferences": _get_user_prefs(user_id)}


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    available = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_dir() and (p / "brief.json").exists():
                available.append(
                    {
                        "id": p.name,
                        "label": "Clear: Data Analyst, Bangalore"
                        if "bangalore" in p.name
                        else "Ambiguous: Engineer, Texas (HITL)",
                    }
                )
    return {"samples": available}


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str) -> dict[str, Any]:
    if "/" in sample_id or "\\" in sample_id or ".." in sample_id:
        raise HTTPException(status_code=400, detail="Invalid sample ID.")

    sample_dir = SAMPLES_DIR / sample_id
    brief_path = sample_dir / "brief.json"
    md_path = sample_dir / "brief.md"

    if not brief_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found.")

    brief_data = json.loads(brief_path.read_text(encoding="utf-8"))
    markdown = md_path.read_text(encoding="utf-8") if md_path.exists() else ""

    notes_file = sample_dir / "questions_and_answers.txt"
    if not notes_file.exists():
        notes_file = sample_dir / "run_log.txt"
    trace_text = notes_file.read_text(encoding="utf-8") if notes_file.exists() else ""

    return {
        "status": "completed",
        "sample_id": sample_id,
        "brief": brief_data,
        "markdown": markdown,
        "search_notes": [line for line in trace_text.splitlines() if line.strip()],
    }
