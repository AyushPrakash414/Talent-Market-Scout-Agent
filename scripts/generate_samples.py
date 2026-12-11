"""Generate the two official Phase 2 sample runs using live Groq + live Adzuna API."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import uuid

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.types import Command
import src.agent.tools as tools_mod
from src.agent.graph import build_graph

MAX_ADZUNA_CALLS = 6
_adzuna_call_count = 0
_orig_fetch = tools_mod.fetch_adzuna_raw


def _guarded_fetch(*args, **kwargs):
    """Count real Adzuna API calls and enforce the hard upper limit of 6."""
    global _adzuna_call_count
    if _adzuna_call_count >= MAX_ADZUNA_CALLS:
        return {
            "ok": False,
            "error": f"Hard Adzuna call cap ({MAX_ADZUNA_CALLS}) reached.",
            "postings": [],
            "total_available": 0,
        }
    _adzuna_call_count += 1
    return _orig_fetch(*args, **kwargs)


tools_mod.fetch_adzuna_raw = _guarded_fetch


def run_and_save(
    out_dir: Path,
    raw_request: str,
    user_id: str,
    resume_answer: str | None = None,
) -> dict:
    """Execute the real LangGraph workflow step-by-step and save JSON, MD, and logs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    calls_before = _adzuna_call_count
    trace_steps: list[str] = []

    result = None
    for event in graph.stream(
        {"raw_request": raw_request, "user_id": user_id},
        config=config,
        stream_mode="updates",
    ):
        for node_name, node_out in event.items():
            trace_steps.append(f"Node '{node_name}' executed.")
        result = graph.get_state(config).values

    state_snapshot = graph.get_state(config)
    questions_asked: list[str] = []

    if state_snapshot.next:
        # Graph is paused at interrupt()
        interrupts = [
            intr.value
            for task in state_snapshot.tasks
            for intr in (task.interrupts or [])
        ]
        if interrupts:
            questions_asked = interrupts[0].get("questions") or []
        trace_steps.append(f"PAUSED at interrupt() with questions: {questions_asked}")

        if resume_answer is None:
            raise RuntimeError(f"Unexpected interrupt for clear request: {questions_asked}")

        trace_steps.append(f"RESUMING via Command(resume={resume_answer!r})")
        for event in graph.stream(
            Command(resume=resume_answer),
            config=config,
            stream_mode="updates",
        ):
            for node_name, _ in event.items():
                trace_steps.append(f"Node '{node_name}' executed.")

    final_state = graph.get_state(config).values
    calls_used = _adzuna_call_count - calls_before

    brief = final_state["market_brief"]
    markdown = final_state["markdown_brief"]

    (out_dir / "brief.json").write_text(
        brief.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "brief.md").write_text(markdown, encoding="utf-8")

    log_lines = [
        f"Request: {raw_request}",
        f"Thread ID: {thread_id}",
        f"Adzuna API calls used: {calls_used}",
        f"Clarifying questions asked: {questions_asked if questions_asked else 'None (clear request)'}",
        f"Clarifying answer given: {resume_answer if resume_answer else 'N/A'}",
        f"Postings analyzed: {brief.run_notes.postings_analyzed}",
        f"Search retries used: {brief.run_notes.search_retries}",
        "",
        "--- Execution Trace ---",
        *trace_steps,
        "",
        "--- Search Notes ---",
        *(final_state.get("search_notes") or []),
    ]

    if questions_asked:
        (out_dir / "questions_and_answers.txt").write_text(
            "\n".join(
                [
                    "Clarifying Questions Asked by Agent:",
                    *[f"  {i}. {q}" for i, q in enumerate(questions_asked, 1)],
                    "",
                    f"User Answer Provided: {resume_answer}",
                    "",
                    *log_lines,
                ]
            ),
            encoding="utf-8",
        )
    else:
        (out_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    return {
        "dir": str(out_dir),
        "calls_used": calls_used,
        "questions_asked": questions_asked,
        "postings_analyzed": brief.run_notes.postings_analyzed,
        "retries": brief.run_notes.search_retries,
        "outlook": brief.hiring_outlook.label,
        "trace_steps": trace_steps,
    }


def main() -> None:
    samples_root = ROOT / "samples"

    print("=== Run 1: Clear Request ('Data Analyst, Bangalore') ===")
    run1_dir = samples_root / "clear_data_analyst_bangalore"
    if (run1_dir / "brief.json").exists():
        print("Run 1 already exists on disk; skipping to preserve Adzuna quota.")
    else:
        r1 = run_and_save(
            out_dir=run1_dir,
            raw_request="Data Analyst, Bangalore",
            user_id="sample_clear",
            resume_answer=None,
        )
        print(json.dumps(r1, indent=2))

    print("\n=== Run 2: Ambiguous Request ('Engineer, Texas') ===")
    r2 = run_and_save(
        out_dir=samples_root / "ambiguous_engineer_texas",
        raw_request="Engineer, Texas",
        user_id="sample_ambiguous",
        resume_answer="Software Engineer, Austin, Senior, USD",
    )
    print(json.dumps(r2, indent=2))

    print(f"\nTotal Adzuna API calls used across Phase 2: {_adzuna_call_count} / {MAX_ADZUNA_CALLS}")


if __name__ == "__main__":
    main()
