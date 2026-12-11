"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import uuid
from langgraph.types import Command

from src.agent.graph import build_graph


def run_cli(request: str, user_id: str = "default") -> None:
    """Run the Talent Market Scout Agent interactively, handling HITL interrupts."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[Scout] Starting run (thread_id={thread_id}, user_id={user_id})")
    print(f"[Scout] Request: {request}\n")

    result = graph.invoke(
        {"raw_request": request, "user_id": user_id},
        config=config,
    )

    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        questions = payload.get("questions") or ["Please clarify your request:"]
        print("[Scout] I need a quick clarification before searching:")
        for i, q in enumerate(questions, 1):
            print(f"  {i}. {q}")
        answer = input("\nYour answer: ").strip()
        result = graph.invoke(Command(resume=answer), config=config)

    print("\n" + "=" * 70)
    print(result.get("markdown_brief") or "No brief generated.")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", type=str, help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--user-id", type=str, default="default", help="User ID for long-term memory")
    args = parser.parse_args()
    run_cli(args.request, user_id=args.user_id)


if __name__ == "__main__":
    main()
