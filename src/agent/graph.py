"""LangGraph StateGraph assembly for the Talent Market Scout Agent."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from src.agent.nodes import (
    analyze_batch,
    broaden_search,
    clarify_user,
    fetch_postings,
    intake_request,
    plan_search,
    route_after_fetch,
    route_after_intake,
    update_memory,
    write_brief,
)
from src.agent.state import AgentState


def build_graph(
    checkpointer: MemorySaver | None = None,
    store: InMemoryStore | None = None,
):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake_request", intake_request)
    builder.add_node("clarify_user", clarify_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("write_brief", write_brief)
    builder.add_node("update_memory", update_memory)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {"clarify_user": "clarify_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_user", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_batch", "write_brief")
    builder.add_edge("write_brief", "update_memory")
    builder.add_edge("update_memory", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    st = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=cp, store=st)
