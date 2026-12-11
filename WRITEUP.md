# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture
The agent is built as an explicit LangGraph `StateGraph` backed by a typed `AgentState(TypedDict)` schema (17 fields covering request metadata, HITL clarification state, search plan, deduplicated postings, retry counter, parallel batch outputs, and the final `MarketBrief`).

Routing decisions live in the graph rather than hidden inside prompts:
- **`route_after_intake`**: Reads `is_clear` (produced by `intake_request` via Pydantic `IntakeAssessment`) and routes either to `clarify_user` or directly to `plan_search`.
- **`route_after_fetch`**: Checks `len(postings) < 15` and `retry_count < 2`. If too few postings are returned, it routes to `broaden_search` (Retry 1 relaxes seniority and extends `max_days_old` to 60; Retry 2 broadens location to countrywide and 90 days). Once enough postings are gathered or 2 retries are exhausted, it fans out via LangGraph's `Send` API to parallel `analyze_batch` workers (40 postings per batch), which merge into `write_brief` and `update_memory`.

To guarantee number traceability, compensation math (hourly/monthly/annual normalization, `min`, `P25`, `median`, `P75`, `max`, and disclosure rate), employer counts, and confidence thresholds (`High` ≥ 30 postings / ≥ 10 with pay; `Medium` 10–29 / 3–9; `Low` < 10 / < 3) are computed deterministically in Python (`src/agent/salary.py`) and clamped onto the `MarketBrief` Pydantic output in `write_brief`.

## 2. Human-in-the-Loop & Long-Term Memory
- **Pause & Resume:** When `is_clear` is `False` (e.g., *"Engineer, Texas"*), `clarify_user` calls LangGraph's `interrupt()` with 1–3 targeted questions. A `MemorySaver` checkpointer persists the exact graph state under the run's `thread_id`. When the user submits answers via CLI or the FastAPI `/api/scout/resume` endpoint, `graph.invoke(Command(resume=answer), config=...)` wakes the same thread, parses `ClarifiedDetails` (recording assumptions if the answer is still vague like *"any"*), and continues to `plan_search`.
- **Long-Term Memory:** A LangGraph `InMemoryStore` keyed by `("user_preferences", user_id)` loads saved `preferred_currency`, `default_country`, and `preferred_work_mode` at `intake_request` and updates them in `update_memory` across separate threads.

## 3. Failure Modes (Honest Self-Assessment)
1. **Truncated Adzuna Descriptions:** Adzuna's search API returns truncated job description snippets (~300–500 chars). As a result, `analyze_batch` can undercount specific technical skills (e.g., `SQL` or `Python`) that appear lower down in the full job posting.
2. **Groq Tool-Calling Schema Strictness:** During live testing, `openai/gpt-oss-120b` occasionally emitted `null` for array fields or failed strict tool-calling when snippets lacked explicit skills. We mitigated this by making optional lists nullable, adding a `method="json_mode"` fallback, and including a deterministic keyword-scanner fallback in `analyze_batch`.
3. **Single-Turn Tool Dispatch:** `fetch_postings` invokes the LLM once with `bind_tools([search_adzuna_jobs])` and executes the returned tool calls rather than running a multi-turn `ToolMessage` loop. If a query returns a malformed location error, the LLM relies on `broaden_search` on the next loop rather than self-correcting mid-node.
4. **Ephemeral Persistence & Static FX:** `MemorySaver` and `InMemoryStore` do not survive process restarts, and cross-currency normalization uses static reference FX rates.

## 4. What's Next
- Swap `MemorySaver` / `InMemoryStore` for PostgreSQL (`PostgresSaver` / `PostgresStore`) for durable multi-user state.
- Add a second optional `interrupt()` after `plan_search` so CSMs can edit title variants before calling Adzuna, and fetch full job descriptions when snippets are sparse.
- Add a multi-turn `ToolMessage` loop in `fetch_postings` and live FX rate lookups.
