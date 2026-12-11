"""LangGraph nodes and conditional routing functions for the Talent Market Scout Agent."""

from __future__ import annotations

import json
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from src.agent.llm import get_llm
from src.agent.salary import (
    COUNTRY_TO_CURRENCY,
    compute_demand_stats,
    compute_salary_stats,
    confidence_from_count,
    merge_batch_skills,
)
from src.agent.schemas import (
    BatchSkillExtraction,
    ClarifiedDetails,
    IntakeAssessment,
    MarketBrief,
    SearchPlan,
    UserPreferences,
    format_brief_markdown,
)
from src.agent.state import AgentState, BatchWorkerState
from src.agent.tools import dedupe_postings, search_adzuna_jobs

MIN_POSTINGS_THRESHOLD = 15
BATCH_SIZE = 40
MAX_RETRIES = 2


def _prefs_namespace(user_id: str) -> tuple[str, str]:
    return ("user_preferences", user_id or "default")


def intake_request(state: AgentState, store: BaseStore) -> dict[str, Any]:
    """Parse hiring request, apply long-term memory defaults, and check clarity."""
    user_id = state.get("user_id") or "default"
    saved_item = store.get(_prefs_namespace(user_id), "prefs")
    saved_prefs = UserPreferences(**saved_item.value) if saved_item else UserPreferences()

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(IntakeAssessment)

    sys_prompt = (
        "You are a talent market intake specialist. Evaluate a hiring request and determine "
        "whether it is specific enough to query a jobs database.\n"
        "Rules for is_clear:\n"
        "- Set is_clear=False if the role is generic/ambiguous (e.g., 'Engineer', 'Developer', "
        "'Manager', 'Analyst' without discipline) OR if the location is too broad/ambiguous "
        "(e.g., a US state like 'Texas' or a whole country like 'India' without specifying a city "
        "or confirming a statewide/nationwide search).\n"
        "- Set is_clear=True ONLY when both the job discipline (e.g., 'Data Analyst', "
        "'Backend Software Engineer') AND the target location (e.g., 'Bangalore', 'Austin, TX', "
        "or 'Remote US') are unambiguous.\n"
        "- If is_clear=False, generate 1 to 3 concise, targeted clarifying questions.\n"
        "- If is_clear=True, clarifying_questions must be an empty list."
    )
    user_prompt = (
        f"Hiring request: {state['raw_request']}\n"
        f"Saved user preferences (if any): {saved_prefs.model_dump_json()}"
    )

    assessment: IntakeAssessment = structured_llm.invoke(
        [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
    )

    country_code = (
        assessment.country_code
        or saved_prefs.default_country
        or "us"
    ).lower()
    currency = (
        assessment.currency
        or saved_prefs.preferred_currency
        or COUNTRY_TO_CURRENCY.get(country_code, "USD")
    ).upper()
    work_mode = assessment.work_mode or saved_prefs.preferred_work_mode

    notes: list[str] = []
    if saved_item:
        notes.append(
            f"Loaded long-term preferences for user '{user_id}': "
            f"currency={currency}, default_country={saved_prefs.default_country}."
        )

    return {
        "user_id": user_id,
        "role": assessment.role,
        "location": assessment.location,
        "country_code": country_code,
        "seniority": assessment.seniority,
        "work_mode": work_mode,
        "currency": currency,
        "is_clear": assessment.is_clear,
        "clarifying_questions": (assessment.clarifying_questions or [])[:3],
        "retry_count": 0,
        "postings": [],
        "search_notes": notes,
    }


def route_after_intake(state: AgentState) -> str:
    """Conditional edge: pause for clarification if ambiguous, else plan search."""
    return "plan_search" if state.get("is_clear") else "clarify_user"


def clarify_user(state: AgentState) -> dict[str, Any]:
    """Pause the graph via interrupt() and resume with user's answers."""
    questions = state.get("clarifying_questions") or [
        "Could you specify the exact job discipline and target city/location?"
    ]
    user_answers = interrupt(
        {
            "message": "Please clarify the following details before I search the market:",
            "questions": questions,
            "current_role": state.get("role"),
            "current_location": state.get("location"),
        }
    )

    answers_text = (
        json.dumps(user_answers)
        if not isinstance(user_answers, str)
        else user_answers
    )

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(ClarifiedDetails)
    sys_prompt = (
        "Extract the clarified hiring details from the user's answers. "
        "If the user replied vaguely (e.g., 'any', 'either', 'doesn't matter'), "
        "pick sensible defaults (e.g., 'Software Engineer', major metro or countrywide) "
        "and record every assumption in the 'assumptions' list."
    )
    user_prompt = (
        f"Original request: {state['raw_request']}\n"
        f"Questions asked: {questions}\n"
        f"User's answers: {answers_text}\n"
        f"Current country_code: {state.get('country_code', 'us')}, "
        f"currency: {state.get('currency', 'USD')}"
    )
    clarified: ClarifiedDetails = structured_llm.invoke(
        [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
    )

    country_code = (clarified.country_code or state.get("country_code") or "us").lower()
    currency = (
        clarified.currency
        or state.get("currency")
        or COUNTRY_TO_CURRENCY.get(country_code, "USD")
    ).upper()

    notes = [f"Clarification assumption: {a}" for a in (clarified.assumptions or [])]

    return {
        "role": clarified.role,
        "location": clarified.location,
        "country_code": country_code,
        "seniority": clarified.seniority or state.get("seniority"),
        "work_mode": clarified.work_mode or state.get("work_mode"),
        "currency": currency,
        "clarifying_answers": answers_text,
        "is_clear": True,
        "search_notes": notes,
    }


def plan_search(state: AgentState) -> dict[str, Any]:
    """Draft a structured search plan (title variants, location, date range)."""
    llm = get_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(SearchPlan)

    sys_prompt = (
        "Create a concise job market search plan for Adzuna. "
        "Include 2-3 realistic title variants, the target location, 2-letter country_code, "
        "max_days_old (default 30), and target_count (default 50)."
    )
    user_prompt = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Country code: {state.get('country_code', 'us')}\n"
        f"Seniority: {state.get('seniority')}\n"
        f"Work mode: {state.get('work_mode')}"
    )
    plan: SearchPlan = structured_llm.invoke(
        [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
    )
    return {
        "search_plan": plan,
        "search_notes": [
            f"Search plan: titles={plan.title_variants}, where='{plan.location}', "
            f"country='{plan.country_code}', max_days_old={plan.max_days_old}"
        ],
    }


def fetch_postings(state: AgentState) -> dict[str, Any]:
    """Use LLM tool-calling against search_adzuna_jobs and deduplicate postings."""
    plan = state.get("search_plan")
    if plan is None:
        return {"postings": state.get("postings", []), "search_notes": ["No search plan found."]}

    llm = get_llm(temperature=0.0).bind_tools([search_adzuna_jobs])
    sys_prompt = (
        "You have access to the `search_adzuna_jobs` tool. "
        "Call `search_adzuna_jobs` for the title variants in the search plan to gather "
        "real job postings. Make 1 to 3 targeted tool calls."
    )
    user_prompt = (
        f"Execute this search plan:\n"
        f"- Title variants: {plan.title_variants}\n"
        f"- Location (where): {plan.location}\n"
        f"- Country: {plan.country_code}\n"
        f"- Max days old: {plan.max_days_old}\n"
        f"- Results per page: 50"
    )

    ai_msg = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
    tool_calls = getattr(ai_msg, "tool_calls", None) or []

    # Fallback if the model didn't emit tool calls
    if not tool_calls:
        tool_calls = [
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "what": plan.title_variants[0],
                    "where": plan.location,
                    "country": plan.country_code,
                    "max_days_old": plan.max_days_old,
                    "results_per_page": 50,
                    "page": 1,
                },
            }
        ]

    gathered: list[dict[str, Any]] = list(state.get("postings") or [])
    notes: list[str] = []

    for tc in tool_calls:
        args = tc.get("args") or {}
        res = search_adzuna_jobs.invoke(args)
        if res.get("ok"):
            batch = res.get("postings") or []
            gathered.extend(batch)
            notes.append(
                f"Fetched {len(batch)} postings for what='{args.get('what')}', "
                f"where='{args.get('where', '')}' (total available: {res.get('total_available')})."
            )
        else:
            notes.append(f"Tool error for {args}: {res.get('error')}")

    deduped = dedupe_postings(gathered)
    notes.append(f"Unique postings after deduplication: {len(deduped)}.")

    return {"postings": deduped, "search_notes": notes}


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Broaden title variants, date range, or location when too few postings are found."""
    retry = int(state.get("retry_count", 0)) + 1
    plan = state.get("search_plan")
    assert plan is not None

    role = state.get("role") or plan.title_variants[0]
    if retry == 1:
        # Retry 1: broaden title variants & extend recency window
        base_words = [w for w in role.split() if w.lower() not in ("senior", "sr", "junior", "jr", "lead", "staff", "principal")]
        broad_title = " ".join(base_words) or role
        new_variants = list(dict.fromkeys([*plan.title_variants, broad_title]))[:4]
        new_plan = plan.model_copy(
            update={
                "title_variants": new_variants,
                "max_days_old": max(plan.max_days_old, 60),
                "rationale": "Retry 1: broadened title variants and extended window to 60 days.",
            }
        )
        note = f"Retry 1/2: broadened titles to {new_variants} and max_days_old=60."
    else:
        # Retry 2: broaden location to nationwide & 90 days
        new_plan = plan.model_copy(
            update={
                "location": "",
                "max_days_old": 90,
                "rationale": "Retry 2: broadened location to countrywide and window to 90 days.",
            }
        )
        note = f"Retry 2/2: broadened location from '{plan.location}' to countrywide ({plan.country_code}) and max_days_old=90."

    return {
        "retry_count": retry,
        "search_plan": new_plan,
        "search_notes": [note],
    }


def route_after_fetch(state: AgentState) -> str | list[Send]:
    """Conditional edge: broaden & retry (max 2) if too few postings, else Send batches."""
    postings = state.get("postings") or []
    retries = int(state.get("retry_count", 0))

    if len(postings) < MIN_POSTINGS_THRESHOLD and retries < MAX_RETRIES:
        return "broaden_search"

    role = state.get("role") or state.get("raw_request")
    location = state.get("location") or state.get("country_code", "us")

    if not postings:
        return [
            Send(
                "analyze_batch",
                {
                    "batch_index": 0,
                    "postings_batch": [],
                    "role": role,
                    "location": location,
                },
            )
        ]

    sends: list[Send] = []
    for idx in range(0, len(postings), BATCH_SIZE):
        chunk = postings[idx : idx + BATCH_SIZE]
        sends.append(
            Send(
                "analyze_batch",
                {
                    "batch_index": idx // BATCH_SIZE,
                    "postings_batch": chunk,
                    "role": role,
                    "location": location,
                },
            )
        )
    return sends


def analyze_batch(state: BatchWorkerState) -> dict[str, Any]:
    """Parallel Send worker: extract canonicalized skill counts from a batch of postings."""
    batch = state.get("postings_batch") or []
    if not batch:
        return {
            "batch_analyses": [
                {
                    "batch_index": state.get("batch_index", 0),
                    "skill_counts": {},
                    "batch_observations": ["No postings in batch."],
                }
            ]
        }

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(BatchSkillExtraction)

    snippets = [
        f"[{i+1}] {p.get('title', '')} | {p.get('company', '')} | "
        f"{(p.get('description') or '')[:350]}"
        for i, p in enumerate(batch)
    ]

    sys_prompt = (
        "Analyze these job postings and count the most-requested technical & domain skills.\n"
        "Rules:\n"
        "- Count each skill AT MOST ONCE per posting.\n"
        "- Merge spelling variants (e.g., 'Postgres' and 'PostgreSQL' -> 'PostgreSQL'; "
        "'JS' -> 'JavaScript'; 'K8s' -> 'Kubernetes').\n"
        "- Return top 15 skills in this batch with exact posting counts <= batch size.\n"
        "- If a posting description lacks explicit skills, infer only clearly stated technical skills from its title/snippet."
    )
    user_prompt = (
        f"Role: {state['role']} | Location: {state['location']} | Batch size: {len(batch)}\n\n"
        + "\n".join(snippets)
    )

    try:
        extraction: BatchSkillExtraction = structured_llm.invoke(
            [SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]
        )
    except Exception:
        try:
            json_llm = get_llm(temperature=0.0).with_structured_output(
                BatchSkillExtraction, method="json_mode"
            )
            extraction = json_llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "Extract top skills from the job postings below. "
                            "Output ONLY a raw JSON object (do NOT call any tool) with keys: "
                            '{"skills": [{"skill": "Python", "count": 3}], "batch_observations": ["..."]}.'
                        )
                    ),
                    HumanMessage(content=user_prompt),
                ]
            )
        except Exception:
            # Deterministic fallback so malformed LLM output never crashes a batch
            from src.agent.salary import SKILL_ALIASES

            counts: dict[str, int] = {}
            for p in batch:
                txt = f" {p.get('title', '')} {p.get('description', '')} ".lower()
                seen_in_posting: set[str] = set()
                for alias, canon in SKILL_ALIASES.items():
                    if f" {alias} " in txt and canon not in seen_in_posting:
                        seen_in_posting.add(canon)
                        counts[canon] = counts.get(canon, 0) + 1
            return {
                "batch_analyses": [
                    {
                        "batch_index": state.get("batch_index", 0),
                        "skill_counts": counts,
                        "batch_observations": ["Used deterministic skill keyword fallback."],
                    }
                ]
            }
    skill_counts = {item.skill: min(item.count, len(batch)) for item in (extraction.skills or [])}

    return {
        "batch_analyses": [
            {
                "batch_index": state.get("batch_index", 0),
                "skill_counts": skill_counts,
                "batch_observations": extraction.batch_observations or [],
            }
        ]
    }


def write_brief(state: AgentState) -> dict[str, Any]:
    """Merge batch analyses + deterministic stats into a structured MarketBrief."""
    postings = state.get("postings") or []
    currency = state.get("currency") or "USD"
    salary_stats = compute_salary_stats(postings, target_currency=currency)
    demand_stats = compute_demand_stats(postings)
    top_skills = merge_batch_skills(state.get("batch_analyses") or [])

    total_n = len(postings)
    demand_conf = confidence_from_count(total_n, is_salary=False)
    comp_conf = confidence_from_count(salary_stats.disclosed_count, is_salary=True)

    llm = get_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(MarketBrief)

    sys_prompt = (
        "You are a senior Customer Success Analyst at Joveo writing an evidence-backed "
        "Talent Market Brief. You MUST use ONLY the exact computed statistics provided below. "
        "Do NOT invent or alter any posting counts, salary figures, or employer names.\n"
        f"Use these confidence thresholds:\n"
        f"- Demand/Skills confidence: '{demand_conf}' (based on n={total_n} postings)\n"
        f"- Compensation confidence: '{comp_conf}' (based on n={salary_stats.disclosed_count} postings with pay)\n"
        "Set hiring_outlook.label to one of: 'Favourable', 'Competitive', or 'Hard to fill'."
    )

    facts_payload = {
        "role": state.get("role") or state.get("raw_request"),
        "location": state.get("location") or state.get("country_code"),
        "demand_stats": demand_stats,
        "salary_stats": salary_stats.model_dump(),
        "top_skills": top_skills,
        "questions_asked": state.get("clarifying_questions") or [],
        "answers_given": state.get("clarifying_answers"),
        "search_retries": state.get("retry_count", 0),
        "search_notes": state.get("search_notes") or [],
    }

    brief: MarketBrief = structured_llm.invoke(
        [
            SystemMessage(content=sys_prompt),
            HumanMessage(content=f"Computed Market Data:\n{json.dumps(facts_payload, indent=2)}"),
        ]
    )

    # Enforce deterministic fields so LLM cannot drift on exact numbers
    brief.salary_stats = salary_stats
    brief.top_employers = demand_stats["top_employers"]
    brief.top_skills = top_skills
    brief.run_notes.postings_analyzed = total_n
    brief.run_notes.search_retries = int(state.get("retry_count", 0))
    brief.run_notes.questions_asked = state.get("clarifying_questions") or []
    brief.run_notes.answers_given = state.get("clarifying_answers")

    # Deterministically clamp insight counts & confidence thresholds
    for ins in brief.insights:
        max_allowed = salary_stats.disclosed_count if ins.category == "Compensation" else total_n
        ins.posting_count = max(0, min(ins.posting_count, max_allowed))
        ins.confidence = confidence_from_count(
            ins.posting_count, is_salary=(ins.category == "Compensation")
        )

    # Merge logged clarification assumptions into run_notes.assumptions
    logged_assumptions = [
        n.replace("Clarification assumption: ", "", 1)
        for n in (state.get("search_notes") or [])
        if n.startswith("Clarification assumption: ")
    ]
    for a in logged_assumptions:
        if a not in brief.run_notes.assumptions:
            brief.run_notes.assumptions.append(a)

    md = format_brief_markdown(brief)
    return {"market_brief": brief, "markdown_brief": md}


def update_memory(state: AgentState, store: BaseStore) -> dict[str, Any]:
    """Persist user preferences (currency, country, work_mode) to LangGraph Store."""
    user_id = state.get("user_id") or "default"
    prefs = UserPreferences(
        preferred_currency=state.get("currency"),
        default_country=state.get("country_code"),
        preferred_work_mode=state.get("work_mode"),
        salary_period="annual",
    )
    store.put(_prefs_namespace(user_id), "prefs", prefs.model_dump())
    return {}
