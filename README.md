# Talent Market Scout Agent

An evidence-backed, human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into a structured **Talent Market Brief** (JSON and Markdown) for Customer Success Managers and recruiting teams.

Given a role and location, the agent checks whether the request is specific enough, pauses to ask 1–3 clarifying questions when needed, gathers real job postings from the Adzuna Jobs API, normalizes compensation and skills across batches, and produces a client-ready market brief with confidence tags and a hiring outlook.

---

## Agent Architecture

![Agent Architecture](assets/agent_architecture.jpg)

---

## Key Capabilities

- **Human-in-the-Loop Clarification:** Ambiguous requests (such as a generic role like *"Engineer"* or a broad region like *"Texas"*) pause the graph via LangGraph's interrupt mechanism, present 1–3 targeted questions, and resume on the exact same thread once answered. Clear requests (such as *"Data Analyst, Bangalore"*) skip the pause.
- **Tool Calling & Retry Loop:** Uses a LangChain tool bound to the Groq model to query real job postings from Adzuna, deduplicates results, and broadens title variants, date range, or location up to two times when fewer than 15 relevant postings are found.
- **Parallel Batch Analysis:** Splits larger posting sets (including >200 postings) into batches of up to 40 and fans out in parallel using LangGraph's Send API before merging skill counts with spelling variants unified (for example, *Postgres* and *PostgreSQL*).
- **Deterministic Compensation & Traceable Output:** Normalizes hourly, monthly, and annual salaries into a single annual currency, computes exact median and middle 50% (P25–P75) figures, and enforces Python-clamped posting counts and confidence tags inside a Pydantic-validated Market Brief.
- **Long-Term Memory:** Remembers user preferences such as preferred currency and default country across separate runs using a LangGraph Store.
- **Web UI & CLI:** Includes both an interactive CLI and a FastAPI + HTML/CSS/JS web interface with light/dark mode, live workflow progress, HITL pause/resume handling, and one-click JSON/Markdown export.

---

## Bonus & Stretch Features Implemented

Beyond the core assessment requirements, this project includes the following production-grade enhancements:

- **Parallel Batch Analysis (`Send` API):** Automatically splits large result sets (tested with 210+ postings) into batches of up to 40 and fans out in parallel using LangGraph's `Send` API, then merges canonicalized skill counts (e.g., *Postgres* + *PostgreSQL*).
- **Long-Term Memory (`LangGraph Store`):** Remembers user preferences (`preferred_currency`, `default_country`, `preferred_work_mode`) across separate runs and threads via `InMemoryStore`.
- **Multi-Layer LLM & API Resilience:** Primary model (`openai/gpt-oss-120b`) with automatic fallback (`openai/gpt-oss-20b`), `json_mode` recovery, deterministic skill-keyword fallback on malformed outputs, and exponential backoff on Adzuna `429` rate limits and timeouts.
- **Web UI (Light & Dark Mode):** Zero-build FastAPI + HTML/CSS/JS interface that handles `interrupt()` / `Command(resume=...)` pauses live, displays Long-Term Memory state, exports JSON/Markdown briefs, and loads saved sample runs with zero API calls.
- **Strict Number Traceability:** All compensation math (hourly/monthly/annual normalization, median, P25–P75, disclosure rate) and insight confidence bounds are enforced deterministically in Python so the LLM cannot drift from real posting counts.

---

## Confidence Thresholds

Every insight in the generated brief carries a confidence tag backed by the exact posting count behind it:

| Confidence | General / Demand / Skills | Compensation Insights | Meaning |
| :--- | :--- | :--- | :--- |
| **High** | 30 or more postings | 10 or more postings disclosing pay | Strong, consistent evidence; safe to share directly |
| **Medium** | 10 to 29 postings | 3 to 9 postings disclosing pay | Partial or mixed evidence; share with a caveat |
| **Low** | Fewer than 10 postings | Fewer than 3 postings disclosing pay | Thin evidence; directional only |

---

## Setup & How to Run

### Prerequisites
- Python 3.10 or higher
- A **Groq API key** (`GROQ_API_KEY`)
- **Adzuna API credentials** (`ADZUNA_APP_ID` and `ADZUNA_APP_KEY`)

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd Talent-Market-Scout-Agent
python -m venv .venv
```

Activate the virtual environment and install dependencies:
```powershell
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Open `.env` and add your `GROQ_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` (never commit `.env`).

### 3. Launch the Web UI (Recommended)
```bash
uvicorn src.web.app:app --reload
```
Open `http://127.0.0.1:8000` in your browser. You can run live queries, answer HITL clarifying questions, toggle Light/Dark mode, inspect Long-Term Memory, or load the pre-generated Phase 2 sample briefs with zero API calls.

### 4. Run via Interactive CLI
```bash
python -m src.cli "Data Analyst, Bangalore"
python -m src.cli "Engineer, Texas"
```

### 5. Run the Test Suite
```bash
# All offline + Groq + Web UI tests (0 Adzuna calls)
pytest -v -k "not live_adzuna"
```

---

## Sample Runs

Two complete, live-executed sample runs are included in the samples directory:
- **Clear Request:** Data Analyst in Bangalore (skipped pause, 49 real postings analyzed).
- **Ambiguous Request:** Engineer in Texas (paused with 3 clarifying questions, resumed with Software Engineer in Austin, 48 real postings analyzed).

---

## Known Limitations

- Adzuna search results return truncated job descriptions, which can undercount deeper technical skills not mentioned in the opening summary.
- Adzuna does not always tag whether a salary is predicted or distinguish hourly vs. annual periods explicitly, requiring magnitude-based heuristics.
- In-memory checkpointer (`MemorySaver`) and `InMemoryStore` reset when the server process restarts; production deployments should swap in a persistent SQLite or PostgreSQL backend.
- Currency conversion uses static reference FX rates rather than a live exchange-rate feed.
