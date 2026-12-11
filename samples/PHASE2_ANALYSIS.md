# Phase 2 Execution & Step-by-Step Verification Report

Both official sample runs were executed **100% live** (no mocks) against **Groq (`openai/gpt-oss-120b`)** and **Adzuna Jobs API**, using **2 total Adzuna API calls** (well under the 6-call upper limit).

---

## Run 1: Clear Request — `"Data Analyst, Bangalore"`
- **Output Directory:** `samples/clear_data_analyst_bangalore/` (`brief.json`, `brief.md`, `run_log.txt`)
- **Adzuna API Calls Used:** `1` (out of 6 max)
- **Step-by-Step Graph Execution:**
  1. `intake_request`: Classified `"Data Analyst, Bangalore"` as `is_clear = True`, `country_code = "in"`, `currency = "INR"`.
  2. `route_after_intake`: Conditional edge routed **directly to `plan_search`** (skipped `clarify_user` pause).
  3. `plan_search`: Generated `SearchPlan(title_variants=['Data Analyst', 'Business Analyst', 'Data Insights Analyst'], location='Bangalore', country='in', max_days_old=30)`.
  4. `fetch_postings`: LLM bound to `@tool search_adzuna_jobs` fetched 50 postings (`total_available: 212`), deduplicated to **49 unique postings**.
  5. `route_after_fetch`: `49 >= 15` threshold → `0` retries needed; dispatched **2 parallel `Send("analyze_batch", ...)` workers** (40 + 9 postings).
  6. `analyze_batch` (x2): Extracted canonicalized skill counts (`AI`: 5, `Power BI`: 3, `Analytics`: 3, `SQL`: 2, `Python`: 1).
  7. `write_brief`: Computed `INR 1,275,000` median (`P25–P75: INR 1,100,000 – 1,562,500`, `12.2%` disclosure rate), top employers (`Eurofins GSC IT DC`, `Smiths Detection`, `Euromonitor`, `HyrHub`, `Labcorp`), `Competitive` outlook, and validated `MarketBrief` JSON + Markdown.
  8. `update_memory`: Persisted `INR` / `in` preferences to `InMemoryStore`.

---

## Run 2: Ambiguous Request — `"Engineer, Texas"`
- **Output Directory:** `samples/ambiguous_engineer_texas/` (`brief.json`, `brief.md`, `questions_and_answers.txt`)
- **Adzuna API Calls Used:** `1` (out of 6 max)
- **Step-by-Step Graph Execution:**
  1. `intake_request`: Detected generic role (`"Engineer"`) and broad state (`"Texas"`) → `is_clear = False` with 3 targeted clarifying questions.
  2. `route_after_intake`: Conditional edge routed to `clarify_user`.
  3. `clarify_user` (**HITL Pause**): Called `interrupt()`, saving state to `MemorySaver` on `thread_id=7090068e-d52b-496c-ad60-be521c44b364` and emitting 3 questions:
     - *What specific engineering discipline are you hiring for?*
     - *Which city or metropolitan area in Texas should the position be based in?*
     - *Is this role remote, and if so, are there any location restrictions?*
  4. **Resume (`Command(resume='Software Engineer, Austin, Senior, USD')`)**: `clarify_user` woke on the exact same thread, parsed `role='Software Engineer'`, `location='Austin'`, `seniority='Senior'`, `currency='USD'`, and routed to `plan_search`.
  5. `plan_search`: Generated `SearchPlan(title_variants=['Senior Software Engineer', 'Lead Software Engineer', 'Principal Software Engineer'], location='Austin, TX', country='us', max_days_old=30)`.
  6. `fetch_postings`: LLM called `@tool search_adzuna_jobs`, fetching 50 postings (`total_available: 154`), deduplicated to **48 unique postings**.
  7. `route_after_fetch`: `48 >= 15` threshold → `0` retries needed; dispatched **2 parallel `Send("analyze_batch", ...)` workers** (40 + 8 postings).
  8. `analyze_batch` (x2): Extracted canonicalized skill counts (`AI`: 9, `Cloud`: 8, `Security`: 7, `Java`: 3, `GCP`: 2).
  9. `write_brief`: Computed `USD 153,280` median (`P25–P75: USD 126,766 – 172,347`, `100.0%` disclosure rate), top employers (`Elastic`, `Emerson`, `Oracle Corporation`, `IBM`, `Procore`), `Favourable` outlook, and recorded all 3 questions + user answer in `RunNotes`.
  10. `update_memory`: Persisted `USD` / `us` preferences to `InMemoryStore`.

---

## PDF Compliance Check
- **Two sample runs in `samples/`**: Both clear (`Data Analyst, Bangalore`) and ambiguous (`Engineer, Texas`) present with `brief.json`, `brief.md`, and questions/logs.
- **No mocks**: Both runs used live Groq LLM + live Adzuna API (`2/6` calls used).
- **Traceability**: Every count, employer, and salary statistic in both briefs traces directly to the 49 and 48 real postings fetched.
