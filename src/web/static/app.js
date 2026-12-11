const themeToggle = document.getElementById("themeToggle");
const themeIcon = document.getElementById("themeIcon");
const userIdInput = document.getElementById("userIdInput");
const memoryBadge = document.getElementById("memoryBadge");

const scoutForm = document.getElementById("scoutForm");
const requestInput = document.getElementById("requestInput");
const runBtn = document.getElementById("runBtn");

const statusBanner = document.getElementById("statusBanner");
const hitlCard = document.getElementById("hitlCard");
const threadMeta = document.getElementById("threadMeta");
const hitlMessage = document.getElementById("hitlMessage");
const questionsList = document.getElementById("questionsList");
const resumeForm = document.getElementById("resumeForm");
const answerInput = document.getElementById("answerInput");
const resumeBtn = document.getElementById("resumeBtn");

const briefSection = document.getElementById("briefSection");

let activeThreadId = null;
let latestBrief = null;
let latestMarkdown = "";

// Theme persistence
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  themeIcon.textContent = theme === "dark" ? "☀" : "☾";
  localStorage.setItem("scout_theme", theme);
}

applyTheme(localStorage.getItem("scout_theme") || "light");
themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "dark" ? "light" : "dark");
});

// Pipeline visualizer
function setPipeline(stage) {
  const order = ["intake", "clarify", "plan", "fetch", "analyze", "brief"];
  const idx = order.indexOf(stage);
  document.querySelectorAll("#pipelineStrip .step").forEach((el, i) => {
    el.classList.remove("active", "done");
    if (stage === "completed") {
      el.classList.add("done");
    } else if (i < idx) {
      el.classList.add("done");
    } else if (i === idx) {
      el.classList.add("active");
    }
  });
}

function showStatus(msg, isError = false) {
  statusBanner.textContent = msg;
  statusBanner.classList.toggle("error", isError);
  statusBanner.classList.remove("hidden");
}

function hideStatus() {
  statusBanner.classList.add("hidden");
}

async function refreshMemoryBadge() {
  const uid = userIdInput.value.trim() || "default";
  try {
    const res = await fetch(`/api/memory/${encodeURIComponent(uid)}`);
    const data = await res.json();
    const prefs = data.preferences || {};
    if (prefs.preferred_currency || prefs.default_country) {
      memoryBadge.textContent = `Memory: ${prefs.preferred_currency || "—"} / ${(prefs.default_country || "—").toUpperCase()}`;
    } else {
      memoryBadge.textContent = "Memory: empty";
    }
  } catch {
    memoryBadge.textContent = "Memory: unavailable";
  }
}

userIdInput.addEventListener("change", refreshMemoryBadge);
refreshMemoryBadge();

// Quick prompt chips
document.querySelectorAll(".chip-btn[data-prompt]").forEach((btn) => {
  btn.addEventListener("click", () => {
    requestInput.value = btn.getAttribute("data-prompt");
    requestInput.focus();
  });
});

// Load saved samples (0 API calls)
document.getElementById("loadSample1").addEventListener("click", () => loadSample("clear_data_analyst_bangalore"));
document.getElementById("loadSample2").addEventListener("click", () => loadSample("ambiguous_engineer_texas"));

async function loadSample(sampleId) {
  hitlCard.classList.add("hidden");
  showStatus("Loading saved Phase 2 sample (0 API calls)...");
  try {
    const res = await fetch(`/api/samples/${encodeURIComponent(sampleId)}`);
    if (!res.ok) throw new Error("Sample not found");
    const data = await res.json();
    hideStatus();
    setPipeline("completed");
    renderBrief(data);
  } catch (err) {
    showStatus(err.message, true);
  }
}

// Start Scout
scoutForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const raw = requestInput.value.trim();
  if (!raw) return;

  runBtn.disabled = true;
  hitlCard.classList.add("hidden");
  briefSection.classList.add("hidden");
  setPipeline("intake");
  showStatus("Running LangGraph Scout (intake → search → analysis)...");

  try {
    const res = await fetch("/api/scout/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        raw_request: raw,
        user_id: userIdInput.value.trim() || "default",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");

    handleAgentResponse(data);
  } catch (err) {
    showStatus(err.message, true);
  } finally {
    runBtn.disabled = false;
  }
});

// Resume HITL
resumeForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const ans = answerInput.value.trim();
  if (!ans || !activeThreadId) return;

  resumeBtn.disabled = true;
  setPipeline("fetch");
  showStatus("Resuming paused thread via Command(resume=...)...");

  try {
    const res = await fetch("/api/scout/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: activeThreadId,
        answer: ans,
        user_id: userIdInput.value.trim() || "default",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Resume failed");

    answerInput.value = "";
    handleAgentResponse(data);
  } catch (err) {
    showStatus(err.message, true);
  } finally {
    resumeBtn.disabled = false;
  }
});

function handleAgentResponse(data) {
  hideStatus();
  refreshMemoryBadge();

  if (data.status === "paused") {
    activeThreadId = data.thread_id;
    setPipeline("clarify");
    threadMeta.textContent = `thread: ${data.thread_id.slice(0, 8)}`;
    hitlMessage.textContent = data.message || "Please clarify:";
    questionsList.innerHTML = "";
    (data.questions || []).forEach((q) => {
      const li = document.createElement("li");
      li.textContent = q;
      questionsList.appendChild(li);
    });
    hitlCard.classList.remove("hidden");
    answerInput.focus();
    return;
  }

  hitlCard.classList.add("hidden");
  setPipeline("completed");
  renderBrief(data);
}

function renderBrief(data) {
  const b = data.brief;
  if (!b) return;

  latestBrief = b;
  latestMarkdown = data.markdown || "";

  document.getElementById("briefTitle").textContent = `${b.role} — ${b.location}`;
  document.getElementById("briefSummary").textContent = b.summary;

  const outlook = b.hiring_outlook || {};
  const outlookPill = document.getElementById("outlookPill");
  outlookPill.textContent = outlook.label || "Unknown";
  outlookPill.className = "pill " + (
    outlook.label === "Favourable"
      ? "pill-green"
      : outlook.label === "Competitive"
      ? "pill-amber"
      : "pill-red"
  );
  document.getElementById("outlookReason").textContent = outlook.reason || "";

  // Metrics
  const s = b.salary_stats || {};
  if (s.disclosed_count > 0 && s.median_annual != null) {
    document.getElementById("metricMedian").textContent = `${s.currency} ${Math.round(s.median_annual).toLocaleString()}`;
    document.getElementById("metricRange").textContent = `P25–P75: ${s.currency} ${Math.round(s.p25_annual).toLocaleString()} – ${Math.round(s.p75_annual).toLocaleString()}`;
  } else {
    document.getElementById("metricMedian").textContent = "Not disclosed";
    document.getElementById("metricRange").textContent = "0 postings included salary";
  }

  document.getElementById("metricDisclosure").textContent = `${(s.disclosure_rate_pct ?? 0).toFixed(1)}%`;
  document.getElementById("metricDisclosureSub").textContent = `${s.disclosed_count || 0} of ${s.total_postings || 0} postings`;

  const rn = b.run_notes || {};
  document.getElementById("metricPostings").textContent = rn.postings_analyzed ?? 0;
  document.getElementById("metricRetries").textContent = `Search retries used: ${rn.search_retries ?? 0}`;

  // Insights
  const insightsList = document.getElementById("insightsList");
  insightsList.innerHTML = "";
  (b.insights || []).forEach((ins) => {
    const confClass =
      ins.confidence === "High"
        ? "pill-green"
        : ins.confidence === "Medium"
        ? "pill-amber"
        : "pill-red";
    const div = document.createElement("div");
    div.className = "insight-item";
    div.innerHTML = `
      <div class="insight-meta">
        <span class="pill ${confClass}">${ins.confidence}</span>
        <span>${ins.category} · n=${ins.posting_count}</span>
      </div>
      <div>${escapeHtml(ins.finding)}</div>
    `;
    insightsList.appendChild(div);
  });

  // Skills & Employers
  renderBars("skillsList", b.top_skills || [], "skill");
  renderBars("employersList", b.top_employers || [], "company");

  // Recommendations
  const rec = b.recommendations || {};
  document.getElementById("recTitle").textContent = rec.suggested_title || "—";
  document.getElementById("recSalary").textContent = rec.salary_band_text || "—";
  document.getElementById("recRationale").textContent = rec.rationale || "";

  const recSkills = document.getElementById("recSkills");
  recSkills.innerHTML = "";
  (rec.top_skills || []).forEach((sk) => {
    const span = document.createElement("span");
    span.className = "tag-item";
    span.textContent = sk;
    recSkills.appendChild(span);
  });

  // Run Notes & Trace
  const traceLines = [
    `Questions Asked: ${(rn.questions_asked || []).length ? rn.questions_asked.join(" | ") : "None (clear request)"}`,
    `Answers Given: ${rn.answers_given || "N/A"}`,
    `Assumptions: ${(rn.assumptions || []).length ? rn.assumptions.join("; ") : "None"}`,
    "",
    "--- Search & Execution Notes ---",
    ...(data.search_notes || []),
  ];
  document.getElementById("runNotesBody").textContent = traceLines.join("\n");

  briefSection.classList.remove("hidden");
}

function renderBars(containerId, items, keyName) {
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  if (!items.length) {
    el.textContent = "No data available.";
    return;
  }
  const max = Math.max(...items.map((x) => Number(x.count || 0)), 1);
  items.slice(0, 8).forEach((item) => {
    const pct = Math.round((Number(item.count || 0) / max) * 100);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-row-top">
        <span>${escapeHtml(String(item[keyName] || ""))}</span>
        <span>${item.count}</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
    `;
    el.appendChild(row);
  });
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// Downloads
document.getElementById("downloadJsonBtn").addEventListener("click", () => {
  if (!latestBrief) return;
  downloadFile("market_brief.json", JSON.stringify(latestBrief, null, 2), "application/json");
});

document.getElementById("downloadMdBtn").addEventListener("click", () => {
  if (!latestMarkdown) return;
  downloadFile("market_brief.md", latestMarkdown, "text/markdown");
});

function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
