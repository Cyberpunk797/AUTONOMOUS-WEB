/* Studio controller: navigation, source editing, API calls, and evidence rendering.
   There are no simulated analysis results. API text is escaped before rendering. */
"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
const icon = (name) => name === "arrow" ? "" : `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const emptyReportHtml = $("#review-results").innerHTML;
const state = {report:null, examples:[], busy:false, editorTab:"source", filename:"auth_query.c", evaluations:null, problemKey:null};
const viewNames = {build:"Website builder",workspace:"Code review",workflow:"Workflows",knowledge:"Knowledge",evaluations:"Evaluations",guide:"Documentation"};
const starter = `int format_auth_query(const char *name, char *out) {
    char username[32];

    // Copy input into the username buffer.
    strcpy(username, name);

    // Build the authentication query.
    sprintf(out,
        "SELECT id FROM users WHERE user='%s'",
        username);

    return 0;
}
`;

let toastTimer;
function toast(message) {
  const element = $("#toast");
  element.textContent = message;
  element.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove("visible"), 4800);
}

async function api(path, body) {
  const options = body === undefined ? {} : {method:"POST",headers:{"Content-Type":"application/json","X-Autonomous-Web":"studio"},body:JSON.stringify(body)};
  const response = await fetch(path, options);
  let result;
  try { result = await response.json(); } catch { throw new Error("The server returned an unreadable response."); }
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status}).`);
  return result;
}

// Node events come from the running graph. Briefly queue fast steps so each is
// readable; buffered events are labelled as recorded steps rather than live.
const workflowStages = ["plan", "retrieve", "build", "verify", "refine", "deliver"];
let workflowEvents = [];
function resetWorkflow(message = "Connecting to graph…", running = true) {
  workflowEvents = [];
  $$(".graph-node").forEach((node) => {
    node.classList.remove("running", "completed", "failed");
    node.removeAttribute("aria-current");
    node.querySelector(".node-state").textContent = "Waiting";
  });
  $("#workflow-current").textContent = message;
  $("#trace-state").textContent = running ? "Running" : "Waiting";
  $("#trace-state").className = `pill ${running ? "green" : "neutral"}`;
  $("#execution-trace").replaceChildren();
}
function showWorkflowEvent(event, playback) {
  workflowEvents.push(event);
  const label = event.stage[0].toUpperCase() + event.stage.slice(1);
  const visits = workflowEvents.filter((item) => item.stage === event.stage && item.phase === "started").length;
  $$(".graph-node").filter((node) => node.dataset.node === event.stage).forEach((node) => {
    node.classList.toggle("running", event.phase === "started");
    node.classList.toggle("completed", event.phase === "completed");
    node.classList.toggle("failed", event.phase === "failed");
    if (event.phase === "started") node.setAttribute("aria-current", "step");
    else node.removeAttribute("aria-current");
    node.querySelector(".node-state").textContent = `${event.phase === "started" ? "Running" : event.phase === "failed" ? "Failed" : "Done"}${visits > 1 ? ` · ${visits}` : ""}`;
  });
  $("#workflow-current").textContent = `${playback ? "Recorded steps" : "Live"} · ${label}${visits > 1 ? ` · pass ${visits}` : ""}`;
  if (event.phase === "started") {
    const row = document.createElement("div");
    row.className = "trace-row";
    row.textContent = `${label}${visits > 1 ? ` · pass ${visits}` : ""}`;
    $("#execution-trace").append(row);
  }
}
function interruptWorkflow() {
  $$(".graph-node.running").forEach((node) => {
    node.classList.remove("running"); node.classList.add("failed");
    node.removeAttribute("aria-current");
    node.querySelector(".node-state").textContent = "Interrupted";
  });
  $("#workflow-current").textContent = "Execution interrupted";
  $("#trace-state").textContent = "Interrupted";
  $("#trace-state").className = "pill red";
}
async function streamOperation(path, body, {
  reset = resetWorkflow, showEvent = showWorkflowEvent, interrupt = interruptWorkflow,
} = {}) {
  reset();
  let presentation = Promise.resolve(), pending = 0, result, receivedResult = false, failure;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  try {
    const response = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json", "X-Autonomous-Web":"studio"}, body:JSON.stringify(body)});
    if (!response.ok) throw new Error((await response.json()).error || "Operation failed.");
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    const consume = (line) => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.type === "stage" && workflowStages.includes(event.stage)) {
        pending++;
        presentation = presentation.then(async () => {
          pending--;
          showEvent(event, pending > 1 || receivedResult);
          if (event.phase === "started" && !reducedMotion) await new Promise((resolve) => setTimeout(resolve, 240));
        });
      } else if (event.type === "result") { result = event.result; receivedResult = true; }
      else if (event.type === "error") failure = event.error;
    };
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream:!done});
      let end;
      while ((end = buffer.indexOf("\n")) !== -1) { consume(buffer.slice(0,end)); buffer = buffer.slice(end+1); }
      if (done) break;
    }
    consume(buffer);
    await presentation;
    if (failure) throw new Error(failure);
    if (!receivedResult) throw new Error("The connection ended before the graph returned a result.");
    return result;
  } catch (error) {
    await presentation;
    interrupt();
    throw error;
  }
}

async function runSiteBuild(event) {
  event.preventDefault();
  if (state.busy) return;
  const button = $("#build-site");
  const brief = $("#site-brief");
  const palette = $("#site-palette");
  const preview = $("#site-preview");
  const download = $("#site-download");
  const checks = $("#site-checks");
  const status = $("#site-status");
  const stages = $$("[data-site-stage]");
  busy(true, "Building site…");
  for (const control of [button, brief, palette]) control.disabled = true;
  try {
    const result = await streamOperation("/api/build_site/stream", {
      brief: brief.value, palette: palette.value,
    }, {
      reset() {
        for (const stage of stages) {
          delete stage.dataset.phase;
          stage.removeAttribute("aria-current");
        }
        status.textContent = "Starting build…";
      },
      showEvent(event, playback) {
        const stage = stages.find((item) => item.dataset.siteStage === event.stage);
        if (!stage) return;
        stage.dataset.phase = event.phase;
        if (event.phase === "started") {
          stage.setAttribute("aria-current", "step");
          status.textContent = `${playback ? "Recorded step" : "Live"} · ${stage.textContent}`;
        } else stage.removeAttribute("aria-current");
      },
      interrupt() {
        for (const stage of stages) {
          if (stage.dataset.phase === "started") stage.dataset.phase = "failed";
          stage.removeAttribute("aria-current");
        }
      },
    });
    preview.src = result.preview;
    preview.title = `${result.title} website preview`;
    download.href = result.download;
    checks.replaceChildren(...result.checks.map((check) => {
      const item = document.createElement("li");
      item.textContent = check;
      return item;
    }));
    for (const element of [preview, download, checks]) element.classList.remove("hidden");
    status.textContent = `${result.title} is ready. ${result.checks.length} checks passed.`;
  } catch (error) {
    status.textContent = error.message + (download.hasAttribute("href") ? " Showing the previous build." : "");
  } finally {
    busy(false);
    for (const control of [button, brief, palette]) control.disabled = false;
  }
}

function navigate() {
  const requested = location.hash.slice(1) || "build";
  const view = Object.hasOwn(viewNames, requested) ? requested : "build";
  $$(".view").forEach((element) => element.classList.toggle("active", element.id === `view-${view}`));
  $$("[data-view]").forEach((element) => {
    element.title = viewNames[element.dataset.view];
    element.classList.toggle("active", element.dataset.view === view);
    if (element.dataset.view === view) element.setAttribute("aria-current", "page");
    else element.removeAttribute("aria-current");
  });
  $("#breadcrumb-current").textContent = viewNames[view];
  document.title = `${viewNames[view]} — Autonomous Web`;
  if (view === "evaluations" && !state.evaluations) loadEvaluations();
}

function highlight(source) {
  const tokens = /\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:int|void|char|const|return|if|else|size_t|unsigned|NULL|sizeof|static|for|while)\b|\b(?:strcpy|strcat|gets|sprintf)\b|\b\d+\b/g;
  let result = "", cursor = 0;
  for (const match of source.matchAll(tokens)) {
    result += escapeHtml(source.slice(cursor, match.index));
    const text = match[0];
    const kind = text.startsWith("//") || text.startsWith("/*") ? "comment" : /^["']/.test(text) ? "string" : /^\d/.test(text) ? "number" : /^(strcpy|strcat|gets|sprintf)$/.test(text) ? "danger" : "keyword";
    result += `<span class="tok-${kind}">${escapeHtml(text)}</span>`;
    cursor = match.index + text.length;
  }
  return result + escapeHtml(source.slice(cursor)) + "\n";
}

function refreshEditor() {
  const source = $("#source-code").value;
  const count = source.split("\n").length;
  $("#code-highlight").innerHTML = highlight(source);
  $("#line-numbers").textContent = Array.from({length:count}, (_, index) => index + 1).join("\n");
  updateLineCount();
  syncEditorScroll();
}

function updateLineCount() {
  const panels = {
    source: [$("#source-code").value, "source"],
    tests: [$("#test-code").value, "test"],
    repair: [hasRepair(state.report) ? state.report.result_code : "", "repaired"],
    diff: [state.report?.diff || "", "diff"],
  };
  const [text, label] = panels[state.editorTab];
  $("#line-count").textContent = `${text ? text.split("\n").length : 0} ${label} lines`;
}

function syncEditorScroll() {
  $("#code-highlight").scrollTop = $("#source-code").scrollTop;
  $("#code-highlight").scrollLeft = $("#source-code").scrollLeft;
  $("#line-numbers").scrollTop = $("#source-code").scrollTop;
}

function setEditorTab(tab) {
  state.editorTab = tab;
  $$("[data-editor-tab]").forEach((button) => {
    const selected = button.dataset.editorTab === tab;
    button.classList.toggle("active", selected);
    button.setAttribute("aria-selected", String(selected));
  });
  ["source","tests","repair","diff"].forEach((name) => $(`#${name}-panel`).classList.toggle("hidden", name !== tab));
  updateLineCount();
}

function busy(active, label = "Reviewing…") {
  state.busy = active;
  $("#run-review").disabled = active;
  $("#run-scenario").disabled = active;
  $("#run-repair").disabled = active;
  for (const id of ["copy-repair","download-repair","use-repair-code"]) $(`#${id}`).disabled = active || !hasRepair(state.report);
  $("#run-review").innerHTML = active ? `${escapeHtml(label)}${icon("clock")}` : `Review code${icon("arrow")}`;
  for (const selector of ["#source-code","#test-code","#caller-code","#retry-detector","#detector-mode","#model-name","#repair-attempts","#execute-tests","#trusted-code","#example-select","#upload-button","#new-review"]) $(selector).disabled = active;
}

function statusPill(text, kind="neutral") { return `<span class="pill ${kind}">${escapeHtml(text)}</span>`; }
function outputDetails(title, text) {
  return text ? `<details class="output-details"><summary>${escapeHtml(title)}</summary><pre>${escapeHtml(text)}</pre></details>` : "";
}

function selectedRecord(report) {
  return report.history.find(entry => entry.attempt === report.selected_attempt) || report.history.at(-1);
}

function renderReport(report) {
  const record = selectedRecord(report), verdict = record.detector;
  const findings = verdict.findings || [];
  const flagged = findings.length || verdict.label === "defect";
  const headline = findings.length ? `${findings.length} finding${findings.length === 1 ? "" : "s"} to review.` : verdict.label === "defect" ? "The model flagged this input." : "No matched findings. Keep reviewing.";
  const detail = verdict.model_available ? `The ${verdict.decision_source === "security_rules" ? "rule checks flagged a potential risk" : "model returned a " + verdict.label + " decision"}. A result is evidence to inspect, not a proof of safety.` : "Rule checks completed. Neural scoring was not used, so the absence of findings cannot establish that code is clean.";
  $("#review-state").textContent = flagged ? "Needs review" : "Review required";
  $("#review-state").className = `pill ${flagged ? "amber" : "neutral"}`;
  $("#review-results").innerHTML = `<div class="result-summary"><h3>${escapeHtml(headline)}</h3><p>${escapeHtml(detail)}</p><div class="result-meta">${statusPill(verdict.engine === "security_rules" ? "Rules only" : "CodeBERT + LoRA")}${statusPill("Official LangGraph", "green")}${verdict.input_truncated ? statusPill("Input truncated", "amber") : ""}</div></div>` +
    findings.map((finding) => `<article class="finding"><div class="finding-top">${statusPill(finding.severity, "red")}<span>${escapeHtml(finding.cwe)}</span><button class="line-link" data-line="${Number(finding.line) || 1}">Line ${Number(finding.line) || 1}</button></div><h3>${escapeHtml(finding.message)}</h3><p>${escapeHtml(finding.fix_hint)}</p></article>`).join("") +
    `<div class="verification-block"><div class="check-row"><span>Compiler check</span><strong class="${record.syntax.syntax_valid ? "" : "failed"}">${record.syntax.syntax_valid ? "Passed" : "Failed / unavailable"}</strong></div><div class="check-row"><span>Acceptance tests</span><strong class="${record.tests.executed && !record.tests.passed ? "failed" : ""}">${record.tests.executed ? record.tests.passed ? "Passed" : "Failed" : "Not run"}</strong></div><div class="check-row"><span>Selected attempt</span><strong>${Number(record.attempt)}</strong></div><div class="check-row"><span>Repair attempts</span><strong>${report.history.length - 1}</strong></div><div class="check-row"><span>Neural defect score</span><strong>${verdict.defect_probability === null ? "Unavailable" : (verdict.defect_probability * 100).toFixed(1) + "%"}</strong></div>${outputDetails("Compiler output", record.syntax.compiler_stderr)}${outputDetails("Test output", [record.tests.stdout, record.tests.stderr].filter(Boolean).join("\n"))}${outputDetails("Model availability", verdict.fallback_reason)}${outputDetails("Repair service", report.error)}</div>`;
  $("#export-report").disabled = false;
  renderDiff(report.diff);
  renderRepairedCode(report);
  renderTrace(report.execution_trace, report.status);
  if (report.error) $("#workflow-current").textContent = "Finished · repair needs attention";
}

function renderDiff(diff) {
  const lines = diff ? diff.split("\n") : [];
  $("#diff-count").textContent = lines.filter((line) => /^[+-]/.test(line) && !/^(---|\+\+\+)/.test(line)).length;
  $("#diff-panel").innerHTML = diff ? lines.map((line) => `<div class="diff-line ${/^(---|\+\+\+|@@)/.test(line) ? "diff-header" : line.startsWith("+") ? "diff-add" : line.startsWith("-") ? "diff-remove" : ""}">${escapeHtml(line) || " "}</div>`).join("") : '<div class="diff-empty">No source changes were made during this review.</div>';
}

function hasRepair(report) {
  return Boolean(report && (report.candidate_available ?? (report.result_code && report.result_code !== report.original_code)));
}

function matchingProblem(source) {
  return state.examples.find((example) => example.vulnerable.trim() === source.trim());
}

function updateProblemContext() {
  const problem = state.examples.find((example) => example.key === state.problemKey);
  $("#problem-context").classList.toggle("hidden", !problem);
  if (!problem) return;
  $("#problem-title").textContent = problem.title || problem.filename;
  $("#problem-tags").innerHTML = `${statusPill(problem.cwe || "C practice")}${statusPill(problem.difficulty || "Practice")}`;
  $("#problem-summary").textContent = problem.summary || problem.objective;
  $("#problem-approach").textContent = (problem.repair_explanation || "Inspect the reference solution and acceptance tests.") +
    (problem.api_changed ? " The reference solution changes the public API; the supplied tests target that repaired contract." : "");
}

function renderRepairedCode(report) {
  const available = hasRepair(report);
  for (const id of ["copy-repair","download-repair","use-repair-code"]) $(`#${id}`).disabled = !available || state.busy;
  $("#repair-placeholder").classList.toggle("hidden", available);
  $("#repaired-code").classList.toggle("hidden", !available);
  $("#repair-explanation").classList.toggle("hidden", !available);
  $("#repaired-code").innerHTML = available ? highlight(report.result_code) : "";
  if (!available) {
    $("#repair-origin").textContent = report?.error ? "Repair unavailable" : "No repair produced";
    $("#repair-placeholder").textContent = report?.error || "Select Repair code for a practice reference solution or a local AI repair. A review alone does not change source.";
    updateLineCount();
    return;
  }
  const last = selectedRecord(report);
  const origin = report.repair_source === "stored_reference" ? "Reference repair" : "Local AI repair";
  const checks = [last.syntax.syntax_valid ? "Compiled" : "Compiler check failed",
                  last.tests.executed ? last.tests.passed ? "Tests passed" : "Tests failed" : "Tests not run"];
  $("#repair-origin").textContent = `${origin} · ${checks.join(" · ")}`;
  $("#repair-explanation").textContent = (report.repair_explanation || "Generated code must be reviewed against your requirements and tests.") +
    (report.api_changed ? " Public API changed; use the supplied acceptance contract." : "");
  updateLineCount();
}

async function runReview(repairRequested = false) {
  if (state.busy) return;
  const source = $("#source-code").value;
  if (!source.trim()) return toast("Open a file or enter C source to review.");
  const reference = repairRequested ? matchingProblem(source) : null;
  if (repairRequested && state.examples.some((example) => example.repaired.trim() === source.trim())) {
    return toast("This is already a reference solution. Review it or run its acceptance tests.");
  }
  const execute = $("#execute-tests").checked;
  if (execute && !$("#test-code").value.trim()) { setEditorTab("tests"); return toast("Add C acceptance tests before enabling test execution."); }
  if (execute && !$("#trusted-code").checked) return toast("Confirm that you trust this code before running it locally.");
  state.report = null;
  $("#export-report").disabled = true;
  renderDiff("");
  renderRepairedCode(null);
  busy(true, repairRequested ? "Repairing…" : "Reviewing…");
  $("#review-state").textContent = repairRequested ? "Repairing" : "Running";
  $("#review-state").className = "pill green";
  const activity = repairRequested ? reference ? "Applying the reference repair and checking the result." : "Requesting a repair from your local coding model." : "Compiling, checking patterns, and recording the evidence.";
  $("#review-results").innerHTML = `<div class="loading-report"><span class="spinner"></span>${escapeHtml(activity)}<span class="small">Compiler, tests, and detector results are reported separately.</span></div>`;
  try {
    const report = await streamOperation("/api/review/stream", {code:source, caller_code:$("#caller-code").value, retry_on_detector:$("#retry-detector").checked, tests:$("#test-code").value, execute_tests:execute, trusted_execution:$("#trusted-code").checked,
      repair:repairRequested, reference_key:reference?.key, mode:$("#detector-mode").value,
      model:$("#model-name").value.trim(), max_attempts:Number($("#repair-attempts").value)});
    state.report = report;
    renderReport(report);
    rememberReview();
    if (repairRequested) setEditorTab("repair");
    toast(report.error ? "Review finished. The repair service needs attention." : hasRepair(report) ? "Repaired code is ready to inspect. Check its verification results before using it." : "Review complete. Inspect the findings and verification output.");
  } catch (error) {
    $("#review-state").textContent = "Could not finish";
    $("#review-state").className = "pill red";
    $("#review-results").innerHTML = `<div class="result-summary"><h3>Review interrupted.</h3><p>${escapeHtml(error.message)}</p></div>`;
    toast(error.message);
  } finally { busy(false); }
}

function rememberReview() {
  try {
    const records = JSON.parse(localStorage.getItem("aw-review-history") || "[]");
    records.unshift({filename:state.filename,time:Date.now(),report:state.report});
    localStorage.setItem("aw-review-history", JSON.stringify(records.slice(0,5)));
  } catch { toast("The report is available, but browser history storage is full or unavailable."); }
  renderHistory();
}

function renderHistory() {
  let records = [];
  try { records = JSON.parse(localStorage.getItem("aw-review-history") || "[]"); } catch { /* Storage can be disabled. */ }
  if (!Array.isArray(records) || !records.length) return;
  $("#recent-list").innerHTML = records.slice(0,5).map((item,index) => `<button class="recent-item" data-history="${index}">${icon("clock")}<span>${escapeHtml(item.filename)}</span></button>`).join("");
  $$("[data-history]").forEach((button) => button.addEventListener("click", () => {
    if (state.busy) return;
    const record = records[Number(button.dataset.history)];
    if (!record?.report?.history?.length) return toast("This saved review cannot be opened.");
    state.report = record.report;
    state.problemKey = record.report.reference_key || matchingProblem(record.report.original_code)?.key || null;
    const savedProblem = state.examples.find((example) => example.key === state.problemKey);
    $("#example-select").value = state.problemKey || "";
    $("#retry-detector").checked = record.report.retry_on_detector !== false;
    $("#caller-code").value = record.report.caller_code || "";
    $("#test-code").value = savedProblem?.tests || "";
    $("#execute-tests").checked = false;
    $("#trusted-code").checked = false;
    $("#trust-option").classList.add("hidden");
    updateProblemContext();
    setSource(record.report.original_code, record.filename);
    renderReport(record.report);
    const menu = $(".history-menu");
    if (menu) menu.open = false;
    location.hash = "workspace";
    toast("Opened a saved review. Run again to check the current source.");
  }));
}

function setSource(source, filename="module.c") {
  $("#source-code").value = source;
  state.filename = filename;
  $("#source-filename").textContent = filename;
  refreshEditor();
  setEditorTab("source");
}

async function refreshStatus() {
  try {
    const status = await api("/api/status");
    $("#connection-label").textContent = "Local backend connected";
    $("#connection-dot").classList.remove("error");
    $("#graph-version").textContent = `Official runtime · v${status.graph.version}`;
    $("#workflow-backend").textContent = `LangGraph ${status.graph.version}`;
    $("#ollama-note").textContent = status.ollama_available ? `Installed local models: ${status.ollama_models.join(", ")}` : "Ollama is not available. Start it with a coding model before enabling AI repairs.";
    if (status.ollama_models.length && !status.ollama_models.includes($("#model-name").value)) $("#model-name").value = status.ollama_models[0];
  } catch {
    $("#connection-label").textContent = "Backend unavailable";
    $("#connection-dot").classList.add("error");
    $("#graph-version").textContent = "Backend unavailable";
    $("#workflow-backend").textContent = "Backend unavailable";
    toast("Start python scripts/run_studio.py and open its local address.");
  }
}

function renderTrace(trace, status) {
  $("#execution-trace").innerHTML = trace.map((node,index) => `<div class="trace-row"><span class="trace-index">${String(index + 1).padStart(2,"0")}</span>${escapeHtml(node)}</div>`).join("") + `<p class="trace-footer">${escapeHtml(status.replaceAll("_"," ").toLowerCase())}. Compiler, tests, and model evidence remain separate.</p>`;
  $("#trace-state").textContent = "Completed";
  $("#trace-state").className = "pill green";
  $$(".graph-node").forEach((node) => {
    const visits = trace.filter((step) => step.startsWith(node.dataset.node));
    const executed = visits.length > 0;
    const failed = visits.some((step) => step.includes("(error)"));
    node.classList.remove("running");
    node.removeAttribute("aria-current");
    node.classList.toggle("failed", failed);
    node.classList.toggle("completed", executed && !failed);
    node.querySelector(".node-state").textContent = failed ? "Failed" : executed ? `Done${visits.length > 1 ? ` · ${visits.length}` : ""}` : "Skipped";
  });
  $("#workflow-current").textContent = "Execution complete";
}

async function runScenario() {
  if (state.busy) return;
  busy(true, "Workflow running…");
  $("#trace-state").textContent = "Running";
  $("#execution-trace").innerHTML = '<div class="loading-report"><span class="spinner"></span>Executing the graph and C acceptance tests…</div>';
  try {
    const result = await streamOperation("/api/run_scenario/stream", {task_key:$("#scenario-select").value,mode:$("#detector-mode").value});
    renderTrace(result.execution_trace,result.status);
    toast(`Workflow complete: ${result.status.replaceAll("_"," ").toLowerCase()}.`);
  } catch (error) { $("#execution-trace").textContent = error.message; $("#trace-state").textContent = "Failed"; toast(error.message); }
  finally { busy(false); }
}

async function searchKnowledge(event) {
  event?.preventDefault();
  const query = $("#knowledge-query").value.trim();
  if (!query) return;
  const submit = $("#knowledge-form button");
  submit.disabled = true;
  try {
    const data = await api("/api/rag", {query});
    $("#knowledge-results").innerHTML = data.results.map((item) => `<article class="knowledge-card"><div class="result-meta">${statusPill(item.id,"green")}${statusPill(item.cwe || item.category || "Reference")}</div><h2>${escapeHtml(item.title)}</h2><p>${escapeHtml(item.rule)}</p><details><summary>Inspect patterns · similarity ${Number(item.similarity_score).toFixed(3)}</summary><pre>${escapeHtml(item.vulnerable_pattern)}</pre><pre>${escapeHtml(item.secure_pattern)}</pre></details></article>`).join("") || '<p class="muted">No matching references were returned.</p>';
  } catch (error) { toast(error.message); } finally { submit.disabled = false; }
}

async function loadEvaluations() {
  try {
    const data = await api("/api/evaluations");
    state.evaluations = data;
    const profiles = data.reports.thresholds?.profiles;
    if (!profiles) { $("#evaluation-content").innerHTML = '<div class="white-card card-padding">No saved evaluation report is available. Run the evaluation commands in the documentation.</div>'; return; }
    const base = profiles.default, balanced = profiles.balanced;
    const pct = (number) => `${(number * 100).toFixed(2)}%`;
    $("#evaluation-content").innerHTML = `<div class="metric-grid"><div class="metric-card"><div class="metric-label">Test examples</div><div class="metric-value">${Number(base.sample_count).toLocaleString()}</div><div class="metric-foot">Same saved adapter, same test split</div></div><div class="metric-card"><div class="metric-label">Default accuracy</div><div class="metric-value">${pct(base.accuracy)}</div><div class="metric-foot">Threshold ${base.threshold.toFixed(2)} · neural-only evaluation</div></div><div class="metric-card"><div class="metric-label">Balanced-profile defect recall</div><div class="metric-value">${pct(balanced.recall)}</div><div class="metric-foot">More defects detected, more false alarms</div></div></div><div class="white-card"><div class="panel-heading"><h2>Threshold comparison</h2>${statusPill("Saved test results")}</div><div class="table-scroll"><table class="data-table"><thead><tr><th>PROFILE</th><th>ACCURACY</th><th>PRECISION</th><th>RECALL</th><th>F1</th></tr></thead><tbody>${Object.entries(profiles).map(([key,item]) => `<tr><td>${escapeHtml({default:"Existing default",accuracy:"Accuracy objective",balanced:"Balanced objective"}[key] || key)}</td><td>${pct(item.accuracy)}</td><td>${pct(item.precision)}</td><td>${pct(item.recall)}</td><td>${item.f1.toFixed(4)}</td></tr>`).join("")}</tbody></table></div><p class="report-note">Alternative thresholds were selected on validation before test evaluation. The default has not been changed. These scores do not establish performance on every project or language.</p></div><div class="white-card audit-row"><div class="audit-number">${Number(data.reports.audit?.training_cleanup_preview?.output_records || 0).toLocaleString()}</div><div><h2>Training records after proposed cleanup</h2><p>The audit found duplicate labels and overlap between splits. Cleanup is implemented for future training; the current adapter predates it. See the measured-results document for details.</p></div></div>`;
    const pilot = data.reports.pilot;
    if (pilot) {
      const labels = {original:"Original function", reference:"Reference repair", visible_only:"Constant fitted to visible case"};
      const rows = Object.entries(pilot.versions).map(([key, counts]) =>
        `<tr><td>${escapeHtml(labels[key] || key)}</td><td>${Number(counts.visible)}</td><td>${Number(counts.reserved)}</td></tr>`).join("");
      $("#evaluation-content").insertAdjacentHTML("beforeend", `<div class="white-card"><div class="panel-heading"><h2>Repair benchmark controls</h2></div><p class="report-note">Passing tasks out of ${Number(pilot.tasks)} scalar C exercises. These controls validate the tests before model evaluation.</p><table class="data-table"><thead><tr><th>Candidate</th><th>Visible</th><th>Reserved</th></tr></thead><tbody>${rows}</tbody></table></div>`);
    }
    for (const [key, model, prompt] of [
      ["small_coder", "Qwen2.5-Coder 0.5B", "Complete function"],
      ["small_prefill", "Qwen2.5-Coder 0.5B", "Signature supplied"],
      ["large_coder", "Qwen2.5-Coder 1.5B", "Complete function"],
      ["large_prefill", "Qwen2.5-Coder 1.5B", "Signature supplied"]
    ]) {
      const experiment = data.reports[key];
      if (!experiment) continue;
      const names = {single:"One attempt", independent:"Independent retries", feedback:"Test feedback", feedback_detector:"Test feedback and CodeBERT"};
      const rows = Object.entries(experiment.arms).map(([arm, values]) =>
        `<tr><td>${escapeHtml(names[arm] || arm)}</td><td>${Number(values.accepted)}</td><td>${Number(values.solved)}</td><td>${Number(values.calls)}</td></tr>`).join("");
      $("#evaluation-content").insertAdjacentHTML("beforeend", `<div class="white-card"><div class="panel-heading"><h2>${model} repair results</h2></div><p class="report-note">${prompt}. Passing tasks out of ${Number(experiment.tasks)} scalar exercises. Retry policies can use up to two attempts per task.</p><div class="table-scroll"><table class="data-table"><thead><tr><th>Policy</th><th>Visible pass</th><th>Visible and reserved pass</th><th>Attempts</th></tr></thead><tbody>${rows}</tbody></table></div></div>`);
    }
    if (data.reports.transfer_matrix?.length) {
      const rows = data.reports.transfer_matrix.map(run =>
        `<tr><td>${escapeHtml(run.target)}</td><td>${Number(run.seed)}</td><td>${pct(run.metrics.accuracy)}</td><td>${pct(run.metrics.recall)}</td><td>${Number(run.metrics.f1_score).toFixed(3)}</td></tr>`).join("");
      $("#evaluation-content").insertAdjacentHTML("beforeend", `<div class="white-card"><div class="panel-heading"><h2>Cross-project runs</h2></div><p class="report-note">Each cutoff was chosen using only source-project validation functions.</p><div class="table-scroll"><table class="data-table"><thead><tr><th>Test project</th><th>Seed</th><th>Accuracy</th><th>Recall</th><th>F1</th></tr></thead><tbody>${rows}</tbody></table></div></div>`);
    }
    const transfer = data.reports.transfer;
    if (transfer) {
      $("#evaluation-content").insertAdjacentHTML("beforeend", `<div class="white-card"><div class="panel-heading"><h2>FFmpeg training to QEMU test</h2></div><p class="report-note">${Number(transfer.sample_count)} held-out functions · accuracy ${pct(transfer.metrics.accuracy)} · defect recall ${pct(transfer.metrics.recall)} · cutoff ${Number(transfer.threshold).toFixed(3)}</p></div>`);
    }
  } catch (error) { $("#evaluation-content").textContent = error.message; toast(error.message); }
}

function initializeGuide() {
  const modules = [
    ["Interface","ui/index.html · styles.css · app.js","Defines the layout and visual system. The controller sends real API requests and renders findings, diffs, and graph traces."],
    ["Local API","scripts/run_studio.py","Serves the workbench and validates JSON requests. Executing supplied tests requires an explicit trusted-code choice."],
    ["Code review graph","ai/agent/repair.py","Official LangGraph nodes retrieve context, compile, test, analyze and repair. Reference repairs require an exact practice-source match; other repairs use local Ollama."],
    ["Teaching workflow","ai/agent/graph.py · scenarios.py · practice_problems.py","Runs the practice library through official LangGraph. Stored repairs are explicitly identified as teaching fixtures."],
    ["Detection","ai/defect/infer/predict.py · security.py","Keeps neural scores, lexical findings, missing-model errors, and input truncation visible. No finding is not proof of safety."],
    ["Execution & evaluation","ai/agent/tools.py · ai/defect/eval/","Compiles and executes trusted C tests with timeouts. Separate evaluation scripts measure frozen thresholds on dataset splits."]
  ];
  $("#module-guide").innerHTML = modules.map(([title,file,description],index) => `<article class="module-card"><h2>${title}</h2><code>${file}</code><p>${description}</p></article>`).join("");
  for (const track of [$("#graph-track"), $("#mini-graph-track")]) {
    track.innerHTML = workflowStages.map((node) => `<div class="graph-node" data-node="${node}"><span class="node-indicator" aria-hidden="true"></span><span class="node-label">${node[0].toUpperCase()+node.slice(1)}</span><span class="node-state">Waiting</span></div>`).join("");
  }
}

function loadProblem(key) {
  const example = state.examples.find((item) => item.key === key);
  if (!example || state.busy) return;
  state.problemKey = key;
  setSource(example.vulnerable, example.filename);
  $("#caller-code").value = "";
  $("#test-code").value = example.tests;
  $("#execute-tests").checked = false;
  $("#trusted-code").checked = false;
  $("#trust-option").classList.add("hidden");
  updateProblemContext();
  resetResult();
}

function resetResult() {
  resetWorkflow("Ready to run", false);
  state.report = null;
  $("#export-report").disabled = true;
  $("#review-state").textContent = "Not run";
  $("#review-state").className = "pill neutral";
  $("#review-results").innerHTML = emptyReportHtml;
  renderDiff("");
  renderRepairedCode(null);
}

async function initialize() {
  initializeGuide();
  setSource(starter, "auth_query.c");
  renderHistory();
  navigate();
  refreshStatus();
  try {
    state.examples = (await api("/api/examples")).examples;
    $(".example-label").textContent = `Problems (${state.examples.length})`;
    $("#scenario-select").replaceChildren();
    for (const example of state.examples) {
      const option = document.createElement("option");
      option.value = example.key;
      option.textContent = example.title || example.filename;
      $("#example-select").append(option);
      $("#scenario-select").append(option.cloneNode(true));
    }
    if (state.examples.length) {
      $("#example-select").value = state.examples[0].key;
      loadProblem(state.examples[0].key);
    }
  } catch (error) { toast(error.message); }
}

window.addEventListener("hashchange", navigate);
$("#builder-form").addEventListener("submit", runSiteBuild);
$("#source-code").addEventListener("input", () => {
  refreshEditor();
  if (state.report) {
    $("#review-state").textContent = "Source changed";
    $("#review-state").className = "pill amber";
  }
});
$("#source-code").addEventListener("scroll", syncEditorScroll);
$("#test-code").addEventListener("input", updateLineCount);
$("#source-code").addEventListener("keydown", (event) => {
  if (event.key === "Tab") {
    event.preventDefault();
    const editor = event.currentTarget, start = editor.selectionStart;
    editor.setRangeText("    ", start, editor.selectionEnd, "end");
    refreshEditor();
    if (state.report) $("#review-state").textContent = "Source changed";
  }
});
$$("[data-editor-tab]").forEach((button) => button.addEventListener("click", () => setEditorTab(button.dataset.editorTab)));
$("#run-review").addEventListener("click", () => runReview(false));
$("#run-repair").addEventListener("click", () => runReview(true));
$("#run-scenario").addEventListener("click", runScenario);
$("#knowledge-form").addEventListener("submit", searchKnowledge);
$$("[data-query]").forEach((button) => button.addEventListener("click", () => { $("#knowledge-query").value = button.dataset.query; searchKnowledge(); }));
$("#options-toggle").addEventListener("click", () => { const expanded = $("#advanced-options").classList.toggle("hidden"); $("#options-toggle").setAttribute("aria-expanded", String(!expanded)); });
$("#execute-tests").addEventListener("change", () => $("#trust-option").classList.toggle("hidden", !$("#execute-tests").checked));
$("#example-select").addEventListener("change", () => loadProblem($("#example-select").value));
$("#upload-button").addEventListener("click", () => $("#file-input").click());
$("#file-input").addEventListener("change", async (event) => { const file = event.target.files[0]; if (!file) return; if (file.size > 512 * 1024) return toast("Choose a source file smaller than 512 KiB."); state.problemKey = null; updateProblemContext(); setSource(await file.text(),file.name); $("#test-code").value = ""; $("#caller-code").value = ""; $("#execute-tests").checked = false; $("#trusted-code").checked = false; $("#trust-option").classList.add("hidden"); resetResult(); event.target.value = ""; });
$("#new-review").addEventListener("click", () => { state.problemKey = null; updateProblemContext(); setSource("", "untitled.c"); $("#test-code").value = ""; $("#caller-code").value = ""; $("#execute-tests").checked = false; $("#trusted-code").checked = false; $("#trust-option").classList.add("hidden"); resetResult(); $("#source-code").focus(); });
$("#copy-code").addEventListener("click", async () => { const text = state.editorTab === "source" ? $("#source-code").value : state.editorTab === "tests" ? $("#test-code").value : state.editorTab === "repair" ? (hasRepair(state.report) ? state.report.result_code : "") : state.report?.diff || ""; try { await navigator.clipboard.writeText(text); toast("Copied to clipboard."); } catch { toast("Clipboard access is unavailable in this browser."); } });
$("#export-report").addEventListener("click", () => { if (!state.report) return; const url = URL.createObjectURL(new Blob([JSON.stringify(state.report,null,2)], {type:"application/json"})); const link = document.createElement("a"); link.href = url; link.download = `${state.filename.replace(/\.[^.]+$/,"")}-review.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000); });
$("#review-results").addEventListener("click", (event) => { const button = event.target.closest("[data-line]"); if (!button) return; setEditorTab("source"); const editor = $("#source-code"), lines = editor.value.split("\n"), index = Math.max(0,Number(button.dataset.line)-1); const start = lines.slice(0,index).reduce((total,line) => total + line.length + 1,0); editor.focus(); editor.setSelectionRange(start,start+(lines[index]?.length || 0)); editor.scrollTop = Math.max(0,index-3)*parseFloat(getComputedStyle(editor).lineHeight); syncEditorScroll(); });
document.addEventListener("keydown", (event) => { if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && $("#view-workspace").classList.contains("active")) { event.preventDefault(); runReview(); } });
$("#copy-repair").addEventListener("click", async () => {
  if (!hasRepair(state.report)) return;
  try { await navigator.clipboard.writeText(state.report.result_code); toast("Repaired code copied."); }
  catch { toast("Clipboard access is unavailable in this browser."); }
});
$("#download-repair").addEventListener("click", () => {
  if (!hasRepair(state.report)) return;
  const url = URL.createObjectURL(new Blob([state.report.result_code], {type:"text/plain"}));
  const link = document.createElement("a");
  link.href = url; link.download = `${state.filename.replace(/\.[^.]+$/, "")}-repaired.c`; link.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
});
$("#use-repair-code").addEventListener("click", () => {
  if (!hasRepair(state.report)) return;
  setSource(state.report.result_code, state.filename);
  resetResult();
  toast("Repaired code loaded as source. Run a review or its acceptance tests.");
});
initialize();
