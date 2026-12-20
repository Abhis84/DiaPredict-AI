/* DiaPredict AI — Frontend Controller */

const state = {
  metadata: null,
  activeSessionId: localStorage.getItem("glucosense_session_id") || null,
  sessions: [],
  features: {},
  lastPrediction: null,
  diagnoses: [],
  reports: [],
  tasks: [],
  batchData: null,
  benchmarkData: null,
  edaData: null,
  predictTimer: null,
};

const MODEL_COLORS = [
  "#38bdf8",
  "#a78bfa",
  "#10b981",
  "#f59e0b",
  "#f43f5e",
  "#ec4899",
];

// ---------- Helpers ----------
function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatDateTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "var(--danger)" : "var(--accent)";
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), 3600);
}

async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function triggerDownload(url, filename) {
  const a = document.createElement("a");
  a.href = url;
  if (filename) a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function switchTab(target) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${target}`);
  });

  if (target === "benchmark" && !state.benchmarkData) {
    loadBenchmark(false);
  }
  if (target === "eda" && !state.edaData) {
    loadEda();
  }
  if (target === "history") {
    refreshArchiveData();
  }
}

// ---------- Initialization ----------
document.addEventListener("DOMContentLoaded", async () => {
  initTheme();
  initTabs();
  initSessionEvents();
  initBatchEvents();
  initBenchmarkEvents();
  initEdaEvents();
  initArchiveEvents();

  try {
    await ensureActiveSession();
    state.metadata = await apiGet("/api/metadata");
    populateGlobalModels();
    initPredictorUI();
    await Promise.all([runLivePrediction(), loadPredictorHistory()]);
  } catch (err) {
    showToast(`Failed to initialize studio: ${err.message}`, true);
  }
});

function initTheme() {
  const saved = localStorage.getItem("glucosense_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  $("themeIcon").textContent = saved === "dark" ? "☀️" : "🌙";
  $("themeToggleBtn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("glucosense_theme", next);
    $("themeIcon").textContent = next === "dark" ? "☀️" : "🌙";
  });
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

// ---------- Sessions ----------
async function ensureActiveSession() {
  const res = await apiPost("/api/sessions", {
    action: "ensure",
    session_id: state.activeSessionId,
  });
  state.activeSessionId = res.session.id;
  localStorage.setItem("glucosense_session_id", state.activeSessionId);
  state.sessions = res.sessions;
  renderSessionDropdowns();
}

function initSessionEvents() {
  $("globalSessionSelect").addEventListener("change", async () => {
    state.activeSessionId = $("globalSessionSelect").value;
    localStorage.setItem("glucosense_session_id", state.activeSessionId);
    await apiPost("/api/sessions", { action: "ensure", session_id: state.activeSessionId });
    await loadPredictorHistory();
    if ($("tab-history").classList.contains("active")) {
      await refreshArchiveData();
    }
    showToast("Switched active session.");
  });

  $("newSessionBtn").addEventListener("click", createNewSessionFlow);
  $("archiveNewSessionBtn").addEventListener("click", createNewSessionFlow);

  $("renameSessionBtn").addEventListener("click", async () => {
    try {
      const cur = state.sessions.find((s) => s.id === state.activeSessionId);
      const nextTitle = window.prompt("Rename current session:", cur ? cur.title : "");
      if (!nextTitle || !nextTitle.trim()) return;
      const res = await apiPost("/api/sessions/rename", {
        session_id: state.activeSessionId,
        title: nextTitle.trim(),
      });
      state.sessions = res.sessions;
      renderSessionDropdowns();
      if ($("tab-history").classList.contains("active")) {
        await refreshArchiveData();
      }
      showToast("Session renamed.");
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

async function createNewSessionFlow() {
  try {
    const title = window.prompt("Optional name for the new session (leave blank for timestamp):", "");
    if (title === null) return;
    const res = await apiPost("/api/sessions", { action: "create", title });
    state.activeSessionId = res.session.id;
    localStorage.setItem("glucosense_session_id", state.activeSessionId);
    state.sessions = res.sessions;
    renderSessionDropdowns();
    await loadPredictorHistory();
    if ($("tab-history").classList.contains("active")) {
      await refreshArchiveData();
    }
    showToast(`Started session: ${res.session.title}`);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderSessionDropdowns() {
  const sel = $("globalSessionSelect");
  sel.innerHTML = "";
  state.sessions.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = `${s.title} (${s.diagnosis_count ?? 0})`;
    if (s.id === state.activeSessionId) opt.selected = true;
    sel.appendChild(opt);
  });

  const archSel = $("archiveSessionFilter");
  if (archSel) {
    const prev = archSel.value || "all";
    archSel.innerHTML = `<option value="all">All Sessions</option>`;
    state.sessions.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.title;
      archSel.appendChild(opt);
    });
    if ([...archSel.options].some((o) => o.value === prev)) {
      archSel.value = prev;
    }
  }
}

function populateGlobalModels() {
  const { available_models, active_model, dataset_rows } = state.metadata;
  $("datasetPill").textContent = `${dataset_rows} Patient Records`;

  const select = $("globalModelSelect");
  select.innerHTML = "";
  available_models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.name;
    if (m.id === active_model.id) opt.selected = true;
    select.appendChild(opt);
  });

  select.onchange = async () => {
    try {
      const res = await apiPost("/api/activate-model", { model_id: select.value });
      state.metadata = await apiGet("/api/metadata");
      populateGlobalModels();
      await runLivePrediction();
      showToast(`Activated: ${res.active_model.name}`);
    } catch (err) {
      showToast(err.message, true);
    }
  };
}

function getFeatureStatus(col, val) {
  const v = Number(val);
  if (["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"].includes(col) && v === 0) {
    return { label: "0 → Auto-fill", cls: "warn" };
  }
  if (col === "Glucose") {
    if (v < 100) return { label: "Normal", cls: "ok" };
    if (v < 140) return { label: "Borderline", cls: "warn" };
    return { label: "High", cls: "high" };
  }
  if (col === "BMI") {
    if (v < 25) return { label: "Healthy", cls: "ok" };
    if (v < 30) return { label: "Overweight", cls: "warn" };
    return { label: "High", cls: "high" };
  }
  if (col === "BloodPressure") {
    if (v <= 80) return { label: "Normal", cls: "ok" };
    if (v <= 90) return { label: "Elevated", cls: "warn" };
    return { label: "High", cls: "high" };
  }
  if (col === "Insulin") {
    if (v <= 166) return { label: "Normal", cls: "ok" };
    return { label: "Elevated", cls: "warn" };
  }
  if (col === "DiabetesPedigreeFunction") {
    if (v < 0.5) return { label: "Low", cls: "ok" };
    if (v < 0.85) return { label: "Moderate", cls: "warn" };
    return { label: "High", cls: "high" };
  }
  return null;
}

function updateFeatureStatusBadge(col, val) {
  const el = $(`status_${col}`);
  if (!el) return;
  const st = getFeatureStatus(col, val);
  if (!st) {
    el.className = "feat-status hidden";
    el.textContent = "";
    return;
  }
  el.className = `feat-status ${st.cls}`;
  el.textContent = st.label;
}

// ---------- TAB 1: CLINICAL PREDICTOR ----------
function initPredictorUI() {
  const { features, raw_features, presets } = state.metadata;
  const grid = $("featureInputsGrid");
  grid.innerHTML = "";

  raw_features.forEach((col) => {
    const meta = features[col];
    state.features[col] = meta.default;

    const field = document.createElement("div");
    field.className = "feature-field";
    field.title = meta.description;
    field.innerHTML = `
      <div class="feature-top">
        <label for="num_${col}">${escapeHtml(meta.label)}</label>
        <span class="action-row" style="gap:5px;">
          <span id="status_${col}" class="feat-status hidden"></span>
          <span class="feature-unit">${escapeHtml(meta.unit)}</span>
        </span>
      </div>
      <div class="feature-controls">
        <input type="range" id="rng_${col}" min="${meta.min}" max="${meta.max}" step="${meta.step}" value="${meta.default}" />
        <input type="number" id="num_${col}" min="${meta.min}" max="${meta.max}" step="${meta.step}" value="${meta.default}" />
      </div>
      <div class="feature-range-hint">
        <span>Normal: ${escapeHtml(meta.normal_range)}</span>
        <span>${meta.allow_zero ? "" : "0 → auto-filled"}</span>
      </div>
    `;
    grid.appendChild(field);
    updateFeatureStatusBadge(col, meta.default);

    const rng = $(`rng_${col}`);
    const num = $(`num_${col}`);
    rng.addEventListener("input", () => {
      num.value = rng.value;
      state.features[col] = Number(rng.value);
      updateFeatureStatusBadge(col, rng.value);
      $("groundTruthBadge").classList.add("hidden");
      schedulePrediction();
    });
    num.addEventListener("input", () => {
      if (num.value === "") return;
      const val = Number(num.value);
      if (Number.isNaN(val)) return;
      rng.value = Math.min(meta.max, Math.max(meta.min, val));
      state.features[col] = val;
      updateFeatureStatusBadge(col, val);
      $("groundTruthBadge").classList.add("hidden");
      schedulePrediction();
    });
  });

  const presetBox = $("presetButtons");
  presetBox.innerHTML = "";
  presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = p.name;
    btn.addEventListener("click", () => {
      applyPatientValues(p.values);
      $("groundTruthBadge").classList.add("hidden");
      showToast(`Loaded preset: ${p.name}`);
    });
    presetBox.appendChild(btn);
  });

  $("randomAnyBtn").addEventListener("click", () => loadRandomPatient());
  $("randomPosBtn").addEventListener("click", () => loadRandomPatient(1));
  $("randomNegBtn").addEventListener("click", () => loadRandomPatient(0));

  $("resetInputsBtn").addEventListener("click", () => {
    const defaults = {};
    raw_features.forEach((c) => (defaults[c] = features[c].default));
    $("patientLabelInput").value = "";
    $("patientNotesInput").value = "";
    applyPatientValues(defaults);
    $("groundTruthBadge").classList.add("hidden");
  });

  $("imputeZerosToggle").addEventListener("change", () => runLivePrediction());
  $("thresholdSlider").addEventListener("input", () => {
    $("thresholdDisplay").textContent = Number($("thresholdSlider").value).toFixed(2);
    schedulePrediction(60);
  });

  $("saveHistoryBtn").addEventListener("click", saveCurrentDiagnosis);
  $("exportReportBtn").addEventListener("click", generateCurrentClinicalPdf);
  $("predictorHistoryScope").addEventListener("change", loadPredictorHistory);
  $("openHistoryTabBtn").addEventListener("click", () => switchTab("history"));
}

function applyPatientValues(values) {
  Object.entries(values).forEach(([col, val]) => {
    state.features[col] = Number(val);
    if ($(`num_${col}`)) $(`num_${col}`).value = val;
    if ($(`rng_${col}`)) $(`rng_${col}`).value = val;
    updateFeatureStatusBadge(col, val);
  });
  runLivePrediction();
}

async function loadRandomPatient(outcome = null) {
  try {
    const q = outcome === null ? "" : `?outcome=${outcome}`;
    const data = await apiGet(`/api/random-patient${q}`);
    applyPatientValues(data.values);
    const badge = $("groundTruthBadge");
    badge.className = `badge ${data.actual_outcome === 1 ? "tier-high" : "tier-low"}`;
    badge.textContent = `Actual Dataset Outcome: ${data.actual_outcome === 1 ? "Diabetic (1)" : "Non-Diabetic (0)"}`;
    badge.classList.remove("hidden");
  } catch (err) {
    showToast(err.message, true);
  }
}

function schedulePrediction(delay = 120) {
  updateEngineeredPreview();
  clearTimeout(state.predictTimer);
  state.predictTimer = setTimeout(() => runLivePrediction(), delay);
}

function updateEngineeredPreview() {
  const g = Number(state.features.Glucose || 0);
  const bmi = Number(state.features.BMI || 0);
  const age = Number(state.features.Age || 0);
  $("engGlucoseBMI").textContent = (g * bmi).toLocaleString(undefined, { maximumFractionDigits: 1 });
  $("engGlucoseAge").textContent = (g * age).toLocaleString(undefined, { maximumFractionDigits: 1 });
}

async function runLivePrediction() {
  try {
    const threshold = Number($("thresholdSlider").value);
    const imputeZeros = $("imputeZerosToggle").checked;
    const res = await apiPost("/api/predict", {
      features: state.features,
      threshold,
      impute_zeros: imputeZeros,
      model_id: $("globalModelSelect").value,
    });
    state.lastPrediction = res;
    renderPredictionResult(res);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderPredictionResult(res) {
  const { probability, probability_pct, prediction_label, risk_tier, threshold, model_used, imputations, processed_features, contributions, counterfactuals } = res;

  if (processed_features.GlucoseBMI !== undefined) {
    $("engGlucoseBMI").textContent = processed_features.GlucoseBMI.toLocaleString(undefined, { maximumFractionDigits: 1 });
    $("engGlucoseAge").textContent = processed_features.GlucoseAge.toLocaleString(undefined, { maximumFractionDigits: 1 });
  } else {
    updateEngineeredPreview();
  }

  const notice = $("imputationNotice");
  if (imputations && imputations.length > 0) {
    const items = imputations.map((i) => `<strong>${i.feature}</strong>: 0 → ${i.imputed}`).join(" · ");
    notice.innerHTML = `ℹ️ Auto-imputed missing/zero labs using training means: ${items}`;
    notice.classList.remove("hidden");
  } else {
    notice.classList.add("hidden");
  }

  $("activeModelSubtitle").textContent = `AI Model: ${model_used.name}`;
  $("riskPctValue").textContent = `${probability_pct.toFixed(1)}%`;

  const arcLen = 276.46;
  const clamped = Math.max(0, Math.min(1, probability));
  const gaugeArc = $("gaugeArc");
  gaugeArc.style.strokeDashoffset = (arcLen * (1 - clamped)).toFixed(2);
  gaugeArc.style.stroke =
    probability < 0.3 ? "var(--success)" : probability < 0.6 ? "var(--warning)" : "var(--danger)";

  const angle = Math.PI * (1 - threshold);
  const cx = 110;
  const cy = 112;
  const rInner = 78;
  const rOuter = 98;
  const tick = $("gaugeThresholdLine");
  tick.setAttribute("x1", (cx + rInner * Math.cos(angle)).toFixed(1));
  tick.setAttribute("y1", (cy - rInner * Math.sin(angle)).toFixed(1));
  tick.setAttribute("x2", (cx + rOuter * Math.cos(angle)).toFixed(1));
  tick.setAttribute("y2", (cy - rOuter * Math.sin(angle)).toFixed(1));

  const tierEl = $("riskTierBadge");
  tierEl.textContent = risk_tier;
  tierEl.className = `tier-badge ${
    risk_tier === "Low Risk" ? "tier-low" : risk_tier === "Moderate Risk" ? "tier-moderate" : "tier-high"
  }`;

  $("predictionLabel").textContent = prediction_label;
  $("predictionSummary").textContent =
    `With a risk cutoff of ${threshold.toFixed(2)}, the estimated diabetes risk is ${probability_pct.toFixed(1)}% ` +
    `(${res.prediction === 1 ? "above cutoff — Positive" : "below cutoff — Negative"}).`;

  const callout = $("riskCallout");
  if (callout) {
    callout.classList.remove("hidden");
    if (risk_tier === "Low Risk") {
      callout.innerHTML = "✅ <strong>Low Risk:</strong> Measurements are mostly within healthy ranges. Keep up balanced nutrition and regular activity.";
    } else if (risk_tier === "Moderate Risk") {
      callout.innerHTML = "⚠️ <strong>Moderate Risk:</strong> Some factors are borderline. Try clicking a <em>What Could Lower the Risk?</em> card below to see potential improvements.";
    } else {
      callout.innerHTML = "🚨 <strong>High Risk:</strong> Key indicators (often Glucose, BMI, or Age) strongly increase predicted risk. Consider downloading the PDF report for review.";
    }
  }

  const contribWrap = $("contributionsChart");
  contribWrap.innerHTML = "";
  const maxAbs = Math.max(0.01, ...contributions.map((c) => Math.abs(c.impact)));
  $("xaiSubtitle").textContent =
    contributions[0]?.unit_type === "log-odds"
      ? "Red bars push risk higher; green bars lower risk."
      : "How much each health factor shifts the risk percentage up or down.";

  contributions.forEach((c) => {
    const pctWidth = Math.min(100, (Math.abs(c.impact) / maxAbs) * 100);
    const sign = c.impact >= 0 ? "+" : "";
    const row = document.createElement("div");
    row.className = "contrib-row";
    row.innerHTML = `
      <div class="contrib-label">
        <strong>${escapeHtml(c.feature)}</strong>
        <small>val: ${c.value} (z=${c.z_score >= 0 ? "+" : ""}${c.z_score})</small>
      </div>
      <div class="contrib-bar-track">
        <div class="contrib-bar-fill ${c.impact >= 0 ? "contrib-pos" : "contrib-neg"}" style="width:${pctWidth.toFixed(1)}%"></div>
      </div>
      <div class="contrib-val" style="color:${c.impact >= 0 ? "var(--danger)" : "var(--success)"}">
        ${sign}${c.impact.toFixed(2)}
      </div>
    `;
    contribWrap.appendChild(row);
  });

  const cfWrap = $("counterfactualList");
  cfWrap.innerHTML = "";
  if (!counterfactuals || counterfactuals.length === 0) {
    cfWrap.innerHTML = `<p class="muted">Patient values are already near target clinical baselines.</p>`;
  } else {
    counterfactuals.forEach((cf) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cf-card";
      const good = cf.delta_pct <= 0;
      btn.innerHTML = `
        <div class="cf-title">${escapeHtml(cf.title)}</div>
        <div class="cf-meta">
          <span>${cf.from_value} → <strong>${cf.to_value}</strong></span>
          <span class="${good ? "cf-delta-good" : "cf-delta-bad"}">
            ${cf.delta_pct > 0 ? "+" : ""}${cf.delta_pct}% (${cf.new_probability_pct}%)
          </span>
        </div>
      `;
      btn.addEventListener("click", () => {
        applyPatientValues({ ...state.features, [cf.feature]: cf.to_value });
        showToast(`Applied What-If: ${cf.title}`);
      });
      cfWrap.appendChild(btn);
    });
  }
}

async function saveCurrentDiagnosis() {
  const btn = $("saveHistoryBtn");
  btn.disabled = true;
  try {
    await apiPost("/api/diagnoses", {
      session_id: state.activeSessionId,
      features: state.features,
      threshold: Number($("thresholdSlider").value),
      impute_zeros: $("imputeZerosToggle").checked,
      model_id: $("globalModelSelect").value,
      patient_label: $("patientLabelInput").value,
      notes: $("patientNotesInput").value,
    });
    await Promise.all([loadPredictorHistory(), refreshSessionsOnly()]);
    showToast("Diagnosis saved permanently to history.");
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
  }
}

async function generateCurrentClinicalPdf() {
  const btn = $("exportReportBtn");
  btn.disabled = true;
  btn.textContent = "Generating PDF...";
  try {
    const res = await apiPost("/api/reports/clinical-pdf", {
      session_id: state.activeSessionId,
      features: state.features,
      threshold: Number($("thresholdSlider").value),
      impute_zeros: $("imputeZerosToggle").checked,
      model_id: $("globalModelSelect").value,
      patient_label: $("patientLabelInput").value,
      notes: $("patientNotesInput").value,
    });
    await Promise.all([loadPredictorHistory(), refreshSessionsOnly()]);
    triggerDownload(res.download_url, res.report.file_name);
    showToast(`PDF Report generated & saved: ${res.report.file_name}`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "📄 Download PDF Report";
  }
}

async function refreshSessionsOnly() {
  const res = await apiGet("/api/sessions");
  state.sessions = res.sessions;
  renderSessionDropdowns();
}

async function loadPredictorHistory() {
  const scope = $("predictorHistoryScope")?.value || "all";
  const sid = scope === "current" ? state.activeSessionId : "all";
  const res = await apiGet(`/api/diagnoses?session_id=${encodeURIComponent(sid)}`);
  state.diagnoses = res.diagnoses;
  renderHistoryTable();
}

function renderHistoryTable() {
  const wrap = $("historyTableWrap");
  if (!state.diagnoses.length) {
    wrap.innerHTML = `<p class="muted empty-state">No saved checks yet. Click "💾 Save Check" or "📄 Download PDF Report".</p>`;
    return;
  }
  const rows = state.diagnoses
    .slice(0, 50)
    .map(
      (h) => `
    <tr>
      <td>${escapeHtml(formatDateTime(h.created_at))}</td>
      <td><strong>${escapeHtml(h.patient_label || "Anonymous")}</strong></td>
      <td>${escapeHtml(h.session_title || h.session_id)}</td>
      <td>${h.features.Glucose} / ${h.features.BMI} / ${h.features.Age}</td>
      <td><strong>${Number(h.probability_pct).toFixed(1)}%</strong></td>
      <td><span class="badge ${h.risk_tier === "Low Risk" ? "tier-low" : h.risk_tier === "Moderate Risk" ? "tier-moderate" : "tier-high"}">${escapeHtml(h.risk_tier)}</span></td>
      <td>${escapeHtml(h.model_name)}</td>
      <td class="action-row">
        <button class="btn btn-secondary btn-sm" data-restore-diag="${escapeHtml(h.id)}" type="button">Restore</button>
        <button class="btn btn-primary btn-sm" data-pdf-diag="${escapeHtml(h.id)}" type="button">PDF</button>
        <button class="btn btn-danger-ghost btn-sm" data-del-diag="${escapeHtml(h.id)}" type="button">✕</button>
      </td>
    </tr>`
    )
    .join("");

  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Saved At</th><th>Patient / Case</th><th>Session</th><th>Gluc / BMI / Age</th>
          <th>Risk %</th><th>Tier</th><th>Model</th><th>Actions</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  attachDiagnosisActionListeners(wrap, state.diagnoses);
}

function attachDiagnosisActionListeners(container, diagList) {
  container.querySelectorAll("[data-restore-diag]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const diag = diagList.find((d) => d.id === btn.dataset.restoreDiag);
        if (!diag) return;
        $("patientLabelInput").value = diag.patient_label || "";
        $("patientNotesInput").value = diag.notes || "";
        $("thresholdSlider").value = diag.threshold;
        $("thresholdDisplay").textContent = Number(diag.threshold).toFixed(2);
        $("imputeZerosToggle").checked = Boolean(diag.impute_zeros);
        const modelSel = $("globalModelSelect");
        if (diag.model_id && [...modelSel.options].some((o) => o.value === diag.model_id) && modelSel.value !== diag.model_id) {
          modelSel.value = diag.model_id;
          await apiPost("/api/activate-model", { model_id: diag.model_id });
          state.metadata = await apiGet("/api/metadata");
          populateGlobalModels();
        }
        applyPatientValues(diag.features);
        switchTab("predictor");
        showToast(`Restored diagnosis from ${formatDateTime(diag.created_at)}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  container.querySelectorAll("[data-pdf-diag]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const diag = diagList.find((d) => d.id === btn.dataset.pdfDiag);
      if (!diag) return;
      if (diag.latest_report_id) {
        triggerDownload(`/api/reports/download?report_id=${encodeURIComponent(diag.latest_report_id)}`);
        showToast("Downloading saved PDF report...");
        return;
      }
      btn.disabled = true;
      try {
        const res = await apiPost("/api/reports/clinical-pdf", {
          session_id: diag.session_id || state.activeSessionId,
          diagnosis_id: diag.id,
        });
        triggerDownload(res.download_url, res.report.file_name);
        await Promise.all([loadPredictorHistory(), refreshSessionsOnly()]);
        if ($("tab-history").classList.contains("active")) await refreshArchiveData();
        showToast(`Generated PDF: ${res.report.file_name}`);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false;
      }
    });
  });

  container.querySelectorAll("[data-del-diag]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiPost("/api/diagnoses/delete", { diagnosis_id: btn.dataset.delDiag });
        await Promise.all([loadPredictorHistory(), refreshSessionsOnly()]);
        if ($("tab-history").classList.contains("active")) await refreshArchiveData();
        showToast("Diagnosis removed from history.");
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });
}

// ---------- TAB 2: BATCH SCREENING ----------
function initBatchEvents() {
  const dropzone = $("csvDropzone");
  const fileInput = $("csvFileInput");

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleBatchFile(file);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleBatchFile(file);
  });

  $("batchThresholdInput").addEventListener("input", () => {
    $("batchThresholdVal").textContent = Number($("batchThresholdInput").value).toFixed(2);
  });

  $("scoreFullDatasetBtn").addEventListener("click", async () => {
    try {
      const th = Number($("batchThresholdInput").value);
      const imp = $("batchImputeToggle").checked;
      const mid = encodeURIComponent($("globalModelSelect").value);
      const sid = encodeURIComponent(state.activeSessionId || "");
      const data = await apiGet(`/api/batch-dataset?threshold=${th}&impute_zeros=${imp}&model_id=${mid}&session_id=${sid}`);
      state.batchData = data;
      renderBatchResults(data);
      await refreshSessionsOnly();
      showToast(`Scored ${data.total_rows} dataset records & logged task.`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("batchTierFilter").addEventListener("change", renderBatchTable);
  $("batchSearchInput").addEventListener("input", renderBatchTable);
  $("downloadBatchCsvBtn").addEventListener("click", exportBatchCsv);
  $("downloadBatchPdfBtn").addEventListener("click", generateBatchPdfReport);
}

async function handleBatchFile(file) {
  try {
    const csvText = await file.text();
    const data = await apiPost("/api/batch-predict", {
      csv_text: csvText,
      file_name: file.name,
      session_id: state.activeSessionId,
      threshold: Number($("batchThresholdInput").value),
      impute_zeros: $("batchImputeToggle").checked,
      model_id: $("globalModelSelect").value,
    });
    state.batchData = data;
    renderBatchResults(data);
    await refreshSessionsOnly();
    showToast(`Scored ${data.total_rows} rows from ${file.name}`);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function generateBatchPdfReport() {
  if (!state.batchData) return;
  const btn = $("downloadBatchPdfBtn");
  btn.disabled = true;
  btn.textContent = "Generating PDF...";
  try {
    const res = await apiPost("/api/reports/batch-pdf", {
      session_id: state.activeSessionId,
      batch_result: state.batchData,
      title: `Batch Screening (${state.batchData.total_rows} records)`,
    });
    triggerDownload(res.download_url, res.report.file_name);
    await refreshSessionsOnly();
    showToast(`Batch PDF saved: ${res.report.file_name}`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "📄 Generate Batch PDF";
  }
}

function renderBatchResults(data) {
  $("batchResultsArea").classList.remove("hidden");
  $("downloadBatchCsvBtn").disabled = false;
  $("downloadBatchPdfBtn").disabled = false;

  const total = Math.max(1, data.total_rows || 0);
  const lowCnt = data.rows.filter((r) => r.risk_tier === "Low Risk").length;
  const modCnt = data.rows.filter((r) => r.risk_tier === "Moderate Risk").length;
  const highCnt = data.rows.filter((r) => r.risk_tier === "High Risk").length;
  const lowPct = ((lowCnt / total) * 100).toFixed(1);
  const modPct = ((modCnt / total) * 100).toFixed(1);
  const highPct = ((highCnt / total) * 100).toFixed(1);

  $("batchTierBarCard").innerHTML = `
    <div class="card-header" style="margin-bottom:4px;">
      <div>
        <h2>Risk Group Breakdown</h2>
        <p class="muted">Visual split across Low, Moderate, and High risk patients.</p>
      </div>
      <div class="chart-legend" style="margin-top:0;">
        <span class="legend-item"><i class="dot" style="background:var(--success)"></i> Low: ${lowCnt} (${lowPct}%)</span>
        <span class="legend-item"><i class="dot" style="background:var(--warning)"></i> Moderate: ${modCnt} (${modPct}%)</span>
        <span class="legend-item"><i class="dot" style="background:var(--danger)"></i> High: ${highCnt} (${highPct}%)</span>
      </div>
    </div>
    <div class="stacked-bar" aria-label="Risk tier breakdown bar">
      <div class="stacked-seg-low" style="width:${lowPct}%"></div>
      <div class="stacked-seg-mod" style="width:${modPct}%"></div>
      <div class="stacked-seg-high" style="width:${highPct}%"></div>
    </div>
  `;

  $("batchKpiGrid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Total Screened</div><div class="kpi-value">${data.total_rows}</div></div>
    <div class="kpi-card"><div class="kpi-label">Predicted Positive</div><div class="kpi-value" style="color:var(--danger)">${data.positive_count} (${data.positive_rate_pct}%)</div></div>
    <div class="kpi-card"><div class="kpi-label">Predicted Negative</div><div class="kpi-value" style="color:var(--success)">${data.negative_count}</div></div>
    <div class="kpi-card"><div class="kpi-label">Mean Risk Score</div><div class="kpi-value">${data.avg_probability_pct}%</div></div>
  `;

  const evalCard = $("batchEvalCard");
  if (data.evaluation) {
    const ev = data.evaluation;
    const [[tn, fp], [fn, tp]] = ev.confusion_matrix;
    evalCard.classList.remove("hidden");
    $("batchEvalContent").innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Accuracy</div><div class="kpi-value">${ev.accuracy_pct}%</div></div>
        <div class="kpi-card"><div class="kpi-label">Precision</div><div class="kpi-value">${ev.precision_pct}%</div></div>
        <div class="kpi-card"><div class="kpi-label">Recall (Sensitivity)</div><div class="kpi-value">${ev.recall_pct}%</div></div>
        <div class="kpi-card"><div class="kpi-label">F1 Score / AUC</div><div class="kpi-value">${ev.f1_pct}% / ${ev.auc ?? "—"}</div></div>
      </div>
      <div class="cm-grid" style="margin-top:12px;">
        <div></div><div class="muted">Pred: 0</div><div class="muted">Pred: 1</div>
        <div class="muted">Actual: 0</div><div class="cm-cell cm-tn"><strong>${tn}</strong><small>True Neg</small></div><div class="cm-cell cm-fp"><strong>${fp}</strong><small>False Pos</small></div>
        <div class="muted">Actual: 1</div><div class="cm-cell cm-fn"><strong>${fn}</strong><small>False Neg</small></div><div class="cm-cell cm-tp"><strong>${tp}</strong><small>True Pos</small></div>
      </div>
    `;
  } else {
    evalCard.classList.add("hidden");
  }

  renderBatchTable();
}

function renderBatchTable() {
  if (!state.batchData) return;
  const tierFilter = $("batchTierFilter").value;
  const q = $("batchSearchInput").value.trim().toLowerCase();

  let rows = state.batchData.rows;
  if (tierFilter !== "all") {
    rows = rows.filter((r) => r.risk_tier === tierFilter);
  }
  if (q) {
    rows = rows.filter((r) => JSON.stringify(r).toLowerCase().includes(q));
  }

  $("batchTableCount").textContent = `Showing ${Math.min(rows.length, 250)} of ${rows.length} filtered rows`;
  const hasActual = rows[0]?.actual_outcome !== undefined;

  const htmlRows = rows
    .slice(0, 250)
    .map(
      (r) => `
    <tr>
      <td>${r.row}</td>
      <td>${r.Pregnancies}</td>
      <td>${r.Glucose}</td>
      <td>${r.BloodPressure}</td>
      <td>${r.BMI}</td>
      <td>${r.Age}</td>
      <td><strong>${r.probability_pct.toFixed(1)}%</strong></td>
      <td><span class="badge ${r.risk_tier === "Low Risk" ? "tier-low" : r.risk_tier === "Moderate Risk" ? "tier-moderate" : "tier-high"}">${r.risk_tier}</span></td>
      <td>${r.prediction_label}</td>
      ${hasActual ? `<td>${r.actual_outcome === 1 ? "1 (Pos)" : "0 (Neg)"}</td>` : ""}
      <td><button class="btn btn-secondary btn-sm" data-inspect-row="${r.row}" type="button">Inspect</button></td>
    </tr>`
    )
    .join("");

  $("batchTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>#</th><th>Preg</th><th>Glucose</th><th>BP</th><th>BMI</th><th>Age</th>
          <th>Risk %</th><th>Tier</th><th>Prediction</th>${hasActual ? "<th>Actual</th>" : ""}<th>Action</th>
        </tr>
      </thead>
      <tbody>${htmlRows}</tbody>
    </table>
  `;

  $("batchTableWrap").querySelectorAll("[data-inspect-row]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rowNum = Number(btn.dataset.inspectRow);
      const rec = state.batchData.rows.find((x) => x.row === rowNum);
      if (!rec) return;
      const vals = {};
      state.metadata.raw_features.forEach((c) => {
        vals[c] = rec[c];
      });
      $("patientLabelInput").value = `Batch Row #${rec.row}`;
      applyPatientValues(vals);
      switchTab("predictor");
      showToast(`Loaded Row #${rec.row} into Diabetes Check`);
    });
  });
}

function exportBatchCsv() {
  if (!state.batchData) return;
  const rows = state.batchData.rows;
  if (!rows.length) return;
  const headers = Object.keys(rows[0]);
  const lines = [
    headers.join(","),
    ...rows.map((r) => headers.map((h) => r[h]).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `scored_diabetes_batch_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------- TAB 3: MODEL BENCHMARK ----------
function initBenchmarkEvents() {
  $("runBenchmarkBtn").addEventListener("click", () => loadBenchmark(true));
  $("benchModelDetailSelect").addEventListener("change", renderBenchmarkSelectedModel);
  $("benchThresholdSlider").addEventListener("input", () => {
    $("benchThresholdVal").textContent = Number($("benchThresholdSlider").value).toFixed(2);
    renderBenchmarkSelectedModel();
  });
}

async function loadBenchmark(logTask = true) {
  $("benchmarkLoading").classList.remove("hidden");
  $("benchmarkResults").classList.add("hidden");
  try {
    const testSize = $("benchTestSize").value;
    const nSplits = $("benchFolds").value;
    const impute = $("benchImpute").value;
    const eng = $("benchEngineered").checked;
    const sid = encodeURIComponent(state.activeSessionId || "");
    const data = await apiGet(
      `/api/benchmark?test_size=${testSize}&n_splits=${nSplits}&impute_strategy=${impute}&use_engineered=${eng}&session_id=${sid}&log=${logTask ? "true" : "false"}`
    );
    state.benchmarkData = data;
    renderBenchmark(data);
    if (logTask) {
      await refreshSessionsOnly();
      showToast("Benchmark completed & saved to task history.");
    }
  } catch (err) {
    showToast(err.message, true);
  } finally {
    $("benchmarkLoading").classList.add("hidden");
  }
}

function renderBenchmark(data) {
  $("benchmarkResults").classList.remove("hidden");
  const top = data.leaderboard[0];
  if (top && $("benchWinnerBanner")) {
    $("benchWinnerBanner").innerHTML = `
      <div>
        <span class="badge tier-low" style="margin-bottom:4px;">🏆 Top Performing Model</span>
        <h3 style="margin:4px 0 2px;">${escapeHtml(top.model)}</h3>
        <p class="muted">Highest overall separation score (ROC-AUC <strong>${top.auc.toFixed(4)}</strong>) with <strong>${top.test_accuracy_pct}%</strong> test accuracy and <strong>${top.cv_mean_pct}%</strong> cross-validation accuracy.</p>
      </div>
      <div class="action-row">
        <span class="badge badge-info">AUC ${top.auc.toFixed(4)}</span>
        <span class="badge tier-low">${top.test_accuracy_pct}% Test Acc</span>
      </div>
    `;
  }
  $("benchSplitSummary").textContent =
    `Train: ${data.config.train_rows} • Held-out Test: ${data.config.test_rows} • ${data.config.n_splits}-Fold Stratified CV`;

  $("leaderboardTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Rank</th><th>Model</th><th>ROC-AUC</th><th>Test Acc</th>
          <th>CV Mean ± Std</th><th>Train Acc</th><th>Precision</th><th>Recall</th><th>F1</th>
        </tr>
      </thead>
      <tbody>
        ${data.leaderboard
          .map(
            (m, i) => `
          <tr>
            <td><strong>#${i + 1}</strong></td>
            <td><strong>${escapeHtml(m.model)}</strong></td>
            <td><span class="badge badge-info">${m.auc.toFixed(4)}</span></td>
            <td>${m.test_accuracy_pct}%</td>
            <td>${m.cv_mean_pct}% ± ${m.cv_std_pct}%</td>
            <td>${m.train_accuracy_pct}%</td>
            <td>${m.precision_pct}%</td>
            <td>${m.recall_pct}%</td>
            <td>${m.f1_pct}%</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  renderRocSvg(data.roc_curves);

  const sel = $("benchModelDetailSelect");
  sel.innerHTML = "";
  data.leaderboard.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.model;
    opt.textContent = m.model;
    sel.appendChild(opt);
  });
  renderBenchmarkSelectedModel();
}

function renderRocSvg(curves) {
  const w = 520;
  const h = 312;
  const pad = { l: 44, r: 16, t: 16, b: 44 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const toX = (fpr) => (pad.l + fpr * pw).toFixed(1);
  const toY = (tpr) => (pad.t + (1 - tpr) * ph).toFixed(1);

  const gridLines = [0, 0.25, 0.5, 0.75, 1]
    .map(
      (v) => `
      <line x1="${toX(v)}" y1="${pad.t}" x2="${toX(v)}" y2="${pad.t + ph}" stroke="var(--border)" stroke-dasharray="3,3" />
      <line x1="${pad.l}" y1="${toY(v)}" x2="${pad.l + pw}" y2="${toY(v)}" stroke="var(--border)" stroke-dasharray="3,3" />
      <text x="${toX(v)}" y="${h - 20}" fill="var(--text-muted)" font-size="10" text-anchor="middle">${v.toFixed(2)}</text>
      <text x="${pad.l - 8}" y="${Number(toY(v)) + 3}" fill="var(--text-muted)" font-size="10" text-anchor="end">${v.toFixed(2)}</text>
    `
    )
    .join("");

  const paths = curves
    .map((c, idx) => {
      const color = MODEL_COLORS[idx % MODEL_COLORS.length];
      const d = c.points
        .map((pt, i) => `${i === 0 ? "M" : "L"}${toX(pt.fpr)},${toY(pt.tpr)}`)
        .join(" ");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.2" />`;
    })
    .join("");

  $("rocChartWrap").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      ${gridLines}
      <line x1="${toX(0)}" y1="${toY(0)}" x2="${toX(1)}" y2="${toY(1)}" stroke="var(--text-muted)" stroke-dasharray="5,5" opacity="0.6" />
      ${paths}
      <text x="${pad.l + pw / 2}" y="${h - 4}" fill="var(--text-muted)" font-size="10" text-anchor="middle">False Positive Rate</text>
    </svg>
  `;

  $("rocLegend").innerHTML = curves
    .map(
      (c, idx) => `
      <span class="legend-item">
        <i class="dot" style="background:${MODEL_COLORS[idx % MODEL_COLORS.length]}"></i>
        ${escapeHtml(c.model)} (${c.auc.toFixed(3)})
      </span>`
    )
    .join("");
}

function renderBenchmarkSelectedModel() {
  if (!state.benchmarkData) return;
  const modelName = $("benchModelDetailSelect").value;
  const detail = state.benchmarkData.model_details[modelName];
  if (!detail) return;

  const th = Number($("benchThresholdSlider").value);
  const yTrue = state.benchmarkData.y_full || detail.y_test;
  const yProb = detail.y_prob_full || detail.y_prob;
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const actual = yTrue[i];
    const pred = yProb[i] >= th ? 1 : 0;
    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 0) tn++;
    else if (actual === 0 && pred === 1) fp++;
    else fn++;
  }
  const acc = ((tp + tn) / Math.max(1, yTrue.length)) * 100;
  const prec = (tp / Math.max(1, tp + fp)) * 100;
  const rec = (tp / Math.max(1, tp + fn)) * 100;
  const f1 = (2 * prec * rec) / Math.max(1e-9, prec + rec);

  $("benchConfusionWrap").innerHTML = `
    <div class="cm-grid">
      <div></div><div class="muted">Pred: 0</div><div class="muted">Pred: 1</div>
      <div class="muted">Actual: 0</div>
      <div class="cm-cell cm-tn"><strong>${tn}</strong><small>True Neg</small></div>
      <div class="cm-cell cm-fp"><strong>${fp}</strong><small>False Pos</small></div>
      <div class="muted">Actual: 1</div>
      <div class="cm-cell cm-fn"><strong>${fn}</strong><small>False Neg</small></div>
      <div class="cm-cell cm-tp"><strong>${tp}</strong><small>True Pos</small></div>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Accuracy</div><div class="kpi-value">${acc.toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Precision</div><div class="kpi-value">${prec.toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Recall</div><div class="kpi-value">${rec.toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-label">F1 Score</div><div class="kpi-value">${f1.toFixed(1)}%</div></div>
    </div>
  `;

  $("cvFoldChartWrap").innerHTML = detail.cv_fold_scores_pct
    .map(
      (s, i) => `
      <div class="bar-row">
        <span>Fold ${i + 1}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${s}%"></div></div>
        <strong>${s.toFixed(1)}%</strong>
      </div>`
    )
    .join("");

  const impWrap = $("globalImportanceWrap");
  if (!detail.feature_importances || detail.feature_importances.length === 0) {
    impWrap.innerHTML = `<p class="muted">Native feature weights are not directly exposed for ${escapeHtml(modelName)} (non-linear kernel/instance model).</p>`;
  } else {
    const maxImp = Math.max(0.01, ...detail.feature_importances.map((f) => f.importance));
    impWrap.innerHTML = detail.feature_importances
      .map(
        (f) => `
        <div class="bar-row">
          <span>${escapeHtml(f.feature)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${((f.importance / maxImp) * 100).toFixed(1)}%"></div></div>
          <strong>${(f.importance * 100).toFixed(1)}%</strong>
        </div>`
      )
      .join("");
  }
}

// ---------- TAB 4: DATASET EXPLORER (EDA) ----------
function initEdaEvents() {
  $("edaHistFeature").addEventListener("change", renderEdaHistogram);
  $("edaScatterX").addEventListener("change", renderEdaScatter);
  $("edaScatterY").addEventListener("change", renderEdaScatter);
  $("edaOutcomeFilter").addEventListener("change", renderEdaRawTable);
  $("edaSearchInput").addEventListener("input", renderEdaRawTable);
}

async function loadEda() {
  try {
    const data = await apiGet("/api/eda");
    state.edaData = data;
    renderEda(data);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderEda(data) {
  const posCount = data.records.filter((r) => r.Outcome === 1).length;
  const negCount = data.records.length - posCount;
  $("edaKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Dataset Shape</div><div class="kpi-value">${data.shape[0]} × ${data.shape[1]}</div></div>
    <div class="kpi-card"><div class="kpi-label">Positive Cases (Outcome=1)</div><div class="kpi-value" style="color:var(--danger)">${posCount} (${((posCount / data.shape[0]) * 100).toFixed(1)}%)</div></div>
    <div class="kpi-card"><div class="kpi-label">Negative Cases (Outcome=0)</div><div class="kpi-value" style="color:var(--success)">${negCount}</div></div>
    <div class="kpi-card"><div class="kpi-label">Nulls / Duplicates</div><div class="kpi-value">${data.nulls} / ${data.duplicates}</div></div>
  `;

  const feats = state.metadata.raw_features;
  ["edaHistFeature", "edaScatterX", "edaScatterY"].forEach((id) => {
    const sel = $(id);
    sel.innerHTML = feats.map((f) => `<option value="${f}">${f}</option>`).join("");
    if (id === "edaHistFeature") sel.value = "Glucose";
    if (id === "edaScatterX") sel.value = "Glucose";
    if (id === "edaScatterY") sel.value = "BMI";
  });

  renderEdaDrivers(data.outcome_correlations || []);
  renderEdaHistogram();
  renderEdaScatter();
  renderEdaHeatmap(data);
  renderEdaAudit(data.zero_audit);
  renderEdaRawTable();
}

function renderEdaDrivers(corrs) {
  const wrap = $("edaDriversWrap");
  if (!wrap || !corrs.length) return;
  const sorted = [...corrs].sort((a, b) => Math.abs(b.corr) - Math.abs(a.corr));
  const maxC = Math.max(0.1, ...sorted.map((c) => Math.abs(c.corr)));
  wrap.innerHTML = sorted
    .map((c) => {
      const pct = (Math.abs(c.corr) / maxC) * 100;
      return `
        <div class="bar-row">
          <span><strong>${escapeHtml(c.feature)}</strong></span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <strong>${c.corr >= 0 ? "+" : ""}${c.corr.toFixed(2)}</strong>
        </div>`;
    })
    .join("");
}

function renderEdaHistogram() {
  if (!state.edaData) return;
  const feat = $("edaHistFeature").value;
  const dist = state.edaData.distributions[feat];
  const w = 520, h = 250, pad = { l: 38, r: 12, t: 16, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const maxCount = Math.max(1, ...dist.negative, ...dist.positive);
  const groupW = pw / dist.bins.length;
  const barW = Math.max(3, groupW * 0.38);

  const bars = dist.bins
    .map((label, i) => {
      const x0 = pad.l + i * groupW;
      const hNeg = (dist.negative[i] / maxCount) * ph;
      const hPos = (dist.positive[i] / maxCount) * ph;
      return `
        <rect x="${(x0 + 2).toFixed(1)}" y="${(pad.t + ph - hNeg).toFixed(1)}" width="${barW.toFixed(1)}" height="${hNeg.toFixed(1)}" fill="#38bdf8" opacity="0.85">
          <title>${label}: No Diabetes = ${dist.negative[i]}</title>
        </rect>
        <rect x="${(x0 + 4 + barW).toFixed(1)}" y="${(pad.t + ph - hPos).toFixed(1)}" width="${barW.toFixed(1)}" height="${hPos.toFixed(1)}" fill="#f43f5e" opacity="0.85">
          <title>${label}: Diabetes = ${dist.positive[i]}</title>
        </rect>
      `;
    })
    .join("");

  $("edaHistWrap").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="var(--border)" />
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="var(--border)" />
      ${bars}
      <text x="${pad.l}" y="${h - 10}" fill="var(--text-muted)" font-size="10">${escapeHtml(dist.bins[0])}</text>
      <text x="${pad.l + pw}" y="${h - 10}" fill="var(--text-muted)" font-size="10" text-anchor="end">${escapeHtml(dist.bins[dist.bins.length - 1])}</text>
    </svg>
  `;
}

function renderEdaScatter() {
  if (!state.edaData) return;
  const xKey = $("edaScatterX").value;
  const yKey = $("edaScatterY").value;
  const pts = state.edaData.records;
  const w = 520, h = 250, pad = { l: 42, r: 16, t: 16, b: 32 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const xs = pts.map((p) => p[xKey]);
  const ys = pts.map((p) => p[yKey]);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || 1;
  const minY = Math.min(...ys), maxY = Math.max(...ys) || 1;

  const circles = pts
    .map((p) => {
      const cx = pad.l + ((p[xKey] - minX) / Math.max(1e-6, maxX - minX)) * pw;
      const cy = pad.t + (1 - (p[yKey] - minY) / Math.max(1e-6, maxY - minY)) * ph;
      const color = p.Outcome === 1 ? "#f43f5e" : "#38bdf8";
      return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="2.7" fill="${color}" opacity="0.65"><title>${xKey}: ${p[xKey]}, ${yKey}: ${p[yKey]}, Outcome: ${p.Outcome}</title></circle>`;
    })
    .join("");

  $("edaScatterWrap").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="var(--border)" />
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="var(--border)" />
      ${circles}
      <text x="${pad.l + pw / 2}" y="${h - 6}" fill="var(--text-muted)" font-size="10" text-anchor="middle">${escapeHtml(xKey)}</text>
      <text x="12" y="${pad.t + ph / 2}" fill="var(--text-muted)" font-size="10" transform="rotate(-90 12 ${pad.t + ph / 2})" text-anchor="middle">${escapeHtml(yKey)}</text>
    </svg>
  `;
}

function renderEdaHeatmap(data) {
  const cols = data.columns;
  const mat = data.correlation_matrix;
  const short = (c) => (c.length > 8 ? c.slice(0, 7) + "." : c);

  const body = mat
    .map(
      (row, i) => `
      <tr>
        <th>${escapeHtml(short(cols[i]))}</th>
        ${row
          .map((val, j) => {
            const alpha = Math.min(0.85, Math.abs(val) * 0.85);
            const bg = val >= 0 ? `rgba(56, 189, 248, ${alpha.toFixed(2)})` : `rgba(244, 63, 94, ${alpha.toFixed(2)})`;
            return `<td style="background:${bg};color:var(--text)" title="${cols[i]} × ${cols[j]}: ${val}">${val.toFixed(2)}</td>`;
          })
          .join("")}
      </tr>`
    )
    .join("");

  $("edaHeatmapWrap").innerHTML = `
    <table class="heatmap-table">
      <thead>
        <tr><th></th>${cols.map((c) => `<th>${escapeHtml(short(c))}</th>`).join("")}</tr>
      </thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderEdaAudit(audit) {
  $("edaAuditWrap").innerHTML = `
    <table>
      <thead>
        <tr><th>Feature</th><th>Zeros</th><th>Zero %</th><th>Mean</th><th>Median</th><th>Min–Max</th></tr>
      </thead>
      <tbody>
        ${audit
          .map(
            (a) => `
          <tr>
            <td><strong>${escapeHtml(a.feature)}</strong> ${a.invalid_zero ? `<span class="badge tier-moderate" title="0 is physiologically invalid and gets imputed">Imputable</span>` : ""}</td>
            <td>${a.zero_count}</td>
            <td>${a.zero_pct}%</td>
            <td>${a.mean}</td>
            <td>${a.median}</td>
            <td>${a.min} – ${a.max}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderEdaRawTable() {
  if (!state.edaData) return;
  const filter = $("edaOutcomeFilter").value;
  const q = $("edaSearchInput").value.trim().toLowerCase();
  let rows = state.edaData.records;
  if (filter !== "all") {
    rows = rows.filter((r) => String(r.Outcome) === filter);
  }
  if (q) {
    rows = rows.filter((r) => JSON.stringify(r).toLowerCase().includes(q));
  }
  $("edaTableInfo").textContent = `Showing ${Math.min(200, rows.length)} of ${rows.length} matching records`;

  const cols = [...state.metadata.raw_features, "Outcome"];
  $("edaRawTableWrap").innerHTML = `
    <table>
      <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows
          .slice(0, 200)
          .map(
            (r) => `<tr>${cols.map((c) => `<td>${r[c]}</td>`).join("")}</tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

// ---------- TAB 6: PERSISTENT HISTORY & PDF ARCHIVE ----------
function initArchiveEvents() {
  $("archiveSessionFilter").addEventListener("change", refreshArchiveData);
  $("refreshArchiveBtn").addEventListener("click", refreshArchiveData);
  $("archiveDiagSearch").addEventListener("input", renderArchiveDiagnoses);
  $("archiveReportSearch")?.addEventListener("input", renderArchiveReports);
  $("archiveTaskTypeFilter").addEventListener("change", refreshArchiveData);
}

async function refreshArchiveData() {
  try {
    const sid = $("archiveSessionFilter").value || "all";
    const taskType = $("archiveTaskTypeFilter").value || "all";
    const [sessRes, diagRes, repRes, taskRes] = await Promise.all([
      apiGet("/api/sessions"),
      apiGet(`/api/diagnoses?session_id=${encodeURIComponent(sid)}`),
      apiGet(`/api/reports?session_id=${encodeURIComponent(sid)}`),
      apiGet(`/api/tasks?session_id=${encodeURIComponent(sid)}&task_type=${encodeURIComponent(taskType)}`),
    ]);

    state.sessions = sessRes.sessions;
    state.diagnoses = diagRes.diagnoses;
    state.reports = repRes.reports;
    state.tasks = taskRes.tasks;
    renderSessionDropdowns();
    renderArchiveKpis();
    renderArchiveSessions();
    renderArchiveReports();
    renderArchiveDiagnoses();
    renderArchiveTasks();
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderArchiveKpis() {
  const totalDiag = state.sessions.reduce((acc, s) => acc + (s.diagnosis_count || 0), 0);
  const totalRep = state.sessions.reduce((acc, s) => acc + (s.report_count || 0), 0);
  const totalTasks = state.sessions.reduce((acc, s) => acc + (s.task_count || 0), 0);
  $("archiveKpiGrid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Total Sessions</div><div class="kpi-value">${state.sessions.length}</div></div>
    <div class="kpi-card"><div class="kpi-label">Diagnoses Saved</div><div class="kpi-value">${totalDiag}</div></div>
    <div class="kpi-card"><div class="kpi-label">PDF Reports Generated</div><div class="kpi-value" style="color:var(--accent)">${totalRep}</div></div>
    <div class="kpi-card"><div class="kpi-label">Total Logged Tasks</div><div class="kpi-value">${totalTasks}</div></div>
  `;
}

function renderArchiveSessions() {
  const wrap = $("archiveSessionsWrap");
  if (!state.sessions.length) {
    wrap.innerHTML = `<p class="muted empty-state">No sessions recorded yet.</p>`;
    return;
  }
  wrap.innerHTML = `
    <table>
      <thead>
        <tr><th>Session</th><th>Last Active</th><th>Diagnoses</th><th>PDFs</th><th>Tasks</th><th>Action</th></tr>
      </thead>
      <tbody>
        ${state.sessions
          .map(
            (s) => `
          <tr>
            <td><strong>${escapeHtml(s.title)}</strong> ${s.id === state.activeSessionId ? `<span class="badge badge-info">Current</span>` : ""}</td>
            <td>${escapeHtml(formatDateTime(s.last_active_at))}</td>
            <td>${s.diagnosis_count || 0}</td>
            <td>${s.report_count || 0}</td>
            <td>${s.task_count || 0}</td>
            <td><button class="btn btn-secondary btn-sm" data-use-session="${escapeHtml(s.id)}" type="button">Use Session</button></td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  wrap.querySelectorAll("[data-use-session]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.activeSessionId = btn.dataset.useSession;
      localStorage.setItem("glucosense_session_id", state.activeSessionId);
      renderSessionDropdowns();
      await Promise.all([loadPredictorHistory(), refreshArchiveData()]);
      showToast("Switched active session.");
    });
  });
}

function renderArchiveReports() {
  const wrap = $("archiveReportsWrap");
  const q = ($("archiveReportSearch")?.value || "").trim().toLowerCase();
  let list = state.reports;
  if (q) {
    list = list.filter((r) => JSON.stringify(r).toLowerCase().includes(q));
  }
  if (!list.length) {
    wrap.innerHTML = `<p class="muted empty-state">No matching PDF reports found.</p>`;
    return;
  }
  wrap.innerHTML = `
    <table>
      <thead>
        <tr><th>Created</th><th>Report Title</th><th>Type</th><th>Session</th><th>Actions</th></tr>
      </thead>
      <tbody>
        ${list
          .map(
            (r) => `
          <tr>
            <td>${escapeHtml(formatDateTime(r.created_at))}</td>
            <td><strong>${escapeHtml(r.title)}</strong></td>
            <td><span class="badge badge-info">${escapeHtml(r.report_type)}</span></td>
            <td>${escapeHtml(r.session_title || r.session_id)}</td>
            <td class="action-row">
              <a class="btn btn-secondary btn-sm" href="/api/reports/download?report_id=${encodeURIComponent(r.id)}&inline=1" target="_blank" rel="noopener">Preview</a>
              <a class="btn btn-primary btn-sm" href="/api/reports/download?report_id=${encodeURIComponent(r.id)}">⬇ PDF</a>
            </td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderArchiveDiagnoses() {
  const wrap = $("archiveDiagnosesWrap");
  const q = ($("archiveDiagSearch")?.value || "").trim().toLowerCase();
  let list = state.diagnoses;
  if (q) {
    list = list.filter((d) => JSON.stringify(d).toLowerCase().includes(q));
  }
  if (!list.length) {
    wrap.innerHTML = `<p class="muted empty-state">No matching diagnoses found.</p>`;
    return;
  }

  wrap.innerHTML = `
    <table>
      <thead>
        <tr><th>Time</th><th>Patient / Case</th><th>Session</th><th>Gluc / BMI / Age</th><th>Risk %</th><th>Tier</th><th>Model</th><th>Actions</th></tr>
      </thead>
      <tbody>
        ${list
          .map(
            (h) => `
          <tr>
            <td>${escapeHtml(formatDateTime(h.created_at))}</td>
            <td><strong>${escapeHtml(h.patient_label || "Anonymous")}</strong></td>
            <td>${escapeHtml(h.session_title || h.session_id)}</td>
            <td>${h.features.Glucose} / ${h.features.BMI} / ${h.features.Age}</td>
            <td><strong>${Number(h.probability_pct).toFixed(1)}%</strong></td>
            <td><span class="badge ${h.risk_tier === "Low Risk" ? "tier-low" : h.risk_tier === "Moderate Risk" ? "tier-moderate" : "tier-high"}">${escapeHtml(h.risk_tier)}</span></td>
            <td>${escapeHtml(h.model_name)}</td>
            <td class="action-row">
              <button class="btn btn-secondary btn-sm" data-restore-diag="${escapeHtml(h.id)}" type="button">Restore</button>
              <button class="btn btn-primary btn-sm" data-pdf-diag="${escapeHtml(h.id)}" type="button">PDF</button>
              <button class="btn btn-danger-ghost btn-sm" data-del-diag="${escapeHtml(h.id)}" type="button">✕</button>
            </td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
  attachDiagnosisActionListeners(wrap, list);
}

function renderArchiveTasks() {
  const wrap = $("archiveTasksWrap");
  if (!state.tasks.length) {
    wrap.innerHTML = `<p class="muted empty-state">No tasks logged yet.</p>`;
    return;
  }

  wrap.innerHTML = `
    <table>
      <thead>
        <tr><th>Time</th><th>Type</th><th>Task</th><th>Summary</th><th>Session</th><th>Action</th></tr>
      </thead>
      <tbody>
        ${state.tasks
          .map(
            (t) => `
          <tr>
            <td>${escapeHtml(formatDateTime(t.created_at))}</td>
            <td><span class="badge badge-info">${escapeHtml(t.task_type)}</span></td>
            <td><strong>${escapeHtml(t.title)}</strong></td>
            <td>${escapeHtml(t.summary)}</td>
            <td>${escapeHtml(t.session_title || t.session_id)}</td>
            <td>
              ${
                t.task_type === "batch_screening" || t.task_type === "benchmark" || t.task_type === "diagnosis" || t.task_type === "pdf_report"
                  ? `<button class="btn btn-secondary btn-sm" data-open-task="${escapeHtml(t.id)}" type="button">Open Task</button>`
                  : `<span class="muted">Saved</span>`
              }
            </td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;

  wrap.querySelectorAll("[data-open-task]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await apiGet(`/api/task?task_id=${encodeURIComponent(btn.dataset.openTask)}`);
        const t = res.task;
        if (t.task_type === "batch_screening") {
          state.batchData = t.payload;
          renderBatchResults(t.payload);
          switchTab("batch");
          showToast(`Restored past batch screening task.`);
        } else if (t.task_type === "benchmark") {
          state.benchmarkData = t.payload;
          renderBenchmark(t.payload);
          switchTab("benchmark");
          showToast(`Restored past benchmark task.`);
        } else if (t.task_type === "diagnosis" && t.payload?.diagnosis_id) {
          let diag = state.diagnoses.find((d) => d.id === t.payload.diagnosis_id);
          if (!diag) {
            const allDiags = await apiGet("/api/diagnoses?session_id=all");
            diag = allDiags.diagnoses.find((d) => d.id === t.payload.diagnosis_id);
          }
          if (!diag) {
            showToast("The saved diagnosis for this task was deleted.", true);
            return;
          }
          $("patientLabelInput").value = diag.patient_label || "";
          $("patientNotesInput").value = diag.notes || "";
          $("thresholdSlider").value = diag.threshold;
          $("thresholdDisplay").textContent = Number(diag.threshold).toFixed(2);
          $("imputeZerosToggle").checked = Boolean(diag.impute_zeros);
          const modelSel = $("globalModelSelect");
          if (diag.model_id && [...modelSel.options].some((o) => o.value === diag.model_id) && modelSel.value !== diag.model_id) {
            modelSel.value = diag.model_id;
            await apiPost("/api/activate-model", { model_id: diag.model_id });
            state.metadata = await apiGet("/api/metadata");
            populateGlobalModels();
          }
          applyPatientValues(diag.features);
          switchTab("predictor");
          showToast("Restored past diagnosis.");
        } else if (t.task_type === "pdf_report" && t.payload?.report_id) {
          window.open(`/api/reports/download?report_id=${encodeURIComponent(t.payload.report_id)}&inline=1`, "_blank", "noopener");
        }
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });
}
