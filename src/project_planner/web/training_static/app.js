"use strict";

const ANCHOR_COUNT = 10;
const RUN_STATUS_META = {
  pending: { label: "Pending", variant: "" },
  running: { label: "Running", variant: "running" },
  completed: { label: "Completed", variant: "active" },
  failed: { label: "Failed", variant: "fail" },
};

const state = {
  activeVersion: null,
  versions: [],
  editing: false,
  busy: false,
  triageResults: [],
  currentTriageId: null,
  runs: [],
  items: [],
  itemTypes: [],
  latestRunId: null,
  eventSource: null,
};

const els = {};

function apiUrl(path) {
  const base = new URL(window.location.href);
  if (!base.pathname.endsWith("/")) base.pathname += "/";
  return new URL(path.replace(/^\//, ""), base).toString();
}

class ApiError extends Error {
  constructor(message, hint, code, status) {
    super(message);
    this.name = "ApiError";
    this.hint = hint || "";
    this.code = code || "error";
    this.status = status || 0;
  }
}

async function requestJson(path, options = {}) {
  const response = await fetch(apiUrl(path), {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const error = body && body.error ? body.error : {};
    throw new ApiError(error.message || `Request failed (${response.status})`, error.hint, error.code, response.status);
  }
  return body;
}

function showError(error) {
  const message = error instanceof Error ? error.message : String(error);
  const hint = error instanceof ApiError ? error.hint : "";
  els.alert.replaceChildren();
  const title = document.createElement("strong");
  title.textContent = message;
  els.alert.append(title);
  if (hint) {
    const hintEl = document.createElement("span");
    hintEl.textContent = hint;
    els.alert.append(hintEl);
  }
  els.alert.hidden = false;
}

function clearError() {
  els.alert.hidden = true;
  els.alert.replaceChildren();
}

function setBusy(busy) {
  state.busy = busy;
  for (const button of document.querySelectorAll("button")) {
    if (button.dataset.keepEnabled === "true") continue;
    button.disabled = busy;
  }
  if (!busy && state.editing) {
    for (const button of document.querySelectorAll(".dimension-remove")) {
      button.disabled = false;
    }
  }
}

function formatDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value || "";
  return date.toLocaleString();
}

function applyBadge(element, text, variant = "") {
  element.textContent = text;
  element.className = variant ? `badge ${variant}` : "badge";
}

function createBadge(text, variant = "") {
  const element = document.createElement("span");
  applyBadge(element, text, variant);
  return element;
}

function mutedMessage(text) {
  const message = document.createElement("p");
  message.className = "muted";
  message.textContent = text;
  return message;
}

function formatAggregateScore(score) {
  return Number(score).toFixed(1);
}

function dimensionCardBase(name) {
  const card = document.createElement("article");
  card.className = "dimension";
  const title = document.createElement("h3");
  title.textContent = name;
  return { card, title };
}

function dimensionCard(dimension) {
  const { card, title } = dimensionCardBase(dimension.name);

  const descriptor = document.createElement("p");
  descriptor.className = "dimension-descriptor";
  descriptor.textContent = dimension.descriptor;

  const table = document.createElement("table");
  table.className = "anchors";
  const head = document.createElement("thead");
  head.innerHTML = "<tr><th>Score</th><th>Anchor</th></tr>";
  table.append(head);
  const body = document.createElement("tbody");
  dimension.anchors.forEach((anchor, index) => {
    const row = document.createElement("tr");
    const score = document.createElement("th");
    score.scope = "row";
    score.textContent = String(index + 1);
    const text = document.createElement("td");
    text.textContent = anchor;
    row.append(score, text);
    body.append(row);
  });
  table.append(body);

  card.append(title, descriptor, table);
  return card;
}

function renderActiveRubric() {
  els.activeRubric.replaceChildren();
  const active = state.activeVersion;
  if (!active) {
    els.activeRubric.append(mutedMessage("No active Rubric Version yet. Regenerate one from the judge rules to begin."));
    applyBadge(els.activeBadge, "None");
    renderTriageRubricBadge();
    renderGenerationRubricBadge();
    return;
  }
  applyBadge(els.activeBadge, `v${active.version_number} active`, "active");
  els.activeRubric.append(
    mutedMessage(`${active.dimensions.length} quality dimension${active.dimensions.length === 1 ? "" : "s"} · created ${formatDate(active.created_at)}`),
  );
  for (const dimension of active.dimensions) {
    els.activeRubric.append(dimensionCard(dimension));
  }
  renderTriageRubricBadge();
  renderGenerationRubricBadge();
}

function renderVersions() {
  els.versionsList.replaceChildren();
  if (state.versions.length === 0) {
    els.versionsList.append(mutedMessage("No Rubric Versions saved."));
    return;
  }
  const newestFirst = [...state.versions].reverse();
  for (const version of newestFirst) {
    const row = document.createElement("div");
    row.className = "version-row";

    const meta = document.createElement("div");
    meta.className = "version-meta";
    const name = document.createElement("strong");
    name.textContent = `v${version.version_number}`;
    meta.append(name);
    if (version.is_active) {
      meta.append(createBadge("Active", "active"));
    }
    const details = document.createElement("span");
    details.className = "version-dimensions";
    details.textContent = `${version.dimensions.map((dimension) => dimension.name).join(", ")} · ${formatDate(version.created_at)}`;
    meta.append(details);

    const actions = document.createElement("div");
    actions.className = "actions";
    if (!version.is_active) {
      const activate = document.createElement("button");
      activate.type = "button";
      activate.textContent = "Activate";
      activate.addEventListener("click", () => activateVersion(version.id));
      actions.append(activate);
    }
    const edit = document.createElement("button");
    edit.type = "button";
    edit.textContent = "Edit copy";
    edit.addEventListener("click", () => openEditor(version));
    actions.append(edit);

    row.append(meta, actions);
    els.versionsList.append(row);
  }
}

function anchorInput(score, value = "") {
  const label = document.createElement("label");
  label.textContent = `Anchor ${score}`;
  const input = document.createElement("textarea");
  input.rows = 2;
  input.dataset.anchorIndex = String(score - 1);
  input.value = value;
  input.required = true;
  label.append(input);
  return label;
}

function editorDimensionCard(dimension = null) {
  const card = document.createElement("article");
  card.className = "editor-dimension";

  const head = document.createElement("div");
  head.className = "editor-dimension-head";
  const heading = document.createElement("strong");
  heading.textContent = dimension ? dimension.name : "New dimension";
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "dimension-remove";
  remove.textContent = "Remove";
  remove.addEventListener("click", () => card.remove());
  head.append(heading, remove);

  const grid = document.createElement("div");
  grid.className = "editor-grid";
  const nameLabel = document.createElement("label");
  nameLabel.textContent = "Name";
  const nameInput = document.createElement("input");
  nameInput.dataset.field = "name";
  nameInput.value = dimension ? dimension.name : "";
  nameInput.required = true;
  nameLabel.append(nameInput);

  const descriptorLabel = document.createElement("label");
  descriptorLabel.textContent = "Descriptor";
  const descriptorInput = document.createElement("textarea");
  descriptorInput.dataset.field = "descriptor";
  descriptorInput.value = dimension ? dimension.descriptor : "";
  descriptorInput.required = true;
  descriptorLabel.append(descriptorInput);
  grid.append(nameLabel, descriptorLabel);

  const anchors = document.createElement("div");
  anchors.className = "anchor-grid";
  for (let score = 1; score <= ANCHOR_COUNT; score += 1) {
    anchors.append(anchorInput(score, dimension ? dimension.anchors[score - 1] || "" : ""));
  }

  card.append(head, grid, anchors);
  return card;
}

function openEditor(version) {
  const source = version || state.activeVersion;
  if (!source) {
    showError(new ApiError("There is no Rubric Version to edit yet."));
    return;
  }
  clearError();
  state.editing = true;
  els.editorDimensions.replaceChildren();
  for (const dimension of source.dimensions) {
    els.editorDimensions.append(editorDimensionCard(dimension));
  }
  els.editorSection.hidden = false;
  els.editorSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function collectEditorDimensions() {
  const dimensions = [];
  for (const card of els.editorDimensions.querySelectorAll(".editor-dimension")) {
    const name = card.querySelector('[data-field="name"]').value;
    const descriptor = card.querySelector('[data-field="descriptor"]').value;
    const anchors = [...card.querySelectorAll("[data-anchor-index]")]
      .sort((a, b) => Number(a.dataset.anchorIndex) - Number(b.dataset.anchorIndex))
      .map((input) => input.value);
    dimensions.push({ name, descriptor, anchors });
  }
  return dimensions;
}

function itemTypeLabel(value) {
  const match = state.itemTypes.find((itemType) => itemType.value === value);
  return match ? match.label : String(value || "").replaceAll("_", " ");
}

function runStatusMeta(status) {
  return RUN_STATUS_META[status] || { label: status || "Unknown", variant: "" };
}

function renderItemTypes() {
  els.itemTypeMix.replaceChildren();
  els.itemTypeOptions.replaceChildren();
  for (const itemType of state.itemTypes) {
    const label = document.createElement("label");
    label.append(`${itemType.label} `);
    const input = document.createElement("input");
    input.id = `mix-${itemType.value}`;
    input.dataset.itemType = itemType.value;
    input.type = "number";
    input.min = "0";
    input.step = "1";
    input.value = "1";
    label.append(input);
    els.itemTypeMix.append(label);

    const option = document.createElement("option");
    option.value = itemType.value;
    els.itemTypeOptions.append(option);
  }
}

function renderTriageRubricBadge() {
  if (!els.triageRubricBadge) return;
  if (!state.activeVersion) {
    applyBadge(els.triageRubricBadge, "No active Rubric Version");
    return;
  }
  applyBadge(els.triageRubricBadge, `Rubric Version v${state.activeVersion.version_number} active`, "active");
}

function renderGenerationRubricBadge() {
  if (!els.generationRubricBadge) return;
  if (!state.activeVersion) {
    applyBadge(els.generationRubricBadge, "No active Rubric Version");
    return;
  }
  applyBadge(els.generationRubricBadge, `v${state.activeVersion.version_number} active`, "active");
}

function triageDimensionCard(dimension) {
  const { card, title } = dimensionCardBase(dimension.name);

  const head = document.createElement("div");
  head.className = "dimension-head";
  const score = createBadge(`${dimension.score} / 10`, "active");
  head.append(title, score);

  const feedback = document.createElement("p");
  feedback.className = "triage-feedback";
  feedback.textContent = dimension.feedback || "No feedback provided.";

  card.append(head, feedback);
  return card;
}

function renderTriageResult() {
  els.triageResult.replaceChildren();
  const result = state.triageResults.find((candidate) => candidate.id === state.currentTriageId);
  if (!result) {
    els.triageResult.append(mutedMessage("Submit an item to see its Triage result."));
    return;
  }

  const summary = document.createElement("div");
  summary.className = "triage-summary";
  const aggregate = document.createElement("div");
  aggregate.className = "triage-aggregate";
  const score = document.createElement("strong");
  score.textContent = formatAggregateScore(result.aggregate_score);
  const scoreLabel = document.createElement("span");
  scoreLabel.className = "muted";
  scoreLabel.textContent = " / 10 aggregate (unweighted)";
  aggregate.append(score, scoreLabel);
  const meta = mutedMessage(
    `${result.title} · ${itemTypeLabel(result.item_type)} · Rubric Version #${result.rubric_version_id} · artifact ${result.artifact_ref} · ${formatDate(result.created_at)}`,
  );
  summary.append(aggregate, meta);

  const badges = document.createElement("div");
  badges.className = "triage-badges";
  const formatBadge =
    result.format_adherence === null || result.format_adherence === undefined
      ? createBadge("Format Adherence: not applicable")
      : createBadge(`Format Adherence: ${result.format_adherence ? "Pass" : "Fail"}`, result.format_adherence ? "active" : "fail");
  const artifactBadge = createBadge(`Artifact: ${result.artifact_ref}`);
  badges.append(formatBadge, artifactBadge);

  const dimensions = document.createElement("div");
  dimensions.className = "rubric-content";
  for (const dimension of result.dimensions || []) {
    dimensions.append(triageDimensionCard(dimension));
  }

  els.triageResult.append(summary, badges, dimensions);
}

function renderTriageHistory() {
  els.triageHistory.replaceChildren();
  if (state.triageResults.length === 0) {
    els.triageHistory.append(mutedMessage("No Triage results saved yet."));
    return;
  }
  const newestFirst = [...state.triageResults].reverse();
  for (const result of newestFirst) {
    const row = document.createElement("div");
    row.className = "version-row";

    const meta = document.createElement("div");
    meta.className = "version-meta";
    const name = document.createElement("strong");
    name.textContent = result.title;
    const details = document.createElement("span");
    details.className = "version-dimensions";
    details.textContent = `${itemTypeLabel(result.item_type)} · ${formatAggregateScore(result.aggregate_score)} / 10 · ${formatDate(result.created_at)}`;
    meta.append(name, details);

    const actions = document.createElement("div");
    actions.className = "actions";
    const view = document.createElement("button");
    view.type = "button";
    view.textContent = result.id === state.currentTriageId ? "Viewing" : "View";
    view.addEventListener("click", () => {
      state.currentTriageId = result.id;
      renderTriageResult();
      renderTriageHistory();
    });
    actions.append(view);

    row.append(meta, actions);
    els.triageHistory.append(row);
  }
}

function renderTriage() {
  renderTriageResult();
  renderTriageHistory();
}

function switchView(viewName) {
  els.rubricView.hidden = viewName !== "rubric";
  els.triageView.hidden = viewName !== "triage";
  els.generationView.hidden = viewName !== "generate";
  for (const tab of document.querySelectorAll("[data-view]")) {
    const active = tab.dataset.view === viewName;
    tab.classList.toggle("active", active);
    if (active) {
      tab.setAttribute("aria-current", "page");
    } else {
      tab.removeAttribute("aria-current");
    }
  }
}

async function loadRubric() {
  const data = await requestJson("api/rubric");
  state.activeVersion = data.active_version;
  state.versions = data.versions || [];
  renderActiveRubric();
  renderVersions();
}

async function loadTriage() {
  const data = await requestJson("api/triage");
  state.triageResults = data.results || [];
  if (state.currentTriageId === null || !state.triageResults.some((result) => result.id === state.currentTriageId)) {
    state.currentTriageId = state.triageResults.length > 0 ? state.triageResults[state.triageResults.length - 1].id : null;
  }
  renderTriage();
}

async function submitTriage(event) {
  event.preventDefault();
  clearError();
  setBusy(true);
  try {
    const payload = {
      title: els.triageTitle.value,
      description: els.triageDescription.value,
      item_type: els.triageItemType.value,
    };
    const data = await requestJson("api/triage", { method: "POST", body: JSON.stringify(payload) });
    const result = data.triage_result;
    state.triageResults = [...state.triageResults.filter((candidate) => candidate.id !== result.id), result];
    state.currentTriageId = result.id;
    renderTriage();
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

async function runAction(action) {
  clearError();
  setBusy(true);
  try {
    await action();
    await loadRubric();
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

async function deriveRubric() {
  await runAction(() => requestJson("api/rubric/derive", { method: "POST" }));
}

async function saveVersion() {
  const dimensions = collectEditorDimensions();
  await runAction(async () => {
    await requestJson("api/rubric/versions", {
      method: "POST",
      body: JSON.stringify({ dimensions }),
    });
    state.editing = false;
    els.editorSection.hidden = true;
  });
}

async function activateVersion(versionId) {
  await runAction(() => requestJson(`api/rubric/versions/${versionId}/activate`, { method: "POST" }));
}

function upsertRun(run) {
  const index = state.runs.findIndex((existing) => existing.id === run.id);
  if (index >= 0) {
    state.runs[index] = run;
  } else {
    state.runs.unshift(run);
  }
  state.runs.sort((left, right) => right.id - left.id);
}

function progressElement(run) {
  const wrapper = document.createElement("div");
  wrapper.className = "run-progress";
  const bar = document.createElement("progress");
  bar.max = Math.max(run.total, 1);
  bar.value = Math.min(run.completed, bar.max);
  const text = document.createElement("span");
  const percent = run.total > 0 ? Math.round((run.completed / run.total) * 100) : 0;
  text.textContent = `${run.completed} / ${run.total} (${percent}%)`;
  wrapper.append(bar, text);
  return wrapper;
}

function renderLatestRun() {
  const run = state.runs.find((candidate) => candidate.id === state.latestRunId) || state.runs[0] || null;
  if (run) state.latestRunId = run.id;
  els.latestRun.replaceChildren();
  if (!run) {
    applyBadge(els.runStatusBadge, "Idle");
    els.latestRun.append(mutedMessage("No generation Runs yet. Configure sampling above and start one."));
    return;
  }
  const status = runStatusMeta(run.status);
  applyBadge(els.runStatusBadge, status.label, status.variant);

  const head = document.createElement("div");
  head.className = "run-head";
  const identity = document.createElement("strong");
  identity.textContent = `Run #${run.id} · Rubric Version #${run.rubric_version_id}`;
  head.append(identity, progressElement(run));

  const timestamps = document.createElement("p");
  timestamps.className = "muted";
  const parts = [`Created ${formatDate(run.created_at)}`];
  if (run.started_at) parts.push(`Started ${formatDate(run.started_at)}`);
  if (run.completed_at) parts.push(`Ended ${formatDate(run.completed_at)}`);
  timestamps.textContent = parts.join(" · ");

  els.latestRun.append(head, timestamps);
  if (run.error) {
    const error = document.createElement("p");
    error.className = "run-error";
    error.textContent = run.error;
    els.latestRun.append(error);
  }
}

function renderRuns() {
  els.runsList.replaceChildren();
  if (state.runs.length === 0) {
    els.runsList.append(mutedMessage("No generation Runs persisted yet."));
    return;
  }
  for (const run of state.runs) {
    const row = document.createElement("div");
    row.className = `run-row${run.id === state.latestRunId ? " selected" : ""}`;

    const meta = document.createElement("div");
    meta.className = "run-meta";
    const name = document.createElement("strong");
    name.textContent = `Run #${run.id}`;
    const status = runStatusMeta(run.status);
    const badge = createBadge(status.label, status.variant);
    meta.append(name, badge, progressElement(run));
    if (run.error) {
      const error = document.createElement("span");
      error.className = "run-error";
      error.textContent = run.error;
      meta.append(error);
    }

    const inspect = document.createElement("button");
    inspect.type = "button";
    inspect.textContent = "Inspect";
    inspect.addEventListener("click", () => {
      state.latestRunId = run.id;
      renderLatestRun();
      renderRuns();
    });

    row.append(meta, inspect);
    els.runsList.append(row);
  }
}

function renderGeneratedItems() {
  els.generatedItems.replaceChildren();
  els.generatedCount.textContent = String(state.items.length);
  if (state.items.length === 0) {
    els.generatedItems.append(mutedMessage("No generated items yet."));
    return;
  }
  for (const item of state.items) {
    const card = document.createElement("article");
    card.className = "generated-item";

    const head = document.createElement("div");
    head.className = "generated-item-head";
    const title = document.createElement("h3");
    title.textContent = item.title;
    const typeBadge = createBadge(itemTypeLabel(item.item_type));
    head.append(title, typeBadge);

    const meta = document.createElement("p");
    meta.className = "muted";
    const metadata = item.provenance_metadata || {};
    const sampling = metadata.sampling_context || {};
    const metaParts = [`Run #${item.run_id ?? "?"}`, `Rubric Version #${item.rubric_version_id}`];
    if (metadata.generator_model) metaParts.push(`Generator ${metadata.generator_model}`);
    if (sampling.topic) metaParts.push(`Topic ${sampling.topic}`);
    meta.textContent = `${metaParts.join(" · ")} · ${formatDate(item.created_at)}`;

    const description = document.createElement("p");
    description.className = "generated-description";
    description.textContent = item.description;

    const profile = document.createElement("details");
    profile.className = "target-profile";
    const summary = document.createElement("summary");
    const targetProfile = item.target_profile || { scores: {}, aggregate_target: 0 };
    summary.textContent = `Target Quality Profile · aggregate ${targetProfile.aggregate_target}/10`;
    profile.append(summary);
    const list = document.createElement("ul");
    for (const [name, score] of Object.entries(targetProfile.scores || {})) {
      const entry = document.createElement("li");
      entry.textContent = `${name}: ${score}/10`;
      list.append(entry);
    }
    profile.append(list);

    card.append(head, meta, description, profile);
    els.generatedItems.append(card);
  }
}

async function loadGeneratedItems() {
  const data = await requestJson("api/generation/items");
  state.items = data.items || [];
  renderGeneratedItems();
}

async function loadGeneration() {
  const [runsData, itemsData, itemTypesData] = await Promise.all([
    requestJson("api/generation/runs"),
    requestJson("api/generation/items"),
    requestJson("api/generation/item-types"),
  ]);
  state.runs = runsData.runs || [];
  if (state.latestRunId === null && state.runs.length > 0) {
    state.latestRunId = state.runs[0].id;
  }
  state.items = itemsData.items || [];
  state.itemTypes = itemTypesData.item_types || [];
  renderItemTypes();
  renderTriage();
  renderLatestRun();
  renderRuns();
  renderGeneratedItems();
  const activeRun = state.runs.find((run) => run.status === "pending" || run.status === "running");
  if (activeRun) subscribeToRun(activeRun.id);
}

function closeEventSource() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function subscribeToRun(runId) {
  closeEventSource();
  const source = new EventSource(apiUrl(`api/generation/runs/${runId}/events`));
  state.eventSource = source;
  let finished = false;

  const handleEvent = (event) => {
    let data;
    try {
      data = JSON.parse(event.data);
    } catch {
      return;
    }
    if (!data || typeof data.status !== "string") return;
    upsertRun(data);
    state.latestRunId = data.id;
    renderLatestRun();
    renderRuns();
    if (data.status === "completed" || data.status === "failed") {
      finished = true;
      closeEventSource();
      loadGeneratedItems().catch(showError);
    }
  };

  const handleStreamFailure = (event) => {
    let data;
    try {
      data = JSON.parse(event.data);
    } catch {
      data = null;
    }
    finished = true;
    closeEventSource();
    const error = (data && data.error) || {};
    showError(new ApiError(error.message || "Generation Run stream failed.", error.hint, error.code, 0));
  };

  source.addEventListener("progress", handleEvent);
  source.addEventListener("done", handleEvent);
  source.addEventListener("failed", handleEvent);
  source.addEventListener("stream_failed", handleStreamFailure);
  source.onerror = () => {
    if (finished || state.eventSource !== source) return;
    closeEventSource();
    showError(new ApiError("Lost connection to generation Run progress. Reload to refresh the Run."));
  };
}

function collectGenerationConfig() {
  const mix = {};
  for (const input of document.querySelectorAll("[data-item-type]")) {
    const weight = Number(input.value);
    if (Number.isFinite(weight) && weight > 0) {
      mix[input.dataset.itemType] = Math.trunc(weight);
    }
  }
  const topics = els.generationTopics.value
    .split(/[
,]+/)
    .map((topic) => topic.trim())
    .filter(Boolean);
  return {
    count: Number(els.generationCount.value),
    item_type_mix: mix,
    topics,
    min_score: Number(els.generationMinScore.value),
    max_score: Number(els.generationMaxScore.value),
  };
}

async function startGeneration(event) {
  event.preventDefault();
  clearError();
  setBusy(true);
  try {
    const payload = collectGenerationConfig();
    const data = await requestJson("api/generation/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const run = data.run;
    upsertRun(run);
    state.latestRunId = run.id;
    renderLatestRun();
    renderRuns();
    subscribeToRun(run.id);
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

function init() {
  els.alert = document.getElementById("alert");
  els.activeBadge = document.getElementById("active-badge");
  els.activeRubric = document.getElementById("active-rubric");
  els.versionsList = document.getElementById("versions-list");
  els.editorSection = document.getElementById("editor-section");
  els.editorDimensions = document.getElementById("editor-dimensions");
  els.rubricView = document.getElementById("rubric-view");
  els.triageView = document.getElementById("triage-view");
  els.generationView = document.getElementById("generation-view");
  els.triageRubricBadge = document.getElementById("triage-rubric-badge");
  els.generationRubricBadge = document.getElementById("generation-rubric-badge");
  els.triageForm = document.getElementById("triage-form");
  els.triageTitle = document.getElementById("triage-title");
  els.triageDescription = document.getElementById("triage-description");
  els.triageItemType = document.getElementById("triage-item-type");
  els.triageResult = document.getElementById("triage-result");
  els.triageHistory = document.getElementById("triage-history");
  els.itemTypeOptions = document.getElementById("item-type-options");
  els.generationForm = document.getElementById("generation-form");
  els.itemTypeMix = document.getElementById("item-type-mix");
  els.generationCount = document.getElementById("generation-count");
  els.generationMinScore = document.getElementById("generation-min-score");
  els.generationMaxScore = document.getElementById("generation-max-score");
  els.generationTopics = document.getElementById("generation-topics");
  els.latestRun = document.getElementById("latest-run");
  els.runStatusBadge = document.getElementById("run-status-badge");
  els.runsList = document.getElementById("runs-list");
  els.generatedItems = document.getElementById("generated-items");
  els.generatedCount = document.getElementById("generated-count");

  document.getElementById("derive-button").addEventListener("click", deriveRubric);
  document.getElementById("edit-button").addEventListener("click", () => openEditor(state.activeVersion));
  document.getElementById("add-dimension-button").addEventListener("click", () => {
    els.editorDimensions.append(editorDimensionCard());
  });
  document.getElementById("save-version-button").addEventListener("click", saveVersion);
  document.getElementById("cancel-edit-button").addEventListener("click", () => {
    state.editing = false;
    els.editorSection.hidden = true;
  });
  for (const tab of document.querySelectorAll("[data-view]")) {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  }
  els.triageForm.addEventListener("submit", submitTriage);
  els.generationForm.addEventListener("submit", startGeneration);

  switchView("rubric");
  loadRubric().catch(showError);
  loadTriage().catch(showError);
  loadGeneration().catch(showError);
}

document.addEventListener("DOMContentLoaded", init);
