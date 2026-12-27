"use strict";

const ANCHOR_COUNT = 10;
const RUN_STATUS_META = {
  pending: { label: "Pending", className: "badge" },
  running: { label: "Running", className: "badge running" },
  completed: { label: "Completed", className: "badge active" },
  failed: { label: "Failed", className: "badge danger" },
};

const state = {
  activeVersion: null,
  versions: [],
  editing: false,
  busy: false,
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
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function itemTypeLabel(value) {
  const match = state.itemTypes.find((itemType) => itemType.value === value);
  return match ? match.label : value;
}

function runStatusMeta(status) {
  return RUN_STATUS_META[status] || { label: status || "Unknown", className: "badge" };
}

function renderItemTypeMix() {
  els.itemTypeMix.replaceChildren();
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
  }
}

function dimensionCard(dimension) {
  const card = document.createElement("article");
  card.className = "dimension";

  const title = document.createElement("h3");
  title.textContent = dimension.name;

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
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No active Rubric Version yet. Regenerate one from the judge rules to begin.";
    els.activeRubric.append(empty);
    els.activeBadge.textContent = "None";
    els.activeBadge.className = "badge";
    els.generationRubricBadge.textContent = "No active Rubric Version";
    els.generationRubricBadge.className = "badge";
    return;
  }
  els.activeBadge.textContent = `v${active.version_number} active`;
  els.activeBadge.className = "badge active";
  els.generationRubricBadge.textContent = `v${active.version_number} active`;
  els.generationRubricBadge.className = "badge active";
  const meta = document.createElement("p");
  meta.className = "muted";
  meta.textContent = `${active.dimensions.length} quality dimension${active.dimensions.length === 1 ? "" : "s"} · created ${formatDate(active.created_at)}`;
  els.activeRubric.append(meta);
  for (const dimension of active.dimensions) {
    els.activeRubric.append(dimensionCard(dimension));
  }
}

function renderVersions() {
  els.versionsList.replaceChildren();
  if (state.versions.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No Rubric Versions saved.";
    els.versionsList.append(empty);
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
      const badge = document.createElement("span");
      badge.className = "badge active";
      badge.textContent = "Active";
      meta.append(badge);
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

async function loadRubric() {
  const data = await requestJson("api/rubric");
  state.activeVersion = data.active_version;
  state.versions = data.versions || [];
  renderActiveRubric();
  renderVersions();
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
    els.runStatusBadge.textContent = "Idle";
    els.runStatusBadge.className = "badge";
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No generation Runs yet. Configure sampling above and start one.";
    els.latestRun.append(empty);
    return;
  }
  const status = runStatusMeta(run.status);
  els.runStatusBadge.textContent = status.label;
  els.runStatusBadge.className = status.className;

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
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No generation Runs persisted yet.";
    els.runsList.append(empty);
    return;
  }
  for (const run of state.runs) {
    const row = document.createElement("div");
    row.className = `run-row${run.id === state.latestRunId ? " selected" : ""}`;

    const meta = document.createElement("div");
    meta.className = "run-meta";
    const name = document.createElement("strong");
    name.textContent = `Run #${run.id}`;
    const badge = document.createElement("span");
    const status = runStatusMeta(run.status);
    badge.className = status.className;
    badge.textContent = status.label;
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
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No generated items yet.";
    els.generatedItems.append(empty);
    return;
  }
  for (const item of state.items) {
    const card = document.createElement("article");
    card.className = "generated-item";

    const head = document.createElement("div");
    head.className = "generated-item-head";
    const title = document.createElement("h3");
    title.textContent = item.title;
    const typeBadge = document.createElement("span");
    typeBadge.className = "badge";
    typeBadge.textContent = itemTypeLabel(item.item_type);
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
  renderItemTypeMix();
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
    .split(/[\n,]+/)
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

function switchView() {
  const view = window.location.hash === "#generate" ? "generate" : "rubric";
  for (const link of document.querySelectorAll("[data-view-link]")) {
    const active = link.dataset.viewLink === view;
    link.classList.toggle("active", active);
    if (active) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  for (const panel of document.querySelectorAll("[data-view-panel]")) {
    panel.hidden = panel.dataset.viewPanel !== view;
  }
  els.viewTitle.textContent = view === "generate" ? "Generate / grade" : "Rubric";
}

function init() {
  els.alert = document.getElementById("alert");
  els.viewTitle = document.getElementById("view-title");
  els.activeBadge = document.getElementById("active-badge");
  els.activeRubric = document.getElementById("active-rubric");
  els.versionsList = document.getElementById("versions-list");
  els.editorSection = document.getElementById("editor-section");
  els.editorDimensions = document.getElementById("editor-dimensions");
  els.generationRubricBadge = document.getElementById("generation-rubric-badge");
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
  els.generationForm.addEventListener("submit", startGeneration);
  window.addEventListener("hashchange", switchView);

  switchView();
  loadRubric().catch(showError);
  loadGeneration().catch(showError);
}

document.addEventListener("DOMContentLoaded", init);
