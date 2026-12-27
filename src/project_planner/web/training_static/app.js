"use strict";

const ANCHOR_COUNT = 10;

const state = {
  activeVersion: null,
  versions: [],
  editing: false,
  busy: false,
  triageResults: [],
  currentTriageId: null,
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
    renderTriageRubricBadge();
    return;
  }
  els.activeBadge.textContent = `v${active.version_number} active`;
  els.activeBadge.className = "badge active";
  const meta = document.createElement("p");
  meta.className = "muted";
  meta.textContent = `${active.dimensions.length} quality dimension${active.dimensions.length === 1 ? "" : "s"} · created ${formatDate(active.created_at)}`;
  els.activeRubric.append(meta);
  for (const dimension of active.dimensions) {
    els.activeRubric.append(dimensionCard(dimension));
  }
  renderTriageRubricBadge();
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

function itemTypeLabel(value) {
  return String(value || "").replaceAll("_", " ");
}

function renderTriageRubricBadge() {
  if (!els.triageRubricBadge) return;
  if (!state.activeVersion) {
    els.triageRubricBadge.textContent = "No active Rubric Version";
    els.triageRubricBadge.className = "badge";
    return;
  }
  els.triageRubricBadge.textContent = `Rubric Version v${state.activeVersion.version_number} active`;
  els.triageRubricBadge.className = "badge active";
}

function triageDimensionCard(dimension) {
  const card = document.createElement("article");
  card.className = "dimension";

  const head = document.createElement("div");
  head.className = "dimension-head";
  const title = document.createElement("h3");
  title.textContent = dimension.name;
  const score = document.createElement("span");
  score.className = "badge active";
  score.textContent = `${dimension.score} / 10`;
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
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Submit an item to see its Triage result.";
    els.triageResult.append(empty);
    return;
  }

  const summary = document.createElement("div");
  summary.className = "triage-summary";
  const aggregate = document.createElement("div");
  aggregate.className = "triage-aggregate";
  const score = document.createElement("strong");
  score.textContent = Number(result.aggregate_score).toFixed(1);
  const scoreLabel = document.createElement("span");
  scoreLabel.className = "muted";
  scoreLabel.textContent = " / 10 aggregate (unweighted)";
  aggregate.append(score, scoreLabel);
  const meta = document.createElement("p");
  meta.className = "muted";
  meta.textContent = `${result.title} · ${itemTypeLabel(result.item_type)} · Rubric Version #${result.rubric_version_id} · artifact ${result.artifact_ref} · ${formatDate(result.created_at)}`;
  summary.append(aggregate, meta);

  const badges = document.createElement("div");
  badges.className = "triage-badges";
  const formatBadge = document.createElement("span");
  if (result.format_adherence === null || result.format_adherence === undefined) {
    formatBadge.className = "badge";
    formatBadge.textContent = "Format Adherence: not applicable";
  } else {
    formatBadge.className = `badge ${result.format_adherence ? "active" : "fail"}`;
    formatBadge.textContent = `Format Adherence: ${result.format_adherence ? "Pass" : "Fail"}`;
  }
  const artifactBadge = document.createElement("span");
  artifactBadge.className = "badge";
  artifactBadge.textContent = `Artifact: ${result.artifact_ref}`;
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
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No Triage results saved yet.";
    els.triageHistory.append(empty);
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
    details.textContent = `${itemTypeLabel(result.item_type)} · ${Number(result.aggregate_score).toFixed(1)} / 10 · ${formatDate(result.created_at)}`;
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
  const showRubric = viewName !== "triage";
  els.rubricView.hidden = !showRubric;
  els.triageView.hidden = showRubric;
  for (const tab of document.querySelectorAll("[data-view]")) {
    const active = tab.dataset.view === (showRubric ? "rubric" : "triage");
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

function init() {
  els.alert = document.getElementById("alert");
  els.activeBadge = document.getElementById("active-badge");
  els.activeRubric = document.getElementById("active-rubric");
  els.versionsList = document.getElementById("versions-list");
  els.editorSection = document.getElementById("editor-section");
  els.editorDimensions = document.getElementById("editor-dimensions");
  els.rubricView = document.getElementById("rubric-view");
  els.triageView = document.getElementById("triage-view");
  els.triageRubricBadge = document.getElementById("triage-rubric-badge");
  els.triageForm = document.getElementById("triage-form");
  els.triageTitle = document.getElementById("triage-title");
  els.triageDescription = document.getElementById("triage-description");
  els.triageItemType = document.getElementById("triage-item-type");
  els.triageResult = document.getElementById("triage-result");
  els.triageHistory = document.getElementById("triage-history");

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

  loadRubric().catch(showError);
  loadTriage().catch(showError);
}

document.addEventListener("DOMContentLoaded", init);
