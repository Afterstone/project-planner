"use strict";

const ANCHOR_COUNT = 10;
const ITEM_TYPES = ["user_story", "bug", "incident", "change_request", "issue"];
const DEFAULT_PROFILE_SCORES = [3, 6, 9];

const state = {
  activeVersion: null,
  versions: [],
  editing: false,
  busy: false,
  triageResults: [],
  currentTriageId: null,
  generationRuns: [],
  generationItems: [],
  currentRunId: null,
  runStream: null,
  gradingRuns: [],
  gradingUngradedItems: [],
  currentGradingRunId: null,
  gradingRunStream: null,
  datasetExamples: [],
  selectionRuns: [],
  selectionRunExamples: {},
  experiments: [],
  experimentExamples: {},
  optimizationRuns: [],
  optimizationRunStreams: {},
  triageArtifacts: [],
  profileSignature: null,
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
    ensureSamplingProfiles();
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
  ensureSamplingProfiles();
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
  return String(value || "").replaceAll("_", " ");
}

function renderTriageRubricBadge() {
  if (!els.triageRubricBadge) return;
  if (!state.activeVersion) {
    applyBadge(els.triageRubricBadge, "No active Rubric Version");
    return;
  }
  applyBadge(els.triageRubricBadge, `Rubric Version v${state.activeVersion.version_number} active`, "active");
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

function renderGenerationRubricBadge() {
  if (!els.generationRubricBadge) return;
  if (!state.activeVersion) {
    applyBadge(els.generationRubricBadge, "No active Rubric Version");
    return;
  }
  applyBadge(els.generationRubricBadge, `Rubric Version v${state.activeVersion.version_number} active`, "active");
}

function itemTypeTitle(value) {
  const label = itemTypeLabel(value);
  return label ? label.charAt(0).toUpperCase() + label.slice(1) : label;
}

function initItemTypeMix() {
  if (!els.itemTypeMix) return;
  els.itemTypeMix.replaceChildren();
  for (const itemType of ITEM_TYPES) {
    const label = document.createElement("label");
    label.className = "mix-field";
    const name = document.createElement("span");
    name.textContent = itemTypeTitle(itemType);
    const input = document.createElement("input");
    input.type = "number";
    input.min = "0";
    input.step = "1";
    input.value = "1";
    input.required = true;
    input.dataset.itemType = itemType;
    label.append(name, input);
    els.itemTypeMix.append(label);
  }
}

function activeDimensionSignature(active) {
  return `${active.id}:${active.dimensions.map((dimension) => dimension.name).join("|")}`;
}

function updateProfileAggregate(card) {
  const target = card.querySelector(".profile-aggregate strong");
  if (!target) return;
  const scores = [...card.querySelectorAll("[data-dimension]")].map((input) => Number(input.value));
  if (scores.length === 0 || scores.some((score) => !Number.isInteger(score) || score < 1 || score > 10)) {
    target.textContent = "—";
    return;
  }
  target.textContent = formatAggregateScore(scores.reduce((total, score) => total + score, 0) / scores.length);
}

function createProfileCard(dimensions, scores = {}) {
  const card = document.createElement("article");
  card.className = "profile-card";
  card.dataset.profile = "true";

  const head = document.createElement("div");
  head.className = "editor-dimension-head";
  const heading = document.createElement("strong");
  heading.textContent = `Quality Profile ${els.qualityProfiles.querySelectorAll("[data-profile]").length + 1}`;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "remove-profile-button";
  remove.textContent = "Remove";
  remove.addEventListener("click", () => card.remove());
  head.append(heading, remove);

  const grid = document.createElement("div");
  grid.className = "profile-scores";
  for (const dimension of dimensions) {
    const label = document.createElement("label");
    label.textContent = dimension.name;
    const input = document.createElement("input");
    input.type = "number";
    input.min = "1";
    input.max = "10";
    input.step = "1";
    input.required = true;
    input.dataset.dimension = dimension.name;
    input.value = String(scores[dimension.name] ?? 5);
    input.addEventListener("input", () => updateProfileAggregate(card));
    label.append(input);
    grid.append(label);
  }

  const aggregate = document.createElement("p");
  aggregate.className = "muted profile-aggregate";
  aggregate.append("Aggregate target: ");
  const strong = document.createElement("strong");
  aggregate.append(strong, " / 10");

  card.append(head, grid, aggregate);
  updateProfileAggregate(card);
  return card;
}

function ensureSamplingProfiles() {
  if (!els.qualityProfiles) return;
  const active = state.activeVersion;
  if (!active) {
    state.profileSignature = null;
    els.qualityProfiles.replaceChildren(mutedMessage("Derive or activate a Rubric Version on the Rubric view before configuring Quality Profiles."));
    return;
  }
  const signature = activeDimensionSignature(active);
  if (state.profileSignature === signature && els.qualityProfiles.querySelector("[data-profile]")) return;
  state.profileSignature = signature;
  els.qualityProfiles.replaceChildren();
  for (const score of DEFAULT_PROFILE_SCORES) {
    const scores = {};
    for (const dimension of active.dimensions) {
      scores[dimension.name] = score;
    }
    els.qualityProfiles.append(createProfileCard(active.dimensions, scores));
  }
}

function addProfile() {
  if (!state.activeVersion) {
    showError(new ApiError("Derive or activate a Rubric Version on the Rubric view before adding a Quality Profile."));
    return;
  }
  els.qualityProfiles.append(createProfileCard(state.activeVersion.dimensions));
}

function collectSamplingPayload() {
  if (!state.activeVersion) {
    throw new ApiError("Derive or activate a Rubric Version on the Rubric view before starting generation.");
  }
  const count = Number(els.samplingCount.value);
  if (!Number.isInteger(count) || count < 1) {
    throw new ApiError("Sampling count must be a positive whole number.");
  }
  const itemTypes = {};
  for (const input of els.itemTypeMix.querySelectorAll("[data-item-type]")) {
    const weight = Number(input.value);
    if (!Number.isInteger(weight) || weight < 0) {
      throw new ApiError("Item Type mix weights must be whole numbers of 0 or more.");
    }
    if (weight > 0) itemTypes[input.dataset.itemType] = weight;
  }
  if (Object.keys(itemTypes).length === 0) {
    throw new ApiError("Include at least one Item Type with a positive mix weight.");
  }
  const topics = els.samplingTopics.value
    .split(/[\n,]/)
    .map((topic) => topic.trim())
    .filter(Boolean);
  if (topics.length === 0) {
    throw new ApiError("Provide at least one sampling topic.");
  }
  const qualityProfiles = [];
  for (const card of els.qualityProfiles.querySelectorAll("[data-profile]")) {
    const targets = {};
    for (const input of card.querySelectorAll("[data-dimension]")) {
      const score = Number(input.value);
      if (!Number.isInteger(score) || score < 1 || score > 10) {
        throw new ApiError(`Quality Profile target for ${input.dataset.dimension} must be a whole number from 1 to 10.`);
      }
      targets[input.dataset.dimension] = score;
    }
    qualityProfiles.push({ targets });
  }
  if (qualityProfiles.length === 0) {
    throw new ApiError("Add at least one Quality Profile.");
  }
  return { count, item_types: itemTypes, topics, quality_profiles: qualityProfiles };
}

function upsertRun(run) {
  const index = state.generationRuns.findIndex((candidate) => candidate.id === run.id);
  if (index === -1) {
    state.generationRuns = [...state.generationRuns, run];
    return;
  }
  const next = [...state.generationRuns];
  next[index] = run;
  state.generationRuns = next;
}

function runStatusVariant(status) {
  if (status === "completed") return "active";
  if (status === "failed") return "fail";
  return "";
}

function runStatusLabel(status) {
  const label = String(status || "");
  return label ? label.charAt(0).toUpperCase() + label.slice(1) : label;
}

function isActiveRunStatus(status) {
  return status === "pending" || status === "running";
}

function renderRunDetails(run, emptyMessage) {
  const fragment = document.createDocumentFragment();
  if (!run) {
    fragment.append(mutedMessage(emptyMessage));
    return fragment;
  }
  const progress = run.progress || { completed: 0, total: run.total || 0 };
  const total = Number(progress.total || 0);
  const completed = Number(progress.completed || 0);
  const percent = total > 0 ? Math.round((completed / total) * 100) : run.status === "completed" ? 100 : 0;

  const summary = document.createElement("div");
  summary.className = "triage-summary";
  const meta = mutedMessage(
    `Run #${run.id} · ${runStatusLabel(run.status)} · ${completed} / ${total} items · created ${formatDate(run.created_at)}`,
  );
  const timing = [];
  if (run.started_at) timing.push(`started ${formatDate(run.started_at)}`);
  if (run.finished_at) timing.push(`finished ${formatDate(run.finished_at)}`);
  if (timing.length > 0) meta.textContent += ` · ${timing.join(" · ")}`;

  const bar = document.createElement("div");
  bar.className = "run-progress";
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", String(total));
  bar.setAttribute("aria-valuenow", String(completed));
  const fill = document.createElement("div");
  fill.className = "run-progress-bar";
  fill.style.width = `${percent}%`;
  bar.append(fill);
  summary.append(meta, bar);
  fragment.append(summary);

  if (run.error) {
    const error = document.createElement("div");
    error.className = "run-error";
    const label = document.createElement("strong");
    label.textContent = "Run error: ";
    error.append(label, document.createTextNode(run.error));
    fragment.append(error);
  }
  return fragment;
}

function renderGenerationRun() {
  if (!els.generationRun) return;
  const run = state.generationRuns.find((candidate) => candidate.id === state.currentRunId);
  if (!run) {
    applyBadge(els.runStatusBadge, "No Run");
  } else {
    applyBadge(els.runStatusBadge, runStatusLabel(run.status), runStatusVariant(run.status));
  }
  els.generationRun.replaceChildren(renderRunDetails(run, "Start a generation Run to see live progress here."));
}

function renderRunHistory() {
  if (!els.runHistory) return;
  els.runHistory.replaceChildren();
  if (state.generationRuns.length === 0) return;
  for (const run of [...state.generationRuns].reverse()) {
    const row = document.createElement("div");
    row.className = "version-row";

    const meta = document.createElement("div");
    meta.className = "version-meta";
    const name = document.createElement("strong");
    name.textContent = `Run #${run.id}`;
    const progress = run.progress || { completed: 0, total: run.total || 0 };
    const details = document.createElement("span");
    details.className = "version-dimensions";
    details.textContent = `${progress.completed} / ${progress.total} · ${formatDate(run.created_at)}`;
    meta.append(name, createBadge(runStatusLabel(run.status), runStatusVariant(run.status)), details);

    const actions = document.createElement("div");
    actions.className = "actions";
    const view = document.createElement("button");
    view.type = "button";
    view.textContent = run.id === state.currentRunId ? "Viewing" : "View";
    view.addEventListener("click", () => {
      state.currentRunId = run.id;
      renderGenerationRun();
      renderRunHistory();
      renderGenerationItems();
      if (isActiveRunStatus(run.status)) attachRunStream(run.id);
    });
    actions.append(view);

    row.append(meta, actions);
    els.runHistory.append(row);
  }
}

function visibleGenerationItems() {
  const items = state.generationItems || [];
  if (state.currentRunId === null) return items;
  return items.filter((item) => item.generation_run_id === state.currentRunId);
}

function renderGenerationItems() {
  if (!els.generationItems) return;
  els.generationItems.replaceChildren();
  const items = visibleGenerationItems();
  applyBadge(els.itemCountBadge, `${items.length} item${items.length === 1 ? "" : "s"}`);
  if (items.length === 0) {
    els.generationItems.append(mutedMessage("No Synthetic Project Board Items yet."));
    return;
  }
  for (const item of [...items].reverse()) {
    const card = document.createElement("article");
    card.className = "synthetic-item";

    const head = document.createElement("div");
    head.className = "dimension-head";
    const title = document.createElement("h3");
    title.textContent = item.title;
    head.append(title, createBadge(itemTypeTitle(item.item_type)));

    const description = document.createElement("p");
    description.className = "synthetic-description";
    description.textContent = item.description;

    const profile = item.target_quality_profile;
    const profileParts = profile
      ? Object.entries(profile.targets)
          .map(([name, score]) => `${name}: ${score}/10`)
          .join(", ")
      : "—";
    const aggregate = profile ? `${formatAggregateScore(profile.aggregate_target)}/10` : "—";
    const metadata = item.provenance_metadata || {};
    const context = metadata.sampling_context || {};
    const target = context.target || {};
    const meta = mutedMessage(
      `Target Quality Profile: ${profileParts} · Aggregate target: ${aggregate} · Rubric Version #${item.rubric_version_id} · Provenance: ${item.provenance} · Generator: ${metadata.generator_model || "unknown"} · Strategy: ${context.strategy || "unknown"} · Topic: ${target.topic || "—"} · Run #${item.generation_run_id}`,
    );
    meta.classList.add("synthetic-meta");

    const badges = document.createElement("div");
    badges.className = "triage-badges";
    badges.append(createBadge(`Item Type: ${itemTypeTitle(item.item_type)}`), createBadge(`Run #${item.generation_run_id}`));

    card.append(head, description, meta, badges);
    els.generationItems.append(card);
  }
}

function closeRunStream() {
  if (state.runStream) {
    state.runStream.close();
    state.runStream = null;
  }
}

function attachRunStream(runId) {
  closeRunStream();
  if (typeof EventSource === "undefined") return;
  const stream = new EventSource(apiUrl(`api/generation/runs/${runId}/stream`));
  state.runStream = stream;

  const updateRunFromEvent = (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch {
      return null;
    }
    if (payload && payload.run) {
      upsertRun(payload.run);
      if (state.currentRunId === null) state.currentRunId = payload.run.id;
      renderGenerationRun();
      renderRunHistory();
    }
    return payload;
  };

  stream.addEventListener("progress", (event) => {
    const payload = updateRunFromEvent(event);
    if (!payload || !payload.run) return;
    loadGeneration({ resumeStream: false }).catch(showError);
  });
  stream.addEventListener("done", (event) => {
    updateRunFromEvent(event);
    closeRunStream();
    loadGeneration({ resumeStream: false }).catch(showError);
    loadGrading({ resumeStream: false }).catch(showError);
  });
  stream.addEventListener("failed", (event) => {
    const payload = updateRunFromEvent(event);
    if (payload && payload.error) {
      showError(new ApiError(payload.error.message, payload.error.hint, payload.error.code));
    }
    closeRunStream();
    loadGeneration({ resumeStream: false }).catch(showError);
  });
}

async function loadGeneration(options = {}) {
  const { resumeStream = true } = options;
  const data = await requestJson("api/generation");
  state.generationRuns = data.runs || [];
  state.generationItems = data.items || [];
  if (state.currentRunId === null || !state.generationRuns.some((run) => run.id === state.currentRunId)) {
    state.currentRunId = state.generationRuns.length > 0 ? state.generationRuns[state.generationRuns.length - 1].id : null;
  }
  renderGenerationRun();
  renderRunHistory();
  renderGenerationItems();
  const run = state.generationRuns.find((candidate) => candidate.id === state.currentRunId);
  if (resumeStream && run && isActiveRunStatus(run.status)) {
    attachRunStream(run.id);
  }
}

async function submitSampling(event) {
  event.preventDefault();
  clearError();
  let payload;
  try {
    payload = collectSamplingPayload();
  } catch (error) {
    showError(error);
    return;
  }
  setBusy(true);
  try {
    const data = await requestJson("api/generation/runs", { method: "POST", body: JSON.stringify(payload) });
    const run = data.run;
    upsertRun(run);
    state.currentRunId = run.id;
    renderGenerationRun();
    renderRunHistory();
    attachRunStream(run.id);
    await loadGeneration({ resumeStream: false });
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

function upsertGradingRun(run) {
  const index = state.gradingRuns.findIndex((candidate) => candidate.id === run.id);
  if (index === -1) {
    state.gradingRuns = [...state.gradingRuns, run];
    return;
  }
  const next = [...state.gradingRuns];
  next[index] = run;
  state.gradingRuns = next;
}

function renderUngradedCount() {
  if (!els.ungradedCountBadge) return;
  const count = (state.gradingUngradedItems || []).length;
  applyBadge(els.ungradedCountBadge, `${count} ungraded item${count === 1 ? "" : "s"}`);
}

function renderGradingRun() {
  if (!els.gradingRun) return;
  const run = state.gradingRuns.find((candidate) => candidate.id === state.currentGradingRunId);
  if (!run) {
    applyBadge(els.gradingRunStatusBadge, "No Run");
  } else {
    applyBadge(els.gradingRunStatusBadge, runStatusLabel(run.status), runStatusVariant(run.status));
  }
  els.gradingRun.replaceChildren(renderRunDetails(run, "Start a grading Run to grade ungraded Synthetic Project Board Items."));
}

function renderGradingRunHistory() {
  if (!els.gradingRunHistory) return;
  els.gradingRunHistory.replaceChildren();
  if (state.gradingRuns.length === 0) return;
  for (const run of [...state.gradingRuns].reverse()) {
    const row = document.createElement("div");
    row.className = "version-row";

    const meta = document.createElement("div");
    meta.className = "version-meta";
    const name = document.createElement("strong");
    name.textContent = `Run #${run.id}`;
    const progress = run.progress || { completed: 0, total: run.total || 0 };
    const details = document.createElement("span");
    details.className = "version-dimensions";
    details.textContent = `${progress.completed} / ${progress.total} · ${formatDate(run.created_at)}`;
    meta.append(name, createBadge(runStatusLabel(run.status), runStatusVariant(run.status)), details);

    const actions = document.createElement("div");
    actions.className = "actions";
    const view = document.createElement("button");
    view.type = "button";
    view.textContent = run.id === state.currentGradingRunId ? "Viewing" : "View";
    view.addEventListener("click", () => {
      state.currentGradingRunId = run.id;
      renderGradingRun();
      renderGradingRunHistory();
      if (isActiveRunStatus(run.status)) attachGradingStream(run.id);
    });
    actions.append(view);

    row.append(meta, actions);
    els.gradingRunHistory.append(row);
  }
}

function closeGradingRunStream() {
  if (state.gradingRunStream) {
    state.gradingRunStream.close();
    state.gradingRunStream = null;
  }
}

function attachGradingStream(runId) {
  closeGradingRunStream();
  if (typeof EventSource === "undefined") return;
  const stream = new EventSource(apiUrl(`api/grading/runs/${runId}/stream`));
  state.gradingRunStream = stream;

  const updateRunFromEvent = (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch {
      return null;
    }
    if (payload && payload.run) {
      upsertGradingRun(payload.run);
      if (state.currentGradingRunId === null) state.currentGradingRunId = payload.run.id;
      renderGradingRun();
      renderGradingRunHistory();
    }
    return payload;
  };

  stream.addEventListener("progress", (event) => {
    updateRunFromEvent(event);
  });
  stream.addEventListener("done", (event) => {
    updateRunFromEvent(event);
    closeGradingRunStream();
    loadGrading({ resumeStream: false }).catch(showError);
    loadDataset().catch(showError);
  });
  stream.addEventListener("failed", (event) => {
    const payload = updateRunFromEvent(event);
    if (payload && payload.error) {
      showError(new ApiError(payload.error.message, payload.error.hint, payload.error.code));
    }
    closeGradingRunStream();
    loadGrading({ resumeStream: false }).catch(showError);
    loadDataset().catch(showError);
  });
}

async function loadGrading(options = {}) {
  const { resumeStream = true } = options;
  const data = await requestJson("api/grading");
  state.gradingRuns = data.runs || [];
  state.gradingUngradedItems = data.ungraded_items || [];
  if (
    state.currentGradingRunId === null ||
    !state.gradingRuns.some((run) => run.id === state.currentGradingRunId)
  ) {
    state.currentGradingRunId =
      state.gradingRuns.length > 0 ? state.gradingRuns[state.gradingRuns.length - 1].id : null;
  }
  renderGradingRun();
  renderGradingRunHistory();
  renderUngradedCount();
  const run = state.gradingRuns.find((candidate) => candidate.id === state.currentGradingRunId);
  if (resumeStream && run && isActiveRunStatus(run.status)) {
    attachGradingStream(run.id);
  }
}

async function startGradingRun() {
  clearError();
  setBusy(true);
  try {
    const data = await requestJson("api/grading/runs", { method: "POST" });
    const run = data.run;
    upsertGradingRun(run);
    state.currentGradingRunId = run.id;
    renderGradingRun();
    renderGradingRunHistory();
    attachGradingStream(run.id);
    await loadGrading({ resumeStream: false });
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

function qualityBandLabel(value) {
  const label = String(value || "");
  return label ? label.charAt(0).toUpperCase() + label.slice(1) : "Unknown";
}

function renderDatasetRubricOptions() {
  if (!els.datasetFilterRubricVersion) return;
  const current = els.datasetFilterRubricVersion.value;
  els.datasetFilterRubricVersion.replaceChildren();
  const all = document.createElement("option");
  all.value = "";
  all.textContent = "All Rubric Versions";
  els.datasetFilterRubricVersion.append(all);
  for (const version of [...(state.versions || [])].reverse()) {
    const option = document.createElement("option");
    option.value = String(version.id);
    option.textContent = `v${version.version_number}${version.is_active ? " (active)" : ""}`;
    els.datasetFilterRubricVersion.append(option);
  }
  if (current && [...els.datasetFilterRubricVersion.options].some((option) => option.value === current)) {
    els.datasetFilterRubricVersion.value = current;
  }
}

function buildDatasetQuery() {
  const params = new URLSearchParams();
  const itemType = els.datasetFilterItemType ? els.datasetFilterItemType.value : "";
  const rubricVersionId = els.datasetFilterRubricVersion ? els.datasetFilterRubricVersion.value : "";
  const qualityBand = els.datasetFilterQualityBand ? els.datasetFilterQualityBand.value : "";
  const disagreement = els.datasetFilterDisagreement ? els.datasetFilterDisagreement.value : "";
  if (itemType) params.set("item_type", itemType);
  if (rubricVersionId) params.set("rubric_version_id", rubricVersionId);
  if (qualityBand) params.set("quality_band", qualityBand);
  if (disagreement) params.set("disagreement", disagreement);
  const query = params.toString();
  return query ? `?${query}` : "";
}

function datasetDimensionRow(dimension, targetProfile) {
  const row = document.createElement("tr");
  const name = document.createElement("th");
  name.scope = "row";
  name.textContent = dimension.name;
  const targetScore = targetProfile && targetProfile.targets ? targetProfile.targets[dimension.name] : undefined;
  const target = document.createElement("td");
  target.textContent = targetScore === undefined ? "—" : `${targetScore} / 10`;
  const grade = document.createElement("td");
  grade.textContent = `${dimension.score} / 10`;
  const feedback = document.createElement("td");
  feedback.textContent = dimension.feedback || "No feedback provided.";
  row.append(name, target, grade, feedback);
  return row;
}

function experimentSplitSignature(experiment) {
  return experiment.split_signature || "";
}

function experimentLabel(experiment) {
  return experiment.name ? `${experiment.name} (#${experiment.id})` : `Experiment #${experiment.id}`;
}

function itemSplitMemberships(itemId) {
  const memberships = [];
  for (const experiment of state.experiments || []) {
    if ((experiment.train_item_ids || []).includes(itemId)) {
      memberships.push({ experiment, split: "train" });
    } else if ((experiment.validation_item_ids || []).includes(itemId)) {
      memberships.push({ experiment, split: "validation" });
    } else if ((experiment.test_item_ids || []).includes(itemId)) {
      memberships.push({ experiment, split: "test" });
    }
  }
  return memberships;
}

function renderSelectionRuns() {
  if (!els.selectionRunsList) return;
  els.selectionRunsList.replaceChildren();
  const runs = state.selectionRuns || [];
  if (runs.length === 0) {
    els.selectionRunsList.append(mutedMessage("No selection runs yet."));
    return;
  }
  for (const run of [...runs].reverse()) {
    const card = document.createElement("article");
    card.className = "synthetic-item";
    const head = document.createElement("div");
    head.className = "dimension-head";
    const title = document.createElement("h3");
    title.textContent = `Selection run #${run.id} · ${run.strategy}`;
    head.append(title, createBadge(`${run.selected_item_ids.length} selected`));
    const summary = document.createElement("p");
    summary.className = "muted synthetic-meta";
    summary.textContent = `Considered ${run.considered_item_ids.length} examples · seed ${run.seed} · ${formatDate(run.created_at)}`;
    const criteria = document.createElement("pre");
    criteria.className = "synthetic-description";
    criteria.textContent = JSON.stringify(run.criteria || {}, null, 2);
    const ids = document.createElement("p");
    ids.className = "muted synthetic-meta";
    ids.textContent = `Selected item IDs: ${run.selected_item_ids.length ? run.selected_item_ids.join(", ") : "none"}`;
    const examples = state.selectionRunExamples[run.id] || [];
    const selected = document.createElement("p");
    selected.className = "muted synthetic-meta";
    selected.textContent = `Selected Training Examples: ${
      examples.length ? examples.map((example) => `${example.item.title} (#${example.item.id})`).join(", ") : "none"
    }`;
    card.append(head, summary, criteria, ids, selected);
    els.selectionRunsList.append(card);
  }
}

function comparabilityText(experiment, experiments) {
  const others = experiments.filter((candidate) => candidate.id !== experiment.id);
  if (others.length === 0) return "No other Experiment to compare splits with yet.";
  const signature = experimentSplitSignature(experiment);
  const same = others.filter((candidate) => experimentSplitSignature(candidate) === signature);
  const different = others.filter((candidate) => experimentSplitSignature(candidate) !== signature);
  if (different.length === 0) {
    return `Comparable split with ${same.map(experimentLabel).join(", ")}.`;
  }
  if (same.length === 0) {
    return `Different split from ${different.map(experimentLabel).join(", ")} — metrics are not directly comparable.`;
  }
  return `Comparable split with ${same.map(experimentLabel).join(", ")}; different split from ${different.map(experimentLabel).join(", ")} — not directly comparable.`;
}

function formatMetricValue(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(3);
  return String(value);
}

function renderExperimentMetrics(experiment) {
  const metrics = experiment.metrics || {};
  const container = document.createElement("div");
  container.className = "experiment-metrics";
  const splitNames = ["validation", "test"];
  let rendered = false;
  for (const splitName of splitNames) {
    const split = metrics[splitName];
    if (!split || typeof split !== "object") continue;
    rendered = true;
    const perDimension = split.per_dimension_mae || {};
    const maeParts = Object.entries(perDimension).map(([name, value]) => `${name} ${formatMetricValue(value)}`);
    const summary = document.createElement("p");
    summary.className = "muted synthetic-meta";
    summary.textContent = `${splitName === "validation" ? "Validation" : "Test"} (${split.example_count ?? 0} examples) · per-dimension MAE: ${
      maeParts.length ? maeParts.join(", ") : "—"
    } · mean MAE: ${formatMetricValue(split.mean_mae)} · rank correlation: ${formatMetricValue(split.rank_correlation)} · Format Adherence accuracy: ${formatMetricValue(split.format_adherence_accuracy)}`;
    container.append(summary);
    const feedback = Array.isArray(split.feedback) ? split.feedback : [];
    if (feedback.length > 0) {
      const details = document.createElement("details");
      const detailsSummary = document.createElement("summary");
      detailsSummary.textContent = `${splitName === "validation" ? "Validation" : "Test"} textual feedback (stored, not automatically scored)`;
      const list = document.createElement("ul");
      for (const record of feedback) {
        const entry = document.createElement("li");
        const dimensionText = (record.dimensions || [])
          .map((dimension) => `${dimension.name}: ${dimension.score}/10 (grade ${dimension.grade_score}) — ${dimension.feedback || "No feedback"}`)
          .join(" | ");
        entry.textContent = `${record.title || `Item #${record.item_id}`}: ${dimensionText}`;
        list.append(entry);
      }
      details.append(detailsSummary, list);
      container.append(details);
    }
  }
  if (!rendered) {
    const empty = document.createElement("p");
    empty.className = "muted synthetic-meta";
    empty.textContent = "No optimization metrics yet. Start an optimization Run to evaluate this Experiment on its validation and test splits.";
    container.append(empty);
  }
  return container;
}

function renderArtifactMetadata(experiment) {
  const metadata = experiment.artifact_metadata;
  if (!metadata) return null;
  const dimensions = (metadata.dimensions || []).map((dimension) => `${dimension.name} (${dimension.demo_count} demos)`).join(", ");
  const trainedAt = metadata.metadata && metadata.metadata.trained_at ? formatDate(metadata.metadata.trained_at) : "—";
  const info = document.createElement("p");
  info.className = "muted synthetic-meta artifact-metadata";
  info.textContent = `Triager artifact: ${metadata.ref || experiment.triager_artifact || "—"} · optimizer ${metadata.optimizer || "—"} · schema v${
    metadata.schema_version ?? "—"
  } · Rubric Version #${metadata.rubric_version_id ?? "—"} · dimensions: ${dimensions || "—"} · trained ${trainedAt}`;
  return info;
}

function experimentOptimizationRuns(experimentId) {
  return (state.optimizationRuns || []).filter((run) => (run.config || {}).experiment_id === experimentId);
}

function renderExperimentOptimizationStatus(experiment) {
  const runs = experimentOptimizationRuns(experiment.id);
  const container = document.createElement("div");
  container.className = "experiment-optimization";
  const header = document.createElement("div");
  header.className = "dimension-head";
  const label = document.createElement("span");
  const latest = runs.length > 0 ? runs[runs.length - 1] : null;
  label.textContent = latest
    ? `Latest optimization Run #${latest.id}: ${runStatusLabel(latest.status)} · ${
        (latest.progress && latest.progress.completed) || 0
      } / ${(latest.progress && latest.progress.total) || 0}`
    : "No optimization Runs yet";
  header.append(label);
  if (latest) header.append(createBadge(runStatusLabel(latest.status), runStatusVariant(latest.status)));
  container.append(header);
  if (latest && latest.error) {
    const error = document.createElement("p");
    error.className = "muted synthetic-meta";
    error.textContent = `Optimization error: ${latest.error}`;
    container.append(error);
  }
  const actions = document.createElement("div");
  actions.className = "actions";
  const optimize = document.createElement("button");
  optimize.type = "button";
  optimize.textContent = latest && isActiveRunStatus(latest.status) ? "Optimization running…" : "Run optimization";
  optimize.disabled = Boolean(latest && isActiveRunStatus(latest.status));
  optimize.addEventListener("click", () => startOptimization(experiment.id));
  actions.append(optimize);
  container.append(actions);
  return container;
}

function renderExperiments() {
  if (!els.experimentsList) return;
  els.experimentsList.replaceChildren();
  const experiments = state.experiments || [];
  const signatures = new Set(experiments.map(experimentSplitSignature));
  if (els.experimentsComparability) {
    els.experimentsComparability.textContent =
      experiments.length < 2
        ? "Split comparability appears once two Experiments exist."
        : signatures.size === 1
          ? "All Experiments share the same resolved split membership and are directly comparable."
          : "Some Experiments use different splits; metrics are only directly comparable between Experiments with matching split membership.";
  }
  if (experiments.length === 0) {
    els.experimentsList.append(mutedMessage("No Experiments yet."));
    return;
  }
  for (const experiment of [...experiments].reverse()) {
    const card = document.createElement("article");
    card.className = "synthetic-item experiment-card";
    const head = document.createElement("div");
    head.className = "dimension-head";
    const title = document.createElement("h3");
    title.textContent = experimentLabel(experiment);
    head.append(title, createBadge(`seed ${experiment.seed}`));
    const summary = document.createElement("p");
    summary.className = "muted synthetic-meta";
    const splitCriteria = experiment.split_criteria || {};
    summary.textContent = `Train ${experiment.train_item_ids.length} · Validation ${experiment.validation_item_ids.length} · Test ${experiment.test_item_ids.length} · Ratios ${splitCriteria.train_ratio ?? "—"}/${splitCriteria.validation_ratio ?? "—"}/${splitCriteria.test_ratio ?? "—"} · Selection run #${experiment.selection_run_id ?? "—"} · ${formatDate(experiment.created_at)}`;
    const comparability = document.createElement("p");
    comparability.className = "muted synthetic-meta";
    comparability.textContent = comparabilityText(experiment, experiments);
    const splitIds = document.createElement("p");
    splitIds.className = "muted synthetic-meta";
    splitIds.textContent = `Train IDs: ${experiment.train_item_ids.join(", ") || "none"} · Validation IDs: ${experiment.validation_item_ids.join(", ") || "none"} · Test IDs: ${experiment.test_item_ids.join(", ") || "none"}`;
    const examples = state.experimentExamples[experiment.id] || [];
    const selected = document.createElement("p");
    selected.className = "muted synthetic-meta";
    selected.textContent = `Selected Training Examples: ${
      examples.length
        ? examples.map((example) => `${example.item.title} (#${example.item.id}, ${example.split || "unassigned"})`).join(", ")
        : "none"
    }`;
    const criteria = document.createElement("pre");
    criteria.className = "synthetic-description";
    criteria.textContent = JSON.stringify(
      { selection: experiment.selection_criteria, split: experiment.split_criteria, optimizer: experiment.optimizer_settings },
      null,
      2,
    );
    card.append(
      head,
      summary,
      comparability,
      splitIds,
      selected,
      criteria,
      renderExperimentOptimizationStatus(experiment),
      renderExperimentMetrics(experiment),
    );
    const artifactMetadata = renderArtifactMetadata(experiment);
    if (artifactMetadata) card.append(artifactMetadata);
    els.experimentsList.append(card);
  }
}

function closeOptimizationRunStream(runId) {
  const stream = state.optimizationRunStreams[runId];
  if (stream) {
    stream.close();
    delete state.optimizationRunStreams[runId];
  }
}

function attachOptimizationStream(runId) {
  if (typeof EventSource === "undefined") return;
  if (state.optimizationRunStreams[runId]) return;
  const stream = new EventSource(apiUrl(`api/optimization-runs/${runId}/stream`));
  state.optimizationRunStreams[runId] = stream;

  const updateRunFromEvent = (event) => {
    let payload;
    try {
      payload = JSON.parse(event.data);
    } catch {
      return null;
    }
    if (payload && payload.run) {
      const nextRuns = (state.optimizationRuns || []).filter((run) => run.id !== payload.run.id);
      state.optimizationRuns = [...nextRuns, payload.run];
      renderExperiments();
    }
    return payload;
  };

  stream.addEventListener("progress", (event) => {
    updateRunFromEvent(event);
  });
  stream.addEventListener("done", (event) => {
    updateRunFromEvent(event);
    closeOptimizationRunStream(runId);
    loadExperiments().catch(showError);
    loadTriageArtifacts().catch(showError);
  });
  stream.addEventListener("failed", (event) => {
    const payload = updateRunFromEvent(event);
    if (payload && payload.error) {
      showError(new ApiError(payload.error.message, payload.error.hint, payload.error.code));
    }
    closeOptimizationRunStream(runId);
    loadExperiments().catch(showError);
  });
}

async function startOptimization(experimentId) {
  clearError();
  setBusy(true);
  try {
    const data = await requestJson(`api/experiments/${experimentId}/optimization-runs`, {
      method: "POST",
      body: JSON.stringify({}),
    });
    const run = data.run;
    state.optimizationRuns = [...(state.optimizationRuns || []).filter((candidate) => candidate.id !== run.id), run];
    renderExperiments();
    attachOptimizationStream(run.id);
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

async function loadExperiments() {
  const [experimentData, selectionData, optimizationData] = await Promise.all([
    requestJson("api/experiments"),
    requestJson("api/selection-runs"),
    requestJson("api/optimization-runs"),
  ]);
  state.experiments = experimentData.experiments || [];
  state.selectionRuns = selectionData.selection_runs || [];
  state.optimizationRuns = optimizationData.runs || [];
  const [selectionExamplePairs, experimentExamplePairs] = await Promise.all([
    Promise.all(
      state.selectionRuns.map(async (run) => [run.id, (await requestJson(`api/selection-runs/${run.id}/examples`)).examples || []]),
    ),
    Promise.all(
      state.experiments.map(async (experiment) => [experiment.id, (await requestJson(`api/experiments/${experiment.id}/examples`)).examples || []]),
    ),
  ]);
  state.selectionRunExamples = Object.fromEntries(selectionExamplePairs);
  state.experimentExamples = Object.fromEntries(experimentExamplePairs);
  renderExperiments();
  renderSelectionRuns();
  renderDataset();
  for (const run of state.optimizationRuns) {
    if (isActiveRunStatus(run.status)) attachOptimizationStream(run.id);
  }
}

function optionalPositiveInteger(input) {
  if (!input || input.value.trim() === "") return null;
  const value = Number(input.value);
  if (!Number.isInteger(value) || value <= 0) {
    throw new ApiError(`Value for ${input.name || "field"} must be a positive whole number.`);
  }
  return value;
}

function commaList(input) {
  if (!input || !input.value.trim()) return null;
  const values = input.value
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
  return values.length ? values : null;
}

function selectionPayloadFromForm() {
  const tolerance = Number(els.selectionTolerance.value);
  if (!Number.isFinite(tolerance) || tolerance < 0) {
    throw new ApiError("Disagreement tolerance must be a finite number of 0 or greater.");
  }
  return {
    strategy: els.selectionStrategy.value || null,
    tolerance,
    seed: Number(els.selectionSeed.value || 0),
    item_types: commaList(els.selectionItemTypes),
    quality_bands: commaList(els.selectionQualityBands),
    balance: els.selectionBalance.checked,
    exclude_format_failures: els.selectionExcludeFormatFailures.checked,
    max_per_cell: optionalPositiveInteger(els.selectionMaxPerCell),
    max_per_item_type: optionalPositiveInteger(els.selectionMaxPerItemType),
    max_per_quality_band: optionalPositiveInteger(els.selectionMaxPerBand),
    max_total: optionalPositiveInteger(els.selectionMaxTotal),
  };
}

async function runSelection() {
  clearError();
  setBusy(true);
  try {
    await requestJson("api/selection-runs", {
      method: "POST",
      body: JSON.stringify(selectionPayloadFromForm()),
    });
    await loadExperiments();
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

async function createExperiment(event) {
  event.preventDefault();
  clearError();
  setBusy(true);
  try {
    let optimizerSettings = {};
    const rawOptimizer = els.experimentOptimizerSettings.value.trim();
    if (rawOptimizer) {
      try {
        optimizerSettings = JSON.parse(rawOptimizer);
      } catch {
        throw new ApiError("Optimizer settings must be valid JSON.");
      }
    }
    const stratifyBy = [];
    if (els.splitStratifyItemType.checked) stratifyBy.push("item_type");
    if (els.splitStratifyQualityBand.checked) stratifyBy.push("quality_band");
    const payload = {
      name: els.experimentName.value.trim() || null,
      selection: selectionPayloadFromForm(),
      split: {
        train_ratio: Number(els.splitTrainRatio.value),
        validation_ratio: Number(els.splitValidationRatio.value),
        test_ratio: Number(els.splitTestRatio.value),
        stratify_by: stratifyBy,
      },
      seed: Number(els.experimentSeed.value || 0),
      optimizer_settings: optimizerSettings,
    };
    await requestJson("api/experiments", { method: "POST", body: JSON.stringify(payload) });
    await loadExperiments();
  } catch (error) {
    showError(error);
  } finally {
    setBusy(false);
  }
}

function renderDataset() {
  if (!els.datasetExamples) return;
  els.datasetExamples.replaceChildren();
  const examples = state.datasetExamples || [];
  applyBadge(els.datasetCountBadge, `${examples.length} example${examples.length === 1 ? "" : "s"}`);
  if (examples.length === 0) {
    els.datasetExamples.append(
      mutedMessage("No graded Synthetic Project Board Items match these filters. Start a grading Run on the Generate/grade view."),
    );
    return;
  }
  for (const example of [...examples].reverse()) {
    const item = example.item;
    const grading = example.grading;
    const card = document.createElement("article");
    card.className = "synthetic-item dataset-example";

    const head = document.createElement("div");
    head.className = "dimension-head";
    const title = document.createElement("h3");
    title.textContent = item.title;
    head.append(title, createBadge(itemTypeTitle(item.item_type)));

    const description = document.createElement("p");
    description.className = "synthetic-description";
    description.textContent = item.description;

    const badges = document.createElement("div");
    badges.className = "triage-badges";
    badges.append(
      createBadge(`Rubric Version #${item.rubric_version_id}`),
      createBadge(`Quality band: ${qualityBandLabel(example.quality_band)}`, example.quality_band === "high" ? "active" : ""),
    );
    if (example.target_grade_disagreement === null || example.target_grade_disagreement === undefined) {
      badges.append(createBadge("Target–grade: no target"));
    } else if (example.target_grade_disagreement) {
      badges.append(createBadge("Target–grade disagreement", "fail"));
    } else {
      badges.append(createBadge("Target–grade aligned", "active"));
    }
    const formatBadge =
      grading.format_adherence === null || grading.format_adherence === undefined
        ? createBadge("Format Adherence: not applicable")
        : createBadge(`Format Adherence: ${grading.format_adherence ? "Pass" : "Fail"}`, grading.format_adherence ? "active" : "fail");
    badges.append(formatBadge);
    for (const membership of itemSplitMemberships(item.id)) {
      badges.append(
        createBadge(
          `${experimentLabel(membership.experiment)} · ${membership.split} split`,
          membership.split === "train" ? "active" : "",
        ),
      );
    }

    const comparison = document.createElement("p");
    comparison.className = "muted synthetic-meta";
    const targetText =
      example.aggregate_target === null || example.aggregate_target === undefined
        ? "—"
        : `${formatAggregateScore(example.aggregate_target)} / 10`;
    const deltaText =
      example.target_grade_delta === null || example.target_grade_delta === undefined
        ? "—"
        : `${example.target_grade_delta >= 0 ? "+" : ""}${formatAggregateScore(example.target_grade_delta)}`;
    comparison.textContent = `Target aggregate: ${targetText} · Grade aggregate: ${formatAggregateScore(example.aggregate_grade)} / 10 · Delta (grade − target): ${deltaText} · Grading Run #${grading.grading_run_id ?? "—"}`;

    const table = document.createElement("table");
    table.className = "anchors dataset-dimension-table";
    const tableHead = document.createElement("thead");
    tableHead.innerHTML = "<tr><th>Dimension</th><th>Target</th><th>Grade</th><th>Feedback</th></tr>";
    table.append(tableHead);
    const tbody = document.createElement("tbody");
    for (const dimension of grading.dimensions || []) {
      tbody.append(datasetDimensionRow(dimension, item.target_quality_profile));
    }
    table.append(tbody);

    card.append(head, description, comparison, badges, table);
    els.datasetExamples.append(card);
  }
}

async function loadDataset() {
  const query = buildDatasetQuery();
  const data = await requestJson(`api/dataset${query}`);
  state.datasetExamples = data.examples || [];
  renderDataset();
}

async function submitDatasetFilters(event) {
  event.preventDefault();
  clearError();
  try {
    await loadDataset();
  } catch (error) {
    showError(error);
  }
}

function switchView(viewName) {
  const normalized = ["rubric", "generate", "dataset", "triage"].includes(viewName) ? viewName : "rubric";
  els.rubricView.hidden = normalized !== "rubric";
  els.generateView.hidden = normalized !== "generate";
  els.datasetView.hidden = normalized !== "dataset";
  els.triageView.hidden = normalized !== "triage";
  if (normalized === "generate") {
    ensureSamplingProfiles();
    loadGrading().catch(showError);
  }
  if (normalized === "triage") {
    loadTriageArtifacts().catch(showError);
  }
  if (normalized === "dataset") {
    renderDatasetRubricOptions();
    loadExperiments().catch(showError);
    loadDataset().catch(showError);
  }
  for (const tab of document.querySelectorAll("[data-view]")) {
    const active = tab.dataset.view === normalized;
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
  renderDatasetRubricOptions();
}

async function loadTriage() {
  const data = await requestJson("api/triage");
  state.triageResults = data.results || [];
  if (state.currentTriageId === null || !state.triageResults.some((result) => result.id === state.currentTriageId)) {
    state.currentTriageId = state.triageResults.length > 0 ? state.triageResults[state.triageResults.length - 1].id : null;
  }
  renderTriage();
}

function renderTriageArtifacts() {
  if (!els.triageArtifact) return;
  const previous = els.triageArtifact.value || "baseline";
  els.triageArtifact.replaceChildren();
  const artifacts =
    state.triageArtifacts && state.triageArtifacts.length > 0
      ? state.triageArtifacts
      : [{ ref: "baseline", kind: "baseline", label: "Baseline Triager", rubric_version_id: null, optimizer: null }];
  for (const artifact of artifacts) {
    const option = document.createElement("option");
    option.value = artifact.ref;
    const rubricText = artifact.rubric_version_id ? ` · Rubric Version #${artifact.rubric_version_id}` : "";
    option.textContent = `${artifact.label}${rubricText}`;
    els.triageArtifact.append(option);
  }
  if ([...els.triageArtifact.options].some((option) => option.value === previous)) {
    els.triageArtifact.value = previous;
  }
}

async function loadTriageArtifacts() {
  const data = await requestJson("api/triage/artifacts");
  state.triageArtifacts = data.artifacts || [];
  renderTriageArtifacts();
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
      artifact_ref: els.triageArtifact ? els.triageArtifact.value || "baseline" : "baseline",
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
  els.generateView = document.getElementById("generate-view");
  els.datasetView = document.getElementById("dataset-view");
  els.triageView = document.getElementById("triage-view");
  els.triageRubricBadge = document.getElementById("triage-rubric-badge");
  els.generationRubricBadge = document.getElementById("generation-rubric-badge");
  els.triageForm = document.getElementById("triage-form");
  els.triageTitle = document.getElementById("triage-title");
  els.triageDescription = document.getElementById("triage-description");
  els.triageItemType = document.getElementById("triage-item-type");
  els.triageArtifact = document.getElementById("triage-artifact");
  els.triageResult = document.getElementById("triage-result");
  els.triageHistory = document.getElementById("triage-history");
  els.samplingForm = document.getElementById("sampling-form");
  els.samplingCount = document.getElementById("sampling-count");
  els.samplingTopics = document.getElementById("sampling-topics");
  els.itemTypeMix = document.getElementById("item-type-mix");
  els.qualityProfiles = document.getElementById("quality-profiles");
  els.generationRun = document.getElementById("generation-run");
  els.runStatusBadge = document.getElementById("run-status-badge");
  els.runHistory = document.getElementById("run-history");
  els.generationItems = document.getElementById("generation-items");
  els.itemCountBadge = document.getElementById("item-count-badge");
  els.ungradedCountBadge = document.getElementById("ungraded-count-badge");
  els.gradingRun = document.getElementById("grading-run");
  els.gradingRunStatusBadge = document.getElementById("grading-run-status-badge");
  els.gradingRunHistory = document.getElementById("grading-run-history");
  els.startGradingButton = document.getElementById("start-grading-button");
  els.datasetFilters = document.getElementById("dataset-filters");
  els.datasetFilterItemType = document.getElementById("dataset-filter-item-type");
  els.datasetFilterRubricVersion = document.getElementById("dataset-filter-rubric-version");
  els.datasetFilterQualityBand = document.getElementById("dataset-filter-quality-band");
  els.datasetFilterDisagreement = document.getElementById("dataset-filter-disagreement");
  els.datasetExamples = document.getElementById("dataset-examples");
  els.datasetCountBadge = document.getElementById("dataset-count-badge");
  els.experimentForm = document.getElementById("experiment-form");
  els.selectionStrategy = document.getElementById("selection-strategy");
  els.selectionTolerance = document.getElementById("selection-tolerance");
  els.selectionSeed = document.getElementById("selection-seed");
  els.selectionItemTypes = document.getElementById("selection-item-types");
  els.selectionQualityBands = document.getElementById("selection-quality-bands");
  els.selectionBalance = document.getElementById("selection-balance");
  els.selectionExcludeFormatFailures = document.getElementById("selection-exclude-format-failures");
  els.selectionMaxPerCell = document.getElementById("selection-max-per-cell");
  els.selectionMaxPerItemType = document.getElementById("selection-max-per-item-type");
  els.selectionMaxPerBand = document.getElementById("selection-max-per-band");
  els.selectionMaxTotal = document.getElementById("selection-max-total");
  els.experimentSeed = document.getElementById("experiment-seed");
  els.splitTrainRatio = document.getElementById("split-train-ratio");
  els.splitValidationRatio = document.getElementById("split-validation-ratio");
  els.splitTestRatio = document.getElementById("split-test-ratio");
  els.splitStratifyItemType = document.getElementById("split-stratify-item-type");
  els.splitStratifyQualityBand = document.getElementById("split-stratify-quality-band");
  els.experimentName = document.getElementById("experiment-name");
  els.experimentOptimizerSettings = document.getElementById("experiment-optimizer-settings");
  els.runSelectionButton = document.getElementById("run-selection-button");
  els.createExperimentButton = document.getElementById("create-experiment-button");
  els.selectionRunsList = document.getElementById("selection-runs-list");
  els.experimentsList = document.getElementById("experiments-list");
  els.experimentsComparability = document.getElementById("experiments-comparability");

  initItemTypeMix();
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
  document.getElementById("add-profile-button").addEventListener("click", addProfile);
  for (const tab of document.querySelectorAll("[data-view]")) {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  }
  els.triageForm.addEventListener("submit", submitTriage);
  els.samplingForm.addEventListener("submit", submitSampling);
  els.startGradingButton.addEventListener("click", startGradingRun);
  els.datasetFilters.addEventListener("submit", submitDatasetFilters);
  els.experimentForm.addEventListener("submit", createExperiment);
  els.runSelectionButton.addEventListener("click", runSelection);
  for (const select of [
    els.datasetFilterItemType,
    els.datasetFilterRubricVersion,
    els.datasetFilterQualityBand,
    els.datasetFilterDisagreement,
  ]) {
    select.addEventListener("change", () => loadDataset().catch(showError));
  }

  loadRubric().catch(showError);
  loadTriage().catch(showError);
  loadTriageArtifacts().catch(showError);
  loadGeneration().catch(showError);
  loadGrading().catch(showError);
  loadDataset().catch(showError);
  loadExperiments().catch(showError);
}

document.addEventListener("DOMContentLoaded", init);
