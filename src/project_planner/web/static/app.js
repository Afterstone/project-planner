"use strict";

const STORAGE_KEY = "project-planner.reviews.v1";
const REFINE_STORAGE_KEY = "project-planner.refinements.v2";
const LEGACY_REFINE_STORAGE_KEY = "project-planner.refinements.v1";
const QUALITY_SCORE_MAX = 5;
const READINESS_SCORE_MAX = 10;

function cleanHint(value) {
  if (typeof value !== "string") return "";
  const trimmed = value.trim();
  return trimmed === "null" || trimmed === "undefined" ? "" : trimmed;
}

class ApiError extends Error {
  constructor(message, hint, code, status) {
    super(message);
    this.name = "ApiError";
    this.hint = cleanHint(hint);
    this.code = code || "error";
    this.status = status || 0;
  }
}

const state = {
  config: null,
  project: null,
  columns: [],
  items: [],
  reviews: new Map(),
  reviewingIds: new Set(),
  refinements: new Map(),
  refiningIds: new Set(),
  refine: { activeId: null, error: null, returnFocus: null, tab: "conversation" },
  expandedIds: new Set(),
  filters: { query: "", status: "all", verdict: "all", sort: "board" },
  stream: null,
  reviewAll: { active: false, total: 0, done: 0 },
  boardLoaded: false,
  loadingBoard: false,
};

const els = {};
let toastTimer = 0;

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = String(value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function parseEvent(event) {
  try {
    return JSON.parse(event.data);
  } catch {
    return null;
  }
}

function itemSignature(item) {
  return JSON.stringify([item.title || "", item.body || ""]);
}

function isValidAssessment(value) {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    typeof value.is_well_written === "boolean" &&
    typeof value.score === "number" &&
    typeof value.feedback === "string" &&
    typeof value.suggested_description === "string"
  );
}

function isValidRefinementStatus(value) {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    typeof value.is_ready === "boolean" &&
    typeof value.score === "number" &&
    Array.isArray(value.open_questions) &&
    value.open_questions.every((question) => typeof question === "string") &&
    typeof value.suggested_description === "string"
  );
}

function isValidRefinementMessage(value) {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    (value.role === "user" || value.role === "assistant") &&
    typeof value.content === "string" &&
    value.content.trim().length > 0
  );
}

function isValidRefinement(value) {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    Array.isArray(value.messages) &&
    value.messages.every(isValidRefinementMessage) &&
    (value.status === null || isValidRefinementStatus(value.status)) &&
    (value.answered_questions === undefined ||
      (Array.isArray(value.answered_questions) && value.answered_questions.every((question) => typeof question === "string")))
  );
}

function safeHttpUrl(value) {
  if (typeof value !== "string" || !value.trim()) return null;
  try {
    const url = new URL(value, window.location.origin);
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}

function formatCount(count, singular) {
  return `${count} ${singular}${count === 1 ? "" : "s"}`;
}

function clampScore(value, max) {
  return Math.max(1, Math.min(max, Number(value) || 1));
}

function scaleQualityToReadiness(score) {
  return clampScore(
    Math.round(clampScore(score, QUALITY_SCORE_MAX) * (READINESS_SCORE_MAX / QUALITY_SCORE_MAX)),
    READINESS_SCORE_MAX,
  );
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError("Could not reach the project-planner server. Is it still running?", "", "network_error", 0);
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const error = body && typeof body === "object" && body.error && typeof body.error === "object" ? body.error : null;
    let message = `Request failed with HTTP ${response.status}.`;
    if (error && typeof error.message === "string" && error.message) message = error.message;
    else if (body && typeof body === "object" && typeof body.detail === "string") message = body.detail;
    throw new ApiError(message, error ? error.hint : "", error ? error.code : "http_error", response.status);
  }
  return body;
}

/* ------------------------------------------------------------------ */
/* Review persistence (localStorage)                                   */
/* ------------------------------------------------------------------ */

function readStoredReviews() {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function persistReviews() {
  const payload = {};
  for (const item of state.items) {
    const assessment = state.reviews.get(item.id);
    if (assessment) payload[item.id] = { signature: itemSignature(item), assessment };
  }
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // Storage may be unavailable (private mode, quota); reviews still live in memory.
  }
}

function readStoredRefinementMap(key) {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(key) || "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function readStoredRefinements() {
  const current = readStoredRefinementMap(REFINE_STORAGE_KEY);
  const legacy = readStoredRefinementMap(LEGACY_REFINE_STORAGE_KEY);
  const refinements = {};
  for (const [id, entry] of Object.entries(legacy)) {
    if (!entry || typeof entry !== "object") continue;
    const status =
      entry.status && typeof entry.status === "object"
        ? { ...entry.status, score: scaleQualityToReadiness(entry.status.score) }
        : entry.status;
    refinements[id] = { ...entry, status };
  }
  for (const [id, entry] of Object.entries(current)) {
    if (entry && typeof entry === "object") refinements[id] = entry;
  }
  return refinements;
}

function persistRefinements() {
  const payload = {};
  for (const item of state.items) {
    const refinement = state.refinements.get(item.id);
    if (refinement) {
      payload[item.id] = {
        signature: itemSignature(item),
        messages: refinement.messages.map(({ role, content }) => ({ role, content })),
        status: refinement.status,
        answered_questions: [...(refinement.answered_questions || [])],
      };
    }
  }
  try {
    window.localStorage.setItem(REFINE_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // Storage may be unavailable (private mode, quota); conversations still live in memory.
  }
}

/* ------------------------------------------------------------------ */
/* Data loading                                                        */
/* ------------------------------------------------------------------ */

async function loadConfig() {
  try {
    state.config = await api("/api/config");
    renderConfigChips();
  } catch {
    // The board view surfaces configuration problems with more context.
  }
}

function applyBoard(board) {
  const previousSignatures = new Map(state.items.map((item) => [item.id, itemSignature(item)]));
  const previousReviews = state.reviews;
  const stored = readStoredReviews();

  state.project = board.project || null;
  state.columns = Array.isArray(board.columns) ? board.columns : [];
  state.items = Array.isArray(board.items) ? board.items : [];
  state.boardLoaded = Boolean(state.project);

  const nextReviews = new Map();
  for (const item of state.items) {
    const signature = itemSignature(item);
    let assessment = null;
    if (previousReviews.has(item.id) && previousSignatures.get(item.id) === signature) {
      assessment = previousReviews.get(item.id);
    } else {
      const entry = stored[item.id];
      if (entry && entry.signature === signature && isValidAssessment(entry.assessment)) {
        assessment = entry.assessment;
      }
    }
    if (assessment) nextReviews.set(item.id, assessment);
  }
  state.reviews = nextReviews;

  const storedRefinements = readStoredRefinements();
  const nextRefinements = new Map();
  for (const item of state.items) {
    const signature = itemSignature(item);
    let refinement = null;
    const previous = state.refinements.get(item.id);
    if (previous && previous.signature === signature) {
      refinement = previous;
    } else {
      const entry = storedRefinements[item.id];
      if (entry && entry.signature === signature && isValidRefinement(entry)) {
        refinement = {
          signature,
          messages: entry.messages.map(({ role, content }) => ({ role, content })),
          status: entry.status,
          answered_questions: Array.isArray(entry.answered_questions)
            ? entry.answered_questions.filter((question) => typeof question === "string")
            : [],
        };
      }
    }
    if (refinement) nextRefinements.set(item.id, refinement);
  }
  state.refinements = nextRefinements;

  const itemIds = new Set(state.items.map((item) => item.id));
  state.expandedIds = new Set([...state.expandedIds].filter((id) => itemIds.has(id)));
  if (state.refine.activeId && !itemIds.has(state.refine.activeId)) {
    closeRefinement({ restoreFocus: false });
  }

  populateStatusFilter();
  persistReviews();
  persistRefinements();
}

async function loadBoard() {
  if (state.loadingBoard) return;
  state.loadingBoard = true;
  clearAlert();
  if (!state.boardLoaded) {
    renderAll();
  } else {
    updateControls();
  }
  try {
    const board = await api("/api/board");
    applyBoard(board);
  } catch (error) {
    if (state.boardLoaded) {
      showAlert({ title: "Could not refresh the board", message: error.message, hint: error.hint });
    } else {
      state.project = null;
      showAlert({ title: "Could not load the board", message: error.message, hint: error.hint });
    }
  } finally {
    state.loadingBoard = false;
    renderAll();
  }
}

function populateStatusFilter() {
  const select = els.statusFilter;
  const wanted = state.filters.status;
  const options = [el("option", { value: "all", text: "All statuses" })];
  for (const column of state.columns) options.push(el("option", { value: column, text: column }));
  select.replaceChildren(...options);
  if (wanted !== "all" && !state.columns.some((column) => column.toLowerCase() === wanted.toLowerCase())) {
    state.filters.status = "all";
  }
  select.value = state.filters.status;
}

/* ------------------------------------------------------------------ */
/* Reviewing                                                           */
/* ------------------------------------------------------------------ */

function itemPayload(item) {
  return {
    id: item.id,
    item_type: item.item_type,
    title: item.title,
    body: item.body,
    url: item.url,
    status: item.status,
    number: item.number,
    repository: item.repository,
  };
}

async function reviewItem(id) {
  const item = state.items.find((candidate) => candidate.id === id);
  if (!item || state.reviewingIds.has(id) || state.reviewAll.active) return;

  state.reviewingIds.add(id);
  renderList();
  try {
    const review = await api("/api/items/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(itemPayload(item)),
    });
    const assessment = review && review.assessment;
    if (!isValidAssessment(assessment)) {
      throw new ApiError("The server returned an unexpected review response.", "", "bad_response", 0);
    }
    state.reviews.set(id, assessment);
    persistReviews();
    clearAlert();
  } catch (error) {
    showAlert({
      title: `Could not review “${String(item.title || "").trim() || "Untitled item"}”`,
      message: error.message,
      hint: error.hint,
    });
  } finally {
    state.reviewingIds.delete(id);
    renderAll();
  }
}

function startReviewAll() {
  if (state.stream || state.reviewAll.active || state.reviewingIds.size > 0) return;
  if (!state.boardLoaded) {
    showAlert({ title: "Board not loaded", message: "Load the board before starting a review.", hint: "" });
    return;
  }

  clearAlert();
  state.reviewAll = { active: true, total: 0, done: 0 };
  const source = new EventSource("/api/reviews/stream");
  state.stream = source;
  renderAll();

  source.addEventListener("start", (event) => {
    if (state.stream !== source) return;
    const data = parseEvent(event);
    if (!data) return;
    applyBoard({ project: data.project, columns: data.columns, items: data.items });
    state.reviewAll.total = typeof data.total === "number" ? data.total : state.items.length;
    state.reviewAll.done = 0;
    renderAll();
  });

  source.addEventListener("review", (event) => {
    if (state.stream !== source) return;
    const data = parseEvent(event);
    if (!data || !data.item || !isValidAssessment(data.assessment)) return;
    state.reviews.set(data.item.id, data.assessment);
    persistReviews();
    state.reviewAll.done += 1;
    renderAll();
  });

  source.addEventListener("done", (event) => {
    if (state.stream !== source) return;
    const data = parseEvent(event) || {};
    const total = typeof data.total === "number" ? data.total : state.reviewAll.total;
    const well = typeof data.well_written_count === "number" ? data.well_written_count : 0;
    const needs = typeof data.needs_work_count === "number" ? data.needs_work_count : 0;
    finishReviewAll();
    if (total === 0) showToast("No backlog items to review.", "info");
    else showToast(`Review complete: ${well} well written, ${needs} need work.`, "success");
  });

  source.addEventListener("failed", (event) => {
    if (state.stream !== source) return;
    const data = parseEvent(event);
    const error = data && data.error ? data.error : {};
    finishReviewAll();
    showAlert({
      title: "Review failed",
      message: typeof error.message === "string" && error.message ? error.message : "The review could not be completed.",
      hint: typeof error.hint === "string" ? error.hint : "",
    });
  });

  // EventSource fires "error" for connection problems and would reconnect automatically.
  // Close it so a finished or broken run never restarts itself; the server sends "failed"
  // for application errors instead of "error".
  source.addEventListener("error", () => {
    if (state.stream !== source) return;
    finishReviewAll();
    showAlert({
      title: "Connection lost",
      message: "The review stream ended unexpectedly. Results received so far are kept.",
      hint: "",
    });
  });
}

function finishReviewAll() {
  if (state.stream) {
    const source = state.stream;
    state.stream = null;
    source.close();
  }
  state.reviewAll.active = false;
  renderAll();
}

function stopReviewAll() {
  if (!state.stream) return;
  const { done, total } = state.reviewAll;
  finishReviewAll();
  showAlert({
    title: "Review stopped",
    message: total > 0 ? `Reviewed ${done} of ${total} items. Results received so far are kept.` : "The review was stopped before any results arrived.",
    hint: "",
    tone: "info",
  });
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */

function hasRefinementStatus(refinement) {
  return Boolean(refinement && refinement.status && refinement.messages.length > 0);
}

function itemState(item) {
  const refinement = state.refinements.get(item.id);
  if (hasRefinementStatus(refinement)) {
    const status = refinement.status;
    const stage = refinementStage(status);
    return {
      source: "refinement",
      isReady: Boolean(status.is_ready),
      score: clampScore(status.score, READINESS_SCORE_MAX),
      maxScore: READINESS_SCORE_MAX,
      label: stage.label,
      tone: stage.tone,
      refinement,
    };
  }
  const review = state.reviews.get(item.id);
  if (review) {
    return {
      source: "review",
      isReady: Boolean(review.is_well_written),
      score: clampScore(review.score, QUALITY_SCORE_MAX),
      maxScore: QUALITY_SCORE_MAX,
      label: review.is_well_written ? "Well written" : "Needs work",
      tone: review.is_well_written ? "good" : "bad",
      review,
    };
  }
  return null;
}

function renderAll() {
  renderBoard();
  renderStats();
  renderList();
  updateControls();
  updateProgress();
  if (state.refine.activeId) renderRefineModal();
}

function renderConfigChips() {
  const config = state.config;
  const chips = [];
  if (!config) {
    els.configChips.replaceChildren();
    return;
  }
  if (config.board) chips.push(chip("Board", `${config.board.owner} #${config.board.number}`));
  if (config.repo) chips.push(chip("Repo", config.repo));
  if (config.llm) chips.push(chip("LLM", config.llm));
  els.configChips.replaceChildren(...chips);
}

function chip(label, value) {
  const text = String(value);
  const valueEl = el("span", { class: "chip-value", text });
  valueEl.title = text;
  return el("span", { class: "chip" }, el("span", { class: "chip-label", text: label }), valueEl);
}

function renderBoard() {
  const project = state.project;
  if (!project) {
    els.boardTitle.textContent = state.loadingBoard ? "Loading board…" : "Board unavailable";
    els.boardSubtitle.textContent = state.loadingBoard ? "Fetching project information from GitHub." : "";
    return;
  }

  const title = String(project.title || "Untitled board");
  const url = safeHttpUrl(project.url);
  els.boardTitle.replaceChildren(
    url ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer", text: title }) : document.createTextNode(title),
  );

  const parts = [];
  if (project.owner_login) parts.push(String(project.owner_login));
  if (typeof project.item_count === "number") parts.push(`${formatCount(project.item_count, "item")} on the board`);
  if (state.columns.length > 0) parts.push(`reviewing ${state.columns.join(" & ")}`);
  els.boardSubtitle.textContent = parts.join(" · ");
}

function renderStats() {
  if (!state.project) {
    els.stats.replaceChildren();
    return;
  }
  let well = 0;
  let needs = 0;
  for (const item of state.items) {
    const status = itemState(item);
    if (!status) continue;
    if (status.isReady) well += 1;
    else needs += 1;
  }
  const total = state.items.length;
  const unreviewed = total - well - needs;
  els.stats.replaceChildren(
    statTile("In scope", total, "accent"),
    statTile("Needs work", needs, needs > 0 ? "bad" : ""),
    statTile("Well written", well, well > 0 ? "good" : ""),
    statTile("Not reviewed", unreviewed, ""),
  );
}

function statTile(label, value, tone) {
  return el(
    "div",
    { class: `stat-tile${tone ? ` stat-${tone}` : ""}` },
    el("span", { class: "stat-value", text: String(value) }),
    el("span", { class: "stat-label", text: label }),
  );
}

function visibleItems() {
  const query = state.filters.query.trim().toLowerCase();
  const wantedStatus = state.filters.status.toLowerCase();
  const verdict = state.filters.verdict;

  const items = state.items.filter((item) => {
    const columnStatus = String(item.status || "");
    if (wantedStatus !== "all" && columnStatus.toLowerCase() !== wantedStatus) return false;

    const status = itemState(item);
    if (verdict === "well-written" && !(status && status.isReady)) return false;
    if (verdict === "needs-work" && !(status && !status.isReady)) return false;
    if (verdict === "unreviewed" && status) return false;

    if (query) {
      const haystack = [item.title, item.body, item.status, item.repository, typeof item.number === "number" ? `#${item.number}` : ""]
        .filter((part) => typeof part === "string")
        .join("\n")
        .toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });

  if (state.filters.sort === "score-asc" || state.filters.sort === "score-desc") {
    const direction = state.filters.sort === "score-asc" ? 1 : -1;
    items.sort((a, b) => {
      const statusA = itemState(a);
      const statusB = itemState(b);
      if (statusA && !statusB) return -1;
      if (!statusA && statusB) return 1;
      if (!statusA && !statusB) return 0;
      return (statusA.score / statusA.maxScore - statusB.score / statusB.maxScore) * direction;
    });
  }
  return items;
}

function renderList() {
  const list = els.itemsList;
  list.replaceChildren();

  if (!state.boardLoaded) {
    if (state.loadingBoard) {
      list.append(
        el(
          "div",
          { class: "empty-state is-loading" },
          el("span", { class: "spinner", "aria-hidden": "true" }),
          el("p", { text: "Loading backlog items…" }),
        ),
      );
    } else {
      list.append(
        el(
          "div",
          { class: "empty-state" },
          el("h3", { text: "Board unavailable" }),
          el("p", { text: "The board could not be loaded. Check the configuration and try again." }),
          el("button", { class: "button button-ghost", type: "button", dataset: { action: "retry-board" } }, "Try again"),
        ),
      );
    }
    return;
  }

  if (state.items.length === 0) {
    const scope = state.columns.length > 0 ? state.columns.join(" or ") : "the configured columns";
    list.append(emptyState("No items to review", `There are no items in ${scope} on this board right now.`));
    return;
  }

  const items = visibleItems();
  if (items.length === 0) {
    list.append(emptyState("No items match your filters", "Try a different search, status, or review filter."));
    return;
  }

  for (const item of items) list.append(renderItemCard(item));
  syncDescriptionToggles();
}

function emptyState(title, message) {
  return el("div", { class: "empty-state" }, el("h3", { text: title }), el("p", { text: message }));
}

function statusPill(status) {
  const label = status ? String(status) : "No status";
  const key = label.toLowerCase();
  const tone = key === "backlog" ? "status-backlog" : key === "ready" ? "status-ready" : "status-other";
  return el("span", { class: `status-pill ${tone}`, text: label });
}

function renderItemCard(item) {
  const review = state.reviews.get(item.id);
  const refinement = state.refinements.get(item.id);
  const status = itemState(item);
  const isReviewing = state.reviewingIds.has(item.id);
  const tone =
    status && status.tone === "good" ? " is-good" : status && status.tone === "warn" ? " is-warn" : status ? " is-needs-work" : "";
  const card = el("article", {
    class: `item-card${tone}${isReviewing ? " is-loading" : ""}`,
    dataset: { id: item.id },
  });

  const titleText = String(item.title || "").trim() || "(untitled)";
  const titleNode = el("button", {
    class: "item-title-button",
    type: "button",
    dataset: { action: "refine", id: item.id },
    "aria-haspopup": "dialog",
    text: titleText,
  });

  const identity = el(
    "div",
    { class: "item-identity" },
    statusPill(item.status),
    el("span", { class: "item-number", text: typeof item.number === "number" ? `#${item.number}` : "draft" }),
    item.repository ? el("span", { class: "item-repo", text: String(item.repository) }) : null,
    el("h3", { class: "item-title" }, titleNode),
  );

  const badgeTone = status && status.tone === "good" ? "good" : status && status.tone === "warn" ? "warn" : "bad";
  const badge = status
    ? el("span", {
        class: `badge badge-${badgeTone}`,
        text: `${status.score}/${status.maxScore} · ${status.label}`,
      })
    : el("span", { class: "badge badge-neutral", text: "Not reviewed" });

  const refineButton = el("button", {
    class: "button button-small button-ghost",
    type: "button",
    dataset: { action: "refine", id: item.id },
    "aria-haspopup": "dialog",
    text: refinement && refinement.messages.length > 0 ? "Continue refinement" : "Refine",
  });

  const reviewButton = el(
    "button",
    {
      class: "button button-small button-ghost",
      type: "button",
      dataset: { action: "review", id: item.id },
      disabled: isReviewing || state.reviewAll.active,
    },
    isReviewing ? el("span", { class: "spinner", "aria-hidden": "true" }) : null,
    isReviewing ? "Reviewing…" : review ? "Review again" : "Review",
  );

  card.append(el("div", { class: "item-header" }, identity, el("div", { class: "item-actions" }, badge, refineButton, reviewButton)));

  const bodyText = typeof item.body === "string" && item.body.trim() ? item.body : "";
  const expanded = state.expandedIds.has(item.id);
  const descriptionText = el("div", {
    class: `description-text${bodyText ? (expanded ? "" : " is-clamped") : " is-empty"}`,
    text: bodyText || "No description provided.",
  });
  const description = el("div", { class: "item-description" }, descriptionText);
  if (bodyText) {
    description.append(
      el("button", {
        class: "description-toggle",
        type: "button",
        hidden: !expanded,
        "aria-expanded": expanded ? "true" : "false",
        dataset: { action: "toggle-description", id: item.id },
        text: expanded ? "Show less" : "Show more",
      }),
    );
  }
  card.append(description);

  if (isReviewing && !review) {
    card.append(
      el(
        "div",
        { class: "review-loading" },
        el("span", { class: "spinner", "aria-hidden": "true" }),
        el("span", { text: "Asking the LLM for feedback and a suggested rewrite…" }),
      ),
    );
  }

  if (status && status.source === "refinement") card.append(renderRefinementSummaryPanel(item, status.refinement));
  else if (review) card.append(renderReviewPanel(item, review));
  return card;
}

function renderRefinementSummaryPanel(item, refinement) {
  const status = refinement.status;
  const stage = refinementStage(status);
  const score = clampScore(status.score, READINESS_SCORE_MAX);
  const toneClass = stage.tone === "good" ? "is-good" : stage.tone === "warn" ? "is-warn" : "is-needs-work";
  const panel = el("div", { class: `review-panel ${toneClass}` });

  panel.append(
    el(
      "div",
      { class: "review-verdict" },
      el("span", { class: "verdict-badge", text: stage.label }),
      scoreMeter(score, { max: READINESS_SCORE_MAX, label: "Readiness score" }),
      el("span", { class: "score-text", text: `Readiness ${score}/${READINESS_SCORE_MAX}` }),
    ),
  );

  const questions = refinementQuestions(refinement);
  if (questions.length > 0) {
    panel.append(
      el(
        "div",
        { class: "review-block" },
        el("h4", { text: "Open questions" }),
        el(
          "ul",
          { class: "refine-summary-questions" },
          ...questions.map((question) => el("li", { text: question })),
        ),
      ),
    );
  }

  const suggestion = typeof status.suggested_description === "string" ? status.suggested_description.trim() : "";
  if (suggestion) {
    panel.append(
      el(
        "div",
        { class: "review-block" },
        el(
          "div",
          { class: "suggestion-header" },
          el("h4", { text: "Proposed description" }),
          el(
            "button",
            { class: "button button-small button-ghost", type: "button", dataset: { action: "copy-proposal", id: item.id } },
            "Copy proposal",
          ),
        ),
        el("pre", { class: "suggestion-text", text: suggestion }),
      ),
    );
  }
  return panel;
}

function renderReviewPanel(item, review) {
  const score = clampScore(review.score, QUALITY_SCORE_MAX);
  const panel = el("div", { class: `review-panel ${review.is_well_written ? "is-good" : "is-needs-work"}` });

  panel.append(
    el(
      "div",
      { class: "review-verdict" },
      el("span", { class: "verdict-badge", text: review.is_well_written ? "Well written" : "Needs work" }),
      scoreMeter(score),
      el("span", { class: "score-text", text: `Score ${score}/${QUALITY_SCORE_MAX}` }),
    ),
    el(
      "div",
      { class: "review-block" },
      el("h4", { text: "Feedback" }),
      el("p", { class: "feedback-text", text: review.feedback || "No feedback provided." }),
    ),
  );

  const suggestion = typeof review.suggested_description === "string" ? review.suggested_description.trim() : "";
  if (suggestion) {
    panel.append(
      el(
        "div",
        { class: "review-block" },
        el(
          "div",
          { class: "suggestion-header" },
          el("h4", { text: "Suggested description" }),
          el(
            "button",
            { class: "button button-small button-ghost", type: "button", dataset: { action: "copy-suggestion", id: item.id } },
            "Copy suggestion",
          ),
        ),
        el("pre", { class: "suggestion-text", text: suggestion }),
      ),
    );
  }
  return panel;
}

function scoreMeter(score, { max = QUALITY_SCORE_MAX, label = "Quality score" } = {}) {
  const value = clampScore(score, max);
  const ratio = value / max;
  const tone = ratio <= 0.4 ? "bad" : ratio <= 0.6 ? "warn" : "good";
  const meter = el("span", {
    class: `score-meter score-tone-${tone}`,
    role: "img",
    "aria-label": `${label} ${value} out of ${max}`,
  });
  for (let index = 1; index <= max; index += 1) {
    meter.append(el("span", { class: `score-segment${index <= value ? " is-filled" : ""}` }));
  }
  return meter;
}

function syncDescriptionToggles() {
  for (const toggle of els.itemsList.querySelectorAll(".description-toggle")) {
    const id = toggle.dataset.id;
    const text = toggle.closest(".item-description")?.querySelector(".description-text");
    if (!text) continue;
    if (state.expandedIds.has(id)) {
      toggle.hidden = false;
      toggle.textContent = "Show less";
      toggle.setAttribute("aria-expanded", "true");
    } else {
      const overflows = text.scrollHeight > text.clientHeight + 1;
      toggle.hidden = !overflows;
      toggle.textContent = "Show more";
      toggle.setAttribute("aria-expanded", "false");
    }
  }
}

function updateControls() {
  const boardReady = state.boardLoaded;
  els.searchInput.disabled = !boardReady;
  els.statusFilter.disabled = !boardReady;
  els.verdictFilter.disabled = !boardReady;
  els.sortSelect.disabled = !boardReady;
  els.statusFilter.value = state.filters.status;
  els.verdictFilter.value = state.filters.verdict;
  els.sortSelect.value = state.filters.sort;

  els.refreshButton.disabled = state.loadingBoard || state.reviewAll.active;
  els.refreshButton.textContent = state.loadingBoard ? "Refreshing…" : "Refresh";

  const reviewing = state.reviewAll.active;
  els.reviewAllButton.disabled = !boardReady || reviewing || state.items.length === 0 || state.reviewingIds.size > 0;
  const reviewAllLabel = reviewing ? "Reviewing…" : "Review all";
  if (reviewing) {
    els.reviewAllButton.replaceChildren(el("span", { class: "spinner", "aria-hidden": "true" }), reviewAllLabel);
  } else {
    els.reviewAllButton.replaceChildren(reviewAllLabel);
  }
  els.stopButton.hidden = !reviewing;
}

function updateProgress() {
  const { active, total, done } = state.reviewAll;
  els.progressRegion.hidden = !active;
  if (!active) return;

  if (total > 0) {
    const percent = Math.min(100, Math.round((done / total) * 100));
    els.progressText.textContent = `Reviewing items — ${done} of ${total} done`;
    els.progressBar.classList.remove("is-indeterminate");
    els.progressBar.setAttribute("aria-valuenow", String(percent));
    els.progressFill.style.width = `${percent}%`;
  } else {
    els.progressText.textContent = "Starting review…";
    els.progressBar.classList.add("is-indeterminate");
    els.progressBar.setAttribute("aria-valuenow", "0");
    els.progressFill.style.width = "";
  }
}

/* ------------------------------------------------------------------ */
/* Alerts and toast                                                    */
/* ------------------------------------------------------------------ */

function showAlert({ title, message, hint = "", tone = "error" }) {
  const alert = el(
    "div",
    { class: `alert alert-${tone}`, role: tone === "error" ? "alert" : "status" },
    el(
      "div",
      { class: "alert-content" },
      el("strong", { class: "alert-title", text: title }),
      el("p", { class: "alert-message", text: message }),
      hint ? el("p", { class: "alert-hint", text: hint }) : null,
    ),
    el("button", { class: "alert-dismiss", type: "button", "aria-label": "Dismiss message", onclick: clearAlert }, "×"),
  );
  els.alertRegion.replaceChildren(alert);
}

function clearAlert() {
  els.alertRegion.replaceChildren();
}

function showToast(message, tone = "info") {
  const toast = els.toast;
  toast.textContent = message;
  toast.className = `toast toast-${tone}`;
  toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toast.hidden = true;
  }, 4000);
}

/* ------------------------------------------------------------------ */
/* Refinement panel                                                    */
/* ------------------------------------------------------------------ */

function refinementStage(status) {
  if (!status) return { key: "not-started", label: "Not started", tone: "neutral" };
  if (status.is_ready) return { key: "ready", label: "Ready", tone: "good" };
  if (Number(status.score) >= 6) return { key: "refining", label: "Needs polish", tone: "warn" };
  return { key: "clarifying", label: "Needs details", tone: "bad" };
}

function ensureRefinement(item) {
  let refinement = state.refinements.get(item.id);
  if (refinement) return refinement;

  const review = state.reviews.get(item.id);
  const status = review
    ? {
        is_ready: review.is_well_written,
        score: scaleQualityToReadiness(review.score),
        open_questions: [],
        suggested_description: "",
      }
    : null;

  refinement = {
    signature: itemSignature(item),
    messages: [],
    status,
    answered_questions: [],
  };
  state.refinements.set(item.id, refinement);
  persistRefinements();
  return refinement;
}

function openRefinement(id, trigger) {
  const item = state.items.find((candidate) => candidate.id === id);
  if (!item) return;
  const refinement = ensureRefinement(item);
  state.refine.activeId = id;
  state.refine.error = null;
  state.refine.tab = "conversation";
  state.refine.returnFocus = trigger instanceof HTMLElement ? trigger : document.activeElement;
  els.refineInput.value = "";
  els.refineModal.hidden = false;
  document.body.classList.add("modal-open");
  renderRefineModal();
  renderList();
  if (refinement.messages.length === 0) startRefinementConversation(id);
  window.requestAnimationFrame(() => {
    if (state.refine.activeId !== id) return;
    if (!els.refineInput.disabled) els.refineInput.focus();
    else els.refineDialog.focus();
  });
}

function closeRefinement({ restoreFocus = true } = {}) {
  if (!state.refine.activeId) return;
  const returnFocus = state.refine.returnFocus;
  state.refine.activeId = null;
  state.refine.error = null;
  state.refine.returnFocus = null;
  state.refine.tab = "conversation";
  els.refineModal.hidden = true;
  document.body.classList.remove("modal-open");
  if (restoreFocus && returnFocus instanceof HTMLElement && returnFocus.isConnected) returnFocus.focus();
}

function renderRefineModal() {
  const id = state.refine.activeId;
  const item = id ? state.items.find((candidate) => candidate.id === id) : null;
  if (!item) {
    closeRefinement({ restoreFocus: false });
    return;
  }
  const refinement = ensureRefinement(item);
  const pending = state.refiningIds.has(item.id);

  els.refineModal.hidden = false;
  document.body.classList.add("modal-open");

  const titleText = String(item.title || "").trim() || "(untitled)";
  const itemUrl = safeHttpUrl(item.url);
  els.refineTitle.replaceChildren(
    itemUrl ? el("a", { href: itemUrl, target: "_blank", rel: "noopener noreferrer", text: titleText }) : document.createTextNode(titleText),
  );
  els.refineMeta.replaceChildren(
    statusPill(item.status),
    el("span", { class: "item-number", text: typeof item.number === "number" ? `#${item.number}` : "draft" }),
    item.repository ? el("span", { class: "item-repo", text: String(item.repository) }) : null,
    itemUrl ? el("a", { class: "refine-github-link", href: itemUrl, target: "_blank", rel: "noopener noreferrer", text: "Open on GitHub ↗" }) : null,
  );

  renderRefineCaseStatus(refinement);
  renderRefineTabs(refinement);
  renderRefineMessages(item, refinement, pending);
  renderRefineError();
  renderRefineQuestions(refinement);
  renderRefineProposal(item, refinement);
  updateRefineControls();
}

function renderRefineMessages(item, refinement, pending) {
  const nodes = [];
  for (const message of refinement.messages) {
    const role = message.role === "user" ? "user" : "assistant";
    nodes.push(
      el(
        "div",
        { class: `refine-message is-${role}` },
        el("span", { class: "refine-message-role", text: role === "user" ? "You" : "Assistant" }),
        el("div", { class: "refine-message-bubble", text: message.content }),
      ),
    );
  }
  if (pending) {
    const pendingText =
      refinement.messages.length === 0
        ? "Reading the issue and summarizing what I understand…"
        : "Thinking about the issue…";
    nodes.push(
      el(
        "div",
        { class: "refine-message is-assistant is-pending" },
        el("span", { class: "refine-message-role", text: "Assistant" }),
        el(
          "div",
          { class: "refine-message-bubble" },
          el("span", { class: "spinner", "aria-hidden": "true" }),
          el("span", { text: pendingText }),
        ),
      ),
    );
  }
  els.refineMessages.replaceChildren(...nodes);
  els.refineMessages.scrollTop = els.refineMessages.scrollHeight;
}

function renderRefineError() {
  const error = state.refine.error;
  if (!error) {
    els.refineError.hidden = true;
    els.refineError.replaceChildren();
    return;
  }
  const activeRefinement = state.refinements.get(state.refine.activeId);
  const canRetryStart = Boolean(activeRefinement && activeRefinement.messages.length === 0);
  const hint = cleanHint(error.hint);
  els.refineError.hidden = false;
  els.refineError.replaceChildren(
    el("strong", { text: error.title || "Could not send that message." }),
    el("span", { text: error.message || "The refinement assistant did not respond." }),
    hint ? el("span", { class: "refine-error-hint", text: hint }) : null,
    canRetryStart
      ? el(
          "button",
          { class: "button button-small button-ghost", type: "button", dataset: { action: "retry-refine-start" } },
          "Try starting again",
        )
      : null,
  );
}

function refinementQuestions(refinement) {
  const status = refinement.status;
  if (!status || !Array.isArray(status.open_questions)) return [];
  return status.open_questions.map((question) => String(question).trim()).filter(Boolean);
}

function renderRefineCaseStatus(refinement) {
  const status = refinement.status;
  const stage = refinementStage(status);
  const score = status ? clampScore(status.score, READINESS_SCORE_MAX) : null;
  const summaries = {
    "not-started": "Send a message to begin; the assistant will clarify before drafting anything.",
    clarifying: "The assistant is asking clarifying questions before it writes any proposal.",
    refining: "Some decisions are settled, but the assistant is still clarifying intent.",
    ready: "The frontier is settled; confirm the shared understanding and proposed description.",
  };

  els.refineCaseStatus.className = `refine-case-status tone-${stage.tone}`;
  els.refineCaseStatus.replaceChildren(
    el("span", { class: "refine-case-label", text: "Case status" }),
    el("span", { class: `refine-stage refine-stage-${stage.tone}`, text: stage.label }),
    el(
      "span",
      { class: "refine-case-score" },
      score !== null ? scoreMeter(score, { max: READINESS_SCORE_MAX, label: "Readiness score" }) : null,
      el("span", {
        class: "score-text",
        text: score !== null ? `Readiness ${score}/${READINESS_SCORE_MAX}` : "Not scored yet",
      }),
    ),
    el("span", { class: "refine-status-summary", text: summaries[stage.key] }),
    el("span", { class: "refine-turn-count", text: formatCount(refinement.messages.length, "message") }),
  );
}

function renderRefineTabs(refinement) {
  const questions = refinementQuestions(refinement);
  const answered = new Set(refinement.answered_questions || []);
  const remaining = questions.filter((question) => !answered.has(question)).length;
  const tab = ["conversation", "questions", "proposal"].includes(state.refine.tab) ? state.refine.tab : "conversation";
  state.refine.tab = tab;

  for (const button of els.refineTabs.querySelectorAll('[role="tab"]')) {
    const isActive = button.dataset.tab === tab;
    button.classList.toggle("is-active", isActive);
    button.setAttribute("aria-selected", isActive ? "true" : "false");
    button.tabIndex = isActive ? 0 : -1;
    const panel = document.getElementById(button.getAttribute("aria-controls") || "");
    if (panel) panel.hidden = !isActive;
  }

  els.refineQuestionsBadge.hidden = questions.length === 0;
  els.refineQuestionsBadge.textContent = questions.length > 0 ? String(remaining) : "";
  els.refineQuestionsBadge.classList.toggle("is-done", questions.length > 0 && remaining === 0);
  els.refineQuestionsBadge.title = questions.length > 0 ? `${remaining} unanswered of ${questions.length}` : "";

  const hasProposal =
    Boolean(refinement.status) &&
    typeof refinement.status.suggested_description === "string" &&
    refinement.status.suggested_description.trim().length > 0;
  els.refineProposalBadge.hidden = !hasProposal;
}

function setRefineTab(tab) {
  if (!["conversation", "questions", "proposal"].includes(tab)) return;
  state.refine.tab = tab;
  renderRefineModal();
  const button = els.refineTabs.querySelector(`[role="tab"][data-tab="${tab}"]`);
  if (button) button.focus();
}

function renderRefineQuestions(refinement) {
  const status = refinement.status;
  const questions = refinementQuestions(refinement);
  const answered = new Set(refinement.answered_questions || []);
  const answeredCount = questions.filter((question) => answered.has(question)).length;

  const nodes = [
    el(
      "div",
      { class: "refine-panel-head" },
      el(
        "div",
        {},
        el("h3", { text: "Open questions" }),
        el("p", {
          class: "refine-panel-subtitle",
          text: "Tick a question when it has been answered. Ticked questions are struck through; the assistant removes them once it has incorporated your answer.",
        }),
      ),
      questions.length > 0
        ? el("span", { class: "refine-panel-meta", text: `${answeredCount} of ${questions.length} answered` })
        : null,
    ),
  ];

  if (questions.length === 0) {
    const starting = refinement.messages.length === 0 && state.refiningIds.has(state.refine.activeId);
    let title = "No questions yet";
    let message = "The assistant will summarize the issue and ask the first round of clarifying questions.";
    let actionLabel = "Go to conversation";
    let actionTab = "conversation";
    if (starting) {
      title = "Summarizing the issue";
      message = "The assistant is reading the issue and summarizing what it understands about the task in its current state before asking questions.";
      actionLabel = null;
    } else if (status && status.is_ready) {
      title = "No open questions";
      message = "The frontier is settled. Open the proposed description to review and confirm it.";
      actionLabel = "View proposed description";
      actionTab = "proposal";
    } else if (status) {
      title = "No questions listed for this round";
      message = "Continue the conversation so the assistant can clarify the remaining decisions.";
    }
    nodes.push(
      el(
        "div",
        { class: "refine-panel-empty" },
        el("h4", { text: title }),
        el("p", { text: message }),
        actionLabel
          ? el("button", {
              class: "button button-small button-ghost",
              type: "button",
              dataset: { action: "refine-tab", tab: actionTab },
              text: actionLabel,
            })
          : null,
      ),
    );
  } else {
    nodes.push(
      el(
        "ul",
        { class: "question-checklist" },
        questions.map((question, index) => {
          const isAnswered = answered.has(question);
          return el(
            "li",
            {},
            el(
              "button",
              {
                class: `question-item${isAnswered ? " is-answered" : ""}`,
                type: "button",
                role: "checkbox",
                "aria-checked": isAnswered ? "true" : "false",
                dataset: { action: "toggle-question", index: String(index) },
              },
              el("span", { class: "question-check", "aria-hidden": "true", text: isAnswered ? "✓" : "" }),
              el("span", { class: "question-text", text: question }),
            ),
          );
        }),
      ),
    );
  }
  els.refineQuestions.replaceChildren(...nodes);
}

function renderRefineProposal(item, refinement) {
  const status = refinement.status;
  const suggestion = status && typeof status.suggested_description === "string" ? status.suggested_description.trim() : "";
  const questions = refinementQuestions(refinement);
  const nodes = [
    el(
      "div",
      { class: "refine-panel-head" },
      el(
        "div",
        {},
        el("h3", { text: "Proposed description" }),
        el("p", {
          class: "refine-panel-subtitle",
          text: "The assistant writes this only after the clarifying questions are settled. Review it and confirm the shared understanding.",
        }),
      ),
      suggestion
        ? el(
            "button",
            { class: "button button-small button-ghost", type: "button", dataset: { action: "copy-proposed" } },
            "Copy",
          )
        : null,
    ),
  ];

  if (suggestion) {
    nodes.push(el("pre", { class: "suggestion-text refine-proposal-text", text: suggestion }));
  } else {
    const starting = refinement.messages.length === 0 && state.refiningIds.has(state.refine.activeId);
    const statusReady = Boolean(status && status.is_ready);
    let emptyMessage = "Answer the open questions in the conversation first. The assistant will not guess at what you mean or draft a rewrite early.";
    if (starting) {
      emptyMessage = "The assistant is still summarizing the issue. A proposal will only appear after the clarifying questions are settled.";
    } else if (statusReady) {
      emptyMessage = "No rewritten description has been returned yet. Ask the assistant in the conversation to write out the agreed text.";
    }
    nodes.push(
      el(
        "div",
        { class: "refine-panel-empty" },
        el("h4", { text: "No proposal yet" }),
        el("p", { text: emptyMessage }),
        starting
          ? null
          : questions.length > 0
            ? el("button", {
                class: "button button-small button-ghost",
                type: "button",
                dataset: { action: "refine-tab", tab: "questions" },
                text: `View open questions (${questions.length})`,
              })
            : el("button", {
                class: "button button-small button-ghost",
                type: "button",
                dataset: { action: "refine-tab", tab: "conversation" },
                text: "Go to conversation",
              }),
      ),
    );
  }

  const body = typeof item.body === "string" && item.body.trim() ? item.body : "";
  nodes.push(
    el(
      "section",
      { class: "refine-original" },
      el("h4", { text: "Original description" }),
      el("p", { class: `refine-original-text${body ? "" : " is-empty"}`, text: body || "No description provided." }),
    ),
  );
  els.refineProposal.replaceChildren(...nodes);
}

function toggleQuestion(index) {
  const refinement = state.refinements.get(state.refine.activeId);
  if (!refinement) return;
  const questions = refinementQuestions(refinement);
  const question = questions[index];
  if (!question) return;
  const answered = new Set(refinement.answered_questions || []);
  if (answered.has(question)) answered.delete(question);
  else answered.add(question);
  refinement.answered_questions = [...answered];
  persistRefinements();
  renderRefineModal();
  window.requestAnimationFrame(() => {
    const button = els.refineQuestions.querySelector(`[data-action="toggle-question"][data-index="${index}"]`);
    if (button) button.focus();
  });
}

function updateRefineControls() {
  const id = state.refine.activeId;
  if (!id) return;
  const refinement = state.refinements.get(id);
  const pending = state.refiningIds.has(id);
  const starting = !refinement || refinement.messages.length === 0;
  els.refineInput.disabled = pending || starting;
  els.refineInput.placeholder = pending
    ? "Waiting for the assistant…"
    : starting
      ? "The assistant starts the conversation…"
      : "Answer a question or describe what to change…";
  els.refineSend.disabled = pending || starting || !els.refineInput.value.trim();
  if (pending) {
    els.refineSend.replaceChildren(el("span", { class: "spinner", "aria-hidden": "true" }), "Refining…");
  } else {
    els.refineSend.replaceChildren("Send");
  }
}

function applyRefinementResponse(refinement, response) {
  const reply = response && response.message;
  const status = response && response.status;
  if (!isValidRefinementMessage(reply) || reply.role !== "assistant" || !isValidRefinementStatus(status)) {
    throw new ApiError("The server returned an unexpected refinement response.", "", "bad_response", 0);
  }
  refinement.messages.push({ role: "assistant", content: reply.content });
  refinement.status = status;
  const currentQuestions = new Set(refinementQuestions(refinement));
  refinement.answered_questions = (refinement.answered_questions || []).filter((question) => currentQuestions.has(question));
  persistRefinements();
  return status;
}

async function startRefinementConversation(id) {
  const item = state.items.find((candidate) => candidate.id === id);
  const refinement = state.refinements.get(id);
  if (!item || !refinement || refinement.messages.length > 0 || state.refiningIds.has(id)) return;

  state.refiningIds.add(id);
  if (state.refine.activeId === id) {
    state.refine.error = null;
    state.refine.tab = "conversation";
  }
  renderAll();

  try {
    const response = await api("/api/items/refine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...itemPayload(item), messages: [] }),
    });
    applyRefinementResponse(refinement, response);
  } catch (error) {
    if (state.refine.activeId === id) {
      const staleServer = error.status === 400 && error.code === "invalid_conversation";
      state.refine.error = {
        title: "Could not start the conversation.",
        message: staleServer
          ? "The running server rejected the opening request, so it may still be running an older version."
          : error.message,
        hint: staleServer
          ? "Restart the project-planner server (stop it, then run `uv run project-planner serve`) and try again."
          : cleanHint(error.hint),
      };
    }
  } finally {
    state.refiningIds.delete(id);
    renderAll();
    if (state.refine.activeId === id) {
      updateRefineControls();
      window.requestAnimationFrame(() => {
        if (state.refine.activeId === id && state.refine.tab === "conversation" && !els.refineInput.disabled) {
          els.refineInput.focus();
        }
      });
    }
  }
}

async function sendRefinementMessage() {
  const id = state.refine.activeId;
  if (!id || state.refiningIds.has(id)) return;
  const item = state.items.find((candidate) => candidate.id === id);
  if (!item) return;
  const text = els.refineInput.value.trim();
  if (!text) return;
  const refinement = ensureRefinement(item);
  if (refinement.messages.length === 0) return;

  const userMessage = { role: "user", content: text };
  const previousStatus = refinement.status;
  refinement.messages.push(userMessage);
  state.refiningIds.add(id);
  state.refine.error = null;
  els.refineInput.value = "";
  persistRefinements();
  renderAll();

  try {
    const response = await api("/api/items/refine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...itemPayload(item),
        messages: refinement.messages.map(({ role, content }) => ({ role, content })),
      }),
    });
    const status = applyRefinementResponse(refinement, response);
    if (status.is_ready && !(previousStatus && previousStatus.is_ready)) {
      showToast("The open questions are settled — review and confirm the proposed description.", "success");
    }
  } catch (error) {
    const index = refinement.messages.lastIndexOf(userMessage);
    if (index >= 0) refinement.messages.splice(index, 1);
    persistRefinements();
    if (state.refine.activeId === id) {
      state.refine.error = { title: "Could not send that message.", message: error.message, hint: cleanHint(error.hint) };
      if (!els.refineInput.value) els.refineInput.value = text;
    }
  } finally {
    state.refiningIds.delete(id);
    renderAll();
    if (state.refine.activeId === id) {
      updateRefineControls();
      window.requestAnimationFrame(() => {
        if (state.refine.activeId === id && state.refine.tab === "conversation" && !els.refineInput.disabled) {
          els.refineInput.focus();
        }
      });
    }
  }
}

async function copyProposedDescription(button) {
  const refinement = state.refinements.get(state.refine.activeId);
  const status = refinement && refinement.status;
  const text = status && typeof status.suggested_description === "string" ? status.suggested_description.trim() : "";
  if (!text) return;
  const copied = await copyText(text);
  if (copied) {
    showToast("Proposed description copied to the clipboard.", "success");
    const original = button.textContent;
    button.textContent = "Copied!";
    window.setTimeout(() => {
      if (button.isConnected) button.textContent = original;
    }, 1600);
  } else {
    showAlert({
      title: "Could not copy",
      message: "Your browser blocked clipboard access. Select the proposed description and copy it manually.",
      hint: "",
    });
  }
}

function onRefineModalClick(event) {
  if (event.target === els.refineModal) {
    closeRefinement();
    return;
  }
  const target = event.target instanceof Element ? event.target.closest("button[data-action]") : null;
  if (!target || target.disabled) return;
  const action = target.dataset.action;
  if (action === "close-refine") closeRefinement();
  else if (action === "copy-proposed") copyProposedDescription(target);
  else if (action === "refine-tab") setRefineTab(target.dataset.tab);
  else if (action === "toggle-question") toggleQuestion(Number(target.dataset.index));
  else if (action === "retry-refine-start") startRefinementConversation(state.refine.activeId);
}

function onRefineTabsKeydown(event) {
  const tabs = [...els.refineTabs.querySelectorAll('[role="tab"]')];
  const current = tabs.indexOf(event.target instanceof Element ? event.target.closest('[role="tab"]') : null);
  if (current < 0) return;
  let next = null;
  if (event.key === "ArrowRight") next = (current + 1) % tabs.length;
  else if (event.key === "ArrowLeft") next = (current - 1 + tabs.length) % tabs.length;
  else if (event.key === "Home") next = 0;
  else if (event.key === "End") next = tabs.length - 1;
  if (next === null) return;
  event.preventDefault();
  setRefineTab(tabs[next].dataset.tab);
}

function onDocumentKeydown(event) {
  if (!state.refine.activeId) return;
  if (event.key === "Escape") {
    event.preventDefault();
    closeRefinement();
    return;
  }
  if (event.key !== "Tab") return;
  const focusable = [...els.refineDialog.querySelectorAll("button, [href], textarea, input, select, [tabindex]:not([tabindex='-1'])")].filter(
    (node) => !node.disabled && node.tabIndex !== -1 && node.getClientRects().length > 0,
  );
  if (focusable.length === 0) return;
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (!els.refineDialog.contains(document.activeElement)) {
    event.preventDefault();
    first.focus();
  } else if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

/* ------------------------------------------------------------------ */
/* Interactions                                                        */
/* ------------------------------------------------------------------ */

async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to the textarea fallback.
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.top = "-1000px";
  textarea.style.opacity = "0";
  document.body.append(textarea);
  textarea.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch {
    copied = false;
  } finally {
    textarea.remove();
  }
  return copied;
}

async function copySuggestion(id, button) {
  const review = state.reviews.get(id);
  const text = review && typeof review.suggested_description === "string" ? review.suggested_description.trim() : "";
  if (!text) return;
  await copyWithFeedback(text, button, "Suggested description copied to the clipboard.", "suggested description");
}

async function copyProposal(id, button) {
  const refinement = state.refinements.get(id);
  const status = refinement && refinement.status;
  const text = status && typeof status.suggested_description === "string" ? status.suggested_description.trim() : "";
  if (!text) return;
  await copyWithFeedback(text, button, "Proposed description copied to the clipboard.", "proposed description");
}

async function copyWithFeedback(text, button, successMessage, descriptionName) {
  const copied = await copyText(text);
  if (copied) {
    showToast(successMessage, "success");
    const original = button.textContent;
    button.textContent = "Copied!";
    window.setTimeout(() => {
      if (button.isConnected) button.textContent = original;
    }, 1600);
  } else {
    showAlert({
      title: "Could not copy",
      message: `Your browser blocked clipboard access. Select the ${descriptionName} and copy it manually.`,
      hint: "",
    });
  }
}

function toggleDescription(id, button) {
  const expanded = !state.expandedIds.has(id);
  if (expanded) state.expandedIds.add(id);
  else state.expandedIds.delete(id);

  const text = button.closest(".item-description")?.querySelector(".description-text");
  if (text) text.classList.toggle("is-clamped", !expanded);
  button.textContent = expanded ? "Show less" : "Show more";
  button.setAttribute("aria-expanded", String(expanded));
}

function onListClick(event) {
  const target = event.target instanceof Element ? event.target.closest("button[data-action]") : null;
  if (target) {
    if (target.disabled) return;
    const { action, id } = target.dataset;
    if (action === "review") reviewItem(id);
    else if (action === "refine") openRefinement(id, target);
    else if (action === "toggle-description") toggleDescription(id, target);
    else if (action === "copy-suggestion") copySuggestion(id, target);
    else if (action === "copy-proposal") copyProposal(id, target);
    else if (action === "retry-board") loadBoard();
    return;
  }
  if (!(event.target instanceof Element)) return;
  if (event.target.closest("a, button, input, textarea, select, .review-panel")) return;
  const card = event.target.closest(".item-card");
  if (!card || !card.dataset.id) return;
  const selection = window.getSelection ? window.getSelection() : null;
  if (selection && !selection.isCollapsed && selection.toString().trim()) return;
  openRefinement(card.dataset.id, card.querySelector('button[data-action="refine"]'));
}

/* ------------------------------------------------------------------ */
/* Bootstrap                                                           */
/* ------------------------------------------------------------------ */

function cacheElements() {
  const ids = {
    configChips: "config-chips",
    boardTitle: "board-title",
    boardSubtitle: "board-subtitle",
    refreshButton: "refresh-button",
    stats: "stats",
    searchInput: "search-input",
    statusFilter: "status-filter",
    verdictFilter: "verdict-filter",
    sortSelect: "sort-select",
    stopButton: "stop-button",
    reviewAllButton: "review-all-button",
    progressRegion: "progress-region",
    progressText: "progress-text",
    progressBar: "progress-bar",
    progressFill: "progress-fill",
    alertRegion: "alert-region",
    itemsList: "items-list",
    refineModal: "refine-modal",
    refineDialog: "refine-dialog",
    refineTitle: "refine-title",
    refineMeta: "refine-meta",
    refineMessages: "refine-messages",
    refineError: "refine-error",
    refineForm: "refine-form",
    refineInput: "refine-input",
    refineSend: "refine-send",
    refineCaseStatus: "refine-case-status",
    refineTabs: "refine-tabs",
    refineQuestionsBadge: "refine-questions-badge",
    refineProposalBadge: "refine-proposal-badge",
    refineQuestions: "refine-questions",
    refineProposal: "refine-proposal",
    toast: "toast",
  };
  for (const [key, id] of Object.entries(ids)) {
    const node = document.getElementById(id);
    if (!node) throw new Error(`Missing element #${id} in index.html`);
    els[key] = node;
  }
}

function bindEvents() {
  els.refreshButton.addEventListener("click", () => {
    loadBoard();
  });
  els.reviewAllButton.addEventListener("click", startReviewAll);
  els.stopButton.addEventListener("click", stopReviewAll);

  els.searchInput.addEventListener("input", () => {
    state.filters.query = els.searchInput.value;
    renderList();
  });
  els.statusFilter.addEventListener("change", () => {
    state.filters.status = els.statusFilter.value;
    renderList();
  });
  els.verdictFilter.addEventListener("change", () => {
    state.filters.verdict = els.verdictFilter.value;
    renderList();
  });
  els.sortSelect.addEventListener("change", () => {
    state.filters.sort = els.sortSelect.value;
    renderList();
  });

  els.itemsList.addEventListener("click", onListClick);

  els.refineModal.addEventListener("click", onRefineModalClick);
  els.refineTabs.addEventListener("keydown", onRefineTabsKeydown);
  els.refineForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendRefinementMessage();
  });
  els.refineInput.addEventListener("input", updateRefineControls);
  els.refineInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendRefinementMessage();
    }
  });
  document.addEventListener("keydown", onDocumentKeydown);
}

function init() {
  cacheElements();
  bindEvents();
  renderConfigChips();
  loadConfig();
  loadBoard();
}

init();
