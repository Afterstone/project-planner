"use strict";

const STORAGE_KEY = "project-planner.reviews.v1";

class ApiError extends Error {
  constructor(message, hint, code, status) {
    super(message);
    this.name = "ApiError";
    this.hint = hint || "";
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

  const itemIds = new Set(state.items.map((item) => item.id));
  state.expandedIds = new Set([...state.expandedIds].filter((id) => itemIds.has(id)));

  populateStatusFilter();
  persistReviews();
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

function renderAll() {
  renderBoard();
  renderStats();
  renderList();
  updateControls();
  updateProgress();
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
    const review = state.reviews.get(item.id);
    if (!review) continue;
    if (review.is_well_written) well += 1;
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
    const status = String(item.status || "");
    if (wantedStatus !== "all" && status.toLowerCase() !== wantedStatus) return false;

    const review = state.reviews.get(item.id);
    if (verdict === "well-written" && !(review && review.is_well_written)) return false;
    if (verdict === "needs-work" && !(review && !review.is_well_written)) return false;
    if (verdict === "unreviewed" && review) return false;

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
      const reviewA = state.reviews.get(a.id);
      const reviewB = state.reviews.get(b.id);
      if (reviewA && !reviewB) return -1;
      if (!reviewA && reviewB) return 1;
      if (!reviewA && !reviewB) return 0;
      return (reviewA.score - reviewB.score) * direction;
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
  const isReviewing = state.reviewingIds.has(item.id);
  const tone = review ? (review.is_well_written ? " is-good" : " is-needs-work") : "";
  const card = el("article", {
    class: `item-card${tone}${isReviewing ? " is-loading" : ""}`,
    dataset: { id: item.id },
  });

  const titleText = String(item.title || "").trim() || "(untitled)";
  const itemUrl = safeHttpUrl(item.url);
  const titleNode = itemUrl
    ? el("a", { href: itemUrl, target: "_blank", rel: "noopener noreferrer", text: titleText })
    : document.createTextNode(titleText);

  const identity = el(
    "div",
    { class: "item-identity" },
    statusPill(item.status),
    el("span", { class: "item-number", text: typeof item.number === "number" ? `#${item.number}` : "draft" }),
    item.repository ? el("span", { class: "item-repo", text: String(item.repository) }) : null,
    el("h3", { class: "item-title" }, titleNode),
  );

  const badge = review
    ? el("span", {
        class: `badge ${review.is_well_written ? "badge-good" : "badge-bad"}`,
        text: `${review.score}/5 · ${review.is_well_written ? "Well written" : "Needs work"}`,
      })
    : el("span", { class: "badge badge-neutral", text: "Not reviewed" });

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

  card.append(el("div", { class: "item-header" }, identity, el("div", { class: "item-actions" }, badge, reviewButton)));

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

  if (review) card.append(renderReviewPanel(item, review));
  return card;
}

function renderReviewPanel(item, review) {
  const score = Math.max(1, Math.min(5, Number(review.score) || 1));
  const panel = el("div", { class: `review-panel ${review.is_well_written ? "is-good" : "is-needs-work"}` });

  panel.append(
    el(
      "div",
      { class: "review-verdict" },
      el("span", { class: "verdict-badge", text: review.is_well_written ? "Well written" : "Needs work" }),
      scoreMeter(score),
      el("span", { class: "score-text", text: `Score ${score}/5` }),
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

function scoreMeter(score) {
  const meter = el("span", { class: `score-meter score-${score}`, role: "img", "aria-label": `Quality score ${score} out of 5` });
  for (let index = 1; index <= 5; index += 1) {
    meter.append(el("span", { class: `score-segment${index <= score ? " is-filled" : ""}` }));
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
  const copied = await copyText(text);
  if (copied) {
    showToast("Suggested description copied to the clipboard.", "success");
    const original = button.textContent;
    button.textContent = "Copied!";
    window.setTimeout(() => {
      if (button.isConnected) button.textContent = original;
    }, 1600);
  } else {
    showAlert({
      title: "Could not copy",
      message: "Your browser blocked clipboard access. Select the suggested description and copy it manually.",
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
  if (!target || target.disabled) return;
  const { action, id } = target.dataset;
  if (action === "review") reviewItem(id);
  else if (action === "toggle-description") toggleDescription(id, target);
  else if (action === "copy-suggestion") copySuggestion(id, target);
  else if (action === "retry-board") loadBoard();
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
}

function init() {
  cacheElements();
  bindEvents();
  renderConfigChips();
  loadConfig();
  loadBoard();
}

init();
