// Human Design Q&A chat: conversations in a sidebar, one JSON request per question,
// messages built with DOM APIs. innerHTML is used only for constant icons and the
// server-rendered answer HTML (CommonMark with raw HTML, links and images disabled).
"use strict";

const MAX_CHARS = 2000;
const MAX_BYTES = 20 * 1024 * 1024;
const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "gif"];
const INVALID_QUESTION = "Enter a question of 1 to 2,000 characters that is not only whitespace.";
const ICONS = {
  mark: '<path d="M12 2.8 20 7.4v9.2l-8 4.6-8-4.6V7.4z"/><path d="M12 7.5 15.9 12 12 16.5 8.1 12z"/>',
  chart: '<path d="M12 2.8 20 7.4v9.2l-8 4.6-8-4.6V7.4z"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  alert:
    '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5h.01" stroke-linecap="round"/>',
};

const $ = (id) => document.getElementById(id);
const app = $("app");
const main = $("main");
const thread = $("thread");
const messages = $("messages");
const form = $("composer");
const question = $("question");
const counter = $("question-count");
const sendButton = $("send");
const fileInput = $("image");
const attachment = $("attachment");
const attachmentThumb = $("attachment-thumb");
const attachmentName = $("attachment-name");
const attachmentSize = $("attachment-size");
const historyList = $("history-list");
const historyEmpty = $("history-empty");
const topbarTitle = $("topbar-title");
const chartBadge = $("chart-badge");
const chartBadgeName = $("chart-badge-name");
const chartPanel = $("chart-panel");
const statusLine = $("status");

let conversation = null; // {id, title, chart_name} of the open conversation
let selectedFile = null;
let previewUrl = null;
let busy = false;
let view = 0; // increases whenever the visible conversation changes

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name, size = 16, extra = "") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  if (extra) svg.setAttribute("class", extra);
  svg.innerHTML = ICONS[name]; // constant markup only
  return svg;
}

function announce(message) {
  statusLine.textContent = message;
}

function scrollToEnd(smooth = true) {
  thread.scrollTo({ top: thread.scrollHeight, behavior: smooth ? "smooth" : "auto" });
}

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

async function api(path, options = {}) {
  const response = await fetch(path, { credentials: "same-origin", ...options });
  let data = null;
  if (response.status !== 204) {
    try {
      data = await response.json();
    } catch {
      data = null;
    }
  }
  return { ok: response.ok, status: response.status, data };
}

/* Composer */

function updateComposer() {
  question.style.height = "auto";
  question.style.height = `${Math.min(question.scrollHeight, 200)}px`;
  // Count characters the way the server does (code points, not UTF-16 units).
  const length = [...question.value].length;
  counter.hidden = length < MAX_CHARS * 0.9;
  counter.textContent = `${length} / ${MAX_CHARS}`;
  counter.classList.toggle("near-limit", length > MAX_CHARS);
  sendButton.disabled = busy || !question.value.trim();
  const aboutChart = selectedFile || (conversation && conversation.chart_name);
  question.placeholder = aboutChart ? "Ask about your chart" : "Ask about Human Design";
}

function clearFile() {
  selectedFile = null;
  fileInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  attachmentThumb.removeAttribute("src");
  attachment.hidden = true;
  updateComposer();
}

function chooseFile(file) {
  if (!file) return;
  const extension = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
  if (!IMAGE_EXTENSIONS.includes(extension)) {
    clearFile();
    showNotice("Upload a PNG, JPEG, WebP or GIF image.");
    return;
  }
  if (file.size === 0 || file.size > MAX_BYTES) {
    clearFile();
    showNotice("The image must not be empty and can be at most 20 MB.");
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  attachmentThumb.src = previewUrl;
  attachmentName.textContent = file.name;
  attachmentSize.textContent = formatSize(file.size);
  attachment.hidden = false;
  updateComposer();
  question.focus();
}

/* Saved chart panel */

function tags(values, className = "tag") {
  const list = el("div", "tags");
  for (const value of values) list.append(el("span", className, String(value)));
  return list;
}

function panelSection(title, ...content) {
  const section = el("section", "panel-section");
  section.append(el("h3", "section-title", title), ...content);
  return section;
}

function activationTable(activations) {
  const table = el("table", "activation-table");
  const head = el("tr");
  head.append(el("th", "", "Planet"), el("th", "", "Personality"), el("th", "", "Design"));
  table.append(head);
  const planets = [...new Set([...activations.personality, ...activations.design].map((a) => a.planet))];
  for (const planet of planets) {
    const row = el("tr");
    const value = (column) => (activations[column].find((a) => a.planet === planet) || { value: "-" }).value;
    row.append(el("td", "", planet), el("td", "", value("personality")), el("td", "", value("design")));
    table.append(row);
  }
  return table;
}

function renderChartPanel(chart, error) {
  chartPanel.replaceChildren();
  const head = el("div", "panel-head");
  head.append(el("h2", "", "Your chart"));
  if (chart) head.append(el("p", "panel-name", chart.name));
  chartPanel.append(head);
  if (error || !chart) {
    chartPanel.append(el("p", "panel-error", error || "No chart is saved for this conversation."));
    return;
  }
  chartPanel.append(el("p", "panel-note", "Read from your image and checked by the chart rules. Answers here use these facts."));

  const basics = el("dl", "fact-grid");
  for (const fact of chart.basics) {
    const pair = el("div");
    pair.append(el("dt", "", fact.label), el("dd", "", fact.value));
    basics.append(pair);
  }
  chartPanel.append(basics);

  if (chart.definition_groups.length) {
    const groups = el("div", "groups");
    chart.definition_groups.forEach((group, index) => {
      const item = el("div", "group");
      item.append(el("p", "group-label", `Group ${index + 1}`), tags(group.centers));
      if (group.channels.length) {
        // Each channel stays on one line; a hyphen must not split "10-57".
        const line = el("p", "group-channels", "Channels ");
        group.channels.forEach((channel, i) => line.append(el("span", "nowrap", channel), i < group.channels.length - 1 ? ", " : ""));
        item.append(line);
      }
      groups.append(item);
    });
    chartPanel.append(panelSection("Definition groups", groups));
  }
  chartPanel.append(panelSection(`Channels (${chart.channels.length})`, tags(chart.channels, "tag mono")));
  const centers = el("div", "centers");
  centers.append(el("p", "group-label", "Defined"), tags(chart.defined_centers));
  centers.append(el("p", "group-label", "Undefined"), tags(chart.undefined_centers, "tag muted"));
  chartPanel.append(panelSection("Centers", centers));

  const more = el("details", "answer-section");
  more.append(el("summary", "", `Gates (${chart.gates.length}) and activations`));
  more.append(tags(chart.gates, "tag mono muted"), activationTable(chart.activations));
  chartPanel.append(more);
}

function setChartPanelOpen(open) {
  chartPanel.hidden = !open;
  chartBadge.setAttribute("aria-expanded", String(open));
}

/* Conversation view */

function setConversation(next, chart = null, chartError = null) {
  conversation = next;
  topbarTitle.textContent = next ? next.title : "New chat";
  const named = !!(next && next.chart_name);
  chartBadge.hidden = !named;
  chartBadgeName.textContent = named ? next.chart_name : "";
  chartBadge.title = named ? `Questions here use this chart: ${next.chart_name}. Show its saved facts.` : "";
  if (named) renderChartPanel(chart, chartError);
  else setChartPanelOpen(false);
  for (const item of historyList.children) item.classList.toggle("active", !!next && item.dataset.id === next.id);
  updateComposer();
}

function setEmpty(empty) {
  main.classList.toggle("is-empty", empty);
}

function userMessage(text, chartName) {
  const item = el("li", "message-user");
  item.append(el("div", "bubble", text));
  if (chartName) {
    const chip = el("span", "attached");
    chip.append(icon("chart", 13), el("span", "", chartName));
    item.append(chip);
  }
  return item;
}

function assistantShell() {
  const item = el("li", "message-assistant");
  const avatar = el("span", "brand-mark avatar");
  avatar.append(icon("mark", 16));
  const body = el("div", "answer-body");
  item.append(avatar, body);
  return { item, body };
}

function sectionTitle(text, count) {
  const title = el("h3", "section-title", text);
  title.append(el("span", "count", String(count)));
  return title;
}

function assistantMessage(answer) {
  const { item, body } = assistantShell();
  if (answer.resolved_question) {
    // A follow-up was answered as this standalone question; show what was looked up.
    const restated = el("p", "resolved");
    restated.append(el("span", "resolved-label", "Answered as"), el("span", "", answer.resolved_question));
    body.append(restated);
  }
  if (answer.html !== null) {
    const prose = el("div", "prose");
    prose.innerHTML = answer.html; // Rendered server-side with raw HTML, links and images disabled.
    body.append(prose);
  } else {
    body.append(el("div", `notice-box ${answer.tone}`, answer.text));
  }

  if (answer.citations.length) {
    const section = el("section", "answer-section");
    const list = el("ul", "source-list");
    for (const citation of answer.citations) {
      const entry = el("li");
      entry.append(el("span", "cite", citation.id), el("span", "source-file", citation.source));
      if (citation.page !== null) entry.append(el("span", "page-ref", `p. ${citation.page}`));
      entry.title = citation.page !== null ? `${citation.source}, page ${citation.page}` : citation.source;
      list.append(entry);
    }
    section.append(sectionTitle("Sources", answer.citations.length), list);
    body.append(section);
  }

  if (answer.chart_facts.length) {
    const details = el("details", "answer-section");
    details.append(el("summary", "", `Chart facts used (${answer.chart_facts.length})`));
    const grid = el("dl", "fact-grid");
    for (const fact of answer.chart_facts) {
      const pair = el("div");
      pair.append(el("dt", "", fact.label), el("dd", "", fact.value));
      grid.append(pair);
    }
    details.append(grid);
    body.append(details);
  }

  if (answer.warnings.length) {
    const details = el("details", "answer-section");
    details.append(el("summary", "", "Limitations and notes"));
    const list = el("ul", "warning-list");
    for (const warning of answer.warnings) list.append(el("li", "", warning));
    details.append(list);
    body.append(details);
  }

  if (answer.usage) {
    const usage = el("p", "answer-usage", answer.usage);
    usage.title = "Time to answer, and OpenAI input plus output tokens for this question";
    body.append(usage);
  }
  return item;
}

function errorMessage(message, retry) {
  const { item, body } = assistantShell();
  const box = el("div", "alert");
  box.setAttribute("role", "alert");
  const text = el("div");
  text.append(el("p", "alert-title", "The answer could not be completed"), el("p", "alert-message", message));
  if (retry) {
    const button = el("button", "retry", "Try again");
    button.type = "button";
    button.addEventListener("click", retry);
    text.append(button);
  }
  box.append(icon("alert", 20, "alert-icon"), text);
  body.append(box);
  return item;
}

function pendingMessage(readingChart) {
  const { item, body } = assistantShell();
  const row = el("div", "pending");
  const dots = el("span", "dots");
  dots.setAttribute("aria-hidden", "true");
  dots.append(el("span"), el("span"), el("span"));
  const label = el("span");
  row.append(dots, label);
  body.append(row);
  const started = Date.now();
  const tick = () => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    label.textContent = readingChart ? `Reading your chart (${seconds} s)` : `Working on it (${seconds} s)`;
  };
  tick();
  const timer = setInterval(tick, 1000);
  return { item, stop: () => clearInterval(timer) };
}

function showNotice(message) {
  setEmpty(false);
  messages.append(errorMessage(message, null));
  scrollToEnd();
}

/* History */

function renderHistory(list) {
  historyList.replaceChildren();
  for (const entry of list) {
    const item = el("li");
    item.dataset.id = entry.id;
    item.classList.toggle("active", !!conversation && conversation.id === entry.id);
    const open = el("button", "history-open", entry.title);
    open.type = "button";
    open.title = entry.title;
    open.addEventListener("click", () => {
      closeSidebar();
      location.hash = `#/c/${entry.id}`;
    });
    const remove = el("button", "icon-button small history-delete");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete conversation: ${entry.title}`);
    remove.append(icon("trash", 15));
    remove.addEventListener("click", () => deleteConversation(entry));
    item.append(open, remove);
    historyList.append(item);
  }
  historyEmpty.hidden = list.length > 0;
}

async function refreshHistory() {
  try {
    const { ok, data } = await api("/api/conversations");
    if (ok && data) renderHistory(data.conversations);
  } catch {
    // The list refreshes again after the next answer.
  }
}

async function deleteConversation(entry) {
  if (!window.confirm(`Delete "${entry.title}"? Its answers and saved chart will be removed.`)) return;
  const { ok, status } = await api(`/api/conversations/${entry.id}`, { method: "DELETE" });
  if (ok || status === 404) {
    if (conversation && conversation.id === entry.id) location.hash = "";
    await refreshHistory();
    announce("Conversation deleted.");
  }
}

/* Navigation */

function startNewChat() {
  view += 1;
  setChartPanelOpen(false);
  setConversation(null);
  messages.replaceChildren();
  setEmpty(true);
  clearFile();
  question.focus();
}

async function openConversation(id) {
  const token = ++view;
  const { ok, data } = await api(`/api/conversations/${encodeURIComponent(id)}`);
  if (token !== view) return;
  if (!ok || !data) {
    history.replaceState(null, "", location.pathname);
    startNewChat();
    refreshHistory();
    return;
  }
  setChartPanelOpen(false);
  setConversation(data.conversation, data.chart, data.chart_error);
  messages.replaceChildren();
  for (const message of data.messages) {
    messages.append(userMessage(message.question, message.chart_name), assistantMessage(message.answer));
  }
  setEmpty(data.messages.length === 0);
  clearFile();
  scrollToEnd(false);
}

function route() {
  const match = location.hash.match(/^#\/c\/([A-Za-z0-9_-]{22})$/);
  if (match) openConversation(match[1]);
  else startNewChat();
}

function closeSidebar() {
  app.classList.remove("sidebar-open");
  $("scrim").hidden = true;
  $("menu").setAttribute("aria-expanded", "false");
}

/* Sending */

async function send(text, file) {
  const token = view;
  const conversationId = conversation ? conversation.id : null;
  busy = true;
  updateComposer();
  setEmpty(false);
  const asked = userMessage(text, file ? file.name : null);
  const pending = pendingMessage(!!file);
  messages.append(asked, pending.item);
  scrollToEnd();

  const body = new FormData();
  body.append("question", text);
  if (file) body.append("image", file);
  if (conversationId) body.append("conversation_id", conversationId);

  let reply;
  try {
    reply = await api("/api/answer", { method: "POST", body });
  } catch {
    reply = { ok: false, data: { error: "Could not reach the local server. Check that the app is still running." } };
  }
  pending.stop();
  busy = false;
  updateComposer();
  if (token !== view) {
    refreshHistory(); // the user opened another conversation meanwhile
    return;
  }

  if (reply.ok && reply.data && reply.data.message) {
    pending.item.replaceWith(assistantMessage(reply.data.message.answer));
    setConversation(reply.data.conversation, reply.data.chart);
    if (!conversationId) history.replaceState(null, "", `#/c/${reply.data.conversation.id}`);
    if (file === selectedFile) clearFile();
    announce("Answer received.");
    refreshHistory();
  } else {
    const message = (reply.data && reply.data.error) || "The answer could not be completed. Please try again.";
    const failed = errorMessage(message, () => {
      asked.remove();
      failed.remove();
      send(text, file);
    });
    pending.item.replaceWith(failed);
    announce("The answer could not be completed.");
  }
  scrollToEnd();
}

function submit(event) {
  event.preventDefault();
  if (busy) return;
  const text = question.value;
  if (!text.trim() || [...text].length > MAX_CHARS) {
    showNotice(INVALID_QUESTION);
    return;
  }
  question.value = "";
  updateComposer();
  send(text.trim(), selectedFile);
}

/* Events */

form.addEventListener("submit", submit);
question.addEventListener("input", updateComposer);
question.addEventListener("keydown", (event) => {
  // Enter sends; Shift+Enter adds a line; never send while an IME is composing.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    form.requestSubmit();
  }
});

fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
$("attachment-remove").addEventListener("click", () => {
  clearFile();
  question.focus();
});

for (const type of ["dragenter", "dragover"]) {
  main.addEventListener(type, (event) => {
    if (!event.dataTransfer || !event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    form.classList.add("dragging");
  });
}
main.addEventListener("dragleave", (event) => {
  if (!main.contains(event.relatedTarget)) form.classList.remove("dragging");
});
main.addEventListener("drop", (event) => {
  if (!event.dataTransfer || !event.dataTransfer.files.length) return;
  event.preventDefault();
  form.classList.remove("dragging");
  chooseFile(event.dataTransfer.files[0]);
});

for (const chip of document.querySelectorAll(".suggestion")) {
  chip.addEventListener("click", () => {
    question.value = chip.dataset.example;
    updateComposer();
    question.focus();
  });
}

$("new-chat").addEventListener("click", () => {
  closeSidebar();
  if (location.hash) location.hash = "";
  else startNewChat();
});
$("menu").addEventListener("click", () => {
  const open = !app.classList.contains("sidebar-open");
  app.classList.toggle("sidebar-open", open);
  $("scrim").hidden = !open;
  $("menu").setAttribute("aria-expanded", String(open));
});
$("scrim").addEventListener("click", closeSidebar);
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  closeSidebar();
  if (!chartPanel.hidden) {
    setChartPanelOpen(false);
    chartBadge.focus();
  }
});
chartBadge.addEventListener("click", () => setChartPanelOpen(chartPanel.hidden));
document.addEventListener("click", (event) => {
  // A click anywhere outside the panel and its button closes the panel.
  if (!chartPanel.hidden && !chartPanel.contains(event.target) && !chartBadge.contains(event.target)) {
    setChartPanelOpen(false);
  }
});
window.addEventListener("hashchange", route);

refreshHistory();
route();
