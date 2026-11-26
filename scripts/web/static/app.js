// Human Design Q&A page: one form, one JSON request, results built with DOM APIs.
// innerHTML is used only for a constant icon and the server-rendered answer HTML
// (CommonMark with raw HTML, links and images disabled).
"use strict";

const MAX_CHARS = 2000;
const MAX_BYTES = 20 * 1024 * 1024;
const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "gif"];
const INVALID_QUESTION = "Enter a question of 1 to 2,000 characters that is not only whitespace.";

const form = document.getElementById("ask");
const question = document.getElementById("question");
const counter = document.getElementById("question-count");
const fileInput = document.getElementById("image");
const dropzone = document.getElementById("dropzone");
const preview = document.getElementById("file-preview");
const thumb = document.getElementById("file-thumb");
const fileName = document.getElementById("file-name");
const fileSize = document.getElementById("file-size");
const removeButton = document.getElementById("file-remove");
const submitButton = document.getElementById("submit");
const statusLine = document.getElementById("status");
const result = document.getElementById("result");

let selectedFile = null;
let previewUrl = null;
let timer = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function setStatus(message, isError = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle("error", isError);
}

function updateCounter() {
  // Count characters the way the server does (code points, not UTF-16 units).
  const length = [...question.value].length;
  counter.textContent = `${length} / ${MAX_CHARS}`;
  counter.classList.toggle("near-limit", length > MAX_CHARS * 0.9);
}

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function clearFile() {
  selectedFile = null;
  fileInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  thumb.removeAttribute("src");
  preview.hidden = true;
  dropzone.hidden = false;
}

function chooseFile(file) {
  if (!file) return;
  const extension = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
  if (!IMAGE_EXTENSIONS.includes(extension)) {
    clearFile();
    setStatus("Upload a PNG, JPEG, WebP or GIF image.", true);
    return;
  }
  if (file.size === 0 || file.size > MAX_BYTES) {
    clearFile();
    setStatus("The image must not be empty and can be at most 20 MB.", true);
    return;
  }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  thumb.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = formatSize(file.size);
  preview.hidden = false;
  dropzone.hidden = true;
  setStatus("");
}

function setBusy(busy) {
  submitButton.disabled = busy;
  submitButton.classList.toggle("busy", busy);
  submitButton.querySelector(".submit-label").textContent = busy ? "Working" : "Ask";
  clearInterval(timer);
  if (!busy) return;
  const started = Date.now();
  const extra = selectedFile ? " Reading a chart for the first time can take a few minutes." : "";
  const tick = () => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    setStatus(`Working on your question (${seconds} s).${extra}`);
  };
  tick();
  timer = setInterval(tick, 1000);
}

function showSkeleton() {
  const card = el("div", "card skeleton");
  card.setAttribute("aria-hidden", "true");
  for (let i = 0; i < 4; i += 1) card.append(el("span"));
  result.replaceChildren(card);
}

function showError(message) {
  const card = el("div", "card alert");
  card.setAttribute("role", "alert");
  const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  icon.setAttribute("viewBox", "0 0 24 24");
  icon.setAttribute("width", "20");
  icon.setAttribute("height", "20");
  icon.setAttribute("class", "alert-icon");
  icon.setAttribute("aria-hidden", "true");
  icon.innerHTML =
    '<circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/>' +
    '<path d="M12 7.5v5.5M12 16.5h.01" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>';
  const body = el("div");
  body.append(el("p", "alert-title", "The answer could not be completed"), el("p", "alert-message", message));
  card.append(icon, body);
  result.replaceChildren(card);
}

function sectionTitle(text, count) {
  const title = el("h2", "section-title", text);
  if (count !== undefined) title.append(el("span", "count", String(count)));
  return title;
}

function showAnswer(answer) {
  const card = el("article", "card answer");
  card.append(el("p", "eyebrow", "Your question"), el("p", "asked", answer.question));

  if (answer.html !== null) {
    const body = el("div", "prose");
    body.innerHTML = answer.html; // Rendered server-side with raw HTML, links and images disabled.
    card.append(body);
  } else {
    card.append(el("div", `notice-box ${answer.tone}`, answer.text));
  }

  if (answer.citations.length) {
    const section = el("section", "section");
    const list = el("ol", "source-list");
    for (const citation of answer.citations) {
      const item = el("li");
      item.append(el("span", "cite", citation.id), el("span", "source-file", citation.source));
      if (citation.page !== null) item.append(el("span", "page-ref", `Page ${citation.page}`));
      list.append(item);
    }
    section.append(sectionTitle("Sources", answer.citations.length), list);
    card.append(section);
  }

  if (answer.chart_facts.length) {
    const details = el("details", "section");
    details.append(el("summary", "", "Chart facts used"));
    const grid = el("dl", "fact-grid");
    for (const fact of answer.chart_facts) {
      const pair = el("div");
      pair.append(el("dt", "", fact.label), el("dd", "", fact.value));
      grid.append(pair);
    }
    details.append(grid);
    card.append(details);
  }

  if (answer.warnings.length) {
    const details = el("details", "section");
    details.append(el("summary", "", "Limitations and notes"));
    const list = el("ul", "warning-list");
    for (const warning of answer.warnings) list.append(el("li", "", warning));
    details.append(list);
    card.append(details);
  }

  result.replaceChildren(card);
}

async function submit(event) {
  event.preventDefault();
  if (submitButton.disabled) return;
  if (!question.value.trim() || [...question.value].length > MAX_CHARS) {
    setStatus(INVALID_QUESTION, true);
    question.focus();
    return;
  }
  const body = new FormData();
  body.append("question", question.value);
  if (selectedFile) body.append("image", selectedFile);

  setBusy(true);
  showSkeleton();
  try {
    const response = await fetch("/api/answer", { method: "POST", body, credentials: "same-origin" });
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    if (response.ok && data && data.answer) {
      showAnswer(data.answer);
    } else {
      showError((data && data.error) || "The answer could not be completed. Please try again later.");
    }
    setStatus("");
  } catch {
    showError("Could not reach the local server. Check that the app is still running.");
    setStatus("");
  } finally {
    setBusy(false);
    result.focus({ preventScroll: true });
    result.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

question.addEventListener("input", updateCounter);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) form.requestSubmit();
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    question.value = chip.dataset.example;
    updateCounter();
    question.focus();
  });
}

fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
removeButton.addEventListener("click", () => {
  clearFile();
  fileInput.focus();
});

for (const type of ["dragenter", "dragover"]) {
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  });
}
for (const type of ["dragleave", "drop"]) {
  dropzone.addEventListener(type, () => dropzone.classList.remove("dragging"));
}
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  chooseFile(event.dataTransfer.files[0]);
});

form.addEventListener("submit", submit);
updateCounter();
