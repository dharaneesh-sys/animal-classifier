"use strict";

const MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];

const els = {
  statusPill: document.getElementById("model-status"),
  statusText: document.getElementById("model-status-text"),
  dropzone: document.getElementById("dropzone"),
  input: document.getElementById("image-input"),
  previewRow: document.getElementById("preview-row"),
  preview: document.getElementById("preview"),
  fileName: document.getElementById("file-name"),
  fileSize: document.getElementById("file-size"),
  removeButton: document.getElementById("remove-button"),
  predictButton: document.getElementById("predict-button"),
  predictLabel: document.getElementById("predict-label"),
  spinner: document.getElementById("spinner"),
  errorBanner: document.getElementById("error-banner"),
  errorMessage: document.getElementById("error-message"),
  results: document.getElementById("results"),
  topLabel: document.getElementById("top-label"),
  topConfidence: document.getElementById("top-confidence"),
  bars: document.getElementById("bars"),
  resetButton: document.getElementById("reset-button"),
};

let selectedFile = null;
let previewUrl = null;
let predicting = false;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatPercent(confidence) {
  return `${(confidence * 100).toFixed(1)}%`;
}

function showError(message) {
  els.errorMessage.textContent = message;
  els.errorBanner.hidden = false;
}

function hideError() {
  els.errorBanner.hidden = true;
  els.errorMessage.textContent = "";
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`status ${response.status}`);
    const data = await response.json();
    if (data.model_loaded) {
      els.statusPill.classList.add("is-ready");
      els.statusPill.classList.remove("is-not-ready");
      els.statusText.textContent = "Model ready";
    } else {
      els.statusPill.classList.add("is-not-ready");
      els.statusPill.classList.remove("is-ready");
      els.statusText.textContent = "Model not trained yet";
    }
    if (data.message) els.statusPill.title = data.message;
  } catch (error) {
    els.statusPill.classList.remove("is-ready", "is-not-ready");
    els.statusText.textContent = "Status unavailable";
  }
}

function setPredicting(isPredicting) {
  predicting = isPredicting;
  els.predictButton.disabled = isPredicting || !selectedFile;
  els.spinner.hidden = !isPredicting;
  els.predictLabel.textContent = isPredicting ? "Predicting\u2026" : "Predict";
  els.predictButton.setAttribute("aria-busy", String(isPredicting));
}

function clearPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  els.preview.removeAttribute("src");
  els.preview.alt = "";
  els.previewRow.hidden = true;
  els.fileName.textContent = "";
  els.fileSize.textContent = "";
}

function selectFile(file) {
  hideError();
  els.results.hidden = true;
  if (!file) return;

  if (!ALLOWED_TYPES.includes(file.type)) {
    selectedFile = null;
    clearPreview();
    els.predictButton.disabled = true;
    showError("Unsupported file type. Please upload a JPEG, PNG, or WebP image.");
    return;
  }
  if (file.size > MAX_BYTES) {
    selectedFile = null;
    clearPreview();
    els.predictButton.disabled = true;
    showError(`"${file.name}" is too large (${formatBytes(file.size)}). Maximum upload size is 10 MB.`);
    return;
  }
  if (file.size === 0) {
    selectedFile = null;
    clearPreview();
    els.predictButton.disabled = true;
    showError("That file is empty. Please choose an image file.");
    return;
  }

  selectedFile = file;
  clearPreview();
  previewUrl = URL.createObjectURL(file);
  els.preview.src = previewUrl;
  els.preview.alt = `Preview of ${file.name}`;
  els.fileName.textContent = file.name;
  els.fileSize.textContent = formatBytes(file.size);
  els.previewRow.hidden = false;
  els.predictButton.disabled = predicting;
}

function resetAll() {
  selectedFile = null;
  els.input.value = "";
  clearPreview();
  hideError();
  els.results.hidden = true;
  els.bars.replaceChildren();
  els.topLabel.textContent = "\u2014";
  els.topConfidence.textContent = "0%";
  setPredicting(false);
  els.dropzone.focus();
}

function renderResults(data) {
  const predictions = Array.isArray(data.predictions) ? data.predictions : [];
  if (!predictions.length) throw new Error("empty predictions");

  const top = predictions[0];
  els.topLabel.textContent = data.label || top.label;
  els.topConfidence.textContent = formatPercent(
    typeof data.confidence === "number" ? data.confidence : top.confidence
  );

  els.bars.replaceChildren();
  const fills = [];
  predictions.slice(0, 5).forEach((prediction, index) => {
    const row = document.createElement("li");
    row.className = index === 0 ? "bar-row is-top" : "bar-row";

    const rank = document.createElement("span");
    rank.className = "bar-rank";
    rank.textContent = `${index + 1}.`;

    const label = document.createElement("span");
    label.className = "bar-label";
    label.textContent = prediction.label;

    const track = document.createElement("span");
    track.className = "bar-track";
    track.setAttribute("role", "img");
    track.setAttribute("aria-label", `${prediction.label}: ${formatPercent(prediction.confidence)}`);
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.dataset.width = `${Math.max(0, Math.min(1, prediction.confidence)) * 100}%`;
    track.appendChild(fill);
    fills.push(fill);

    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = formatPercent(prediction.confidence);

    row.append(rank, label, track, value);
    els.bars.appendChild(row);
  });

  els.results.hidden = false;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      for (const fill of fills) fill.style.width = fill.dataset.width;
    });
  });
}

async function errorMessageFrom(response) {
  let detail = "";
  try {
    const data = await response.json();
    if (data && typeof data.detail === "string") detail = data.detail;
  } catch (ignored) {
    detail = "";
  }
  if (!detail) detail = `Request failed (${response.status}). Please try again.`;
  if (response.status === 503 && !/train|README/i.test(detail)) {
    detail += " Train the model first, then restart the dashboard (see README.md).";
  }
  return detail;
}

async function runPrediction() {
  if (!selectedFile || predicting) return;
  hideError();
  els.results.hidden = true;
  setPredicting(true);
  try {
    const formData = new FormData();
    formData.append("image", selectedFile);
    const response = await fetch("/api/predict", { method: "POST", body: formData });
    if (!response.ok) {
      showError(await errorMessageFrom(response));
      return;
    }
    const data = await response.json();
    renderResults(data);
  } catch (error) {
    showError("Could not reach the server. Make sure the dashboard is running, then try again.");
  } finally {
    setPredicting(false);
  }
}

els.input.addEventListener("change", () => selectFile(els.input.files[0] || null));

els.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    els.input.click();
  }
});

["dragenter", "dragover"].forEach((type) => {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.classList.add("is-dragging");
  });
});
["dragleave", "drop"].forEach((type) => {
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.classList.remove("is-dragging");
  });
});
els.dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) selectFile(file);
});

els.removeButton.addEventListener("click", () => {
  selectedFile = null;
  els.input.value = "";
  clearPreview();
  hideError();
  els.results.hidden = true;
  els.predictButton.disabled = true;
  els.dropzone.focus();
});

els.predictButton.addEventListener("click", runPrediction);
els.resetButton.addEventListener("click", resetAll);

refreshStatus();
window.setInterval(refreshStatus, 10000);
