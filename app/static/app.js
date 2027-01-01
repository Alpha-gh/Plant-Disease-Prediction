/* Botanical Field Lab — Interactive Client Logic */

(() => {
  "use strict";

  const el = {
    statusDot: document.getElementById("statusDot"),
    statusText: document.getElementById("statusText"),
    f1Chip: document.getElementById("f1Chip"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    newUploadBtn: document.getElementById("newUploadBtn"),
    compareWrapper: document.getElementById("compareWrapper"),
    compareStage: document.getElementById("compareStage"),
    originalImg: document.getElementById("originalImg"),
    gradcamImg: document.getElementById("gradcamImg"),
    camTag: document.getElementById("camTag"),
    splitHandle: document.getElementById("splitHandle"),
    stageLoading: document.getElementById("stageLoading"),
    opacitySlider: document.getElementById("opacitySlider"),
    opacityValue: document.getElementById("opacityValue"),
    resetSplitBtn: document.getElementById("resetSplitBtn"),
    fullOverlayBtn: document.getElementById("fullOverlayBtn"),
    errorBanner: document.getElementById("errorBanner"),
    samplesSection: document.getElementById("samplesSection"),
    samplesStrip: document.getElementById("samplesStrip"),
    specimenName: document.getElementById("specimenName"),
    readoutEmpty: document.getElementById("readoutEmpty"),
    readoutBody: document.getElementById("readoutBody"),
    verdictTag: document.getElementById("verdictTag"),
    verdictText: document.getElementById("verdictText"),
    primaryConfidence: document.getElementById("primaryConfidence"),
    conditionTitle: document.getElementById("conditionTitle"),
    speciesSubtitle: document.getElementById("speciesSubtitle"),
    topkList: document.getElementById("topkList"),
    metricLatency: document.getElementById("metricLatency"),
    metricResolution: document.getElementById("metricResolution"),
    metricBackbone: document.getElementById("metricBackbone"),
    metricClasses: document.getElementById("metricClasses"),
  };

  let activeSampleName = null;
  let isDraggingSplit = false;
  let currentSplit = 52;

  function showError(message) {
    el.errorBanner.textContent = message;
    el.errorBanner.hidden = false;
  }

  function clearError() {
    el.errorBanner.textContent = "";
    el.errorBanner.hidden = true;
  }

  function setSplit(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    currentSplit = clamped;
    el.compareStage.style.setProperty("--split", `${clamped}%`);
    el.splitHandle.setAttribute("aria-valuenow", String(Math.round(clamped)));
  }

  function setOpacity(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    el.opacitySlider.value = String(clamped);
    el.opacityValue.textContent = `${clamped}%`;
    el.compareStage.style.setProperty("--cam-opacity", String(clamped / 100));
  }

  function setLoading(loading) {
    el.stageLoading.hidden = !loading;
  }

  function updateActiveSampleHighlight(filename) {
    activeSampleName = filename;
    const buttons = el.samplesStrip.querySelectorAll(".sample-thumb");
    buttons.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.filename === filename);
    });
  }

  function renderPrediction(data) {
    clearError();

    // Switch stage from dropzone to interactive comparison view
    el.dropzone.hidden = true;
    el.compareWrapper.hidden = false;
    el.newUploadBtn.hidden = false;

    el.originalImg.src = `data:image/png;base64,${data.original_b64}`;
    el.gradcamImg.src = `data:image/png;base64,${data.gradcam_b64}`;
    el.specimenName.textContent = data.source_name || "uploaded specimen";

    // Right readout panel
    el.readoutEmpty.hidden = true;
    el.readoutBody.hidden = false;

    const isHealthy = Boolean(data.is_healthy);
    el.verdictTag.classList.toggle("healthy", isHealthy);
    el.verdictTag.classList.toggle("diseased", !isHealthy);
    el.verdictText.textContent = isHealthy ? "HEALTHY" : "DISEASE DETECTED";

    el.primaryConfidence.textContent = `${(data.confidence * 100).toFixed(2)}%`;
    el.conditionTitle.textContent = data.condition;
    el.speciesSubtitle.textContent = data.species;

    // Top-3 differential breakdown with animated bars
    el.topkList.innerHTML = "";
    const barFills = [];
    (data.top3 || []).forEach((item, index) => {
      const li = document.createElement("li");
      li.className = "topk-item";

      const row = document.createElement("div");
      row.className = "topk-row";

      const name = document.createElement("span");
      name.className = "topk-name";
      name.textContent = `${item.species} — ${item.condition}`;
      name.title = `${item.species} — ${item.condition}`;

      const pct = document.createElement("span");
      pct.className = "topk-pct";
      const pctNum = item.confidence * 100;
      pct.textContent = `${pctNum.toFixed(2)}%`;

      row.appendChild(name);
      row.appendChild(pct);

      const track = document.createElement("div");
      track.className = "bar-track";

      const fill = document.createElement("div");
      fill.className = "bar-fill";
      if (index === 0) {
        fill.classList.add(isHealthy ? "healthy" : "diseased");
      } else {
        fill.classList.add("secondary");
      }
      track.appendChild(fill);

      li.appendChild(row);
      li.appendChild(track);
      el.topkList.appendChild(li);
      barFills.push({ node: fill, width: Math.max(0.5, pctNum) });
    });

    // Trigger CSS width animation on next frame
    requestAnimationFrame(() => {
      barFills.forEach(({ node, width }) => {
        node.style.width = `${Math.min(100, width)}%`;
      });
    });

    // Telemetry footer
    el.metricLatency.textContent = `${Number(data.latency_ms).toFixed(1)} ms`;
    el.metricResolution.textContent = `${data.image_size}×${data.image_size}`;
  }

  async function runPredictionWithFile(file) {
    if (!file) return;
    updateActiveSampleHighlight(null);
    clearError();

    // Ensure stage shows loading feedback
    if (el.compareWrapper.hidden) {
      el.dropzone.hidden = true;
      el.compareWrapper.hidden = false;
      el.newUploadBtn.hidden = false;
    }
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("/api/predict?alpha=1.0", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Prediction failed." }));
        throw new Error(err.detail || `Server error (${res.status})`);
      }

      const data = await res.json();
      renderPrediction(data);
    } catch (err) {
      showError(err.message || "Unable to analyze this image.");
    } finally {
      setLoading(false);
    }
  }

  async function runPredictionWithSample(filename) {
    updateActiveSampleHighlight(filename);
    clearError();

    if (el.compareWrapper.hidden) {
      el.dropzone.hidden = true;
      el.compareWrapper.hidden = false;
      el.newUploadBtn.hidden = false;
    }
    setLoading(true);

    try {
      const url = `/api/predict?sample_name=${encodeURIComponent(filename)}&alpha=1.0`;
      const res = await fetch(url, { method: "POST" });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Prediction failed." }));
        throw new Error(err.detail || `Server error (${res.status})`);
      }

      const data = await res.json();
      renderPrediction(data);
    } catch (err) {
      showError(err.message || "Unable to analyze the selected sample.");
    } finally {
      setLoading(false);
    }
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (res.ok && data.status === "ok") {
        el.statusDot.classList.add("online");
        const devShort = data.device === "cuda" ? "CUDA" : "CPU";
        el.statusText.textContent = `${data.model_name} · ${devShort} · ${data.num_classes} Classes`;
        el.f1Chip.textContent =
          data.val_macro_f1 !== null ? `F1 ${Number(data.val_macro_f1).toFixed(4)}` : "F1 N/A";
        el.metricBackbone.textContent = data.model_name;
        el.metricClasses.textContent = String(data.num_classes);
        el.metricResolution.textContent = `${data.image_size}×${data.image_size}`;
      } else {
        el.statusDot.classList.add("offline");
        el.statusText.textContent = "Checkpoint Missing";
        el.f1Chip.textContent = "OFFLINE";
        showError("Model checkpoint not found. Run `python -m src.train` to generate outputs/best_model.pth.");
      }
    } catch {
      el.statusDot.classList.add("offline");
      el.statusText.textContent = "Backend Unreachable";
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const data = await res.json();
      const samples = data.samples || [];
      if (!samples.length) return;

      el.samplesStrip.innerHTML = "";
      samples.forEach((sample) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-thumb";
        btn.dataset.filename = sample.filename;
        btn.setAttribute("role", "listitem");
        btn.title = `${sample.label} (${sample.filename})`;

        const img = document.createElement("img");
        img.src = sample.url;
        img.alt = sample.label;
        img.loading = "lazy";

        btn.appendChild(img);
        btn.addEventListener("click", () => runPredictionWithSample(sample.filename));
        el.samplesStrip.appendChild(btn);
      });

      el.samplesSection.hidden = false;
    } catch {
      // Leave strip hidden gracefully if samples endpoint is unavailable
    }
  }

  // ── Drag-and-drop / File picker wiring ────────────────────────────
  function openFilePicker() {
    el.fileInput.value = "";
    el.fileInput.click();
  }

  el.dropzone.addEventListener("click", openFilePicker);
  el.newUploadBtn.addEventListener("click", openFilePicker);

  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openFilePicker();
    }
  });

  el.fileInput.addEventListener("change", () => {
    const file = el.fileInput.files && el.fileInput.files[0];
    if (file) runPredictionWithFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropzone.classList.add("drag-active");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    el.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("drag-active");
    });
  });

  el.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) runPredictionWithFile(file);
  });

  // Also allow dropping a replacement image directly onto the active comparison stage
  el.compareStage.addEventListener("dragover", (e) => e.preventDefault());
  el.compareStage.addEventListener("drop", (e) => {
    e.preventDefault();
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) runPredictionWithFile(file);
  });

  // ── Comparison slider dragging & keyboard accessibility ───────────
  function updateSplitFromPointer(clientX) {
    const rect = el.compareStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplit(pct);
  }

  el.compareStage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    isDraggingSplit = true;
    el.compareStage.setPointerCapture(e.pointerId);
    updateSplitFromPointer(e.clientX);
  });

  el.compareStage.addEventListener("pointermove", (e) => {
    if (!isDraggingSplit) return;
    updateSplitFromPointer(e.clientX);
  });

  const endDrag = () => {
    isDraggingSplit = false;
  };
  el.compareStage.addEventListener("pointerup", endDrag);
  el.compareStage.addEventListener("pointercancel", endDrag);

  el.splitHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplit(currentSplit - 4);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplit(currentSplit + 4);
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplit(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplit(100);
    }
  });

  // ── Opacity slider & quick stage buttons ──────────────────────────
  el.opacitySlider.addEventListener("input", () => {
    setOpacity(Number(el.opacitySlider.value));
  });

  el.resetSplitBtn.addEventListener("click", () => setSplit(50));
  el.fullOverlayBtn.addEventListener("click", () => {
    setSplit(100);
    if (Number(el.opacitySlider.value) < 25) {
      setOpacity(50);
    }
  });

  // Initialize
  setSplit(52);
  setOpacity(45);
  loadHealth();
  loadSamples();
})();
