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

  let isDraggingSplit = false;
  let currentSplit = 52;
  let hasResult = false;
  let activeController = null;
  let requestSeq = 0;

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
    el.samplesStrip.querySelectorAll(".sample-thumb").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.filename === filename);
    });
  }

  function renderPrediction(data) {
    clearError();
    hasResult = true;

    el.dropzone.hidden = true;
    el.compareWrapper.hidden = false;
    el.newUploadBtn.hidden = false;

    const mime = data.image_mime || "image/png";
    el.originalImg.src = `data:${mime};base64,${data.original_b64}`;
    el.gradcamImg.src = `data:${mime};base64,${data.gradcam_b64}`;
    el.specimenName.textContent = data.source_name || "uploaded specimen";

    el.readoutEmpty.hidden = true;
    el.readoutBody.hidden = false;

    const isHealthy = Boolean(data.is_healthy);
    el.verdictTag.classList.toggle("healthy", isHealthy);
    el.verdictTag.classList.toggle("diseased", !isHealthy);
    el.verdictText.textContent = isHealthy ? "HEALTHY" : "DISEASE DETECTED";

    el.primaryConfidence.textContent = `${(data.confidence * 100).toFixed(2)}%`;
    el.conditionTitle.textContent = data.condition;
    el.speciesSubtitle.textContent = data.species;

    el.topkList.innerHTML = "";
    const barFills = [];
    (data.top3 || []).forEach((item, index) => {
      const li = document.createElement("li");
      li.className = "topk-item";

      const row = document.createElement("div");
      row.className = "topk-row";

      const name = document.createElement("span");
      name.className = "topk-name";
      const label = `${item.species} — ${item.condition}`;
      name.textContent = label;
      name.title = label;

      const pct = document.createElement("span");
      pct.className = "topk-pct";
      const pctNum = item.confidence * 100;
      pct.textContent = `${pctNum.toFixed(2)}%`;

      row.append(name, pct);

      const track = document.createElement("div");
      track.className = "bar-track";

      const fill = document.createElement("div");
      fill.className = `bar-fill ${index === 0 ? (isHealthy ? "healthy" : "diseased") : "secondary"}`;
      track.appendChild(fill);

      li.append(row, track);
      el.topkList.appendChild(li);
      barFills.push({ node: fill, width: Math.max(0.5, pctNum) });
    });

    requestAnimationFrame(() => {
      barFills.forEach(({ node, width }) => {
        node.style.width = `${Math.min(100, width)}%`;
      });
    });

    el.metricLatency.textContent = `${Number(data.latency_ms).toFixed(1)} ms`;
    el.metricResolution.textContent = `${data.image_size}×${data.image_size}`;
  }

  async function runPrediction(url, fetchOptions, sampleFilename) {
    if (activeController) activeController.abort();
    const controller = new AbortController();
    activeController = controller;
    const mySeq = ++requestSeq;

    updateActiveSampleHighlight(sampleFilename);
    clearError();

    if (hasResult) {
      setLoading(true);
    } else {
      el.specimenName.textContent = "analyzing…";
      const emptyTitle = el.readoutEmpty.querySelector(".empty-serif");
      if (emptyTitle) emptyTitle.textContent = "Analyzing specimen…";
    }

    try {
      const res = await fetch(url, { ...fetchOptions, signal: controller.signal });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Prediction failed." }));
        throw new Error(err.detail || `Server error (${res.status})`);
      }

      const data = await res.json();
      if (mySeq !== requestSeq) return;
      renderPrediction(data);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (mySeq !== requestSeq) return;
      if (!hasResult) {
        el.dropzone.hidden = false;
        el.compareWrapper.hidden = true;
        el.newUploadBtn.hidden = true;
        el.specimenName.textContent = "—";
        const emptyTitle = el.readoutEmpty.querySelector(".empty-serif");
        if (emptyTitle) emptyTitle.textContent = "Awaiting specimen";
      }
      showError(err.message || "Unable to analyze this image.");
    } finally {
      if (mySeq === requestSeq) {
        activeController = null;
        setLoading(false);
      }
    }
  }

  function predictFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    runPrediction("/api/predict?alpha=1.0", { method: "POST", body: formData }, null);
  }

  function predictSample(filename) {
    const url = `/api/predict?sample_name=${encodeURIComponent(filename)}&alpha=1.0`;
    runPrediction(url, { method: "POST" }, filename);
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
      const samples = (await res.json()).samples || [];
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
        btn.addEventListener("click", () => predictSample(sample.filename));
        el.samplesStrip.appendChild(btn);
      });

      el.samplesSection.hidden = false;
    } catch {
      // Leave strip hidden gracefully if samples endpoint is unavailable
    }
  }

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
    if (file) predictFile(file);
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
    if (file) predictFile(file);
  });

  el.compareStage.addEventListener("dragover", (e) => e.preventDefault());
  el.compareStage.addEventListener("drop", (e) => {
    e.preventDefault();
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) predictFile(file);
  });

  function updateSplitFromPointer(clientX) {
    const rect = el.compareStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  }

  el.compareStage.addEventListener("pointerdown", (e) => {
    if (!hasResult || !el.stageLoading.hidden) return;
    if (e.button !== 0 && e.pointerType === "mouse") return;
    isDraggingSplit = true;
    try {
      el.compareStage.setPointerCapture(e.pointerId);
    } catch {
      // Fallback safely if browser denies capture
    }
    updateSplitFromPointer(e.clientX);
  });

  el.compareStage.addEventListener("pointermove", (e) => {
    if (!isDraggingSplit) return;
    updateSplitFromPointer(e.clientX);
  });

  const endDrag = (e) => {
    if (!isDraggingSplit) return;
    isDraggingSplit = false;
    try {
      if (e && el.compareStage.hasPointerCapture(e.pointerId)) {
        el.compareStage.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore release errors on detached pointers
    }
  };
  el.compareStage.addEventListener("pointerup", endDrag);
  el.compareStage.addEventListener("pointercancel", endDrag);

  el.splitHandle.addEventListener("keydown", (e) => {
    if (!hasResult) return;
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

  el.opacitySlider.addEventListener("input", () => {
    setOpacity(Number(el.opacitySlider.value));
  });

  el.resetSplitBtn.addEventListener("click", () => setSplit(50));
  el.fullOverlayBtn.addEventListener("click", () => {
    setSplit(100);
    if (Number(el.opacitySlider.value) < 25) setOpacity(50);
  });

  setSplit(52);
  setOpacity(45);
  loadHealth();
  loadSamples();
})();
