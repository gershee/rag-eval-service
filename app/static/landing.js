(function () {
  "use strict";

  const TIMEOUT_MS = 75000;
  const SLOW_NOTICE_MS = 4000;
  const MAX_SNIPPET_CHARS = 420;

  const form = document.getElementById("search-form");
  const qInput = document.getElementById("q");
  const modeSelect = document.getElementById("mode");
  const strategySelect = document.getElementById("strategy");
  const collectionSelect = document.getElementById("collection");
  const submitBtn = document.getElementById("submit-btn");
  const statusEl = document.getElementById("status");
  const resultsEl = document.getElementById("results");
  const uploadForm = document.getElementById("upload-form");
  const uploadCollectionInput = document.getElementById("upload-collection");
  const uploadFilesInput = document.getElementById("upload-files");
  const uploadUrlInput = document.getElementById("upload-url");
  const uploadBtn = document.getElementById("upload-btn");
  const uploadStatusEl = document.getElementById("upload-status");
  let activeController = null;

  function safeHttpUrl(raw) {
    if (typeof raw !== "string" || !raw.trim()) return null;
    try {
      const parsed = new URL(raw);
      return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
    } catch (_err) {
      return null;
    }
  }

  function truncateText(text) {
    const clean = typeof text === "string" ? text.trim() : "";
    return clean.length <= MAX_SNIPPET_CHARS ? clean : clean.slice(0, MAX_SNIPPET_CHARS).trimEnd() + "\u2026";
  }

  function fmt(n) {
    return Number(n).toFixed(4);
  }

  function setStatus(message, isError) {
    statusEl.textContent = message;
    statusEl.classList.toggle("is-error", Boolean(isError));
  }

  function renderResults(hits) {
    resultsEl.replaceChildren();
    const frag = document.createDocumentFragment();
    for (const hit of hits) {
      const li = document.createElement("li");
      li.className = "result-item";

      const head = document.createElement("div");
      head.className = "result-head";
      const url = safeHttpUrl(hit.url);
      const titleEl = document.createElement(url ? "a" : "span");
      titleEl.className = "result-title";
      titleEl.textContent = hit.title || hit.doc_id || "Untitled document";
      if (url) {
        titleEl.href = url;
        titleEl.target = "_blank";
        titleEl.rel = "noopener noreferrer";
      }

      const meta = document.createElement("span");
      meta.className = "result-meta";
      meta.textContent = [hit.doc_id, hit.format].filter(Boolean).join(" \u00b7 ");
      head.append(titleEl, meta);

      const snippet = document.createElement("p");
      snippet.className = "result-text";
      snippet.textContent = truncateText(hit.text);

      const scores = document.createElement("p");
      scores.className = "result-scores";
      const parts = ["score " + fmt(hit.score)];
      if (hit.vector_score !== null && hit.vector_score !== undefined) parts.push("vector " + fmt(hit.vector_score));
      if (hit.bm25_score !== null && hit.bm25_score !== undefined) parts.push("bm25 " + fmt(hit.bm25_score));
      scores.textContent = parts.join(" \u00b7 ");

      li.append(head, snippet, scores);
      frag.appendChild(li);
    }
    resultsEl.appendChild(frag);
  }

  async function runSearch(event) {
    event.preventDefault();
    const q = qInput.value.trim();
    if (!q) return;

    if (activeController) activeController.abort();
    const controller = new AbortController();
    activeController = controller;
    let timedOut = false;

    const slowTimer = window.setTimeout(function () {
      if (activeController === controller) setStatus("Waking up the free-tier server, this can take ~30 s\u2026", false);
    }, SLOW_NOTICE_MS);
    const timeoutTimer = window.setTimeout(function () {
      timedOut = true;
      controller.abort();
    }, TIMEOUT_MS);

    submitBtn.disabled = true;
    setStatus("Searching\u2026", false);
    const params = new URLSearchParams({ q: q, k: "5", mode: modeSelect.value, strategy: strategySelect.value });
    if (collectionSelect && collectionSelect.value) {
      params.set("collection", collectionSelect.value);
    }

    try {
      const resp = await fetch("/search?" + params.toString(), {
        signal: controller.signal,
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) {
        let detail = "";
        try {
          const errBody = await resp.json();
          if (errBody && typeof errBody.detail === "string") detail = ": " + errBody.detail;
        } catch (_err) {}
        resultsEl.replaceChildren();
        setStatus("Search failed (HTTP " + resp.status + ")" + detail, true);
        return;
      }

      const data = await resp.json();
      const hits = Array.isArray(data.results) ? data.results : [];
      renderResults(hits);
      if (hits.length === 0) {
        setStatus("No matching chunks.", false);
        return;
      }
      const ms = Math.round(Number(data.latency_ms) || 0);
      const label = hits.length === 1 ? "1 result" : hits.length + " results";
      setStatus(label + " \u00b7 server latency " + ms + " ms \u00b7 " + data.mode + "/" + data.strategy, false);
    } catch (err) {
      if (timedOut) {
        resultsEl.replaceChildren();
        setStatus("Timed out after 75 s. The free-tier server may still be waking up; try again.", true);
      } else if (err && err.name === "AbortError") {
        return;
      } else {
        resultsEl.replaceChildren();
        setStatus("Network error: " + (err && err.message ? err.message : "request failed"), true);
      }
    } finally {
      window.clearTimeout(slowTimer);
      window.clearTimeout(timeoutTimer);
      if (activeController === controller) {
        activeController = null;
        submitBtn.disabled = false;
      }
    }
  }

  function setUploadStatus(message, isError) {
    if (!uploadStatusEl) return;
    uploadStatusEl.textContent = message;
    uploadStatusEl.classList.toggle("is-error", Boolean(isError));
  }

  async function loadCollections(preferredCollection) {
    if (!collectionSelect) return;
    try {
      const resp = await fetch("/collections", { headers: { Accept: "application/json" } });
      if (!resp.ok) return;
      const data = await resp.json();
      const list = Array.isArray(data.collections) ? data.collections : [];
      const currentVal = preferredCollection || collectionSelect.value || data.default_collection || "demo";
      const seen = new Set();
      collectionSelect.replaceChildren();

      const addOpt = function (value, label) {
        if (seen.has(value)) return;
        seen.add(value);
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = label;
        collectionSelect.appendChild(opt);
      };

      const defaultCol = data.default_collection || "demo";
      const defaultEntry = list.find(function (c) { return c.name === defaultCol; });
      addOpt(
        defaultCol,
        defaultEntry ? defaultCol + " (" + defaultEntry.doc_count + " docs)" : defaultCol + " (NYC regulations)"
      );
      for (const col of list) {
        if (col && typeof col.name === "string" && col.name !== defaultCol) {
          addOpt(col.name, col.name + " (" + col.doc_count + " docs)");
        }
      }
      if (seen.has(currentVal)) {
        collectionSelect.value = currentVal;
      }
    } catch (_err) {
      // Keep default option when DB is unavailable
    }
  }

  async function runUpload(event) {
    event.preventDefault();
    if (!uploadForm || !uploadCollectionInput) return;

    const col = uploadCollectionInput.value.trim();
    if (!/^[a-z0-9][a-z0-9_-]{0,62}$/.test(col)) {
      setUploadStatus("Collection name must be lowercase letters, numbers, '-' or '_'.", true);
      return;
    }
    if (col === "demo") {
      setUploadStatus("The 'demo' collection is read-only; choose another collection name.", true);
      return;
    }

    const files = uploadFilesInput && uploadFilesInput.files ? Array.from(uploadFilesInput.files) : [];
    const urlVal = uploadUrlInput ? uploadUrlInput.value.trim() : "";
    if (files.length === 0 && !urlVal) {
      setUploadStatus("Choose at least one file or enter a public HTTP(S) URL.", true);
      return;
    }

    uploadBtn.disabled = true;
    setUploadStatus("Uploading and indexing\u2026", false);

    try {
      let resp;
      const endpoint = "/collections/" + encodeURIComponent(col) + "/documents";
      if (files.length > 0) {
        const fd = new FormData();
        for (const f of files) {
          fd.append("files", f, f.name);
        }
        if (urlVal) fd.append("url", urlVal);
        resp = await fetch(endpoint, { method: "POST", body: fd });
      } else {
        resp = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify({ url: urlVal }),
        });
      }

      if (!resp.ok) {
        let detail = "";
        try {
          const errBody = await resp.json();
          if (errBody && typeof errBody.detail === "string") detail = ": " + errBody.detail;
        } catch (_err) {}
        setUploadStatus("Upload failed (HTTP " + resp.status + ")" + detail, true);
        return;
      }

      const body = await resp.json();
      const count = Array.isArray(body.ingested) ? body.ingested.length : 0;
      const structChunks = body.total_chunks && typeof body.total_chunks.structure === "number"
        ? body.total_chunks.structure
        : 0;
      setUploadStatus(
        "Indexed " + count + " document(s) into '" + body.collection + "' (" +
        body.total_documents + " total docs, " + structChunks + " structure chunks).",
        false
      );
      if (uploadFilesInput) uploadFilesInput.value = "";
      if (uploadUrlInput) uploadUrlInput.value = "";
      await loadCollections(body.collection);
    } catch (err) {
      setUploadStatus("Upload error: " + (err && err.message ? err.message : "request failed"), true);
    } finally {
      uploadBtn.disabled = false;
    }
  }

  form.addEventListener("submit", runSearch);
  if (uploadForm) {
    uploadForm.addEventListener("submit", runUpload);
  }
  loadCollections();
  for (const btn of document.querySelectorAll(".example")) {
    btn.addEventListener("click", function () {
      const exampleQuery = btn.getAttribute("data-q") || "";
      if (!exampleQuery) return;
      qInput.value = exampleQuery;
      form.requestSubmit();
    });
  }
})();
