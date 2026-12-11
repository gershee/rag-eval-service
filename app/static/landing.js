(function () {
  "use strict";

  const TIMEOUT_MS = 75000;
  const SLOW_NOTICE_MS = 4000;
  const MAX_SNIPPET_CHARS = 420;

  const form = document.getElementById("search-form");
  const qInput = document.getElementById("q");
  const modeSelect = document.getElementById("mode");
  const strategySelect = document.getElementById("strategy");
  const submitBtn = document.getElementById("submit-btn");
  const statusEl = document.getElementById("status");
  const resultsEl = document.getElementById("results");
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

  form.addEventListener("submit", runSearch);
  for (const btn of document.querySelectorAll(".example")) {
    btn.addEventListener("click", function () {
      const exampleQuery = btn.getAttribute("data-q") || "";
      if (!exampleQuery) return;
      qInput.value = exampleQuery;
      form.requestSubmit();
    });
  }
})();
