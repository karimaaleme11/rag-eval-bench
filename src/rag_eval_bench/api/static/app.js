"use strict";

const $ = (id) => document.getElementById(id);

/* --- Tab Switching --- */
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = tab.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.toggle("active", t === tab);
      t.setAttribute("aria-selected", String(t === tab));
    });
    document.querySelectorAll(".panel-grid").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${target}`);
    });
  });
});

/* --- Copy to Clipboard --- */
document.addEventListener("click", async (e) => {
  const btn = e.target.closest(".btn-copy");
  if (!btn) return;
  const target = $(btn.dataset.copyTarget);
  if (!target) return;
  try {
    await navigator.clipboard.writeText(target.textContent || "");
    const prev = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => {
      btn.textContent = prev;
    }, 1200);
  } catch {
    // Clipboard unavailable in non-secure context
  }
});

/* --- JSON Drawer Toggles --- */
function wireJsonToggle(btnId, preId) {
  const btn = $(btnId);
  const pre = $(preId);
  if (!btn || !pre) return;
  btn.addEventListener("click", () => {
    pre.classList.toggle("hidden");
  });
}
wireJsonToggle("toggle-ingest-json", "ingest-json");
wireJsonToggle("toggle-query-json", "query-json");
wireJsonToggle("toggle-eval-json", "eval-json");

/* --- Health Status Strip --- */
function setPill(id, state, text) {
  const pill = $(id);
  const dot = pill.querySelector(".dot");
  const val = pill.querySelector(".pill-val");
  dot.className = `dot ${state === "up" ? "dot-up" : state === "down" ? "dot-down" : "dot-muted"}`;
  val.textContent = text;
}

async function refreshHealth() {
  try {
    const res = await fetch("/api/v1/health");
    const data = await res.json();
    setPill("pill-api", res.ok ? "up" : "down", data.status || String(res.status));
    const pg = data.components?.postgres;
    const rd = data.components?.redis;
    setPill("pill-postgres", pg?.status || "down", pg?.latency_ms != null ? `${pg.latency_ms} ms` : "down");
    setPill("pill-redis", rd?.status || "down", rd?.latency_ms != null ? `${rd.latency_ms} ms` : "down");
  } catch {
    setPill("pill-api", "down", "unreachable");
    setPill("pill-postgres", "muted", "—");
    setPill("pill-redis", "muted", "—");
  }
}

$("btn-refresh-health").addEventListener("click", refreshHealth);
refreshHealth();

/* --- 01. Ingest Studio --- */
const dropzone = $("dropzone");
const fileInput = $("ingest-file");
let selectedFile = null;

function setSelectedFile(file) {
  selectedFile = file;
  $("dropzone-label").textContent = file
    ? `Selected: ${file.name} (${file.size.toLocaleString()} bytes)`
    : "Drop a .txt, .md, or .pdf file here, or click to browse";
}

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files?.[0]) setSelectedFile(fileInput.files[0]);
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.[0]) setSelectedFile(e.dataTransfer.files[0]);
});

$("btn-ingest-clear").addEventListener("click", () => {
  setSelectedFile(null);
  fileInput.value = "";
  $("ingest-metadata").value = "";
  $("ingest-error").classList.add("hidden");
  $("ingest-result").classList.add("hidden");
  $("toggle-ingest-json").classList.add("hidden");
  $("ingest-empty").classList.remove("hidden");
});

$("ingest-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errBox = $("ingest-error");
  errBox.classList.add("hidden");

  if (!selectedFile) {
    errBox.textContent = "Select a .txt, .md, or .pdf file before ingesting.";
    errBox.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  formData.append("file", selectedFile);
  const meta = $("ingest-metadata").value.trim();
  if (meta) formData.append("metadata", meta);

  $("ingest-empty").classList.add("hidden");
  $("ingest-result").classList.add("hidden");
  $("ingest-skeleton").classList.remove("hidden");
  $("btn-ingest").disabled = true;

  try {
    const res = await fetch("/api/v1/documents/ingest", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${data.detail || "Ingestion failed"}`);
    }

    const badge = $("ingest-dedup-badge");
    badge.textContent = data.deduplicated ? "DEDUPLICATED" : "NEW DOCUMENT";
    badge.className = `status-badge ${data.deduplicated ? "badge-amber" : "badge-green"}`;

    $("ingest-chunk-count").textContent = `${data.chunk_count} chunk${data.chunk_count === 1 ? "" : "s"}`;
    $("ingest-doc-id").textContent = data.document_id;
    $("ingest-filename").textContent = data.filename;
    $("ingest-hash").textContent = data.content_hash;
    $("ingest-json").textContent = JSON.stringify(data, null, 2);

    $("toggle-ingest-json").classList.remove("hidden");
    $("ingest-result").classList.remove("hidden");
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    $("ingest-skeleton").classList.add("hidden");
    $("btn-ingest").disabled = false;
  }
});

/* --- 02. Grounded Query & Cache Lab --- */
function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function renderCitedAnswer(answer, citedIds) {
  const escaped = escapeHtml(answer);
  const validSet = new Set(citedIds || []);
  return escaped.replace(/\[([A-Za-z0-9_.:-]+)\]/g, (full, cid) => {
    if (!validSet.has(cid)) return full;
    return `<button type="button" class="cite-chip" data-chunk-id="${cid}">[${cid}]</button>`;
  });
}

function highlightChunkScore(chunkId) {
  document.querySelectorAll(".score-row").forEach((row) => {
    row.classList.toggle("highlight", row.dataset.chunkId === chunkId);
  });
}

document.addEventListener("click", (e) => {
  const chip = e.target.closest(".cite-chip");
  if (chip) highlightChunkScore(chip.dataset.chunkId);
});

$("query-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("query-input").value.trim();
  if (!question) return;

  $("query-error").classList.add("hidden");
  $("query-empty").classList.add("hidden");
  $("telemetry-empty").classList.add("hidden");
  $("query-answer-wrap").classList.add("hidden");
  $("telemetry-wrap").classList.add("hidden");
  $("query-skeleton").classList.remove("hidden");
  $("btn-query").disabled = true;

  try {
    const res = await fetch("/api/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number($("query-topk").value) || 5,
        rrf_k: Number($("query-rrfk").value) || 60,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${data.detail || "Query failed"}`);
    }

    $("query-answer").innerHTML = renderCitedAnswer(data.answer, data.cited_chunk_ids);
    const pills = $("query-cited-pills");
    pills.innerHTML = "";
    (data.cited_chunk_ids || []).forEach((cid) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cite-chip";
      btn.dataset.chunkId = cid;
      btn.textContent = cid;
      pills.appendChild(btn);
    });
    if ((data.cited_chunk_ids || []).length === 0) {
      pills.innerHTML = `<span class="mono-pill">none</span>`;
    }

    const cacheBadge = $("query-cache-badge");
    cacheBadge.textContent = data.cache_hit ? "CACHE HIT" : "CACHE MISS";
    cacheBadge.className = `status-badge ${data.cache_hit ? "badge-green" : "badge-amber"}`;

    $("tel-retrieval").textContent = `${data.retrieval_ms} ms`;
    $("tel-generation").textContent = `${data.generation_ms} ms`;
    $("tel-total").textContent = `${data.total_ms} ms`;

    const scoresList = $("query-scores-list");
    scoresList.innerHTML = "";
    const entries = Object.entries(data.similarity_scores || {});
    if (entries.length === 0) {
      scoresList.innerHTML = `<div class="empty-state">No chunks retrieved.</div>`;
    } else {
      entries.forEach(([cid, score]) => {
        const row = document.createElement("div");
        row.className = "score-row";
        row.dataset.chunkId = cid;
        row.innerHTML = `<code class="mono truncate">${escapeHtml(cid)}</code><span class="mono tabular">${Number(score).toFixed(6)}</span>`;
        scoresList.appendChild(row);
      });
    }

    $("query-json").textContent = JSON.stringify(data, null, 2);
    $("toggle-query-json").classList.remove("hidden");
    $("query-answer-wrap").classList.remove("hidden");
    $("telemetry-wrap").classList.remove("hidden");
  } catch (err) {
    $("query-error").textContent = err.message;
    $("query-error").classList.remove("hidden");
  } finally {
    $("query-skeleton").classList.add("hidden");
    $("btn-query").disabled = false;
  }
});

/* --- 03. Eval & Gate Inspector --- */
$("btn-load-sample-eval").addEventListener("click", () => {
  $("eval-dataset").value = JSON.stringify(
    [
      { question: "What index does pgvector use?", ground_truth_ids: ["sample-chunk-1"] },
      { question: "How does Redis cache invalidation work?", ground_truth_ids: ["sample-chunk-2"] },
    ],
    null,
    2
  );
});

function formatDelta(val, unit = "", invertGood = false) {
  if (val == null) return "";
  const sign = val > 0 ? "+" : "";
  const text = `${sign}${val}${unit}`;
  const isGood = invertGood ? val <= 0 : val >= 0;
  return { text, color: isGood ? "var(--green)" : "var(--red)" };
}

$("eval-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errBox = $("eval-error");
  errBox.classList.add("hidden");

  let dataset;
  try {
    dataset = JSON.parse($("eval-dataset").value);
    if (!Array.isArray(dataset) || dataset.length === 0) {
      throw new Error("Dataset must be a non-empty JSON array.");
    }
  } catch (err) {
    errBox.textContent = `Invalid dataset JSON: ${err.message}`;
    errBox.classList.remove("hidden");
    return;
  }

  const mode = $("eval-mode").value;
  const topK = Number($("eval-topk").value) || 5;
  const baselineMode = $("eval-baseline").value;
  const payload = {
    dataset,
    config: {
      name: `${mode}_ui`,
      mode,
      top_k: topK,
      min_recall_at_k: Number($("eval-min-recall").value) || 0,
      min_mrr: Number($("eval-min-mrr").value) || 0,
      min_faithfulness: Number($("eval-min-faith").value) || 0,
    },
    baseline_config: baselineMode ? { name: `${baselineMode}_baseline`, mode: baselineMode, top_k: topK } : null,
  };

  $("eval-empty").classList.add("hidden");
  $("eval-result").classList.add("hidden");
  $("eval-skeleton").classList.remove("hidden");
  $("btn-eval").disabled = true;

  try {
    const res = await fetch("/api/v1/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${data.detail || "Evaluation failed"}`);
    }

    const summary = data.summary;
    const ab = data.ab_comparison;
    const passed = ab ? ab.passed_gate : summary.passed_gate;
    const failures = ab ? ab.failures : summary.failures;

    const banner = $("eval-gate-banner");
    banner.textContent = passed
      ? `CI QUALITY GATE: PASS (${summary.total_cases} cases · ${summary.mode})`
      : `CI REGRESSION GATE: FAIL (exit 1 · ${summary.total_cases} cases · ${summary.mode})`;
    banner.className = `gate-banner ${passed ? "badge-green" : "badge-red"}`;

    const failList = $("eval-failures");
    failList.innerHTML = "";
    if (failures && failures.length > 0) {
      failures.forEach((f) => {
        const li = document.createElement("li");
        li.textContent = f;
        failList.appendChild(li);
      });
      failList.classList.remove("hidden");
    } else {
      failList.classList.add("hidden");
    }

    $("ev-recall").textContent = summary.mean_recall_at_k.toFixed(4);
    $("ev-mrr").textContent = summary.mean_mrr.toFixed(4);
    $("ev-ndcg").textContent = summary.mean_ndcg_at_k.toFixed(4);
    $("ev-faith").textContent = summary.mean_faithfulness.toFixed(4);
    $("ev-p95").textContent = `${summary.latency_percentiles?.p95 ?? 0} ms`;

    const deltaMap = [
      ["ev-recall-delta", ab ? formatDelta(ab.delta_recall_at_k.toFixed(4)) : null],
      ["ev-mrr-delta", ab ? formatDelta(ab.delta_mrr.toFixed(4)) : null],
      ["ev-ndcg-delta", ab ? formatDelta(ab.delta_ndcg_at_k.toFixed(4)) : null],
      ["ev-faith-delta", ab ? formatDelta(ab.delta_faithfulness.toFixed(4)) : null],
      ["ev-p95-delta", ab ? formatDelta(ab.delta_p95_ms.toFixed(2), " ms", true) : null],
    ];
    deltaMap.forEach(([id, info]) => {
      const el = $(id);
      if (!info) {
        el.textContent = "";
      } else {
        el.textContent = `vs baseline: ${info.text}`;
        el.style.color = info.color;
      }
    });

    $("eval-json").textContent = JSON.stringify(data, null, 2);
    $("toggle-eval-json").classList.remove("hidden");
    $("eval-result").classList.remove("hidden");
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    $("eval-skeleton").classList.add("hidden");
    $("btn-eval").disabled = false;
  }
});
