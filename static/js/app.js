const state = { corpusId: null };

const $ = (sel) => document.querySelector(sel);

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: "Request failed" }));
    throw new Error(err.error || "Request failed");
  }
  return res.json();
}

async function loadCorpora(selectId = null) {
  const corpora = await api("/api/corpora");
  const select = $("#corpusSelect");
  select.innerHTML = "";
  corpora.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `${c.name} (${c.token_count} tok)`;
    select.appendChild(opt);
  });
  if (corpora.length) {
    state.corpusId = selectId || corpora[0].id;
    select.value = state.corpusId;
    await refreshStats();
  }
}

async function refreshStats() {
  if (!state.corpusId) return;
  const stats = await api(`/api/corpora/${state.corpusId}/stats`);
  $("#corpusStats").innerHTML = `
    tokens&nbsp;&nbsp;${stats.tokens}<br/>
    types&nbsp;&nbsp;&nbsp;&nbsp;${stats.types}<br/>
    docs&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;${stats.documents}<br/>
    TTR&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;${stats.type_token_ratio}
  `;
}

$("#corpusSelect").addEventListener("change", async (e) => {
  state.corpusId = e.target.value;
  await refreshStats();
});

$("#createCorpusBtn").addEventListener("click", async () => {
  const name = $("#newCorpusName").value.trim();
  if (!name) return;
  const corpus = await api("/api/corpora", {
    method: "POST",
    body: JSON.stringify({ name }),
  });
  $("#newCorpusName").value = "";
  await loadCorpora(corpus.id);
});

$("#addDocBtn").addEventListener("click", async () => {
  if (!state.corpusId) return alert("Create or select a corpus first.");
  const text = $("#docText").value;
  const title = $("#docTitle").value || "untitled";
  $("#ingestStatus").textContent = "processing…";
  try {
    const result = await api(`/api/corpora/${state.corpusId}/documents`, {
      method: "POST",
      body: JSON.stringify({ text, title }),
    });
    $("#ingestStatus").textContent = `added ${result.tokens_added} tokens.`;
    $("#docText").value = "";
    await loadCorpora(state.corpusId);
  } catch (e) {
    $("#ingestStatus").textContent = e.message;
  }
});

// ---------- Tabs ----------

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    $(`#tab-${tab.dataset.tab}`).classList.add("active");
  });
});

// ---------- Query runner ----------

$("#runQueryBtn").addEventListener("click", async () => {
  if (!state.corpusId) return alert("Create or select a corpus first.");
  const node = $("#queryWord").value.trim();
  if (!node) return;
  const by = $("#byLemma").checked ? "lemma" : "text";
  const window = $("#windowSize").value;

  await Promise.all([
    runConcordance(node, by, window),
    runCollocations(node, by, window),
    runWordSketch(node, by),
  ]);
});

async function runConcordance(node, by, window) {
  const data = await api(
    `/api/corpora/${state.corpusId}/concordance?q=${encodeURIComponent(node)}&by=${by}&window=${window}`
  );
  const container = $("#concordanceResults");
  container.innerHTML = "";
  if (!data.lines || !data.lines.length) {
    container.innerHTML = `<div class="kwic-empty">No occurrences of "${node}" found.</div>`;
    return;
  }
  data.lines.forEach((line) => {
    const row = document.createElement("div");
    row.className = "kwic-line";
    row.innerHTML = `
      <span class="kwic-left">${escapeHtml(line.left)}</span>
      <span class="kwic-node">${escapeHtml(line.node)}</span>
      <span class="kwic-right">${escapeHtml(line.right)}</span>
    `;
    container.appendChild(row);
  });
}

async function runCollocations(node, by, window) {
  const data = await api(
    `/api/corpora/${state.corpusId}/collocations?node=${encodeURIComponent(node)}&by=${by}&window=${window}`
  );
  const tbody = $("#collocationsTable tbody");
  tbody.innerHTML = "";
  (data.collocates || []).forEach((c) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escapeHtml(c.collocate)}</td>
      <td>${c.co_frequency}</td>
      <td>${c.corpus_frequency}</td>
      <td>${c.log_dice}</td>
      <td>${c.mi}</td>
      <td>${c.t_score}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function runWordSketch(node, by) {
  const data = await api(
    `/api/corpora/${state.corpusId}/wordsketch?node=${encodeURIComponent(node)}&by=${by}`
  );
  const container = $("#wordSketchResults");
  container.innerHTML = "";
  const relations = data.relations || {};
  const labels = Object.keys(relations);
  if (!labels.length) {
    container.innerHTML = `<div class="kwic-empty">No grammatical relations found for "${node}".</div>`;
    return;
  }
  labels.forEach((label) => {
    const card = document.createElement("div");
    card.className = "sketch-card";
    const items = relations[label]
      .map((it) => `<li><span>${escapeHtml(it.word)}</span><span class="sketch-freq">${it.freq}</span></li>`)
      .join("");
    card.innerHTML = `<h3>${escapeHtml(label)}</h3><ul>${items}</ul>`;
    container.appendChild(card);
  });
}

// ---------- Keywords ----------

document.querySelector('[data-tab="keywords"]').addEventListener("click", loadKeywords);

async function loadKeywords() {
  if (!state.corpusId) return;
  const data = await api(`/api/corpora/${state.corpusId}/keywords`);
  const tbody = $("#keywordsTable tbody");
  tbody.innerHTML = "";
  data.forEach((k) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escapeHtml(k.word)}</td>
      <td>${k.corpus_freq_per_million}</td>
      <td>${k.reference_freq_per_million}</td>
      <td>${k.log_likelihood}</td>
    `;
    tbody.appendChild(tr);
  });
}

// ---------- Frequency list ----------

$("#refreshFreqBtn").addEventListener("click", loadFrequency);
document.querySelector('[data-tab="frequency"]').addEventListener("click", loadFrequency);

async function loadFrequency() {
  if (!state.corpusId) return;
  const pos = $("#posFilter").value;
  const data = await api(
    `/api/corpora/${state.corpusId}/frequency?pos=${encodeURIComponent(pos)}`
  );
  const tbody = $("#frequencyTable tbody");
  tbody.innerHTML = "";
  data.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(row.lemma)}</td><td>${row.pos}</td><td>${row.freq}</td>`;
    tbody.appendChild(tr);
  });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

// ---------- init ----------
loadCorpora();
