"""
Konkordanz — a single-file corpus analysis web app.

Reproduces the core analytical machinery of professional corpus tools
(Sketch Engine, AntConc): KWIC concordancing, collocation statistics
(MI, T-score, logDice), keyness via log-likelihood, and dependency-based
word sketches — all in one script.

Setup:
    pip install flask spacy wordfreq
    python -m spacy download en_core_web_sm
    python konkordanz.py

Then open http://localhost:5050
"""

import math
import sqlite3
from collections import defaultdict, Counter

from flask import Flask, request, jsonify, render_template_string
import spacy
from wordfreq import zipf_frequency

# =====================================================================
# CORPUS ENGINE
# =====================================================================

_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


SCHEMA = """
CREATE TABLE IF NOT EXISTS corpora (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corpus_id INTEGER NOT NULL,
    title TEXT,
    FOREIGN KEY (corpus_id) REFERENCES corpora(id)
);

CREATE TABLE IF NOT EXISTS tokens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corpus_id INTEGER NOT NULL,
    doc_id INTEGER NOT NULL,
    sent_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    lemma TEXT NOT NULL,
    lower TEXT NOT NULL,
    pos TEXT NOT NULL,
    tag TEXT NOT NULL,
    dep TEXT NOT NULL,
    head_position INTEGER NOT NULL,
    is_alpha INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tokens_corpus ON tokens(corpus_id);
CREATE INDEX IF NOT EXISTS idx_tokens_lower ON tokens(corpus_id, lower);
CREATE INDEX IF NOT EXISTS idx_tokens_lemma ON tokens(corpus_id, lemma);
CREATE INDEX IF NOT EXISTS idx_tokens_doc_sent ON tokens(doc_id, sent_id, position);
"""


class CorpusEngine:
    def __init__(self, db_path="konkordanz.db"):
        self.db_path = db_path
        self._init_db()

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._conn()
        conn.executescript(SCHEMA)
        conn.commit()
        conn.close()

    # ---------------- Corpus / document management ----------------

    def create_corpus(self, name):
        conn = self._conn()
        cur = conn.execute("INSERT INTO corpora (name) VALUES (?)", (name,))
        conn.commit()
        corpus_id = cur.lastrowid
        conn.close()
        return corpus_id

    def list_corpora(self):
        conn = self._conn()
        rows = conn.execute(
            """
            SELECT c.id, c.name, c.created_at,
                   COUNT(DISTINCT d.id) AS doc_count,
                   COUNT(t.id) AS token_count
            FROM corpora c
            LEFT JOIN documents d ON d.corpus_id = c.id
            LEFT JOIN tokens t ON t.corpus_id = c.id
            GROUP BY c.id
            ORDER BY c.id DESC
            """
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def add_document(self, corpus_id, text, title="untitled"):
        nlp = get_nlp()
        conn = self._conn()
        cur = conn.execute(
            "INSERT INTO documents (corpus_id, title) VALUES (?, ?)",
            (corpus_id, title),
        )
        doc_id = cur.lastrowid

        doc = nlp(text)
        rows = []
        for sent_id, sent in enumerate(doc.sents):
            for position, tok in enumerate(sent):
                if tok.is_space:
                    continue
                rows.append(
                    (
                        corpus_id, doc_id, sent_id, position,
                        tok.text, tok.lemma_.lower(), tok.text.lower(),
                        tok.pos_, tok.tag_, tok.dep_,
                        tok.head.i - sent.start,
                        1 if tok.is_alpha else 0,
                    )
                )
        conn.executemany(
            """INSERT INTO tokens
               (corpus_id, doc_id, sent_id, position, text, lemma, lower,
                pos, tag, dep, head_position, is_alpha)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        conn.commit()
        conn.close()
        return {"doc_id": doc_id, "tokens_added": len(rows)}

    def corpus_stats(self, corpus_id):
        conn = self._conn()
        total = conn.execute(
            "SELECT COUNT(*) FROM tokens WHERE corpus_id=? AND is_alpha=1",
            (corpus_id,),
        ).fetchone()[0]
        docs = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE corpus_id=?", (corpus_id,)
        ).fetchone()[0]
        sents = conn.execute(
            "SELECT COUNT(DISTINCT doc_id || '-' || sent_id) FROM tokens WHERE corpus_id=?",
            (corpus_id,),
        ).fetchone()[0]
        types = conn.execute(
            "SELECT COUNT(DISTINCT lower) FROM tokens WHERE corpus_id=? AND is_alpha=1",
            (corpus_id,),
        ).fetchone()[0]
        conn.close()
        ttr = (types / total) if total else 0
        return {
            "tokens": total, "types": types, "documents": docs,
            "sentences": sents, "type_token_ratio": round(ttr, 4),
        }

    # ---------------- Concordance (KWIC) ----------------

    def concordance(self, corpus_id, query, by="lemma", window=8, limit=200):
        query = query.lower().strip()
        field = "lemma" if by == "lemma" else "lower"
        conn = self._conn()
        hits = conn.execute(
            f"""SELECT id, doc_id, sent_id, position FROM tokens
                WHERE corpus_id=? AND {field}=?
                ORDER BY doc_id, sent_id, position LIMIT ?""",
            (corpus_id, query, limit),
        ).fetchall()

        results = []
        for hit in hits:
            sent_tokens = conn.execute(
                """SELECT text, position FROM tokens
                   WHERE doc_id=? AND sent_id=? ORDER BY position""",
                (hit["doc_id"], hit["sent_id"]),
            ).fetchall()
            words = [t["text"] for t in sent_tokens]
            pos = hit["position"]
            left = " ".join(words[max(0, pos - window):pos])
            node = words[pos] if pos < len(words) else query
            right = " ".join(words[pos + 1: pos + 1 + window])
            results.append({
                "left": left, "node": node, "right": right,
                "doc_id": hit["doc_id"], "sent_id": hit["sent_id"],
            })
        conn.close()
        return {"query": query, "count": len(results), "lines": results}

    # ---------------- Frequency list ----------------

    def frequency_list(self, corpus_id, pos_filter=None, top_n=100):
        conn = self._conn()
        if pos_filter:
            rows = conn.execute(
                """SELECT lemma, pos, COUNT(*) as freq FROM tokens
                   WHERE corpus_id=? AND is_alpha=1 AND pos=?
                   GROUP BY lemma, pos ORDER BY freq DESC LIMIT ?""",
                (corpus_id, pos_filter, top_n),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT lemma, pos, COUNT(*) as freq FROM tokens
                   WHERE corpus_id=? AND is_alpha=1
                   GROUP BY lemma, pos ORDER BY freq DESC LIMIT ?""",
                (corpus_id, top_n),
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ---------------- Collocations: MI, T-score, logDice ----------------

    def collocations(self, corpus_id, node, window=5, top_n=30, by="lemma"):
        node = node.lower().strip()
        field = "lemma" if by == "lemma" else "lower"
        conn = self._conn()

        N = (conn.execute(
            "SELECT COUNT(*) AS n FROM tokens WHERE corpus_id=? AND is_alpha=1",
            (corpus_id,),
        ).fetchone()["n"] or 1)

        f_node = (conn.execute(
            f"SELECT COUNT(*) AS f FROM tokens WHERE corpus_id=? AND {field}=?",
            (corpus_id, node),
        ).fetchone()["f"] or 0)
        if f_node == 0:
            conn.close()
            return {"node": node, "f_node": 0, "collocates": []}

        occurrences = conn.execute(
            f"""SELECT doc_id, sent_id, position FROM tokens
                WHERE corpus_id=? AND {field}=?""",
            (corpus_id, node),
        ).fetchall()

        co_counter = Counter()
        for occ in occurrences:
            sent_tokens = conn.execute(
                f"""SELECT {field} as f, is_alpha FROM tokens
                    WHERE doc_id=? AND sent_id=? ORDER BY position""",
                (occ["doc_id"], occ["sent_id"]),
            ).fetchall()
            pos = occ["position"]
            lo, hi = max(0, pos - window), pos + window + 1
            for i, tok in enumerate(sent_tokens[lo:hi], start=lo):
                if i == pos or not tok["is_alpha"] or tok["f"] == node:
                    continue
                co_counter[tok["f"]] += 1

        collocates = []
        for word, f_co in co_counter.items():
            f_word = (conn.execute(
                f"SELECT COUNT(*) AS f FROM tokens WHERE corpus_id=? AND {field}=?",
                (corpus_id, word),
            ).fetchone()["f"] or 1)

            span = 2 * window
            expected = max((f_node * f_word * span) / N if N else 0, 1e-6)

            mi = math.log2(f_co / expected) if f_co > 0 else float("-inf")
            t_score = (f_co - expected) / math.sqrt(f_co) if f_co > 0 else 0.0
            log_dice = 14 + math.log2((2 * f_co) / (f_node + f_word)) if (f_node + f_word) else 0.0

            collocates.append({
                "collocate": word, "co_frequency": f_co, "corpus_frequency": f_word,
                "mi": round(mi, 3), "t_score": round(t_score, 3), "log_dice": round(log_dice, 3),
            })

        collocates.sort(key=lambda c: c["log_dice"], reverse=True)
        conn.close()
        return {"node": node, "f_node": f_node, "window": window, "collocates": collocates[:top_n]}

    # ---------------- Keyness: log-likelihood vs. wordfreq norm ----------------

    def keywords(self, corpus_id, top_n=50, min_freq=3):
        conn = self._conn()
        N1 = (conn.execute(
            "SELECT COUNT(*) AS n FROM tokens WHERE corpus_id=? AND is_alpha=1",
            (corpus_id,),
        ).fetchone()["n"] or 1)

        rows = conn.execute(
            """SELECT lower, COUNT(*) as freq FROM tokens
               WHERE corpus_id=? AND is_alpha=1
               GROUP BY lower HAVING freq >= ?""",
            (corpus_id, min_freq),
        ).fetchall()
        conn.close()

        results = []
        for row in rows:
            word, O1 = row["lower"], row["freq"]
            zipf = zipf_frequency(word, "en")
            ref_freq_per_million = (10 ** (zipf - 3)) if zipf > 0 else 0.001
            E1 = max(N1 * (ref_freq_per_million / 1_000_000), 1e-6)

            g2 = 2 * O1 * math.log(O1 / E1)
            direction = "+" if O1 > E1 else "-"

            results.append({
                "word": word, "corpus_freq": O1,
                "corpus_freq_per_million": round((O1 / N1) * 1_000_000, 1),
                "reference_freq_per_million": round(ref_freq_per_million, 2),
                "log_likelihood": round(g2, 2), "direction": direction,
            })

        results = [r for r in results if r["direction"] == "+"]
        results.sort(key=lambda r: r["log_likelihood"], reverse=True)
        return results[:top_n]

    # ---------------- Word Sketch: grammatical-relation profile ----------------

    RELATION_LABELS = {
        ("nsubj", "child"): "subject of",
        ("nsubjpass", "child"): "subject of (passive)",
        ("dobj", "child"): "object of",
        ("obj", "child"): "object of",
        ("amod", "child"): "modified by (adj.)",
        ("amod", "head"): "modifies (noun)",
        ("advmod", "child"): "modified by (adv.)",
        ("compound", "child"): "compound with",
        ("prep", "child"): "used with (prep.)",
        ("pobj", "child"): "object of preposition",
        ("conj", "child"): "co-occurs with (conj.)",
    }

    def word_sketch(self, corpus_id, node, by="lemma", top_n=10):
        node = node.lower().strip()
        field = "lemma" if by == "lemma" else "lower"
        conn = self._conn()

        node_tokens = conn.execute(
            f"""SELECT doc_id, sent_id, position FROM tokens
                WHERE corpus_id=? AND {field}=?""",
            (corpus_id, node),
        ).fetchall()

        relations = defaultdict(Counter)

        for nt in node_tokens:
            sent_tokens = conn.execute(
                f"""SELECT position, {field} as f, dep, head_position FROM tokens
                    WHERE doc_id=? AND sent_id=? AND is_alpha=1""",
                (nt["doc_id"], nt["sent_id"]),
            ).fetchall()
            by_pos = {t["position"]: t for t in sent_tokens}
            node_pos = nt["position"]
            if node_pos not in by_pos:
                continue

            for t in sent_tokens:
                if t["head_position"] == node_pos and t["position"] != node_pos:
                    label = self.RELATION_LABELS.get((t["dep"], "child"))
                    if label:
                        relations[label][t["f"]] += 1

            node_row = by_pos[node_pos]
            head_pos = node_row["head_position"]
            if head_pos in by_pos and head_pos != node_pos:
                label = self.RELATION_LABELS.get((node_row["dep"], "head"))
                if label:
                    relations[label][by_pos[head_pos]["f"]] += 1

        conn.close()
        out = {}
        for label, counter in relations.items():
            out[label] = [{"word": w, "freq": c} for w, c in counter.most_common(top_n)]
        return {"node": node, "relations": out}


# =====================================================================
# FRONTEND — HTML + CSS + JS, all inlined
# =====================================================================

PAGE_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Konkordanz — Corpus Analysis</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {
  --paper: #EDEAE4; --card: #F7F5F0; --ink: #1C1B19; --ink-soft: #55524A;
  --rule: #C8C2B4; --green: #2E5339; --green-soft: #E4EAE2;
  --rubric: #8B3A3A; --rubric-soft: #F3E6E1;
}
* { box-sizing: border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font-family:'Source Serif 4',Georgia,serif; -webkit-font-smoothing:antialiased; }
.app { display:grid; grid-template-columns:320px 1fr; min-height:100vh; }
.sidebar { background:var(--card); border-right:1px solid var(--rule); padding:28px 22px; display:flex; flex-direction:column; gap:26px; }
.brand { display:flex; align-items:center; gap:12px; padding-bottom:18px; border-bottom:2px solid var(--ink); }
.brand-mark { font-size:30px; color:var(--rubric); line-height:1; }
.brand h1 { font-size:20px; margin:0; letter-spacing:0.02em; }
.brand-sub { margin:2px 0 0; font-size:12px; color:var(--ink-soft); font-style:italic; }
.panel-title { font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:0.12em; text-transform:uppercase; color:var(--ink-soft); margin:0 0 10px; }
.panel { display:flex; flex-direction:column; gap:8px; }
.field { width:100%; font-family:'Source Serif 4',Georgia,serif; font-size:14px; padding:9px 10px; border:1px solid var(--rule); background:var(--paper); color:var(--ink); border-radius:2px; }
.field:focus { outline:2px solid var(--green); outline-offset:1px; }
.field-textarea { resize:vertical; font-family:'IBM Plex Mono',monospace; font-size:12.5px; line-height:1.5; }
.field-small { width:64px; }
.field-inline { display:flex; align-items:center; gap:8px; font-size:13px; font-family:'IBM Plex Mono',monospace; color:var(--ink-soft); }
.row { display:flex; gap:8px; align-items:center; }
.check { display:flex; align-items:center; gap:6px; font-size:13px; font-family:'IBM Plex Mono',monospace; color:var(--ink-soft); }
.btn { font-family:'IBM Plex Mono',monospace; font-size:12px; letter-spacing:0.06em; text-transform:uppercase; padding:10px 14px; border-radius:2px; cursor:pointer; border:1px solid var(--ink); transition:transform .08s ease,background .15s ease; }
.btn:active { transform:translateY(1px); }
.btn-primary { background:var(--green); border-color:var(--green); color:#fff; }
.btn-primary:hover { background:#24422d; }
.btn-outline { background:transparent; color:var(--ink); }
.btn-outline:hover { background:var(--rule); }
.stats-card { font-family:'IBM Plex Mono',monospace; font-size:12px; color:var(--ink-soft); line-height:1.7; padding-top:4px; }
.status-line { font-family:'IBM Plex Mono',monospace; font-size:11.5px; color:var(--green); min-height:14px; margin:0; }
.main { padding:28px 40px; max-width:980px; }
.tabs { display:flex; gap:2px; border-bottom:2px solid var(--ink); margin-bottom:24px; }
.tab { font-family:'IBM Plex Mono',monospace; font-size:12.5px; letter-spacing:0.04em; text-transform:uppercase; background:var(--rule); color:var(--ink-soft); border:none; border-radius:4px 4px 0 0; padding:10px 18px; cursor:pointer; position:relative; top:2px; }
.tab.active { background:var(--paper); color:var(--ink); font-weight:600; border:2px solid var(--ink); border-bottom:2px solid var(--paper); }
.tab-panel { display:none; }
.tab-panel.active { display:block; }
.tab-header h2 { margin:0 0 6px; font-size:24px; }
.tab-desc { color:var(--ink-soft); font-size:14px; max-width:640px; margin:0 0 22px; }
.kwic-list { display:flex; flex-direction:column; gap:1px; background:var(--rule); border:1px solid var(--rule); }
.kwic-line { display:grid; grid-template-columns:1fr auto 1fr; align-items:baseline; background:var(--card); padding:10px 14px; font-family:'IBM Plex Mono',monospace; font-size:13px; }
.kwic-left { text-align:right; color:var(--ink-soft); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.kwic-node { padding:0 12px; font-weight:600; color:var(--rubric); background:var(--rubric-soft); text-align:center; }
.kwic-right { color:var(--ink-soft); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.kwic-empty { font-family:'IBM Plex Mono',monospace; color:var(--ink-soft); font-size:13px; padding:20px 0; }
.data-table { width:100%; border-collapse:collapse; font-family:'IBM Plex Mono',monospace; font-size:13px; }
.data-table th { text-align:left; font-size:11px; letter-spacing:0.08em; text-transform:uppercase; color:var(--ink-soft); border-bottom:2px solid var(--ink); padding:8px 10px; }
.data-table td { padding:8px 10px; border-bottom:1px solid var(--rule); }
.data-table tr:hover td { background:var(--green-soft); }
.sketch-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:14px; }
.sketch-card { background:var(--card); border:1px solid var(--rule); border-top:3px solid var(--green); padding:14px 16px; }
.sketch-card h3 { font-family:'IBM Plex Mono',monospace; font-size:11.5px; text-transform:uppercase; letter-spacing:0.06em; color:var(--green); margin:0 0 10px; }
.sketch-card ul { list-style:none; margin:0; padding:0; font-size:14px; }
.sketch-card li { display:flex; justify-content:space-between; padding:3px 0; border-bottom:1px dotted var(--rule); }
.sketch-freq { font-family:'IBM Plex Mono',monospace; color:var(--ink-soft); font-size:12px; }
</style>
</head>
<body>

<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <span class="brand-mark">&sect;</span>
      <div><h1>Konkordanz</h1><p class="brand-sub">a corpus workbench</p></div>
    </div>

    <section class="panel">
      <h2 class="panel-title">01 &mdash; Corpus</h2>
      <select id="corpusSelect" class="field"></select>
      <div class="row">
        <input id="newCorpusName" class="field" type="text" placeholder="New corpus name" />
        <button id="createCorpusBtn" class="btn btn-outline">Add</button>
      </div>
      <div id="corpusStats" class="stats-card"></div>
    </section>

    <section class="panel">
      <h2 class="panel-title">02 &mdash; Add text</h2>
      <input id="docTitle" class="field" type="text" placeholder="Document title" />
      <textarea id="docText" class="field field-textarea" placeholder="Paste raw text here..." rows="6"></textarea>
      <button id="addDocBtn" class="btn btn-primary">Ingest into corpus</button>
      <p id="ingestStatus" class="status-line"></p>
    </section>

    <section class="panel">
      <h2 class="panel-title">03 &mdash; Query</h2>
      <input id="queryWord" class="field" type="text" placeholder="node word, e.g. queer" />
      <div class="row">
        <label class="check"><input type="checkbox" id="byLemma" checked /> lemma</label>
        <label class="field-inline">span <input id="windowSize" class="field field-small" type="number" min="1" max="12" value="5" /></label>
      </div>
      <button id="runQueryBtn" class="btn btn-primary">Run</button>
    </section>
  </aside>

  <main class="main">
    <nav class="tabs">
      <button class="tab active" data-tab="concordance">Concordance</button>
      <button class="tab" data-tab="collocations">Collocations</button>
      <button class="tab" data-tab="wordsketch">Word Sketch</button>
      <button class="tab" data-tab="keywords">Keywords</button>
      <button class="tab" data-tab="frequency">Frequency</button>
    </nav>

    <section id="tab-concordance" class="tab-panel active">
      <header class="tab-header"><h2>KWIC Concordance</h2>
        <p class="tab-desc">Every occurrence of the node word, aligned on a fixed pivot column.</p></header>
      <div id="concordanceResults" class="kwic-list"></div>
    </section>

    <section id="tab-collocations" class="tab-panel">
      <header class="tab-header"><h2>Collocations</h2>
        <p class="tab-desc">Ranked by <strong>logDice</strong>, the same measure Sketch Engine uses, alongside MI and T-score.</p></header>
      <table class="data-table" id="collocationsTable">
        <thead><tr><th>Collocate</th><th>Co-freq</th><th>Corpus freq</th><th>logDice</th><th>MI</th><th>T-score</th></tr></thead>
        <tbody></tbody>
      </table>
    </section>

    <section id="tab-wordsketch" class="tab-panel">
      <header class="tab-header"><h2>Word Sketch</h2>
        <p class="tab-desc">Collocates grouped by grammatical relation, from dependency parses.</p></header>
      <div id="wordSketchResults" class="sketch-grid"></div>
    </section>

    <section id="tab-keywords" class="tab-panel">
      <header class="tab-header"><h2>Keywords</h2>
        <p class="tab-desc">Words statistically over-represented vs. general English, by log-likelihood (G&sup2;).</p></header>
      <table class="data-table" id="keywordsTable">
        <thead><tr><th>Word</th><th>Corpus freq / million</th><th>Reference freq / million</th><th>log-likelihood</th></tr></thead>
        <tbody></tbody>
      </table>
    </section>

    <section id="tab-frequency" class="tab-panel">
      <header class="tab-header"><h2>Frequency List</h2>
        <p class="tab-desc">Raw lemma frequencies across the corpus.</p></header>
      <div class="row">
        <select id="posFilter" class="field field-small">
          <option value="">all parts of speech</option>
          <option value="NOUN">noun</option><option value="VERB">verb</option>
          <option value="ADJ">adjective</option><option value="ADV">adverb</option>
        </select>
        <button id="refreshFreqBtn" class="btn btn-outline">Refresh</button>
      </div>
      <table class="data-table" id="frequencyTable">
        <thead><tr><th>Lemma</th><th>POS</th><th>Frequency</th></tr></thead>
        <tbody></tbody>
      </table>
    </section>
  </main>
</div>

<script>
const state = { corpusId: null };
const $ = (sel) => document.querySelector(sel);

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: {"Content-Type":"application/json"}, ...opts });
  if (!res.ok) { const err = await res.json().catch(()=>({error:"Request failed"})); throw new Error(err.error||"Request failed"); }
  return res.json();
}

async function loadCorpora(selectId=null) {
  const corpora = await api("/api/corpora");
  const select = $("#corpusSelect");
  select.innerHTML = "";
  corpora.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.id; opt.textContent = `${c.name} (${c.token_count} tok)`;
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
  $("#corpusStats").innerHTML = `tokens&nbsp;&nbsp;${stats.tokens}<br/>types&nbsp;&nbsp;&nbsp;&nbsp;${stats.types}<br/>docs&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;${stats.documents}<br/>TTR&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;${stats.type_token_ratio}`;
}

$("#corpusSelect").addEventListener("change", async (e) => { state.corpusId = e.target.value; await refreshStats(); });

$("#createCorpusBtn").addEventListener("click", async () => {
  const name = $("#newCorpusName").value.trim();
  if (!name) return;
  const corpus = await api("/api/corpora", { method:"POST", body: JSON.stringify({name}) });
  $("#newCorpusName").value = "";
  await loadCorpora(corpus.id);
});

$("#addDocBtn").addEventListener("click", async () => {
  if (!state.corpusId) return alert("Create or select a corpus first.");
  const text = $("#docText").value;
  const title = $("#docTitle").value || "untitled";
  $("#ingestStatus").textContent = "processing...";
  try {
    const result = await api(`/api/corpora/${state.corpusId}/documents`, { method:"POST", body: JSON.stringify({text, title}) });
    $("#ingestStatus").textContent = `added ${result.tokens_added} tokens.`;
    $("#docText").value = "";
    await loadCorpora(state.corpusId);
  } catch (e) { $("#ingestStatus").textContent = e.message; }
});

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    $(`#tab-${tab.dataset.tab}`).classList.add("active");
  });
});

$("#runQueryBtn").addEventListener("click", async () => {
  if (!state.corpusId) return alert("Create or select a corpus first.");
  const node = $("#queryWord").value.trim();
  if (!node) return;
  const by = $("#byLemma").checked ? "lemma" : "text";
  const windowSize = $("#windowSize").value;
  await Promise.all([runConcordance(node,by,windowSize), runCollocations(node,by,windowSize), runWordSketch(node,by)]);
});

async function runConcordance(node,by,windowSize) {
  const data = await api(`/api/corpora/${state.corpusId}/concordance?q=${encodeURIComponent(node)}&by=${by}&window=${windowSize}`);
  const container = $("#concordanceResults");
  container.innerHTML = "";
  if (!data.lines || !data.lines.length) { container.innerHTML = `<div class="kwic-empty">No occurrences of "${node}" found.</div>`; return; }
  data.lines.forEach((line) => {
    const row = document.createElement("div");
    row.className = "kwic-line";
    row.innerHTML = `<span class="kwic-left">${escapeHtml(line.left)}</span><span class="kwic-node">${escapeHtml(line.node)}</span><span class="kwic-right">${escapeHtml(line.right)}</span>`;
    container.appendChild(row);
  });
}

async function runCollocations(node,by,windowSize) {
  const data = await api(`/api/corpora/${state.corpusId}/collocations?node=${encodeURIComponent(node)}&by=${by}&window=${windowSize}`);
  const tbody = $("#collocationsTable tbody");
  tbody.innerHTML = "";
  (data.collocates||[]).forEach((c) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(c.collocate)}</td><td>${c.co_frequency}</td><td>${c.corpus_frequency}</td><td>${c.log_dice}</td><td>${c.mi}</td><td>${c.t_score}</td>`;
    tbody.appendChild(tr);
  });
}

async function runWordSketch(node,by) {
  const data = await api(`/api/corpora/${state.corpusId}/wordsketch?node=${encodeURIComponent(node)}&by=${by}`);
  const container = $("#wordSketchResults");
  container.innerHTML = "";
  const relations = data.relations || {};
  const labels = Object.keys(relations);
  if (!labels.length) { container.innerHTML = `<div class="kwic-empty">No grammatical relations found for "${node}".</div>`; return; }
  labels.forEach((label) => {
    const card = document.createElement("div");
    card.className = "sketch-card";
    const items = relations[label].map((it)=>`<li><span>${escapeHtml(it.word)}</span><span class="sketch-freq">${it.freq}</span></li>`).join("");
    card.innerHTML = `<h3>${escapeHtml(label)}</h3><ul>${items}</ul>`;
    container.appendChild(card);
  });
}

document.querySelector('[data-tab="keywords"]').addEventListener("click", loadKeywords);
async function loadKeywords() {
  if (!state.corpusId) return;
  const data = await api(`/api/corpora/${state.corpusId}/keywords`);
  const tbody = $("#keywordsTable tbody");
  tbody.innerHTML = "";
  data.forEach((k) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(k.word)}</td><td>${k.corpus_freq_per_million}</td><td>${k.reference_freq_per_million}</td><td>${k.log_likelihood}</td>`;
    tbody.appendChild(tr);
  });
}

$("#refreshFreqBtn").addEventListener("click", loadFrequency);
document.querySelector('[data-tab="frequency"]').addEventListener("click", loadFrequency);
async function loadFrequency() {
  if (!state.corpusId) return;
  const pos = $("#posFilter").value;
  const data = await api(`/api/corpora/${state.corpusId}/frequency?pos=${encodeURIComponent(pos)}`);
  const tbody = $("#frequencyTable tbody");
  tbody.innerHTML = "";
  data.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(row.lemma)}</td><td>${row.pos}</td><td>${row.freq}</td>`;
    tbody.appendChild(tr);
  });
}

function escapeHtml(str) { const div = document.createElement("div"); div.textContent = str; return div.innerHTML; }

loadCorpora();
</script>
</body>
</html>
"""

# =====================================================================
# FLASK APP
# =====================================================================

app = Flask(__name__)
engine = CorpusEngine(db_path="konkordanz.db")


@app.route("/")
def index():
    return render_template_string(PAGE_TEMPLATE)


@app.route("/api/corpora", methods=["GET"])
def list_corpora():
    return jsonify(engine.list_corpora())


@app.route("/api/corpora", methods=["POST"])
def create_corpus():
    data = request.get_json(force=True)
    name = data.get("name", "Untitled Corpus").strip() or "Untitled Corpus"
    corpus_id = engine.create_corpus(name)
    return jsonify({"id": corpus_id, "name": name})


@app.route("/api/corpora/<int:corpus_id>/documents", methods=["POST"])
def add_document(corpus_id):
    data = request.get_json(force=True)
    text = data.get("text", "")
    title = data.get("title", "untitled")
    if not text.strip():
        return jsonify({"error": "No text provided."}), 400
    return jsonify(engine.add_document(corpus_id, text, title))


@app.route("/api/corpora/<int:corpus_id>/stats", methods=["GET"])
def corpus_stats(corpus_id):
    return jsonify(engine.corpus_stats(corpus_id))


@app.route("/api/corpora/<int:corpus_id>/concordance", methods=["GET"])
def concordance(corpus_id):
    query = request.args.get("q", "")
    by = request.args.get("by", "lemma")
    window = int(request.args.get("window", 8))
    if not query:
        return jsonify({"error": "Missing query parameter 'q'."}), 400
    return jsonify(engine.concordance(corpus_id, query, by=by, window=window))


@app.route("/api/corpora/<int:corpus_id>/frequency", methods=["GET"])
def frequency(corpus_id):
    pos = request.args.get("pos") or None
    top_n = int(request.args.get("top_n", 100))
    return jsonify(engine.frequency_list(corpus_id, pos_filter=pos, top_n=top_n))


@app.route("/api/corpora/<int:corpus_id>/collocations", methods=["GET"])
def collocations(corpus_id):
    node = request.args.get("node", "")
    window = int(request.args.get("window", 5))
    by = request.args.get("by", "lemma")
    if not node:
        return jsonify({"error": "Missing 'node' parameter."}), 400
    return jsonify(engine.collocations(corpus_id, node, window=window, by=by))


@app.route("/api/corpora/<int:corpus_id>/keywords", methods=["GET"])
def keywords(corpus_id):
    top_n = int(request.args.get("top_n", 50))
    return jsonify(engine.keywords(corpus_id, top_n=top_n))


@app.route("/api/corpora/<int:corpus_id>/wordsketch", methods=["GET"])
def wordsketch(corpus_id):
    node = request.args.get("node", "")
    by = request.args.get("by", "lemma")
    if not node:
        return jsonify({"error": "Missing 'node' parameter."}), 400
    return jsonify(engine.word_sketch(corpus_id, node, by=by))


if __name__ == "__main__":
    app.run(debug=True, port=5050)
