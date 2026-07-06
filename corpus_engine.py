"""
Konkordanz — corpus analysis engine.

Implements the core statistical machinery of professional corpus tools
(Sketch Engine, AntConc): KWIC concordancing, collocation extraction with
association measures (MI, T-score, logDice), keyness via log-likelihood
against a reference frequency norm, and dependency-based "word sketches"
(grammatical collocate profiles).

All frequency-based statistics use the standard corpus-linguistics formulas
so results are directly comparable to published corpus tools.
"""

import math
import sqlite3
import re
from collections import defaultdict, Counter

import spacy
from wordfreq import zipf_frequency

_NLP = None


def get_nlp():
    """Lazy-load the spaCy pipeline (loaded once per process)."""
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

    # ---------------------------------------------------------------
    # Corpus / document management
    # ---------------------------------------------------------------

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
        """Runs the full NLP pipeline and stores annotated tokens."""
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
                        corpus_id,
                        doc_id,
                        sent_id,
                        position,
                        tok.text,
                        tok.lemma_.lower(),
                        tok.text.lower(),
                        tok.pos_,
                        tok.tag_,
                        tok.dep_,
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
            "tokens": total,
            "types": types,
            "documents": docs,
            "sentences": sents,
            "type_token_ratio": round(ttr, 4),
        }

    # ---------------------------------------------------------------
    # Concordance (KWIC — Key Word In Context)
    # ---------------------------------------------------------------

    def concordance(self, corpus_id, query, by="lemma", window=8, limit=200):
        query = query.lower().strip()
        field = "lemma" if by == "lemma" else "lower"
        conn = self._conn()
        hits = conn.execute(
            f"""SELECT id, doc_id, sent_id, position FROM tokens
                WHERE corpus_id=? AND {field}=?
                ORDER BY doc_id, sent_id, position
                LIMIT ?""",
            (corpus_id, query, limit),
        ).fetchall()

        results = []
        for hit in hits:
            sent_tokens = conn.execute(
                """SELECT text, position FROM tokens
                   WHERE doc_id=? AND sent_id=?
                   ORDER BY position""",
                (hit["doc_id"], hit["sent_id"]),
            ).fetchall()
            words = [t["text"] for t in sent_tokens]
            pos = hit["position"]
            left = " ".join(words[max(0, pos - window):pos])
            node = words[pos] if pos < len(words) else query
            right = " ".join(words[pos + 1: pos + 1 + window])
            results.append(
                {
                    "left": left,
                    "node": node,
                    "right": right,
                    "doc_id": hit["doc_id"],
                    "sent_id": hit["sent_id"],
                }
            )
        conn.close()
        return {"query": query, "count": len(results), "lines": results}

    # ---------------------------------------------------------------
    # Frequency list
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Collocations — MI, T-score, logDice (Sketch Engine's own measure)
    # ---------------------------------------------------------------

    def collocations(self, corpus_id, node, window=5, top_n=30, by="lemma"):
        node = node.lower().strip()
        field = "lemma" if by == "lemma" else "lower"
        conn = self._conn()

        total_row = conn.execute(
            "SELECT COUNT(*) AS n FROM tokens WHERE corpus_id=? AND is_alpha=1",
            (corpus_id,),
        ).fetchone()
        N = total_row["n"] or 1

        node_freq_row = conn.execute(
            f"SELECT COUNT(*) AS f FROM tokens WHERE corpus_id=? AND {field}=?",
            (corpus_id, node),
        ).fetchone()
        f_node = node_freq_row["f"] or 0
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
                    WHERE doc_id=? AND sent_id=?
                    ORDER BY position""",
                (occ["doc_id"], occ["sent_id"]),
            ).fetchall()
            pos = occ["position"]
            lo, hi = max(0, pos - window), pos + window + 1
            for i, tok in enumerate(sent_tokens[lo:hi], start=lo):
                if i == pos or not tok["is_alpha"]:
                    continue
                if tok["f"] == node:
                    continue
                co_counter[tok["f"]] += 1

        collocates = []
        for word, f_co in co_counter.items():
            f_word_row = conn.execute(
                f"SELECT COUNT(*) AS f FROM tokens WHERE corpus_id=? AND {field}=?",
                (corpus_id, word),
            ).fetchone()
            f_word = f_word_row["f"] or 1

            span = 2 * window
            expected = (f_node * f_word * span) / N if N else 0
            expected = max(expected, 1e-6)

            mi = math.log2(f_co / expected) if f_co > 0 else float("-inf")
            t_score = (f_co - expected) / math.sqrt(f_co) if f_co > 0 else 0.0
            log_dice = 14 + math.log2((2 * f_co) / (f_node + f_word)) if (f_node + f_word) else 0.0

            collocates.append(
                {
                    "collocate": word,
                    "co_frequency": f_co,
                    "corpus_frequency": f_word,
                    "mi": round(mi, 3),
                    "t_score": round(t_score, 3),
                    "log_dice": round(log_dice, 3),
                }
            )

        collocates.sort(key=lambda c: c["log_dice"], reverse=True)
        conn.close()
        return {"node": node, "f_node": f_node, "window": window, "collocates": collocates[:top_n]}

    # ---------------------------------------------------------------
    # Keyness — log-likelihood against a reference frequency norm
    # (uses `wordfreq`'s large-scale multi-source frequency data as the
    # reference corpus, so no separate reference corpus needs hosting)
    # ---------------------------------------------------------------

    def keywords(self, corpus_id, top_n=50, min_freq=3):
        conn = self._conn()
        total_row = conn.execute(
            "SELECT COUNT(*) AS n FROM tokens WHERE corpus_id=? AND is_alpha=1",
            (corpus_id,),
        ).fetchone()
        N1 = total_row["n"] or 1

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
            # zipf scale: zipf = log10(freq per billion); convert to per-million
            ref_freq_per_million = (10 ** (zipf - 3)) if zipf > 0 else 0.001
            E1 = N1 * (ref_freq_per_million / 1_000_000)
            E1 = max(E1, 1e-6)

            # Log-likelihood (G2), simplified one-sample form (Dunning 1993)
            g2 = 2 * O1 * math.log(O1 / E1)
            direction = "+" if O1 > E1 else "-"

            results.append(
                {
                    "word": word,
                    "corpus_freq": O1,
                    "corpus_freq_per_million": round((O1 / N1) * 1_000_000, 1),
                    "reference_freq_per_million": round(ref_freq_per_million, 2),
                    "log_likelihood": round(g2, 2),
                    "direction": direction,
                }
            )

        results = [r for r in results if r["direction"] == "+"]
        results.sort(key=lambda r: r["log_likelihood"], reverse=True)
        return results[:top_n]

    # ---------------------------------------------------------------
    # Word Sketch — grammatical-relation collocate profile
    # (the signature Sketch Engine feature: collocates grouped by the
    # syntactic relation they hold with the node, via dependency parses)
    # ---------------------------------------------------------------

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

            # children of node: this token IS the head of some other token
            for t in sent_tokens:
                if t["head_position"] == node_pos and t["position"] != node_pos:
                    label = self.RELATION_LABELS.get((t["dep"], "child"))
                    if label:
                        relations[label][t["f"]] += 1

            # node as a dependent of some head: node IS the child
            node_row = by_pos[node_pos]
            head_pos = node_row["head_position"]
            if head_pos in by_pos and head_pos != node_pos:
                label = self.RELATION_LABELS.get((node_row["dep"], "head"))
                if label:
                    relations[label][by_pos[head_pos]["f"]] += 1

        conn.close()
        out = {}
        for label, counter in relations.items():
            out[label] = [
                {"word": w, "freq": c} for w, c in counter.most_common(top_n)
            ]
        return {"node": node, "relations": out}
