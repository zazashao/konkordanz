# Konkordanz

A web-based corpus analysis workbench, built from scratch to reproduce the
core analytical machinery of professional tools like **Sketch Engine**:
KWIC concordancing, collocation statistics, dependency-based word sketches,
and keyness analysis — all computed with the same formulas used in
published corpus linguistics research, not approximations.

Built with Flask, spaCy, and SQLite. No external corpus-analysis API is
used — every statistic below is computed locally from the text you upload.

## Features

- **KWIC concordance** — every occurrence of a search word shown in a fixed
  pivot-column layout, the standard "Key Word In Context" view.
- **Collocations** — ranked by **logDice**, the association measure Sketch
  Engine itself uses (`14 + log2(2·f(node,collocate) / (f(node)+f(collocate)))`),
  alongside pointwise mutual information (MI) and T-score for cross-checking.
- **Word sketches** — collocates automatically grouped by grammatical
  relation (subject-of, object-of, modified-by, etc.), derived from spaCy's
  dependency parser — the feature Sketch Engine is best known for.
- **Keyness** — words statistically over-represented in your corpus versus
  general English, via log-likelihood (G²) against reference frequencies
  from the `wordfreq` library (a large-scale, multi-source frequency norm).
- **Frequency lists** — lemma frequencies with part-of-speech filtering.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm

python app.py
```

Then open **http://localhost:5000** in a browser.

## Using it

1. **Create a corpus** in the sidebar (e.g. "Queer Slang Corpus").
2. **Paste text** into the "Add text" box and click *Ingest into corpus*.
   Repeat for each document — each ingestion runs full tokenization,
   lemmatization, POS-tagging, and dependency parsing via spaCy.
3. **Type a node word** in the Query box and click *Run* to populate the
   Concordance, Collocations, and Word Sketch tabs at once.
4. Use the **Keywords** tab to see which words in your corpus are
   statistically distinctive compared to general English.

A small sample text is included at `sample_corpora/sample.txt` if you want
to try the tool immediately — paste its contents into the "Add text" box.

## Project structure

```
konkordanz/
├── app.py                 Flask routes / API
├── corpus_engine.py       Core NLP + statistics engine
├── requirements.txt
├── templates/index.html
├── static/css/style.css
├── static/js/app.js
└── sample_corpora/sample.txt
```

## Why this is precise, not approximate

- **logDice** and **MI/T-score** use the exact formulas published in the
  corpus linguistics literature (Rychlý 2008 for logDice; Church & Hanks
  1990 for MI).
- **Keyness** uses Dunning's (1993) log-likelihood ratio test rather than a
  raw frequency-ratio heuristic, which is the standard in keyword-list
  research and what tools like Sketch Engine and #LancsBox use internally.
- **Word sketches** are derived directly from spaCy's dependency parse
  tree per sentence, not from a hand-written pattern list, so they extend
  automatically to any grammatical construction spaCy recognizes.

## Possible extensions

- Multi-word (n-gram) concordancing
- Corpus-vs-corpus comparison (parallel keyness)
- Export concordance/collocation results to CSV
- Support for uploading `.txt` files directly instead of pasting text
