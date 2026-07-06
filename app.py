from flask import Flask, request, jsonify, render_template
from corpus_engine import CorpusEngine

app = Flask(__name__)
engine = CorpusEngine(db_path="konkordanz.db")


@app.route("/")
def index():
    return render_template("index.html")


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
    result = engine.add_document(corpus_id, text, title)
    return jsonify(result)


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
    app.run(debug=True, port=5000)
