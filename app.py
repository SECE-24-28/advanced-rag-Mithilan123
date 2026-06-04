import os, pickle, numpy as np, faiss
from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

app = Flask(__name__)
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
embed_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

INDEX_FILE = "sece.index"
CHUNKS_FILE = "sece.chunks"
CONTENT_FILE = "sece_content.txt"

# ── Build or load index ──────────────────────────────────────────────────────

def chunk_text(text, size=600, overlap=100):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def build_index(text):
    chunks = chunk_text(text)
    vecs = embed_model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    index = faiss.IndexFlatL2(vecs.shape[1])
    index.add(vecs.astype("float32"))
    faiss.write_index(index, INDEX_FILE)
    pickle.dump(chunks, open(CHUNKS_FILE, "wb"))
    return index, chunks

def load_or_build():
    if os.path.exists(INDEX_FILE) and os.path.exists(CHUNKS_FILE):
        print("Loading existing SECE index...")
        return faiss.read_index(INDEX_FILE), pickle.load(open(CHUNKS_FILE, "rb"))

    if not os.path.exists(CONTENT_FILE):
        print("Scraping SECE website...")
        from scraper import scrape_sece
        scrape_sece()

    text = open(CONTENT_FILE, encoding="utf-8").read()
    print("Building index...")
    return build_index(text)

index, chunks = load_or_build()

# ── Hybrid search ────────────────────────────────────────────────────────────

def search(query, top_k=5):
    vec = embed_model.encode([query], convert_to_numpy=True)
    _, ids = index.search(vec.astype("float32"), top_k)
    semantic = [chunks[i] for i in ids[0] if i < len(chunks)]

    bm25 = BM25Okapi([c.split() for c in chunks])
    scores = bm25.get_scores(query.split())
    keyword = [chunks[i] for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]]

    seen, merged = set(), []
    for c in semantic + keyword:
        if c not in seen:
            seen.add(c); merged.append(c)
    return merged[:top_k]

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        query = request.json.get("message", "").strip()
        if not query:
            return jsonify({"reply": "Please ask something."})

        context = "\n".join(search(query))
        prompt = f"""You are a helpful assistant for Sri Eshwar College of Engineering (SECE).
Answer ONLY using the context below. If not found, say "I don't have that information about SECE."

Context:
{context}

Question: {query}
Answer:"""

        resp = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        return jsonify({"reply": resp.choices[0].message.content})
    except Exception as e:
        print(f"ERROR in /chat: {e}")
        return jsonify({"reply": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5001)
