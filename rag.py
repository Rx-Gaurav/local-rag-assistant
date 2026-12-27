import json, os, re, sys
import numpy as np, ollama
from pypdf import PdfReader

LLM = os.getenv("LLM", "qwen2.5:3b")
EMB = os.getenv("EMB", "nomic-embed-text")
CHUNK = int(os.getenv("CHUNK", "800"))
OVERLAP = int(os.getenv("OVERLAP", "150"))
TOPK = int(os.getenv("TOPK", "8"))
INDEX = os.getenv("INDEX", "index.npz")

PROMPT = """You answer questions using ONLY the context below.
If the context does not contain the answer, reply exactly: NOT_IN_DOCUMENT
Be concise. Do not use outside knowledge.

Context:
{ctx}

Question: {q}
Answer:"""

def embed(texts):
    out = []
    for t in texts:
        out.append(ollama.embeddings(model=EMB, prompt=t)["embedding"])
    v = np.array(out, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def build_index(pdf):
    chunks = []
    for pno, page in enumerate(PdfReader(pdf).pages, 1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        i = 0
        while i < len(text):
            piece = text[i:i + CHUNK]
            if len(piece) > 50:
                chunks.append({"page": pno, "text": piece})
            i += CHUNK - OVERLAP
    vecs = embed([c["text"] for c in chunks])
    np.savez(INDEX, vecs=vecs, meta=json.dumps(chunks))
    print(f"Indexed {len(chunks)} chunks from {pno} pages -> {INDEX}")

def load_index():
    d = np.load(INDEX, allow_pickle=False)
    return d["vecs"], json.loads(str(d["meta"]))

def ask(q, vecs, meta):
    qv = embed([q])[0]
    top = np.argsort(-(vecs @ qv))[:TOPK]
    hits = [meta[i] for i in top]
    ctx = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    r = ollama.chat(model=LLM, messages=[{"role": "user", "content": PROMPT.format(ctx=ctx, q=q)}],
                    options={"temperature": 0})
    return r["message"]["content"].strip(), hits

if __name__ == "__main__":
    if sys.argv[1] == "ingest":
        build_index(sys.argv[2])
    else:
        v, m = load_index()
        while True:
            q = input("\nQuestion (blank to quit): ").strip()
            if not q: break
            a, hits = ask(q, v, m)
            print("\nANSWER:", a)
            for h in hits:
                print(f"  - Page {h['page']}: {h['text'][:160]}...")
