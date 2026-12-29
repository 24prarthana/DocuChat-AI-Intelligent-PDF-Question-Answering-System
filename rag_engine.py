import os, uuid, re
import requests
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()
DB_DIR = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = "docuchat_documents"

def _collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    return client.get_or_create_collection(COLLECTION, embedding_function=ef)

def _chunks(text, size=900, overlap=150):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap
    return chunks

def build_index(uploaded_files):
    col = _collection()
    # Rebuild on each upload session to avoid stale chunks from previous runs.
    try:
        col.delete(where={"session": "active"})
    except Exception:
        pass
    ids, docs, metas = [], [], []
    for file in uploaded_files:
        reader = PdfReader(file)
        for page_no, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            for chunk_no, chunk in enumerate(_chunks(text)):
                ids.append(str(uuid.uuid4()))
                docs.append(chunk)
                metas.append({"source": file.name, "page": page_no, "chunk": chunk_no, "session": "active"})
    if not docs:
        raise ValueError("No extractable text found. Scanned PDFs require OCR.")
    col.add(ids=ids, documents=docs, metadatas=metas)
    return len(docs)

def _llm(prompt):
    key = os.getenv("LLM_API_KEY")
    base = os.getenv("LLM_BASE_URL", "").rstrip("/")
    model = os.getenv("LLM_MODEL", "")
    if not (key and base and model):
        return None
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    r = requests.post(url, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "temperature": 0.1, "messages": [
            {"role": "system", "content": "Answer only from the supplied context. If the answer is not present, say you cannot find it in the documents. Cite source labels such as [1]."},
            {"role": "user", "content": prompt}
        ]}, timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def answer_question(question, top_k=4):
    col = _collection()
    result = col.query(query_texts=[question], n_results=min(top_k, col.count()))
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    sources = []
    context_parts = []
    for i, (doc, meta, distance) in enumerate(zip(docs, metas, distances), 1):
        sources.append({"source": meta["source"], "page": meta["page"], "text": doc, "distance": float(distance)})
        context_parts.append(f"[{i}] Source: {meta['source']}, page {meta['page']}\n{doc}")
    context = "\n\n".join(context_parts)
    prompt = f"Question: {question}\n\nContext:\n{context}\n\nAnswer with citations like [1]."
    answer = _llm(prompt)
    if not answer:
        answer = "LLM is not configured. Here are the most relevant retrieved excerpts:\n\n" + "\n\n".join(
            f"[{i}] {s['text']}" for i, s in enumerate(sources, 1))
    return answer, sources
