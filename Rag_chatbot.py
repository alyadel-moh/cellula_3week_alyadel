import argparse
import os
from dataclasses import dataclass

import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CHAT_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 8


# 1. Loading the CV
def load_cv_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext} (use .pdf or .txt)")


# 2. Chunking
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


# 3 & 4. Embedding + FAISS index
@dataclass
class RagIndex:
    chunks: list[str]
    index: faiss.IndexFlatIP
    embedder: SentenceTransformer

    def search(self, query: str, k: int = TOP_K) -> list[str]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        scores, idxs = self.index.search(np.array(q_emb, dtype="float32"), k)
        return [self.chunks[i] for i in idxs[0] if i != -1]


def build_index(chunks: list[str]) -> RagIndex:
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return RagIndex(chunks=chunks, index=index, embedder=embedder)


# 5. Answering via OpenRouter, grounded in retrieved chunks
SYSTEM_PROMPT = """You are a chatbot that answers questions about a specific person, \
based strictly on the CV excerpts provided in each message. Rules:
- Answer ONLY using the provided CV context. Do not invent facts.
- If the answer isn't in the context, say you don't have that information in the CV.
- Speak about the person in third person, in a professional and concise tone.
- Keep answers short and directly relevant to the question.
"""


def answer_question(rag: RagIndex, question: str, api_key: str | None = None) -> str:
    api_key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return "ERROR: no OpenRouter API key found. Set OPENROUTER_API_KEY as an environment variable."

    context_chunks = rag.search(question)
    context = "\n\n---\n\n".join(context_chunks)

    user_message = f"""CV context:
{context}

Question: {question}"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    }

    try:
        resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
    except requests.exceptions.HTTPError:
        return f"ERROR from OpenRouter (HTTP {resp.status_code}): {resp.text[:300]}"
    except requests.exceptions.RequestException as e:
        return f"ERROR reaching OpenRouter: {e}"

    data = resp.json()
    return data["choices"][0]["message"]["content"]


# CLI
def main():
    parser = argparse.ArgumentParser(description="RAG chatbot over your CV (OpenRouter free tier)")
    parser.add_argument("--cv", required=True, help="Path to your CV (.pdf or .txt)")
    args = parser.parse_args()

    if not os.getenv("OPENROUTER_API_KEY"):
        print("ERROR: set OPENROUTER_API_KEY as an environment variable first.")
        print('  PowerShell: $env:OPENROUTER_API_KEY="sk-or-v1-..."')
        return

    print(f"Loading CV from {args.cv} ...")
    text = load_cv_text(args.cv)
    chunks = chunk_text(text)
    print(f"Split into {len(chunks)} chunks. Building embeddings index...")
    rag = build_index(chunks)

    print(f"\nUsing model '{CHAT_MODEL}' via OpenRouter")
    print("Ready. Ask anything about the CV (type 'exit' to quit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        answer = answer_question(rag, question)
        print(f"\nBot: {answer}\n")


if __name__ == "__main__":
    main()
