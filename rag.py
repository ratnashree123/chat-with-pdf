"""The RAG logic: read PDF -> split -> embed -> search -> answer."""
import time

import numpy as np
import requests
from pypdf import PdfReader

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/"
EMBED_MODEL = "gemini-embedding-2"
CHAT_MODEL = "gemini-3.5-flash-lite"  # change here if Google renames the model


def read_pdf(file):
    """Step 1: return a list of (page_number, text)."""
    reader = PdfReader(file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append((number, text))
    return pages


def split_into_chunks(pages, size=1000, overlap=200):
    """Step 2: cut each page into overlapping pieces, keeping the page number."""
    chunks = []
    for number, text in pages:
        start = 0
        while start < len(text):
            chunks.append({"page": number, "text": text[start:start + size]})
            if start + size >= len(text):
                break
            start += size - overlap
    return chunks


def call_api(path, api_key, body, tries=4):
    """Send a request to Gemini. Wait and retry if the service is busy."""
    for attempt in range(tries):
        response = requests.post(
            BASE_URL + path,
            headers={"x-goog-api-key": api_key},
            json=body,
            timeout=90,
        )
        if response.status_code in (429, 500, 503) and attempt < tries - 1:
            time.sleep(15 * (attempt + 1))
            continue
        if response.status_code != 200:
            raise RuntimeError(f"API error {response.status_code}: {response.text[:400]}")
        return response.json()


def embed(texts, api_key, batch_size=50):
    """Step 3: turn each text into a list of numbers (an embedding)."""
    vectors = []
    for i in range(0, len(texts), batch_size):
        body = {"requests": [
            {"model": f"models/{EMBED_MODEL}", "content": {"parts": [{"text": t}]}}
            for t in texts[i:i + batch_size]
        ]}
        data = call_api(f"{EMBED_MODEL}:batchEmbedContents", api_key, body)
        vectors += [item["values"] for item in data["embeddings"]]
    return np.array(vectors, dtype=float)


def build_index(file, api_key):
    """Steps 1 to 4. The 'vector database' is a simple NumPy array."""
    chunks = split_into_chunks(read_pdf(file))
    if not chunks:
        raise ValueError("No text found. This PDF is probably scanned images.")
    documents = [f"title: none | text: {c['text']}" for c in chunks]
    return chunks, embed(documents, api_key)


def search(question_vector, chunks, vectors, top_k=4):
    """Step 5: find the chunks closest in meaning (cosine similarity)."""
    lengths = np.linalg.norm(vectors, axis=1) * np.linalg.norm(question_vector)
    scores = vectors @ question_vector / np.maximum(lengths, 1e-10)
    best = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in best]


def answer(question, chunks, vectors, api_key):
    """Step 6: send the best chunks and the question to the LLM."""
    query = f"task: question answering | query: {question}"
    found = search(embed([query], api_key)[0], chunks, vectors)
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in found)
    prompt = (
        "Answer the question using only the context below. "
        "Mention the page numbers you used. "
        "If the answer is not in the context, say: I could not find this in the document.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    data = call_api(f"{CHAT_MODEL}:generateContent", api_key,
                    {"contents": [{"parts": [{"text": prompt}]}]})
    candidates = data.get("candidates") or [{}]
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text or "The model returned no answer. Please rephrase.", found
