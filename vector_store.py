
import json
from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# 1. Initialize embedding model

@lru_cache(maxsize=1)
def get_embedding_model():

    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


# 2. Convert text into embeddings

def embed_texts(texts):

    vectors = get_embedding_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.ascontiguousarray(
        vectors,
        dtype=np.float32
    )


# 3. Build FAISS vector index

def build_vector_store(chunks):

    if not chunks:
        raise ValueError("Document is empty.")

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    vectors = embed_texts(texts)

    index = faiss.IndexFlatIP(
        vectors.shape[1]
    )

    index.add(vectors)

    return index


# 4. Retrieve relevant documents

def retrieve_documents(query, index, chunks, k=3):

    if not query.strip() or index.ntotal == 0 or k <= 0:
        return []

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks are out of sync.")

    query_vector = embed_texts([query])

    scores, positions = index.search(
        query_vector,
        min(k, index.ntotal)
    )

    results = []

    for score, position in zip(
        scores[0],
        positions[0]
    ):

        if position < 0:
            continue

        chunk = chunks[int(position)]

        results.append({
            "source": chunk.metadata.get(
                "source", "Unknown"
            ),
            "page": chunk.metadata.get(
                "page", "Unknown"
            ),
            "chunk_id": chunk.metadata.get(
                "chunk_id", int(position)
            ),
            "content": chunk.page_content,
            "similarity": round(float(score), 4)
        })

    return results


# 5. Prepare context for LLM

def retrieve_context(query, document, k=4):

    if not document:
        return ""

    results = retrieve_documents(
        query,
        document["index"],
        document["chunks"],
        k=k
    )

    return (
        json.dumps(results, ensure_ascii=False)
        if results else ""
    )
