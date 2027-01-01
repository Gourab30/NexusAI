import os
import tempfile
import hashlib

from pathlib import Path
from langchain_core.documents import Document
import json
from functools import lru_cache

import faiss
import numpy as np

# Persistent vector storage directory

STORE_DIR = Path(__file__).resolve().parent / "vector_db"


EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# 1. Initialize embedding model

@lru_cache(maxsize=1)
def get_embedding_model():

    # Plain chat and restoring saved indexes do not need the embedding library.
    from sentence_transformers import SentenceTransformer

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

# ==================================================
# 6. GENERATE DOCUMENT STORAGE PATH
# ==================================================

def document_path(thread_id):

    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("Missing conversation ID.")

    name = hashlib.sha256(
        thread_id.encode("utf-8")
    ).hexdigest()

    return STORE_DIR / f"{name}.npz"


# ==================================================
# 7. SAVE DOCUMENT PERMANENTLY
# ==================================================

def save_document(thread_id, document):

    path = document_path(thread_id)

    # Create storage directory if missing

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    index = document["index"]

    chunks = document["chunks"]

    if not chunks or len(chunks) != index.ntotal:
        raise ValueError(
            "Invalid document or mismatched index."
        )

    # Extract existing embeddings from FAISS

    vectors = index.reconstruct_n(
        0,
        index.ntotal
    )

    # Validate embedding dimensions

    if (
        not np.isfinite(vectors).all()
        or vectors.shape != (len(chunks), 384)
    ):
        raise ValueError(
            "Unexpected MiniLM embedding format."
        )

    # Convert document information into JSON

    metadata = json.dumps(
        {
            "version": 1,
            "model": EMBEDDING_MODEL,
            "thread": thread_id,
            "filename": document["filename"],

            "chunks": [
                {
                    "text": chunk.page_content,
                    "metadata": chunk.metadata
                }
                for chunk in chunks
            ]
        },
        ensure_ascii=False
    )

    # Create temporary file

    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        delete=False
    ) as file:

        temp_path = Path(file.name)

    try:

        # Save vectors and metadata together

        with temp_path.open("wb") as file:

            np.savez_compressed(
                file,
                vectors=vectors,
                metadata=np.array(metadata)
            )

            file.flush()

            os.fsync(file.fileno())

        # Replace the previous saved document

        os.replace(temp_path, path)

    finally:

        temp_path.unlink(missing_ok=True)


# ==================================================
# 8. LOAD SAVED DOCUMENT
# ==================================================

def load_document(thread_id):

    path = document_path(thread_id)

    # No document exists for this conversation

    if not path.exists():
        return None

    # Load vectors and metadata

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        info = json.loads(
            data["metadata"].item()
        )

        vectors = data["vectors"]

    # Verify saved document compatibility

    if (
        info["version"] != 1
        or info["model"] != EMBEDDING_MODEL
        or info["thread"] != thread_id
    ):

        raise ValueError(
            "Incompatible saved document."
        )

    records = info["chunks"]

    # Validate saved vectors

    if (
        not records
        or vectors.shape != (len(records), 384)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
    ):

        raise ValueError(
            "Invalid saved vectors. Reprocess the PDF."
        )

    # Reconstruct LangChain Document objects

    chunks = [

        Document(
            page_content=record["text"],
            metadata=record["metadata"]
        )

        for record in records
    ]

    # Rebuild FAISS index using saved embeddings

    index = faiss.IndexFlatIP(
        vectors.shape[1]
    )

    index.add(
        np.ascontiguousarray(vectors)
    )

    return {
        "filename": info["filename"],
        "index": index,
        "chunks": chunks
    }


# ==================================================
# 9. DELETE SAVED DOCUMENT
# ==================================================

def remove_document(thread_id):

    path = document_path(thread_id)

    path.unlink(missing_ok=True)
# ==================================================
# 10. GROUP CHUNKS BY DOCUMENT
# ==================================================

def sources(doc):

    groups = {}

    if doc:

        for i, chunk in enumerate(doc["chunks"]):

            name = (
                chunk.metadata.get("source")
                or doc["filename"]
            )

            groups.setdefault(name, []).append(i)

    return groups


# ==================================================
# 11. CREATE INDEX FROM SELECTED CHUNKS
# ==================================================

def subset(doc, rows):

    if not rows:

        raise ValueError("No chunks selected.")

    chunks = [
        doc["chunks"][i]
        for i in rows
    ]

    # Reuse existing embeddings

    vectors = np.stack([
        doc["index"].reconstruct(i)
        for i in rows
    ])

    # Build FAISS index

    index = faiss.IndexFlatIP(
        vectors.shape[1]
    )

    index.add(vectors)

    return {
        "filename": chunks[0].metadata["source"],
        "chunks": chunks,
        "index": index
    }


# ==================================================
# 12. COMBINE MULTIPLE DOCUMENTS
# ==================================================

def combine(old, new):

    # First document in conversation

    if not old:

        return new

    # Combine existing and new chunks

    chunks = old["chunks"] + new["chunks"]

    # Validate embedding dimensions

    if old["index"].d != new["index"].d:

        raise ValueError(
            "Embedding dimensions do not match."
        )

    # Create combined FAISS index

    index = faiss.IndexFlatIP(
        old["index"].d
    )

    # Reuse embeddings from both documents

    for part in (old, new):

        src = part["index"]

        vectors = src.reconstruct_n(
            0,
            src.ntotal
        )

        index.add(vectors)

    return {
        "filename": old["filename"],
        "chunks": chunks,
        "index": index
    }


# ==================================================
# 13. ADD DOCUMENT TO CONVERSATION
# ==================================================

def add_document(thread_id, new_document):

    existing_document = load_document(thread_id)

    existing_names = sources(existing_document)

    new_filename = new_document["filename"]

    # Prevent duplicate filenames

    if new_filename.casefold() in {
        name.casefold()
        for name in existing_names
    }:

        raise ValueError(
            f"{new_filename} already exists."
        )

    # Combine document indexes

    combined_document = combine(
        existing_document,
        new_document
    )

    # Save updated index

    save_document(
        thread_id,
        combined_document
    )

    return combined_document


# ==================================================
# 14. REMOVE INDIVIDUAL DOCUMENT
# ==================================================

def remove_single_document(thread_id, filename):

    document = load_document(thread_id)

    if document is None:

        return

    groups = sources(document)

    if filename not in groups:

        raise ValueError("Document not found.")

    # Identify chunks belonging to selected PDF

    remove_rows = set(groups[filename])

    # Keep chunks from remaining PDFs

    remaining_rows = [

        i

        for i in range(len(document["chunks"]))

        if i not in remove_rows
    ]

    # Delete entire index if no PDFs remain

    if not remaining_rows:

        remove_document(thread_id)

        return

    # Rebuild index without removed document

    updated_document = subset(
        document,
        remaining_rows
    )

    # Save updated index

    save_document(
        thread_id,
        updated_document
    )


# ==================================================
# 15. MULTI-DOCUMENT RETRIEVAL
# ==================================================

def multi_context(query, doc, selected):

    # Normal semantic search across all PDFs

    if not doc or not selected:

        return retrieve_context(
            query,
            doc,
            k=4
        )

    # Group chunks by source filename

    groups = sources(doc)

    # Generate query embedding only once

    vector = embed_texts([query])

    results = []

    # Retrieve evidence from each selected PDF

    for name in selected:

        rows = groups[name]

        part = subset(doc, rows)

        # Retrieve top two chunks per document

        scores, positions = part["index"].search(
            vector,
            min(2, len(rows))
        )

        for score, pos in zip(
            scores[0],
            positions[0]
        ):

            if pos < 0:

                continue

            chunk = part["chunks"][int(pos)]

            results.append({

                "source": name,

                "page": chunk.metadata.get(
                    "page",
                    "Unknown"
                ),

                "content": chunk.page_content,

                "similarity": round(
                    float(score),
                    4
                )
            })

    return json.dumps(
        results,
        ensure_ascii=False
    )