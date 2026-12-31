import json
import math
import re

from collections import Counter

from vector_store import (
    embed_texts,
    sources,
    subset
)


# ==================================================
# 1. TEXT TOKENIZATION
# ==================================================

def tokens(text):

    return re.findall(
        r"\w+(?:[.-]\w+)*",
        text.casefold()
    )


# ==================================================
# 2. BM25 KEYWORD SEARCH
# ==================================================

def bm25(query, chunks):

    # Extract unique query terms

    terms = set(
        tokens(query)
    )

    # Calculate word frequency for each chunk

    counts = [
        Counter(tokens(chunk.page_content))
        for chunk in chunks
    ]

    # Total number of chunks

    n = len(counts)

    # Average chunk length

    avg = sum(
        count.total()
        for count in counts
    ) / max(n, 1)

    if not terms or not avg:

        return {}

    # Document frequency

    df = Counter(

        term

        for count in counts

        for term in terms

        if term in count
    )

    scores = {}

    # BM25 parameters

    k1 = 1.2

    b = 0.75

    # Calculate BM25 score for each chunk

    for i, count in enumerate(counts):

        norm = k1 * (
            1 - b + b * count.total() / avg
        )

        score = 0.0

        for term in terms:

            freq = count[term]

            if freq:

                # Inverse document frequency

                idf = math.log1p(
                    (n - df[term] + 0.5)
                    / (df[term] + 0.5)
                )

                # BM25 relevance score

                score += (
                    idf
                    * freq
                    * (k1 + 1)
                    / (freq + norm)
                )

        if score > 0:

            scores[i] = score

    return scores


# ==================================================
# 3. HYBRID SEARCH USING FAISS AND BM25
# ==================================================

def search_part(query, vector, part, limit):

    chunks = part["chunks"]

    index = part["index"]

    # Validate index consistency

    if index.ntotal != len(chunks):

        raise ValueError(
            "FAISS index and chunks are out of sync."
        )

    if not chunks or limit <= 0:

        return []

    # Number of candidate chunks

    window = min(len(chunks), 20)

    # ----------------------------------------------
    # Semantic search using FAISS
    # ----------------------------------------------

    _, positions = index.search(
        vector,
        window
    )

    semantic = [

        int(i)

        for i in positions[0]

        if i >= 0
    ]

    # ----------------------------------------------
    # Keyword search using BM25
    # ----------------------------------------------

    scores = bm25(
        query,
        chunks
    )

    lexical = sorted(
        scores,
        key=scores.get,
        reverse=True
    )[:window]

    # ----------------------------------------------
    # Reciprocal Rank Fusion (RRF)
    # ----------------------------------------------

    fused = Counter()

    for ranking in (semantic, lexical):

        for rank, i in enumerate(
            ranking,
            start=1
        ):

            fused[i] += 1 / (60 + rank)

    # ----------------------------------------------
    # Retrieve final ranked chunks
    # ----------------------------------------------

    results = []

    for i, score in fused.most_common(limit):

        chunk = chunks[i]

        results.append({

            "source": chunk.metadata.get(
                "source",
                part["filename"]
            ),

            "page": chunk.metadata.get(
                "page",
                "Unknown"
            ),

            "chunk_id": chunk.metadata.get(
                "chunk_id",
                i
            ),

            "content": chunk.page_content,

            "rrf_score": round(score, 6)
        })

    return results


# ==================================================
# 4. MULTI-DOCUMENT HYBRID RETRIEVAL
# ==================================================

def hybrid_context(query, doc, selected=None):

    # Normal conversation without PDFs

    if not doc or not query.strip() or not doc["chunks"]:

        return ""

    # Generate query embedding only once

    vector = embed_texts([query])

    # Search selected PDFs

    if selected:

        groups = sources(doc)

        results = []

        for name in dict.fromkeys(selected):

            if name not in groups:

                raise ValueError(
                    f"PDF no longer available: {name}"
                )

            # Create index for selected document

            part = subset(
                doc,
                groups[name]
            )

            # Retrieve two chunks per PDF

            results.extend(
                search_part(
                    query,
                    vector,
                    part,
                    2
                )
            )

    # Search across all saved PDFs

    else:

        results = search_part(
            query,
            vector,
            doc,
            4
        )

    # Prepare context for LangGraph

    return (
        json.dumps(
            results,
            ensure_ascii=False
        )
        if results else ""
    )