"""Check PDF references against this answer's retrieval results, without an LLM."""

import hashlib
import json
import re


# A filename may contain spaces, commas or a bracketed part like "Notes [2].pdf".
BRACKETS = re.compile(r"\[((?:[^\[\]\r\n]|\[[^\[\]\r\n]*\])+)\]")
CITATION = re.compile(r"(.+\.pdf)\s*,\s*page\s+([1-9][0-9]{0,8})", re.IGNORECASE)
METADATA_KEY = "nexusai_pdf_citations_v1"


def page_number(value):
    """PDF pages are counted from 1. Never guess a missing page."""
    text = str(value).strip()
    return int(text) if re.fullmatch(r"[1-9][0-9]{0,8}", text) else None


def prepare_evidence(context):
    """Turn the JSON returned by hybrid_context into citable passages."""
    if not context:
        return []

    try:
        rows = json.loads(context) if isinstance(context, str) else context
    except json.JSONDecodeError:
        return []

    if not isinstance(rows, list):
        return []

    passages = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        source = row.get("source")
        page = page_number(row.get("page"))
        content = row.get("content")
        if not isinstance(source, str) or not source.lower().endswith(".pdf"):
            continue
        if not page or not isinstance(content, str) or not content.strip():
            continue
        passages.append({
            "source": source,
            "page": page,
            "content": content,
            "citation": f"[{source}, Page {page}]",
        })
    return passages


def passage_id(text):
    """Identify the exact text without saving another copy in assistant messages."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_citations(answer, passages):
    """Match each PDF citation to an exact (filename, page) pair for this turn.

    A matching page does not guarantee that it supports the claim. The user
    can inspect every retrieved passage from that page in the source preview.
    """
    # Some chat models return a list of text blocks instead of a single string.
    if isinstance(answer, list):
        answer = "\n".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in answer
        )
    if not isinstance(answer, str):
        return None

    available = {}
    for row in passages:
        key = (row["source"], row["page"])
        ids = available.setdefault(key, [])
        fingerprint = passage_id(row["content"])
        if fingerprint not in ids:
            ids.append(fingerprint)

    matched = {}
    invalid = []
    for found in BRACKETS.finditer(answer):
        label = found.group(1).strip()
        # An ordinary web link such as [paper.pdf](https://...) is not a local cite.
        if answer.startswith("](", found.end() - 1) and "," not in label:
            continue
        if ".pdf" not in label.lower() and not re.search(r",\s*page\s+\d", label, re.I):
            continue
        citation = CITATION.fullmatch(label)
        key = (citation[1], int(citation[2])) if citation else None
        if key in available:
            matched[key] = {
                "source": key[0], "page": key[1], "passages": available[key]
            }
        elif found[0] not in invalid:
            invalid.append(found[0])

    if not available and not invalid:
        return None  # Ordinary chat without PDF references.
    return {"matched": list(matched.values()), "invalid": invalid}


def preview_index(document):
    """Index only this conversation's currently saved passages, once per render."""
    index = {}
    if not document:
        return index
    for chunk in document["chunks"]:
        source = chunk.metadata.get("source") or document.get("filename")
        page = page_number(chunk.metadata.get("page"))
        if source and page:
            text = chunk.page_content
            offset = chunk.metadata.get("start_index")
            index[(source, page, passage_id(text))] = (offset, text)
    return index


def source_previews(reference, index):
    """Missing or replaced passages return None instead of showing unrelated text."""
    records = [
        index.get((reference["source"], reference["page"], fingerprint))
        for fingerprint in reference["passages"]
    ]
    # Preserve unavailable passage markers and older archives without offsets.
    if any(row is None or type(row[0]) is not int or row[0] < 0 for row in records):
        return [row[1] if row is not None else None for row in records]

    # On this one cited page, show chunks in reading order. Join only when
    # positions and exact text agree. Keep intentional repetitions and gaps.
    merged = []
    for offset, text in sorted(records, key=lambda row: row[0]):
        if merged:
            start, previous = merged[-1]
            position = offset - start
            overlap = min(len(previous) - position, len(text))
            if overlap > 0 and previous[position:position + overlap] == text[:overlap]:
                merged[-1] = (start, previous + text[overlap:])
                continue
        merged.append((offset, text))
    return [text for _, text in merged]
