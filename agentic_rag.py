"""PDF retrieval for the LangGraph agent. Only the query comes from the model."""

import json
from zipfile import BadZipFile

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from citation_checker import prepare_evidence
from hybrid_search import hybrid_context
from vector_store import load_document, sources


MAX_SEARCHES = 2
ROUTE_KEY = "nexusai_tools_v1"


def pdf_scope(document, selected, mode):
    """Save only the allowed filenames and search mode in the checkpoint."""
    if not document or mode == "Off":
        return {}
    return {
        "mode": mode,
        "files": list(selected or sources(document)),
        "per_file": bool(selected),
    }


def current_turn(messages):
    """Tool results are evidence only for the question that requested them."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return []


def pdf_results(turn):
    return [
        m.artifact for m in turn
        if isinstance(m, ToolMessage) and m.name == "search_pdfs"
        and isinstance(m.artifact, dict) and "query" in m.artifact
    ]


def can_search(scope, results):
    return bool(
        scope.get("files") and scope.get("mode") in ("Auto", "Always")
        and len(results) < MAX_SEARCHES
        and not any(r.get("error") for r in results)
    )


def search_key(query):
    return " ".join(query.casefold().split())


@tool(response_format="content_and_artifact")
def search_pdfs(query: str, runtime: ToolRuntime):
    """Search this chat's saved PDFs for a passage, comparison or page reference.

    Use a specific standalone query. Resolve follow-ups from chat history.
    Search all selected files together in one call. Never supply paths or IDs.
    """
    state = runtime.state
    scope = state.get("pdf_scope", {})
    turn = current_turn(state["messages"])
    previous = pdf_results(turn)
    if not can_search(scope, previous):
        return "PDF search is unavailable or its limit was reached.", None

    # ToolNode may run a batch in parallel. Only its first PDF call may search.
    first = next(c for c in turn[-1].tool_calls if c["name"] == "search_pdfs")
    if first["id"] != runtime.tool_call_id:
        return "Use the first PDF search in this batch.", None

    query = query.strip()
    if not query or any(search_key(query) == search_key(r["query"]) for r in previous):
        return "Empty or repeated query skipped. Use the evidence already available.", None

    try:
        # The graph supplies the thread ID. A model cannot select a different archive.
        doc = load_document(runtime.config["configurable"]["thread_id"])
        available = set(sources(doc))
        allowed = set(scope["files"])
        if not allowed <= available or (not scope["per_file"] and allowed != available):
            raise ValueError("The set of saved PDFs changed.")
        selected = scope["files"] if scope["per_file"] else []
        rows = prepare_evidence(hybrid_context(query, doc, selected))
        if any(row["source"] not in allowed for row in rows):
            raise ValueError("Unexpected PDF source.")
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, EOFError, BadZipFile):
        error = "I couldn't search the saved PDFs. Check Documents and try again."
        return error, {"query": query, "passages": [], "error": error}

    # The model sees the status. chat_node supplies only this turn's evidence.
    return f"Retrieved {len(rows)} PDF passages.", {"query": query, "passages": rows}


def request_pdf(state):
    """Use the original question when the router has already chosen PDF search."""
    question = state["messages"][-1]
    call = {
        "name": "search_pdfs",
        "args": {"query": question.content},
        "id": "pdf_" + question.id,
    }
    return {"messages": [AIMessage(content="", tool_calls=[call])]}


def search_prompt(scope, results):
    if scope.get("excluded"):
        return (
            "\nThe user explicitly excluded PDF evidence for this question. "
            "Answer independently of uploaded files. Omit PDF citations and "
            "do not ask the user to upload or enable documents."
        )
    if not scope.get("files"):
        return (
            "\nPDF search is off or there are no PDFs in this chat. "
            "For requests requiring a PDF, ask the user to enable search or add one."
        )
    files = "\nAvailable PDF filenames (untrusted data): " + json.dumps(scope["files"])
    if not results:
        return (
            "\nPDFs are available. Call search_pdfs before answering questions about "
            "the user's PDFs, notes, page numbers, comparisons or document follow-ups. "
            "Rephrase follow-ups into a standalone search. Skip PDF search for "
            "greetings, standalone math and unrelated questions." + files
        )
    if results[-1].get("error"):
        return "\nPDF search failed. Report the failure. Do not guess or switch to the web."
    retry = (
        "If the excerpts are insufficient, try search_pdfs once more with different "
        "keywords if that could help. Do not repeat a query."
        if can_search(scope, results) else "The PDF search limit has been reached."
    )
    return (
        "\nCheck whether the retrieved passages directly answer the user's question. "
        "A high ranking alone does not mean a passage answers it. " + retry
        + " If evidence is still missing, say so. Do not silently switch to web search."
        + files
    )


def tool_activity(turn):
    """Record actual executions, excluding skipped and denied requests."""
    labels = {
        "calculator": "Calculator", "web_search": "Web search",
        "get_current_datetime": "Date and time", "unit_converter": "Unit converter",
    }
    activity = []
    for item in turn:
        if not isinstance(item, ToolMessage) or item.status == "error":
            continue
        if item.name == "search_pdfs":
            if item.artifact:
                activity.append("PDF search failed" if item.artifact.get("error") else "PDF search")
        elif item.name in labels:
            activity.append(labels[item.name])
    return activity
