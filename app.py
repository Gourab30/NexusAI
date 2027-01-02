import streamlit as st
import uuid
import re
import traceback
import tempfile

from pathlib import Path

from document_processor import process_pdf
from response_timing import ResponseTimer
from query_router import LOCAL_ROUTES, ROUTE_LABELS

from vector_store import (
    build_vector_store,
    load_document,
    remove_document,
    sources,
    add_document,
    remove_single_document
)

from agentic_rag import ROUTE_KEY, pdf_scope
from citation_checker import METADATA_KEY, preview_index, source_previews

from langgraph_chatbot import (
    chatbot,
    retrieve_all_threads,
    delete_thread,
    generate_ai_title,
    get_pending_approval
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langgraph.types import Command

from database import (
    initialize_database,
    create_conversation,
    get_all_conversations,
    get_conversation,
    rename_conversation,
    delete_conversation,
    update_conversation,
    update_generated_title,
    generate_title
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NexusAI",
    page_icon=":material/chat_bubble_outline:",
    layout="centered"
)

# Small layout changes. Colours follow Streamlit's light or dark theme.
st.html("""
<style>
    [data-testid="stMainBlockContainer"] {
        max-width: 53rem;
        padding-top: 4rem;
    }
    [data-testid="stBottomBlockContainer"] { max-width: 53rem; }
    [data-testid="stSidebarUserContent"] { padding-top: 0; }
    [data-testid="stSidebar"] hr { margin-block: 0.25rem; }
    [data-testid="stSidebarHeader"] { height: 3.5rem; }
    [data-testid="stAppDeployButton"] { display: none; }

    .st-key-new_chat button {
        background: #285ec3;
        border-color: #285ec3;
        color: white;
        height: 2.6rem;
    }
    .st-key-new_chat button:hover { background: #214fa6; color: white; }

    /* Keep the chat title and its three-dot menu on the same row. */
    .st-key-history [data-testid="stColumn"]:first-child {
        flex: 1 1 0;
        min-width: 0;
    }
    .st-key-history [data-testid="stColumn"]:last-child {
        flex: 0 0 2rem;
        min-width: 2rem;
    }
    .st-key-history button {
        background: transparent;
        border: none;
        text-align: left;
        padding: 0.4rem 0.5rem;
        min-height: 2.3rem;
    }
    .st-key-history button > div { width: 100%; justify-content: flex-start; }
    .st-key-history button p { font-size: 0.91rem; }
    .st-key-history [data-testid="stPopoverButton"] { padding: 0; }
    .st-key-history [data-testid="stPopoverButton"] > div { justify-content: center; }
    .st-key-history [data-testid="stPopoverButton"] p { font-size: 1.25rem; }
    .st-key-history [data-testid="stPopoverButton"] [aria-hidden="true"] {
        display: none;
    }
    .st-key-history [data-testid="stHorizontalBlock"] { border-radius: 8px; }
    .st-key-history [data-testid="stHorizontalBlock"]:hover,
    .st-key-history [data-testid="stHorizontalBlock"]:has([class*="st-key-active_"]) {
        background: rgba(100, 138, 201, 0.15);
    }
    .st-key-start { padding-top: clamp(1rem, 22vh, 13rem); }
    .st-key-start h1 { font-size: 2.2rem; padding-bottom: 0.4rem; }
    [data-testid="stChatInput"] > div { border-radius: 16px; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: rgba(100, 138, 201, 0.13);
        border-radius: 14px;
        padding: 0.9rem 1rem;
    }
    @media (max-width: 640px) {
        .st-key-start { padding-top: 14vh; }
        [data-testid="stMainBlockContainer"] { padding-inline: 1rem; }
    }
</style>
""")


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["search_query"] = ""


def get_config(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 25
    }


def load_conversation(thread_id):
    state = chatbot.get_state(
        get_config(thread_id)
    )
    return state.values.get("messages", [])


def display_error(message, error):
    st.error(message)
    with st.expander("Error details"):
        st.exception(error)
    traceback.print_exc()


def show_pdf_sources(report, index):
    """Display only the references checked when this reply was generated."""
    if not report:
        return  # Plain chat or a reply saved before citation checking.

    if report["invalid"]:
        st.warning("These PDF references could not be matched to the retrieved pages.")
        for label in report["invalid"]:
            st.text(label)

    matches = report["matched"]
    if not matches:
        receipts = report.get("retrieved", [])
        if receipts:
            with st.expander("Pages searched"):
                st.caption(
                    "The model received excerpts from these pages. "
                    "No matching PDF citation was found in this reply."
                    if report["invalid"] else
                    "The model received excerpts from these pages. "
                    "This reply does not cite a PDF."
                )
                for page in receipts:
                    st.text(page)
        elif not report["invalid"]:
            st.caption("No PDF citation in this reply.")
        return

    with st.expander(f"PDF sources ({len(matches)})", icon=":material/menu_book:"):
        st.caption(
            "These pages were retrieved for this answer. "
            "Check the passages below to see whether they support the claims."
        )
        for i, reference in enumerate(matches):
            if i:
                st.divider()
            st.text(f"{reference['source']} · Page {reference['page']}")
            for text in source_previews(reference, index):
                if text is None:
                    st.caption("The original passage is no longer available in this chat.")
                else:
                    # Show the extracted PDF as text, never as HTML or Markdown.
                    st.text(text)


# ==================================================
# 3. PDF PROCESSING
# ==================================================

def process_uploaded_pdf(uploaded_file):
    """
    Extract PDF text, create chunks and generate
    embeddings using the existing embedding model.
    """
    original_name = Path(
        uploaded_file.name.replace("\\", "/")
    ).name
    # Create temporary PDF file
    with tempfile.TemporaryDirectory() as folder:
        file_path = Path(folder) / "document.pdf"
        file_path.write_bytes(
            uploaded_file.getvalue()
        )
        # Extract text and split into chunks
        chunks = process_pdf(str(file_path))
    # Validate extracted text
    if not chunks:
        raise ValueError(
            "No readable text found in this PDF."
        )
    # Preserve original filename in metadata
    for chunk in chunks:
        chunk.metadata["source"] = original_name
    # Create FAISS vector index
    index = build_vector_store(chunks)
    return {
        "filename": original_name,
        "chunks": chunks,
        "index": index
    }

# ==================================================
# 4. MULTI-DOCUMENT MANAGEMENT
# ==================================================

def render_document_upload(thread_id, locked=False):
    revision = st.session_state["upload_revision"]
    document_error = False
    selected_documents = []
    mode = "Off"

    try:
        document = load_document(thread_id)
    except Exception as error:
        document = None
        document_error = True
        display_error("Unable to restore saved documents.", error)

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_upload_{thread_id}_{revision}",
        disabled=document_error or locked
    )

    if uploaded_files and st.button(
        "Process documents",
        key=f"process_pdf_{thread_id}",
        disabled=document_error or locked,
        width="stretch"
    ):
        progress = st.progress(0)
        saved = 0

        for i, uploaded_file in enumerate(uploaded_files):
            try:
                filename = Path(uploaded_file.name.replace("\\", "/")).name
                existing = {name.casefold() for name in sources(document)}

                if filename.casefold() in existing:
                    st.caption(f"Already saved · {filename}")
                    continue

                with st.spinner(f"Processing {filename}..."):
                    result = process_uploaded_pdf(uploaded_file)

                    if get_conversation(thread_id) is None:
                        create_conversation(thread_id, generate_title(filename))

                    document = add_document(thread_id, result)
                    update_conversation(thread_id)
                    saved += 1

            except Exception as error:
                display_error(f"Unable to process {uploaded_file.name}", error)
            finally:
                progress.progress((i + 1) / len(uploaded_files))

        progress.empty()
        if saved:
            if saved == len(uploaded_files):
                # Clear the upload widget after saving all files.
                st.session_state["upload_revision"] += 1
                st.session_state["saved_count"] = saved
                st.rerun()
            st.caption(f"Saved {saved} of {len(uploaded_files)} files.")

    if document is not None:
        groups = sources(document)
        count = len(groups)
        label = "PDF" if count == 1 else "PDFs"
        chunk_count = len(document["chunks"])
        unit = "chunk" if chunk_count == 1 else "chunks"
        st.caption(f"{count} {label} · {chunk_count} {unit}")

        mode = st.radio(
            "PDF search", ["Auto", "Always", "Off"], horizontal=True,
            key=f"pdf_mode_{thread_id}", disabled=locked,
            help="Auto handles clear requests first and asks the model about the rest. "
                 "Always searches first. Off disables PDF search. A request like "
                 "'without using my PDF' skips retrieval for that question."
        )
        if count > 1:
            selected_documents = st.multiselect(
                "Search or compare",
                options=list(groups),
                placeholder="All PDFs",
                key=f"selected_{thread_id}_{revision}",
                help="Leave empty to search all PDFs. Choose two or more to compare them.",
                disabled=locked
            )

        # Show one preview at a time to keep the sidebar short.
        preview_name = st.selectbox(
            "Preview a PDF",
            options=list(groups),
            key=f"preview_{thread_id}_{revision}"
        )
        rows = groups[preview_name]
        first_chunk = document["chunks"][rows[0]]

        with st.popover("Preview", icon=":material/visibility:", width="stretch"):
            st.text(preview_name)
            page = first_chunk.metadata.get("page", "Unknown")
            st.caption(f"Page {page} · First of {len(rows)} text sections" if len(rows) > 1
                       else f"Page {page}")
            st.text(first_chunk.page_content[:650])

        with st.popover("Remove PDF", icon=":material/delete_outline:",
                        width="stretch", disabled=locked):
            st.write("Remove this PDF from the chat?")
            st.text(preview_name)
            if st.button("Remove", key=f"remove_{thread_id}", width="stretch"):
                try:
                    remove_single_document(thread_id, preview_name)
                except Exception as error:
                    display_error("Unable to remove PDF.", error)
                else:
                    st.session_state["upload_revision"] += 1
                    st.rerun()

    if document_error or (document and len(sources(document)) > 1):
        with st.popover("Remove all documents", width="stretch", disabled=locked):
            st.warning("All saved PDFs in this chat will be removed. Messages will stay.")
            if st.button("Confirm removal", key=f"clear_all_{thread_id}", width="stretch"):
                try:
                    remove_document(thread_id)
                except Exception as error:
                    display_error("Unable to remove documents.", error)
                else:
                    st.session_state["upload_revision"] += 1
                    st.rerun()

    return document, document_error, pdf_scope(document, selected_documents, mode), mode


# ==================================================
# 5. AGENT RESPONSE STREAMING
# ==================================================

def show_timing(timer):
    """Show the latest answer's costs in the current Streamlit session."""
    with st.expander("Response timing"):
        if timer.route in ROUTE_LABELS:
            st.caption("Routing · " + ROUTE_LABELS[timer.route])
        if timer.first_text is not None:
            st.markdown(f"First text **{timer.first_text:.2f} s**")
        st.markdown(f"Answer finished **{timer.elapsed:.2f} s**")
        totals = timer.breakdown()
        if timer.route in LOCAL_ROUTES and "Groq" not in totals:
            st.caption("Groq · 0 calls")
        if "PDF search" not in totals:
            st.caption("No PDF search ran")
        for label, (count, seconds) in totals.items():
            unit = "call" if count == 1 else "calls"
            st.caption(f"{label} · {count} {unit} · {seconds:.3f} s")
        if timer.title is not None:
            st.caption(f"Chat title · {timer.title:.3f} s extra")
        st.caption(
            "Times start when the agent runs. The answer includes model and tool time. "
            "Parallel calls can overlap. Approval wait and title generation are excluded."
        )


def stream_agent_response(graph_input, thread_id):
    timing_key = f"timing_{thread_id}"
    if isinstance(graph_input, Command):
        # Continue a pending request. A new browser session lacks the first part.
        timer = st.session_state.get(timing_key)
    else:
        timer = ResponseTimer()
        st.session_state[timing_key] = timer

    config = get_config(thread_id)
    if timer is not None:
        config["callbacks"] = [timer]
    status = st.empty()
    status.caption("NexusAI is thinking...")
    def response_generator():
        for mode, data in chatbot.stream(
            graph_input,
            config=config,
            stream_mode=["messages", "updates"]
        ):
            # Stream AI response tokens
            if mode == "messages":
                chunk, metadata = data
                if (
                    isinstance(chunk, AIMessage)
                    and isinstance(chunk.content, str)
                    and chunk.content
                    and not chunk.tool_calls
                    and not getattr(
                        chunk,
                        "tool_call_chunks",
                        []
                    )
                    and metadata.get("langgraph_node") in ("chat_node", "route_question")
                ):
                    if timer is not None:
                        timer.mark_text(chunk.content)
                    status.empty()
                    yield chunk.content
            # Track agent execution updates
            elif mode == "updates":
                if not isinstance(data, dict):
                    continue
                for node_name, update in data.items():
                    # Detect tool requests
                    if node_name == "route_question":
                        if timer is not None and isinstance(update, dict):
                            timer.route = update.get("query_route")
                    elif node_name == "chat_node":
                        if not isinstance(update, dict):
                            continue
                        for message in update.get(
                            "messages", []
                        ):
                            if (
                                isinstance(message, AIMessage)
                                and message.tool_calls
                            ):
                                names = {c["name"] for c in message.tool_calls}
                                if "web_search" in names:
                                    status.caption("Waiting for approval...")
                                elif "search_pdfs" in names:
                                    status.caption("Searching PDFs...")
                                else:
                                    status.caption("Using tools...")
                    # Tool execution completed
                    elif node_name == "request_pdf":
                        status.caption("Searching PDFs...")
                    elif node_name == "tools":
                        status.caption(
                            "Generating response..."
                        )
                    # Human approval required
                    elif node_name == "__interrupt__":
                        status.caption(
                            "Waiting for your approval..."
                        )
    try:
        if timer is None:
            st.write_stream(response_generator())
        else:
            with timer.measure_stream():
                st.write_stream(response_generator())
        return timer
    finally:
        status.empty()


# ==================================================
# 6. SEARCH CONVERSATIONS
# ==================================================

def search_conversations(query):
    conversations = get_all_conversations()
    query = query.strip().casefold()
    # Return all conversations if search is empty
    if not query:
        return conversations
    results = []
    for thread_id, title in conversations:
        # Search conversation title
        if query in title.casefold():
            results.append(
                (thread_id, title)
            )
            continue
        # Search conversation messages
        messages = load_conversation(thread_id)
        for message in messages:
            if isinstance(
                message,
                (HumanMessage, AIMessage)
            ):
                content = message.content
                if (
                    isinstance(content, str)
                    and query in content.casefold()
                ):
                    results.append(
                        (thread_id, title)
                    )
                    break
    return results


# ==================================================
# 7. MIGRATE EXISTING CONVERSATIONS
# ==================================================

def migrate_existing_conversations():
    existing_threads = {
        thread_id
        for thread_id, title in get_all_conversations()
    }
    for thread_id in retrieve_all_threads():
        if thread_id in existing_threads:
            continue
        messages = load_conversation(thread_id)
        for message in messages:
            if isinstance(message, HumanMessage):
                create_conversation(
                    thread_id,
                    generate_title(message.content)
                )
                break


# ==================================================
# 8. DATABASE INITIALIZATION
# ==================================================

initialize_database()

if "database_initialized" not in st.session_state:
    migrate_existing_conversations()
    st.session_state["database_initialized"] = True


# ==================================================
# 9. SESSION STATE INITIALIZATION
# ==================================================

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


if "upload_revision" not in st.session_state:
    st.session_state["upload_revision"] = 0


# ==================================================
# 10. RENAME CONVERSATION
# ==================================================

@st.dialog("Rename Conversation")
def rename_chat_dialog(thread_id, current_title):
    new_title = st.text_input(
        "Conversation title",
        value=current_title,
        max_chars=100
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "Cancel",
            key="cancel_rename",
            width="stretch"
        ):
            st.rerun()
    with col2:
        if st.button(
            "Save",
            key="save_rename",
            type="primary",
            width="stretch"
        ):
            if not new_title.strip():
                st.warning(
                    "Title cannot be empty."
                )
            else:
                try:
                    rename_conversation(
                        thread_id,
                        new_title.strip()
                    )
                except Exception as error:
                    display_error(
                        "Unable to rename conversation.",
                        error
                    )
                else:
                    st.rerun()


# ==================================================
# 11. DELETE CONVERSATION
# ==================================================

@st.dialog("Delete Conversation")
def delete_chat_dialog(thread_id, title):
    st.warning(
        "This conversation and all its saved PDFs "
        "will be permanently deleted."
    )
    st.write(
        f"Conversation: {title}"
    )
    st.caption(
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "Cancel",
            key="cancel_delete",
            width="stretch"
        ):
            st.rerun()
    with col2:
        if st.button(
            "Delete",
            key="confirm_delete",
            type="primary",
            width="stretch"
        ):
            try:
                # Delete persistent PDF embeddings
                remove_document(thread_id)
                # Delete LangGraph checkpoints
                delete_thread(thread_id)
                # Delete conversation metadata
                delete_conversation(thread_id)
            except Exception as error:
                display_error(
                    "Unable to delete conversation.",
                    error
                )
            else:
                st.session_state.pop(f"timing_{thread_id}", None)
                # Reset active conversation if deleted
                if (
                    st.session_state["thread_id"]
                    == thread_id
                ):
                    st.session_state["thread_id"] = generate_thread_id()
                st.rerun()


# ==================================================
# 12. SIDEBAR
# ==================================================

thread_id = st.session_state["thread_id"]
pending_approval = get_pending_approval(thread_id)
dialog_action = None

with st.sidebar:
    st.subheader("NexusAI", anchor=False)

    st.button(
        "New chat",
        icon=":material/add:",
        key="new_chat",
        width="stretch",
        on_click=reset_chat
    )

    with st.expander("Documents", icon=":material/folder_open:"):
        document, document_error, scope, pdf_mode = render_document_upload(
            thread_id, locked=pending_approval is not None
        )

    if "saved_count" in st.session_state:
        count = st.session_state.pop("saved_count")
        st.toast("PDF saved" if count == 1 else f"{count} PDFs saved")

    st.divider()
    search_query = st.text_input(
        "Search conversations",
        placeholder="Search chats",
        icon=":material/search:",
        key="search_query",
        label_visibility="collapsed"
    )

    conversations = search_conversations(search_query)
    if search_query.strip():
        st.caption(f"Search results ({len(conversations)})")
    else:
        st.caption("Chat history")

    with st.container(key="history", gap=None):
        if not conversations:
            st.caption("No matches found." if search_query.strip() else "No conversations yet.")

        for chat_id, title in conversations:
            col1, col2 = st.columns([6, 1], gap=None, wrap=False)
            prefix = "active_" if chat_id == thread_id else "chat_"

            # Keep titles as plain text, even if a title contains Markdown.
            label = re.sub(r"([\\`*_{}\[\]()<>#+!|~$])", r"\\\1", title.replace("\n", " "))
            if col1.button(
                label or "Untitled",
                key=prefix + chat_id,
                width="stretch",
                wrap=False
            ):
                st.session_state["thread_id"] = chat_id
                st.rerun()

            with col2.popover("⋯", key=f"menu_{chat_id}", width="stretch"):
                if st.button("Rename", key=f"rename_{chat_id}",
                             icon=":material/edit:", width="stretch"):
                    dialog_action = ("rename", chat_id, title)
                if st.button("Delete", key=f"delete_{chat_id}",
                             icon=":material/delete_outline:", width="stretch"):
                    dialog_action = ("delete", chat_id, title)

    st.divider()
    with st.expander("About NexusAI"):
        st.write("Ask questions, search the web, calculate, or compare PDFs.")
        st.caption("Open PDF sources below a reply to inspect the cited passages.")
        st.caption("Hybrid search combines BM25 keyword matches and FAISS semantic "
                   "results using Reciprocal Rank Fusion.")
        st.caption("Chat history and PDF data are saved locally. Groq receives your "
                   "questions and relevant passages. Web searches require approval.")
        st.caption("Streamlit · LangChain · LangGraph · Groq · SQLite · DDGS · Hugging Face")


# ==================================================
# 13. HANDLE CONVERSATION DIALOGS
# ==================================================

if dialog_action is not None:
    action, selected_id, selected_title = dialog_action
    if action == "rename":
        rename_chat_dialog(
            selected_id,
            selected_title
        )
    elif action == "delete":
        delete_chat_dialog(
            selected_id,
            selected_title
        )


# ==================================================
# 14. MAIN CHAT INTERFACE
# ==================================================

messages = load_conversation(thread_id)
new_chat = not messages and pending_approval is None

if document_error:
    st.error("Open Documents in the sidebar to check the saved PDFs.")

if not new_chat:
    title = dict(get_all_conversations()).get(thread_id, "NexusAI")
    st.subheader(title, anchor=False, divider="gray")

if document is not None:
    names = scope.get("files") or list(sources(document))
    st.caption("PDF search off" if pdf_mode == "Off"
               else f"PDF search ready · {pdf_mode} · " + ", ".join(names))


# ==================================================
# 15. LOAD CONVERSATION HISTORY
# ==================================================

passages_by_page = None
for message in messages:
    # Display human messages
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    # Display assistant messages
    elif isinstance(message, AIMessage):
        if message.content and not message.tool_calls:
            with st.chat_message("assistant"):
                st.markdown(message.content)
                activity = message.response_metadata.get(ROUTE_KEY)
                if activity is not None:
                    st.caption(" → ".join(activity) if activity else "Direct reply")
                report = message.response_metadata.get(METADATA_KEY)
                if report and report["matched"] and passages_by_page is None:
                    passages_by_page = preview_index(document)
                show_pdf_sources(report, passages_by_page)
                timer = st.session_state.get(f"timing_{thread_id}")
                if message is messages[-1] and timer is not None:
                    show_timing(timer)


# ==================================================
# 16. HUMAN-IN-THE-LOOP APPROVAL
# ==================================================

if pending_approval is not None:
    with st.container(border=True):
        st.markdown("**Allow this tool request?**")
        # Display requested tools
        for call in pending_approval.get(
            "tool_calls", []
        ):
            tool_name = call.get("name", "")
            arguments = call.get("args", {})
            if tool_name == "web_search":
                st.markdown("**Web Search**")
                st.text(arguments.get("query", ""))
            else:
                readable_name = (
                    tool_name.replace("_", " ").title()
                )
                st.markdown(
                    f"**{readable_name}**"
                )
                for key, value in arguments.items():
                    st.text(f"{key}: {value}")
        st.caption(
            "Web search queries will be sent "
            "to an external search service."
        )
        col1, col2 = st.columns(2)
        # Approve tool execution
        with col1:
            approve = st.button(
                "Allow",
                key=f"approve_{thread_id}",
                type="primary",
                width="stretch"
            )
        # Reject tool execution
        with col2:
            reject = st.button(
                "Deny",
                key=f"reject_{thread_id}",
                width="stretch"
            )
    # Resume interrupted LangGraph workflow
    if approve or reject:
        with st.chat_message("assistant"):
            try:
                stream_agent_response(
                    Command(
                        resume={
                            "approved": approve
                        }
                    ),
                    thread_id
                )
            except Exception as error:
                display_error(
                    "Unable to resume agent execution.",
                    error
                )
            else:
                update_conversation(thread_id)
                st.rerun()
        st.stop()


# ==================================================
# 17. USER INPUT
# ==================================================

def chat_box():
    return st.chat_input(
        "Ask NexusAI anything...",
        key=f"question_{thread_id}",
        disabled=pending_approval is not None or document_error
    )


# Start in the centre, then keep the input at the bottom of the chat.
if new_chat:
    welcome = st.empty()
    with welcome.container(key="start"):
        st.title("NexusAI", anchor=False)
        if scope:
            st.caption("Ask a question about your PDF." if len(names) == 1
                       else "Ask about these PDFs or compare them.")
        elif document is not None:
            st.caption("PDF search is off. Turn it on under Documents to ask about your files.")
        else:
            st.caption("Ask a question or add a PDF from the sidebar.")
        user_input = chat_box()
    if user_input and user_input.strip():
        welcome.empty()
else:
    user_input = chat_box()


# ==================================================
# 18. RAG AND AGENT EXECUTION
# ==================================================

if user_input and user_input.strip():
    user_input = user_input.strip()
    # Retrieve existing conversation title
    existing_title = dict(
        get_all_conversations()
    ).get(thread_id)
    # Check if this is a new conversation
    is_new_chat = (
        existing_title is None
        or (
            not messages
            and document is not None
            and existing_title == generate_title(
                document["filename"]
            )
        )
    )
    # Generate fallback conversation title
    default_title = (
        existing_title
        if existing_title is not None
        else generate_title(user_input)
    )
    # Register new conversation
    if existing_title is None:
        create_conversation(
            thread_id,
            default_title
        )
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
    # Execute agent workflow
    with st.chat_message("assistant"):
        try:
            # LangGraph decides whether a search is necessary. Never checkpoint FAISS.
            timer = stream_agent_response(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "pdf_scope": scope,
                    "document_context": ""
                },
                thread_id
            )
        except Exception as error:
            display_error(
                "Unable to complete the request.",
                error
            )
            if new_chat:
                st.button("Back to chat", key="return_to_chat")
        else:
            # Keep the local fallback title for a greeting or calculation.
            if is_new_chat and timer.route not in LOCAL_ROUTES:
                try:
                    with timer.measure_title():
                        ai_title = generate_ai_title(user_input)
                    update_generated_title(
                        thread_id,
                        default_title,
                        ai_title
                    )
                except Exception as error:
                    print(
                        f"Title generation error: {error}"
                    )
            # Update conversation activity
            update_conversation(thread_id)
            # Refresh Streamlit interface
            st.rerun()
