import streamlit as st
import uuid
import traceback
import tempfile

from pathlib import Path

from document_processor import process_pdf

from vector_store import (
    build_vector_store,
    retrieve_context,
    save_document,
    load_document,
    remove_document
)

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
    page_icon="🤖",
    layout="centered"
)


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def generate_thread_id():

    return str(uuid.uuid4())


def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()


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
# 4. PERSISTENT DOCUMENT MANAGEMENT
# ==================================================

def render_document_upload(thread_id):

    st.subheader("📄 Documents")

    # Initialize uploader revision

    if "upload_revision" not in st.session_state:

        st.session_state["upload_revision"] = 0

    revision = st.session_state["upload_revision"]

    # PDF uploader

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        key=f"pdf_upload_{thread_id}_{revision}"
    )

    st.caption(
        "Processing a new PDF replaces the "
        "current document in this conversation."
    )

    # Process uploaded document

    if st.button(
        "Process Document",
        key=f"process_pdf_{thread_id}",
        disabled=uploaded_file is None,
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Extracting text and creating embeddings..."
            ):

                result = process_uploaded_pdf(
                    uploaded_file
                )

                # Register conversation if it is new

                if get_conversation(thread_id) is None:

                    create_conversation(
                        thread_id,
                        generate_title(
                            result["filename"]
                        )
                    )

                # Save document permanently

                save_document(
                    thread_id,
                    result
                )

                # Update conversation activity

                update_conversation(thread_id)

            st.success(
                "PDF processed and saved successfully!"
            )

        except Exception as error:

            display_error(
                "Unable to process or save PDF.",
                error
            )

    # Automatically restore saved document

    document_error = False

    try:

        document = load_document(thread_id)

    except Exception as error:

        document = None

        document_error = True

        display_error(
            "Unable to restore the saved document. "
            "Please reprocess or remove it.",
            error
        )

    # Display active document information

    if document is not None:

        chunks = document["chunks"]

        st.success("Document ready")

        st.write("Active document")

        st.text(document["filename"])

        st.caption(
            f"Total chunks: {len(chunks)}"
        )

        st.caption(
            "Storage: Persistent local storage"
        )

        # Preview first chunk

        with st.expander("Preview first chunk"):

            st.text(
                chunks[0].page_content[:800]
            )

            st.caption(
                f"Page: {chunks[0].metadata.get('page', 'Unknown')}"
            )

    # Remove persistent document

    if document is not None or document_error:

        if st.button(
            "Remove Document",
            key=f"remove_pdf_{thread_id}",
            use_container_width=True
        ):

            try:

                remove_document(thread_id)

            except Exception as error:

                display_error(
                    "Unable to remove document.",
                    error
                )

            else:

                # Clear uploaded file widget

                st.session_state["upload_revision"] += 1

                st.rerun()

        st.caption(
            "Removing a document preserves "
            "existing conversation messages."
        )

    else:

        st.caption(
            "Upload a PDF to ask questions "
            "about your document."
        )

    return document, document_error


# ==================================================
# 5. AGENT RESPONSE STREAMING
# ==================================================

def stream_agent_response(graph_input, thread_id):

    config = get_config(thread_id)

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
                    and metadata.get("langgraph_node")
                    == "chat_node"
                ):

                    status.empty()

                    yield chunk.content

            # Track agent execution updates

            elif mode == "updates":

                if not isinstance(data, dict):

                    continue

                for node_name, update in data.items():

                    # Detect tool requests

                    if node_name == "chat_node":

                        if not isinstance(update, dict):

                            continue

                        for message in update.get(
                            "messages", []
                        ):

                            if (
                                isinstance(message, AIMessage)
                                and message.tool_calls
                            ):

                                status.caption(
                                    "Using tools..."
                                )

                    # Tool execution completed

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

        response = st.write_stream(
            response_generator()
        )

        return response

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
            use_container_width=True
        ):

            st.rerun()

    with col2:

        if st.button(
            "Save",
            key="save_rename",
            type="primary",
            use_container_width=True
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
        "This conversation and its saved document "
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
            use_container_width=True
        ):

            st.rerun()

    with col2:

        if st.button(
            "Delete",
            key="confirm_delete",
            type="primary",
            use_container_width=True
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

                # Reset active conversation if deleted

                if (
                    st.session_state["thread_id"]
                    == thread_id
                ):

                    reset_chat()

                st.rerun()


# ==================================================
# 12. SIDEBAR
# ==================================================

dialog_action = None

with st.sidebar:

    st.title("NexusAI")

    st.caption(
        "Your intelligent AI assistant"
    )

    # Create new conversation

    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        reset_chat()

        st.rerun()

    st.divider()

    # Persistent document management

    document, document_error = render_document_upload(
        st.session_state["thread_id"]
    )

    st.divider()

    # Search conversations

    search_query = st.text_input(
        "Search conversations",
        placeholder="🔍 Search chats...",
        key="search_query",
        label_visibility="collapsed"
    )

    st.subheader("Chat History")

    conversations = search_conversations(
        search_query
    )

    # Empty search results

    if not conversations:

        if search_query.strip():

            st.caption(
                "No matching conversations."
            )

        else:

            st.caption(
                "No conversations yet."
            )

    elif search_query.strip():

        st.caption(
            f"{len(conversations)} matching conversations"
        )

    # Display conversation history

    for chat_id, title in conversations:

        col1, col2 = st.columns([5, 1])

        with col1:

            if st.button(
                title,
                key=f"chat_{chat_id}",
                use_container_width=True,

                type=(
                    "primary"
                    if chat_id == st.session_state["thread_id"]
                    else "secondary"
                )
            ):

                st.session_state["thread_id"] = chat_id

                st.rerun()

        # Conversation action menu

        with col2:

            with st.popover("⋯"):

                if st.button(
                    "✏️ Rename",
                    key=f"rename_{chat_id}",
                    use_container_width=True
                ):

                    dialog_action = (
                        "rename",
                        chat_id,
                        title
                    )

                if st.button(
                    "🗑️ Delete",
                    key=f"delete_{chat_id}",
                    use_container_width=True
                ):

                    dialog_action = (
                        "delete",
                        chat_id,
                        title
                    )

    st.divider()

    # Technology stack

    with st.expander("Powered By"):

        st.write("LangChain")

        st.write("LangGraph")

        st.write("Groq")

        st.write("Streamlit")

        st.write("SQLite")

        st.write("DDGS")

        st.write("FAISS")

        st.write("Hugging Face")

    # Agent capabilities

    with st.expander("Agent Capabilities"):

        st.write("🧮 Calculator")

        st.write("🌐 Web Search")

        st.write("🕒 Date and Time")

        st.write("📏 Unit Converter")

        st.write("📄 PDF Question Answering")

        st.write("🔍 Semantic Search")

        st.write("💾 Persistent Documents")

    # Implemented features

    with st.expander("System Features"):

        st.success("Conversational Memory")

        st.success("Real-time Streaming")

        st.success("SQLite Persistence")

        st.success("AI-generated Titles")

        st.success("Tool Calling")

        st.success("Human-in-the-loop")

        st.success("RAG Integration")

        st.success("Persistent Vector Storage")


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

st.title("🤖 NexusAI")

st.caption(
    "An intelligent agentic AI assistant"
)

thread_id = st.session_state["thread_id"]


# Display active document

if document is not None:

    st.info(
        f"📄 Active document: {document['filename']}"
    )


# ==================================================
# 15. LOAD CONVERSATION HISTORY
# ==================================================

messages = load_conversation(thread_id)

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


# ==================================================
# 16. HUMAN-IN-THE-LOOP APPROVAL
# ==================================================

pending_approval = get_pending_approval(
    thread_id
)

if pending_approval is not None:

    with st.container(border=True):

        st.markdown("### 🌐 Permission Required")

        st.write(
            "NexusAI needs your permission "
            "to execute the following tools."
        )

        # Display requested tools

        for call in pending_approval.get(
            "tool_calls", []
        ):

            tool_name = call.get("name", "")

            arguments = call.get("args", {})

            if tool_name == "web_search":

                st.markdown("**Web Search**")

                st.write(
                    arguments.get("query", "")
                )

            else:

                readable_name = (
                    tool_name.replace("_", " ").title()
                )

                st.markdown(
                    f"**{readable_name}**"
                )

                for key, value in arguments.items():

                    st.write(
                        f"{key}: {value}"
                    )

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
                use_container_width=True
            )

        # Reject tool execution

        with col2:

            reject = st.button(
                "Deny",
                key=f"reject_{thread_id}",
                use_container_width=True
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

user_input = st.chat_input(
    "Ask NexusAI anything...",

    disabled=(
        pending_approval is not None
        or document_error
    )
)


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

            # Retrieve relevant document chunks

            document_context = retrieve_context(
                user_input,
                document,
                k=4
            )

            # Send user message and retrieved context
            # to the LangGraph workflow

            stream_agent_response(
                {
                    "messages": [
                        HumanMessage(
                            content=user_input
                        )
                    ],

                    "document_context": document_context
                },

                thread_id
            )

        except Exception as error:

            display_error(
                "Unable to complete the request.",
                error
            )

        else:

            # Generate AI conversation title

            if is_new_chat:

                try:

                    ai_title = generate_ai_title(
                        user_input
                    )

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