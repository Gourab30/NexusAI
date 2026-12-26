
import streamlit as st
import uuid
import traceback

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
# 3. AGENT RESPONSE STREAMING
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

            # Stream natural language responses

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

            # Handle graph execution updates

            elif mode == "updates":

                if not isinstance(data, dict):
                    continue

                for node_name, update in data.items():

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

                    elif node_name == "tools":

                        status.caption(
                            "Generating response..."
                        )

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

        # Remove processing indicator
        status.empty()


# ==================================================
# 4. SEARCH CHAT HISTORY
# ==================================================

def search_conversations(query):

    conversations = get_all_conversations()

    query = query.strip().casefold()

    if not query:

        return conversations

    results = []

    for thread_id, title in conversations:

        # Search by conversation title

        if query in title.casefold():

            results.append((thread_id, title))

            continue

        # Search by message content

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

                    results.append((thread_id, title))

                    break

    return results


# ==================================================
# 5. MIGRATE EXISTING CONVERSATIONS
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
# 6. INITIALIZE DATABASE
# ==================================================

initialize_database()


# ==================================================
# 7. INITIALIZE SESSION STATE
# ==================================================

if "database_initialized" not in st.session_state:

    migrate_existing_conversations()

    st.session_state["database_initialized"] = True


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


# ==================================================
# 8. RENAME CONVERSATION DIALOG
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
            use_container_width=True
        ):

            st.rerun()

    with col2:

        if st.button(
            "Save",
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
                        new_title
                    )

                except Exception as error:

                    display_error(
                        "Unable to rename conversation.",
                        error
                    )

                else:

                    st.rerun()


# ==================================================
# 9. DELETE CONVERSATION DIALOG
# ==================================================

@st.dialog("Delete Conversation")
def delete_chat_dialog(thread_id, title):

    st.warning(
        "This conversation will be permanently deleted."
    )

    st.write(f"Conversation: {title}")

    st.caption(
        "This action cannot be undone."
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Cancel",
            use_container_width=True
        ):

            st.rerun()

    with col2:

        if st.button(
            "Delete",
            type="primary",
            use_container_width=True
        ):

            try:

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

                if (
                    st.session_state["thread_id"]
                    == thread_id
                ):

                    reset_chat()

                st.rerun()


# ==================================================
# 10. SIDEBAR
# ==================================================

dialog_action = None

with st.sidebar:

    st.title("NexusAI")

    st.caption(
        "Your intelligent AI assistant"
    )

    # New conversation

    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        reset_chat()

        st.rerun()

    st.divider()

    # Search chat history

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

    # Agent capabilities

    with st.expander("Agent Capabilities"):

        st.write("🧮 Calculator")
        st.write("🌐 Web Search")
        st.write("🕒 Date and Time")
        st.write("📏 Unit Converter")

    # Feature status

    with st.expander("System Status"):

        st.success("Conversational Memory")
        st.success("Real-time Streaming")
        st.success("SQLite Persistence")
        st.success("AI-generated Titles")
        st.success("Tool Calling")
        st.success("Human-in-the-loop")


# ==================================================
# 11. OPEN CONVERSATION DIALOGS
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
# 12. MAIN INTERFACE
# ==================================================

st.title("🤖 NexusAI")

st.caption(
    "An intelligent agentic AI assistant"
)


# ==================================================
# 13. LOAD ACTIVE CONVERSATION
# ==================================================

thread_id = st.session_state["thread_id"]

messages = load_conversation(thread_id)


# ==================================================
# 14. DISPLAY CONVERSATION MESSAGES
# ==================================================

# Only display user messages and natural language
# AI responses. Internal tool calls and tool results
# remain hidden but are preserved in SQLite.

for message in messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):

            st.markdown(message.content)

    elif isinstance(message, AIMessage):

        if message.content and not message.tool_calls:

            with st.chat_message("assistant"):

                st.markdown(message.content)


# ==================================================
# 15. HUMAN-IN-THE-LOOP APPROVAL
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

        # Display readable tool information
        # instead of raw JSON arguments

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

                    st.write(f"{key}: {value}")

        st.caption(
            "Web search queries will be sent "
            "to an external search service."
        )

        col1, col2 = st.columns(2)

        with col1:

            approve = st.button(
                "Allow",
                key=f"approve_{thread_id}",
                type="primary",
                use_container_width=True
            )

        with col2:

            reject = st.button(
                "Deny",
                key=f"reject_{thread_id}",
                use_container_width=True
            )

    # Resume interrupted agent execution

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

        # Prevent new input during this execution

        st.stop()


# ==================================================
# 16. USER INPUT
# ==================================================

user_input = st.chat_input(
    "Ask NexusAI anything...",
    disabled=pending_approval is not None
)


if user_input and user_input.strip():

    # Check whether conversation is new

    is_new_chat = (
        get_conversation(thread_id) is None
    )

    # Generate fallback title

    default_title = generate_title(
        user_input
    )

    # Register conversation metadata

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

            stream_agent_response(
                {
                    "messages": [
                        HumanMessage(
                            content=user_input
                        )
                    ]
                },
                thread_id
            )

        except Exception as error:

            display_error(
                "Unable to complete the request.",
                error
            )

        else:

            # Generate AI title for new conversations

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

            # Refresh interface

            st.rerun()
