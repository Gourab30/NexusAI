
import streamlit as st
import uuid

from langgraph_chatbot import (
    chatbot,
    retrieve_all_threads,
    delete_thread,
    generate_ai_title
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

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


# 1. Page configuration

st.set_page_config(
    page_title="NexusAI",
    page_icon="🤖",
    layout="centered"
)


# 2. Helper functions

def generate_thread_id():

    return str(uuid.uuid4())


def reset_chat():

    st.session_state["thread_id"] = generate_thread_id()


def load_conversation(thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = chatbot.get_state(config)

    return state.values.get("messages", [])


# 3. Search conversation history

def search_conversations(query):

    conversations = get_all_conversations()

    query = query.strip().casefold()

    if not query:
        return conversations

    results = []

    for thread_id, title in conversations:

        # Search by title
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


# 4. Migrate existing conversations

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


# 5. Initialize database

initialize_database()


# 6. Initialize session state

if "database_initialized" not in st.session_state:

    migrate_existing_conversations()

    st.session_state["database_initialized"] = True


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


# 7. Rename conversation dialog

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

            if new_title.strip():

                rename_conversation(
                    thread_id,
                    new_title
                )

                st.rerun()

            else:

                st.warning("Title cannot be empty.")


# 8. Delete conversation dialog

@st.dialog("Delete Conversation")
def delete_chat_dialog(thread_id, title):

    st.warning(
        "This conversation will be permanently deleted."
    )

    st.write(f"Conversation: {title}")

    st.caption("This action cannot be undone.")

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

                delete_thread(thread_id)

                delete_conversation(thread_id)

            except Exception as error:

                st.error(
                    "Unable to complete deletion. "
                    "Please try again."
                )

                print(f"Deletion error: {error}")

            else:

                if st.session_state["thread_id"] == thread_id:

                    reset_chat()

                st.rerun()


# 9. Sidebar

with st.sidebar:

    st.title("NexusAI")

    st.caption("Your intelligent AI assistant")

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

            st.caption("No matching conversations.")

        else:

            st.caption("No conversations yet.")

    elif search_query.strip():

        st.caption(
            f"{len(conversations)} matching conversations"
        )

    # Display conversations
    for thread_id, title in conversations:

        col1, col2 = st.columns([5, 1])

        with col1:

            if st.button(
                title,
                key=f"chat_{thread_id}",
                use_container_width=True,
                type=(
                    "primary"
                    if thread_id == st.session_state["thread_id"]
                    else "secondary"
                )
            ):

                st.session_state["thread_id"] = thread_id

                st.rerun()

        with col2:

            with st.popover("⋯"):

                if st.button(
                    "✏️ Rename",
                    key=f"rename_{thread_id}",
                    use_container_width=True
                ):

                    rename_chat_dialog(
                        thread_id,
                        title
                    )

                if st.button(
                    "🗑️ Delete",
                    key=f"delete_{thread_id}",
                    use_container_width=True
                ):

                    delete_chat_dialog(
                        thread_id,
                        title
                    )

    st.divider()

    st.subheader("Powered By")

    st.write("LangChain")
    st.write("LangGraph")
    st.write("Groq")
    st.write("Streamlit")
    st.write("SQLite")

    st.divider()

    st.success("Conversational Memory Enabled")
    st.success("Streaming Enabled")
    st.success("SQLite Persistence Enabled")
    st.success("AI Chat Titles Enabled")


# 10. Main interface

st.title("🤖 NexusAI")

st.caption(
    "An AI assistant powered by LangGraph and Generative AI"
)


# 11. Load active conversation

thread_id = st.session_state["thread_id"]

messages = load_conversation(thread_id)


# 12. Display previous messages

for message in messages:

    if isinstance(message, HumanMessage):

        role = "user"

    elif isinstance(message, AIMessage):

        role = "assistant"

    else:

        continue

    with st.chat_message(role):

        st.markdown(message.content)


# 13. Take user input

user_input = st.chat_input(
    "Ask NexusAI anything..."
)


if user_input and user_input.strip():

    # Check whether conversation is new
    is_new_chat = get_conversation(thread_id) is None

    default_title = generate_title(user_input)

    # Register conversation with fallback title
    create_conversation(
        thread_id,
        default_title
    )

    # Display user message
    with st.chat_message("user"):

        st.markdown(user_input)

    # Configure LangGraph thread
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Stream AI response
    with st.chat_message("assistant"):

        try:

            ai_message = st.write_stream(
                chunk.content
                for chunk, metadata in chatbot.stream(
                    {
                        "messages": [
                            HumanMessage(content=user_input)
                        ]
                    },
                    config=config,
                    stream_mode="messages"
                )
                if isinstance(chunk.content, str)
                and chunk.content
                and metadata.get("langgraph_node") == "chat_node"
            )

        except Exception as error:

            st.error(
                "Unable to generate a response. "
                "Please try again."
            )

            print(f"Streaming error: {error}")

        else:

            # Generate AI title only for new chats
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

                    # Keep fallback title if generation fails
                    print(f"Title generation error: {error}")

            # Update conversation activity
            update_conversation(thread_id)

            # Refresh sidebar
            st.rerun()
