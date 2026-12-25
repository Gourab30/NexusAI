
import streamlit as st
import uuid

from langgraph_chatbot import chatbot
from langchain_core.messages import HumanMessage, AIMessage


# 1. Page configuration
st.set_page_config(
    page_title="NexusAI",
    page_icon="🤖",
    layout="centered"
)


# 2. Helper functions

def generate_thread_id():

    return str(uuid.uuid4())


def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:

        st.session_state["chat_threads"][thread_id] = "New Chat"


def reset_chat():

    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id

    add_thread(thread_id)


def load_conversation(thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = chatbot.get_state(config)

    return state.values.get("messages", [])


def generate_title(user_input):

    title = " ".join(user_input.split())

    if len(title) > 35:
        return title[:35] + "..."

    return title


# 3. Initialize session state

if "chat_threads" not in st.session_state:

    st.session_state["chat_threads"] = {}


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


add_thread(st.session_state["thread_id"])


# 4. Sidebar

with st.sidebar:

    st.title("NexusAI")

    st.caption("Your intelligent AI assistant")

    if st.button("➕ New Chat", use_container_width=True):

        reset_chat()

        st.rerun()

    st.divider()

    st.subheader("Chat History")

    # Display newest conversations first
    for thread_id, title in reversed(
        list(st.session_state["chat_threads"].items())
    ):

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

    st.divider()

    st.subheader("Powered By")

    st.write("LangChain")
    st.write("LangGraph")
    st.write("Groq")
    st.write("Streamlit")

    st.divider()

    st.success("Conversational Memory Enabled")
    st.success("Streaming Enabled")


# 5. Main interface

st.title("🤖 NexusAI")

st.caption(
    "An AI assistant powered by LangGraph and Generative AI"
)


# 6. Get active conversation

thread_id = st.session_state["thread_id"]

messages = load_conversation(thread_id)


# 7. Display previous messages

for message in messages:

    if isinstance(message, HumanMessage):

        role = "user"

    elif isinstance(message, AIMessage):

        role = "assistant"

    else:

        continue

    with st.chat_message(role):

        st.markdown(message.content)


# 8. Take user input

user_input = st.chat_input("Ask NexusAI anything...")


if user_input and user_input.strip():

    # Generate title for a new conversation
    if not messages:

        st.session_state["chat_threads"][thread_id] = (
            generate_title(user_input)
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

            # Refresh sidebar title and load saved messages
            st.rerun()
