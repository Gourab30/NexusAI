
import os

from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


# 1. Initialize LLM
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    temperature=0.7
)


# 2. Define state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# 3. Define chatbot node
def chat_node(state: ChatState):

    messages = state["messages"]

    response = llm.invoke(messages)

    return {"messages": [response]}


# 4. Initialize checkpointer
checkpointer = InMemorySaver()


# 5. Build graph
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)


# 6. Compile graph with persistence
chatbot = graph.compile(
    checkpointer=checkpointer
)


# 7. Chat interface
def main():

    print("Welcome to NexusAI!")
    print("Type 'exit' to quit.\n")

    config = {
        "configurable": {
            "thread_id": "1"
        }
    }

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("NexusAI: Goodbye!")
            break

        if not user_input:
            continue

        try:

            response = chatbot.invoke(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },
                config=config
            )

            print(
                "NexusAI:",
                response["messages"][-1].content
            )

        except Exception as error:
            print("Error:", error)


if __name__ == "__main__":
    main()
 