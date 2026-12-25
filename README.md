
# NexusAI

NexusAI is a modular AI assistant built using
LangChain, LangGraph, Groq and Streamlit.

The project aims to develop a ChatGPT-like assistant
with Generative AI, Agentic AI and RAG capabilities.

## Current Features

- LLM-powered conversational chatbot
- LangGraph-based workflow architecture
- State management using TypedDict
- Checkpoint-based persistence using InMemorySaver
- Context-aware conversational memory
- Interactive Streamlit interface
- Real-time response streaming
- Multiple conversation threads
- Chat history sidebar
- Resume previous conversations
- Automatic conversation titles
- Independent conversation context

## Technology Stack

- Python
- LangChain
- LangGraph
- Groq
- Streamlit
- python-dotenv

## Installation

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Create a .env file using .env.example.
5. Configure your Groq API key and model.

## Run Application

    streamlit run app.py

## Development Roadmap

- [x] Basic LangChain chatbot
- [x] LangGraph integration
- [x] Conversational memory
- [x] Checkpoint-based persistence
- [x] Streamlit frontend
- [x] Streaming responses
- [x] Multiple conversation threads
- [x] Chat history and resume chat
- [ ] SQLite database persistence
- [ ] Rename and delete conversations
- [ ] Tool calling
- [ ] Web search integration
- [ ] Agentic AI workflows
- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Agentic RAG
- [ ] FastAPI backend
- [ ] Testing and deployment

## Current Limitations

Conversation checkpoints are stored in memory.
Chat history is lost when the application restarts.

## Learning Reference

CampusX - Generative AI using LangChain
