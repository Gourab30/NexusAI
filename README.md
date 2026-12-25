
# NexusAI

NexusAI is a modular AI assistant built using
LangChain, LangGraph, Groq and Streamlit.

The project aims to develop a ChatGPT-like assistant
with Generative AI, Agentic AI and RAG capabilities.


## Current Features

### Conversational AI
- LLM-powered chatbot using Groq
- LangGraph-based workflow architecture
- Context-aware conversational memory
- Real-time response streaming

### Conversation Management
- Multiple conversation threads
- Chat history sidebar
- Resume previous conversations
- AI-generated conversation titles
- Rename conversations
- Delete conversations with confirmation
- Search conversations by title and message content
- Case-insensitive keyword search
- Recently updated conversation ordering

### Database and Persistence
- SQLite-based persistent checkpoints
- Automatic conversation history restoration
- Conversation metadata management
- CRUD operations using parameterized SQL
- Existing conversation migration

### User Interface
- Interactive Streamlit frontend
- ChatGPT-inspired conversation interface
- Conversation action menus
- Rename and delete dialogs

## Project Structure

NexusAI/
├── chatbot.py
├── langgraph_chatbot.py
├── database.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── LICENSE

## Development Roadmap

- [x] Basic LangChain chatbot
- [x] LangGraph integration
- [x] Conversational memory
- [x] Checkpoint-based persistence
- [x] Streamlit frontend
- [x] Streaming responses
- [x] Multiple conversation threads
- [x] Chat history and resume chat
- [x] SQLite database persistence
- [x] Rename conversations
- [x] Delete conversations
- [x] AI-generated chat titles
- [x] Search chat history
- [ ] Tool calling
- [ ] Web search integration
- [ ] Conditional edges
- [ ] Agentic AI workflows
- [ ] Human-in-the-loop
- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Agentic RAG
- [ ] FastAPI backend
- [ ] Authentication
- [ ] Testing and deployment

## Current Limitations

- Designed for local single-user usage.
- Conversation search uses linear scanning.
- AI title generation requires an additional LLM call.
- SQLite is used for local persistent storage.
- Conversation deletion is not yet atomic across
  metadata and checkpoint operations.
