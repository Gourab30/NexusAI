
# NexusAI

NexusAI is a modular, intelligent AI assistant built using
LangChain, LangGraph, Groq, Streamlit and SQLite.

The project aims to develop a ChatGPT-like assistant
with Generative AI, Agentic AI, autonomous tool execution,
persistent conversational memory and Retrieval-Augmented
Generation (RAG) capabilities.

## Current Features

### Conversational AI

- LLM-powered chatbot using Groq
- LangGraph-based workflow architecture
- Context-aware conversational memory
- Real-time response streaming
- Context-aware follow-up conversations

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
- Persistent tool execution history
- Persistent interrupted agent workflows
- Human approval state restoration

### Tool Calling and Agentic AI

- Autonomous tool selection using LLM tool binding
- Custom tool development using the LangChain @tool decorator
- Calculator for mathematical operations
- Web search integration using DDGS
- Real-time date and time retrieval
- Unit conversion for length, mass and temperature
- LangGraph ToolNode integration
- Conditional routing using tools_condition
- Multi-step agentic workflows
- Iterative tool execution and result evaluation
- Dynamic decision-making based on tool responses
- Recursion limits for controlled agent execution
- Source URLs for web search responses

### Human-in-the-Loop (HITL)

- Human approval before external web searches
- Approve or reject tool execution
- Workflow interruption using LangGraph interrupt()
- Resume interrupted workflows using Command()
- SQLite-based persistence of pending approvals
- Chat input disabled while approval is pending
- User-controlled external tool execution

### User Interface

- Interactive Streamlit frontend
- ChatGPT-inspired conversation interface
- Conversation action menus
- Rename and delete dialogs
- Clean conversational interface
- Hidden internal tool requests and results
- Real-time processing indicators
- Human approval interface
- Expandable error details for debugging

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| LangChain | LLM integration and custom tools |
| LangGraph | Stateful agentic workflow orchestration |
| Groq | LLM inference |
| Streamlit | Interactive frontend |
| SQLite | Persistent memory and conversation metadata |
| DDGS | Web search integration |
| Python-dotenv | Environment variable management |
| Git and GitHub | Version control |

## System Architecture

```text
                    User Interface
                     (Streamlit)
                          |
                          v
                   LangGraph Agent
                          |
                          v
                   LLM (Groq API)
                          |
                   Tool Selection
                          |
              +-----------+-----------+
              |                       |
         Tool Required          No Tool Required
              |                       |
              v                       v
       Conditional Router       Final Response
              |
      +-------+--------+
      |                |
  Local Tools      External Tools
      |                |
      |         Human-in-the-Loop
      |                |
      |         +------+------+
      |         |             |
      |      Approved      Rejected
      |         |             |
      v         v             |
        ToolNode              |
            |                 |
            v                 v
          Tool Results / Rejection
                    |
                    v
              LangGraph Agent
                    |
                    v
               Final Response

    -----------------------------------------
          SQLite Persistence Layer
    -----------------------------------------
    Conversation History | Tool Results
    Metadata | Checkpoints | Approval State
    -----------------------------------------
```

## Available Tools

| Tool | Description | Approval Required |
|------|-------------|-------------------|
| Calculator | Performs arithmetic operations | No |
| Web Search | Retrieves external web information | Yes |
| Date and Time | Returns current server date and time | No |
| Unit Converter | Converts supported measurement units | No |

If a tool-call batch contains a web search, the entire
batch requires human approval.

## Project Structure

```text
NexusAI/
├── chatbot.py
├── langgraph_chatbot.py
├── tools.py
├── database.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── LICENSE
```

### File Responsibilities

| File | Responsibility |
|------|----------------|
| chatbot.py | Basic LangChain chatbot implementation |
| langgraph_chatbot.py | Agentic workflows, memory and tool orchestration |
| tools.py | Custom tools and web search integration |
| database.py | SQLite conversation metadata and CRUD operations |
| app.py | Streamlit frontend and human approval interface |
| requirements.txt | Project dependencies |
| .env.example | Environment variable configuration template |
| .gitignore | Excludes sensitive and generated files |
| LICENSE | MIT License |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gourab30/NexusAI.git
cd NexusAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Obtain a Groq API key from:

https://console.groq.com/keys

Choose a Groq model that supports tool calling.

Never commit your actual `.env` file or API keys.

### 6. Run the application

```bash
streamlit run app.py
```

The application will be available at:

http://localhost:8501

## Example Queries

### General Conversation

- Explain inheritance and polymorphism in Java.
- What is the difference between CNN and RNN?
- Explain the architecture of LangGraph.

### Calculator

- Calculate 785 multiplied by 349.
- Calculate 25 raised to the power of 4.
- Divide 1500 by 25.

### Web Search

- Search for the latest developments in Generative AI.
- Find the current temperature in Kolkata.
- Search for recent LangGraph updates.

### Custom Tools

- What is today's date and time?
- Convert 100 miles into kilometres.
- Convert 37 degrees Celsius into Fahrenheit.

### Multi-Step Agentic Workflow

- Convert 15 miles into kilometres and multiply
  the result by 20.
- Find today's date and calculate 125 multiplied by 48.

## Development Roadmap

### Phase 1 — Conversational AI

- [x] Basic LangChain chatbot
- [x] LangGraph integration
- [x] Conversational memory
- [x] Checkpoint-based persistence
- [x] Streamlit frontend
- [x] Real-time streaming
- [x] Multiple conversation threads
- [x] Chat history and resume chat

### Phase 2 — Advanced Conversation Management

- [x] SQLite database persistence
- [x] Conversation metadata management
- [x] CRUD operations
- [x] Rename conversations
- [x] Delete conversations
- [x] AI-generated chat titles
- [x] Search chat history
- [x] Recent conversation ordering

### Phase 3 — Tool Calling and Agentic AI

- [x] Calculator tool
- [x] Web search integration
- [x] Custom tools
- [x] Date and time tool
- [x] Unit conversion tool
- [x] LLM tool binding
- [x] ToolNode integration
- [x] tools_condition integration
- [x] Conditional edges
- [x] Multi-step agentic workflows
- [x] Human-in-the-loop
- [x] Approve and reject tool execution
- [x] Persistent interrupted workflows
- [x] Clean conversational interface

### Phase 4 — RAG and Agentic RAG

- [ ] PDF document upload
- [ ] Multiple document support
- [ ] Document loading and processing
- [ ] Text splitting and chunking
- [ ] Embedding models
- [ ] FAISS vector database
- [ ] Semantic similarity search
- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Document source citations
- [ ] Agentic RAG
- [ ] Automatic retrieval decisions
- [ ] Retrieval quality evaluation

### Phase 5 — Production Engineering

- [ ] FastAPI backend
- [ ] REST API development
- [ ] User authentication and authorization
- [ ] PostgreSQL integration
- [ ] Multi-user conversation isolation
- [ ] Logging and monitoring
- [ ] Automated unit testing
- [ ] Integration testing
- [ ] Docker containerization
- [ ] CI/CD pipeline
- [ ] Cloud deployment

## Engineering Concepts

NexusAI demonstrates the practical implementation of:

- Generative AI
- Large Language Model integration
- Agentic AI
- Stateful graph-based workflows
- Function calling and tool orchestration
- Conditional routing
- Human-in-the-loop systems
- Persistent conversational memory
- Database management
- Modular software architecture
- Separation of concerns
- Error handling and graceful degradation
- Real-time response streaming
- Secure environment variable management

## Current Limitations

- Designed for local single-user usage.
- Conversation search uses linear scanning.
- AI title generation requires an additional LLM call.
- SQLite is used for local persistent storage.
- Conversation deletion is not yet atomic across
  metadata and checkpoint operations.
- Web search depends on external search availability
  and returns search summaries rather than full webpages.
- Tool selection depends on LLM capabilities.
- Human approval currently applies to an entire
  tool-call batch containing a web search.
- Prompt injection mitigation is currently prompt-based.
- Automated testing and production deployment
  are not yet implemented.
- RAG and document-based question answering
  are planned for future development.

## Learning Resources

- LangChain: https://docs.langchain.com/
- LangGraph: https://docs.langchain.com/
- Groq: https://console.groq.com/docs/
- Streamlit: https://docs.streamlit.io/
- SQLite: https://www.sqlite.org/docs.html
- CampusX Generative AI and LangGraph tutorials


