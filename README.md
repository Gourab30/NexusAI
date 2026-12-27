
# NexusAI

NexusAI is a modular, local-first conversational AI
assistant built with Python, LangChain, LangGraph,
Groq, Streamlit and SQLite.

It combines persistent conversational memory,
Generative AI, Agentic AI, autonomous tool execution,
human-in-the-loop workflows and Retrieval-Augmented
Generation (RAG) for uploaded PDF documents.

The project is developed incrementally to demonstrate
practical AI engineering and software development concepts.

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
- Custom tools using the LangChain @tool decorator
- Calculator for mathematical operations
- Web search integration using DDGS
- Real-time date and time retrieval
- Unit conversion for length, mass and temperature
- LangGraph ToolNode integration
- Conditional routing using tools_condition
- Multi-step agentic workflows
- Iterative tool execution and result evaluation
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

### Retrieval-Augmented Generation (RAG)

- PDF document upload using Streamlit
- PDF text extraction using pypdf
- Page-wise document loading
- Recursive text splitting and overlapping chunks
- Source and page metadata preservation
- Local Hugging Face embedding generation
- SentenceTransformer integration
- 384-dimensional MiniLM embeddings
- FAISS-based vector indexing
- Cosine similarity search using normalized vectors
- Top-K relevant document retrieval
- LangGraph document context integration
- Document-grounded question answering
- Prompt-based filename and page number citations
- Document preview and removal
- Temporary document isolation between conversations

### User Interface

- Interactive Streamlit frontend
- ChatGPT-inspired conversation interface
- Conversation action menus
- Rename and delete dialogs
- Clean conversational interface
- Hidden internal tool requests and results
- Real-time processing indicators
- Human approval interface
- PDF upload and processing interface
- Document chunk preview
- Expandable error details for debugging

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| LangChain | LLM integration and custom tools |
| LangGraph | Stateful agentic workflow orchestration |
| Groq | LLM inference and response generation |
| Streamlit | Interactive frontend |
| SQLite | Persistent memory and conversation metadata |
| DDGS | Web search integration |
| pypdf | PDF document loading and text extraction |
| LangChain Text Splitters | Recursive document chunking |
| Sentence Transformers | Local embedding generation |
| Hugging Face MiniLM | Pretrained embedding model |
| FAISS | Vector indexing and similarity search |
| NumPy | Numerical vector processing |
| Python-dotenv | Environment variable management |
| Git and GitHub | Version control |

## System Architecture

### Overall Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Interface]

    UI --> R{Document Available?}

    R -->|Yes| RET[Retrieve Relevant Chunks]
    R -->|No| STATE[LangGraph State]

    RET --> STATE

    STATE --> LLM[Groq LLM]
    LLM --> ROUTER{Tool Required?}

    ROUTER -->|No| RESPONSE[Final Response]
    ROUTER -->|Yes| CHECK{Web Search?}

    CHECK -->|No| TOOL[ToolNode]
    CHECK -->|Yes| HITL[Human Approval]

    HITL -->|Allow| TOOL
    HITL -->|Deny| REJECT[Tool Rejection]

    TOOL --> LLM
    REJECT --> LLM

    RESPONSE --> UI

    STATE -.-> DB[(SQLite Checkpoints)]
    HITL -.-> DB
```

### Document Ingestion Pipeline

```mermaid
flowchart TD
    PDF[PDF Upload]
    PDF --> LOAD[PDF Text Extraction]
    LOAD --> CHUNK[Recursive Text Splitting]
    CHUNK --> META[Preserve Source Metadata]
    META --> EMB[Hugging Face Embeddings]
    EMB --> FAISS[FAISS Vector Index]
    FAISS --> SESSION[Per-Chat Document Storage]
    META --> SESSION
```

### RAG Question Answering Pipeline

```mermaid
flowchart TD
    QUERY[User Question]
    QUERY --> EMB[Query Embedding]
    EMB --> SEARCH[FAISS Similarity Search]
    SEARCH --> TOPK[Top 4 Relevant Chunks]
    TOPK --> CONTEXT[Retrieved Document Context]
    CONTEXT --> STATE[LangGraph ChatState]
    STATE --> LLM[Groq LLM]
    LLM --> ANSWER[Document-Grounded Answer]
    ANSWER --> SOURCE[Source and Page Citations]
```

Document retrieval is currently triggered automatically
when an indexed PDF is available in the active chat.
Autonomous retrieval decisions through Agentic RAG
are planned for future development.

## Embedding Model

NexusAI uses the following pretrained embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

| Property | Configuration |
|----------|---------------|
| Model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Execution | Local CPU |
| Normalization | L2 normalization |
| Vector index | FAISS IndexFlatIP |
| Similarity metric | Cosine similarity |
| Default retrieval count | Top 4 chunks |
| Separate embedding API key | Not required |

The model was selected for its lightweight architecture
and suitability for local semantic retrieval.

The embedding model is downloaded on first use and
reused through model caching.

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
├── document_processor.py
├── vector_store.py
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
| chatbot.py | Basic LangChain chatbot |
| langgraph_chatbot.py | Agentic workflows, RAG context, memory and persistence |
| tools.py | Custom tool implementation |
| database.py | Conversation metadata and CRUD operations |
| document_processor.py | PDF loading, text extraction and recursive chunking |
| vector_store.py | Embedding generation, FAISS indexing and semantic retrieval |
| app.py | Streamlit frontend and chatbot orchestration |
| requirements.txt | Project dependencies |
| .env.example | Environment variable configuration template |
| .gitignore | Excludes sensitive and generated files |
| LICENSE | MIT License |

The SQLite database, API credentials, virtual
environment and private documents are local runtime
data and should not be committed to GitHub.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gourab30/NexusAI.git
cd NexusAI
```

### 2. Create a virtual environment

Python 3.11 or Python 3.12 is recommended.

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

Check dependency compatibility:

```bash
pip check
```

### 5. Configure environment variables

Create a `.env` file in the project root using
`.env.example`.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Obtain a Groq API key from:

https://console.groq.com/keys

Choose a Groq model that supports tool calling.

The embedding model runs locally and does not require
an additional API key.

Never upload your actual `.env` file or API keys.

### 6. Run the application

```bash
streamlit run app.py
```

The application will be available at:

http://localhost:8501

## Requirements

The project uses the following Python packages:

```txt
langchain
langchain-groq
python-dotenv
langgraph
streamlit
langgraph-checkpoint-sqlite
ddgs
pypdf
langchain-text-splitters
sentence-transformers
faiss-cpu
numpy
```

## How to Use NexusAI

### General Conversation

1. Launch the Streamlit application.
2. Create a new conversation.
3. Ask any question.
4. Resume previous conversations from the sidebar.

### Document Question Answering

1. Create or open a conversation.
2. Upload a text-based PDF in the Documents section.
3. Click Process Document.
4. Wait for text extraction, chunking and indexing.
5. Ask a question related to the uploaded document.
6. Review the generated answer and source citations.

### Agentic Tool Execution

1. Submit a query requiring an external tool.
2. The LLM determines whether tool execution is needed.
3. LangGraph routes execution to the appropriate tool.
4. External web searches request human approval.
5. The workflow resumes after approval or rejection.
6. The LLM generates the final response.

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

- Search for recent developments in Generative AI.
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

### PDF Question Answering

- Explain e-commerce according to my uploaded PDF.
- What are the advantages of e-commerce mentioned
  in the document?
- Summarize the key points about electronic transactions.

## Current Storage Architecture

| Data | Storage | Permanent |
|------|---------|-----------|
| Conversation messages | SQLite checkpoints | Yes |
| Conversation metadata | SQLite | Yes |
| Tool execution history | SQLite checkpoints | Yes |
| Human approval state | SQLite checkpoints | Yes |
| PDF document chunks | Streamlit Session State | No |
| FAISS vector index | Streamlit Session State | No |

Conversation history survives application restarts.

However, the current PDF chunks and FAISS indexes
are stored temporarily in Streamlit Session State.

Users must re-upload and process their documents
after the browser session is lost or the application
restarts.

The current implementation supports one processed PDF
per conversation. Processing another PDF replaces
the active document index for that conversation.

PDF extraction, embeddings and similarity searching
run locally. Retrieved document excerpts are sent
to Groq for answer generation and may be retained
in LangGraph checkpoints.

Removing an active PDF index does not erase previously
saved conversation excerpts or generated answers.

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

- [x] PDF document upload
- [x] PDF loading and text extraction
- [x] Recursive document chunking
- [x] Chunk metadata preservation
- [x] Hugging Face embedding model
- [x] Local SentenceTransformer integration
- [x] FAISS vector index
- [x] Cosine similarity search
- [x] Top-K document retrieval
- [x] Retrieval-Augmented Generation (RAG)
- [x] LangGraph document context integration
- [x] Prompt-based document source citations
- [x] Temporary document isolation between chats
- [x] Document preview and removal
- [ ] Persistent FAISS vector storage
- [ ] Document restoration after application restart
- [ ] Multiple PDF support
- [ ] Agentic RAG
- [ ] Automatic retrieval decisions
- [ ] Hybrid search
- [ ] Document reranking
- [ ] Retrieval quality evaluation
- [ ] OCR support for scanned PDFs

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

NexusAI demonstrates practical implementation of:

- Generative AI
- Large Language Model integration
- Agentic AI
- Retrieval-Augmented Generation
- Semantic search
- Vector embeddings
- Vector indexing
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
- FAISS indexes are not permanently stored.
- Documents must be processed again after session loss
  or application restart.
- Only one active processed PDF per conversation.
- Scanned PDFs require OCR.
- Encrypted PDFs are not supported.
- Long text chunks may exceed the embedding model's
  supported input length.
- Retrieval quality depends on embedding and chunking
  configurations.
- Document citations are prompted but not independently
  validated.
- Conversation deletion is not yet atomic across
  metadata and checkpoint operations.
- Web search returns search summaries rather than
  complete webpages.
- Tool selection depends on LLM capabilities.
- Human approval applies to an entire tool-call batch
  containing a web search.
- Prompt-based injection defenses are not complete
  security guarantees.
- Agentic RAG is planned for future development.
- Formal retrieval benchmarks, automated end-to-end
  testing and production deployment are pending.


## Learning Resources

- LangChain: https://docs.langchain.com/
- LangGraph: https://docs.langchain.com/
- Groq: https://console.groq.com/docs/
- Streamlit: https://docs.streamlit.io/
- SQLite: https://www.sqlite.org/docs.html
- FAISS: https://github.com/facebookresearch/faiss
- Sentence Transformers:
  https://www.sbert.net/
- Hugging Face MiniLM:
  https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- CampusX Generative AI and LangGraph tutorials:
  https://www.youtube.com/playlist?list=PLKnIA16_RmvaTbihpo4MtzVm4XOQa0ER0


