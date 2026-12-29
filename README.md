# NexusAI

NexusAI is a Streamlit assistant for chatting with multiple PDFs, comparing sources and using tools such as a calculator or web search. It uses LangGraph to manage conversations, Groq to generate answers and FAISS to find relevant passages.

**Upload your notes once, then return to the same chat after a restart.** Each conversation has its own saved documents. You can add a PDF later without rebuilding embeddings for the others.

## Compare two PDFs

1. Start a **New Chat**. Under **Upload PDFs**, choose two or more PDFs with selectable text.
2. Click **Process Documents**. Expand each filename under **Saved Documents** to preview the extracted text and check the page number.
3. Under **Document Selection**, choose the files you want to compare.
4. Ask a question about something both files cover. For example, try this with operating systems and database notes.

> Compare how OS.pdf and DBMS.pdf explain deadlock. Give one example from each PDF, cite the filename and page, and say if either document lacks an example.

| Document selection | Passages retrieved for each question |
| --- | --- |
| Leave it empty | Up to four passages across all saved PDFs in this chat |
| Select one PDF | Up to two passages from that PDF |
| Select several PDFs | Up to two passages from each selected PDF |

**Select both files explicitly when comparing them.** With an empty selection, all four matches could come from one PDF. Selection limits the new passages retrieved for the question. The model can still see earlier chat messages.

NexusAI asks the model to cite filenames and PDF page numbers. Check important claims against the original documents. Page numbers count from the first page of the PDF, which may differ from the printed numbering.

## Quick start

You need Python, Git and a Groq API key. These commands use PowerShell in VS Code.

### 1. Set up the project

If you already have the repository open, skip the first two commands. Reuse your existing virtual environment if you have one.

```powershell
git clone https://github.com/Gourab30/NexusAI.git
cd NexusAI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure Groq

Create a local configuration file if one does not already exist.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env` in VS Code. Replace both placeholders with your API key and the ID of a tool-calling model available in your [Groq console](https://console.groq.com/).

```dotenv
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=your_model_id_here
```

Keep your real API key out of Git. Leave only example values in `.env.example`.

### 3. Start the app

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually [localhost:8501](http://localhost:8501). The first PDF may take longer to process while the embedding model downloads.

## More features

- **Conversation history** — Resume, rename or delete chats. Search titles and message text without matching capitalization. Recently updated chats appear first.
- **Streaming** — Read responses as they arrive. The first question can generate a conversation title automatically.
- **Tools** — Calculate expressions, convert units and check the date and time. Review a proposed DDGS web search and choose **Allow** or **Deny** before it runs.

## Manage saved PDFs

| Action | Effect |
| --- | --- |
| **Process Documents** | Adds new PDFs to the current conversation. Existing documents remain available. |
| **Remove PDF** | Removes that file’s chunks and vectors. The other PDFs stay available. |
| **Remove All Documents** → **Confirm Removal** | Deletes the current chat’s document archive and keeps its messages. |
| **Delete Conversation** | Removes the archive, LangGraph checkpoints and conversation metadata. |

Duplicate detection compares filenames without matching capitalization. A newer file with the same name is skipped. Remove the previous version before processing its replacement. Identical content under a different filename can be added twice.

## How retrieval works

NexusAI uses retrieval-augmented generation (RAG). It searches the current chat’s documents and sends the retrieved passages to the language model with the question.

```mermaid
flowchart TD
    A[New PDFs] --> B[Extract text and split by page]
    B --> C[Embed new chunks with MiniLM]
    C --> D[Combine with saved vectors for this chat]
    D --> E[Save text, metadata and vectors locally]
    E --> F[Restore FAISS index]
    G[User question] --> H[Embed question once]
    H --> I{PDFs selected?}
    F --> I
    I -->|No| J[Top four chunks across the chat]
    I -->|Yes| K[Top two chunks per selected PDF]
    J --> L[LangGraph and Groq]
    K --> L
    L --> M[Stream answer in Streamlit]
```

- **Extraction** uses pypdf and preserves the original filename and page number. LangChain splits text into chunks of up to 1,000 characters with a target overlap of 150 characters.
- **Embeddings** come from `sentence-transformers/all-MiniLM-L6-v2`. Each chunk becomes a normalized 384-dimensional vector.
- **Search** uses FAISS `IndexFlatIP`. With normalized vectors, the inner product gives cosine similarity. Each chunk keeps its source filename and page number.
- **Persistence** uses the conversation ID to locate a compressed NumPy archive. Reopening the chat restores its FAISS index from saved vectors. Adding or removing a file reuses embeddings for the remaining PDFs.

## Storage and privacy

| Location | Contents |
| --- | --- |
| `nexusai.db` | SQLite conversation metadata and LangGraph checkpoints |
| `vector_db/*.npz` | One archive per chat containing text, metadata and vectors for its saved PDFs |
| `.env` | Local Groq configuration |

Keep your original PDFs. NexusAI processes temporary copies and stores extracted text and embeddings locally in unencrypted archives. Removing a PDF can leave excerpts in earlier messages and checkpoints. Conversation deletion uses separate file and database operations, so a failure can leave some data behind.

Groq receives prompts and retrieved excerpts for answer generation. Approved web searches send the displayed query to an external search service. Review the query for private information before allowing a search.

Keep the following entries in `.gitignore` so local secrets, conversations and document data stay out of new commits.

```gitignore
.env
venv/
__pycache__/
*.pyc
*.db
*.db-shm
*.db-wal
vector_db/
```

## Project structure

```text
NexusAI/
├── app.py                 # Streamlit UI, chat history and PDF controls
├── langgraph_chatbot.py   # Agent workflow, tools and approval handling
├── chatbot.py             # Basic chatbot
├── database.py            # Conversation metadata and SQLite operations
├── tools.py               # Calculator, web search, time and conversion tools
├── document_processor.py  # PDF extraction and text splitting
├── vector_store.py        # Multi-PDF indexing, selection and retrieval
├── requirements.txt       # Python dependencies
├── .env.example           # Configuration template
├── .gitignore
├── README.md
└── LICENSE
```

The app creates `vector_db/` automatically when you save your first PDF.

## Test persistence and document selection

Use two sample PDFs with distinct facts that you can verify.

1. Process both PDFs in one chat. Check that **Saved Documents** lists both filenames.
2. Select one PDF and ask about a fact it contains. Then select both and ask for a comparison with page references.
3. Add a third PDF. Confirm the first two remain available. Upload the third filename again and check that NexusAI skips it.
4. Stop Streamlit with **Ctrl+C**, restart it and reopen the same chat from **Chat History**. Ask about a different section without uploading again.
5. Remove one PDF. Confirm the other files remain available. Open **New Chat** and check that it starts with no documents.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| A PDF has no readable text | Try selecting text in the PDF. Image-only scans need OCR first. Encrypted PDFs are unsupported. |
| A comparison mentions only one source | Select both filenames explicitly. Check that both previews contain readable text and that the PDFs discuss the question. |
| PDFs are missing after restart | Reopen the original conversation and check that its archive still exists in `vector_db/`. |
| A saved archive cannot load | Back it up before removing it. Reprocess the original PDFs if the archive is damaged or the embedding model has changed. |
| A Groq request fails | Check the API key, model ID and account limits. Try selecting fewer PDFs to reduce the amount of context. |

## Limitations and roadmap

NexusAI is designed for local, single-user use. Chat search scans stored messages. Larger document collections take longer to restore, and selecting more files increases the amount of text sent to Groq. AI-generated titles require an extra model call.

### Implemented

- [x] Streaming chat, SQLite persistence and searchable conversations
- [x] Tool calling with approval for web searches
- [x] Multiple PDFs per conversation with persistent FAISS retrieval
- [x] Filename duplicate checks and individual document removal
- [x] Selected-document comparisons with model-generated filename and page references

### Planned

- [ ] Hybrid search with BM25 and FAISS
- [ ] Reranking and retrieval evaluation
- [ ] Automated citation checks against retrieved passages
- [ ] Agentic retrieval and corrective RAG
- [ ] Automated retrieval and persistence tests
- [ ] FastAPI backend and user authentication
- [ ] Docker packaging and deployment

## License

Released under the [MIT License](LICENSE).
