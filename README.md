# NexusAI

NexusAI is a Streamlit assistant for chatting with multiple PDFs, comparing sources and using tools such as a calculator or web search. It uses LangGraph to manage conversations, Groq to generate answers and **hybrid search (BM25 + FAISS)** to find relevant passages.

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

You need Python 3.10 or newer, Git and a Groq API key. These commands use PowerShell in VS Code.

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

## How hybrid search works

NexusAI searches the saved PDF text in two ways. BM25 finds terms such as a course code, while FAISS can find passages that express a related idea in different words. The app combines both rankings before sending excerpts to Groq.

For example, ask *“What does PCCAIML602 cover about learning from errors?”* BM25 can find the exact course code. FAISS can bring in a passage about backpropagation even if it uses different wording.

```mermaid
flowchart TD
    A[Question and current chat] --> B{PDFs available?}
    B -->|No| C[LangGraph and Groq]
    B -->|Yes| D[Search all PDFs together or each selected PDF separately]
    D --> E[BM25 keyword ranking]
    D --> F[FAISS semantic ranking]
    E --> G[Reciprocal Rank Fusion]
    F --> G
    G --> H[Passages with filename and page]
    H --> C
    C --> I[Stream answer in Streamlit]
```

### From upload to answer

1. **Process the PDFs.** pypdf extracts text by page. LangChain creates chunks of up to 1,000 characters with a target overlap of 150 characters. Each chunk keeps its filename and page number.
2. **Save and reuse embeddings.** `sentence-transformers/all-MiniLM-L6-v2` produces normalized 384-dimensional vectors. The app restores the FAISS index from the chat’s saved archive. Existing PDFs need no re-upload for hybrid search.
3. **Rank passages.** The app embeds each question once. FAISS uses inner product on normalized vectors for semantic similarity. BM25 scores matching terms in the saved text. Each search contributes up to 20 candidates per ranking.
4. **Combine rankings.** Reciprocal Rank Fusion (RRF) adds `1 / (60 + rank)` for each list where a passage appears. Ranks start at 1. A passage that ranks well in both lists can move ahead of a semantic match alone. If no keywords match, the FAISS order is preserved.
5. **Send the context.** With no selection, the app sends up to four passages overall. When you select PDFs, it sends up to two per selected file. Each result includes the text, filename, page, chunk ID and `rrf_score`. The score is for ordering passages. It does not measure answer accuracy.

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
├── hybrid_search.py       # BM25, FAISS and Reciprocal Rank Fusion
├── requirements.txt       # Python dependencies
├── .env.example           # Configuration template
├── .gitignore
├── README.md
└── LICENSE
```

The app creates `vector_db/` automatically when you save your first PDF.

## Test hybrid ranking

Run this block in PowerShell from the project folder with the virtual environment active. It uses two sample passages and a fixed vector, so the semantic ranking stays the same. The first query has no keyword match. The second matches a course code on page 2. This isolates the effect of BM25 and RRF without calling Groq or loading a PDF.

```powershell
@'
from types import SimpleNamespace
import faiss
import numpy as np
from hybrid_search import search_part

texts = ["Introduction to neural networks", "PCCAIML602 covers deep learning"]
chunks = [SimpleNamespace(page_content=t, metadata={"page": i})
          for i, t in enumerate(texts, 1)]
index = faiss.IndexFlatIP(2)
index.add(np.array([[1, 0], [0, 1]], dtype="float32"))
doc = {"filename": "notes.pdf", "index": index, "chunks": chunks}
vector = np.array([[1, 0]], dtype="float32")

def top_page(query):
    return search_part(query, vector, doc, 1)[0]["page"]

assert top_page("unmatched") == 1
assert top_page("PCCAIML602") == 2
print("PASS - keyword match moved page 2 to first place")
'@ | python -
```

Expected output is `PASS - keyword match moved page 2 to first place`. This checks ranking on a controlled example. To check the app itself, run the PDF tests below.

## Test persistence and document selection

Use two sample PDFs with distinct facts you can verify. Try one question about an exact identifier and another that paraphrases the source. Check the cited pages for both.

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

NexusAI is designed for local, single-user use. Chat search scans stored messages. BM25 recalculates word counts for each query, which can slow searches over large collections. Larger document collections take longer to restore, and selecting more files increases the amount of text sent to Groq. AI-generated titles require an extra model call.

### Implemented

- [x] Streaming chat, SQLite persistence and searchable conversations
- [x] Tool calling with approval for web searches
- [x] Multiple PDFs per conversation with persistent FAISS retrieval
- [x] Filename duplicate checks and individual document removal
- [x] Selected-document comparisons with model-generated filename and page references
- [x] Hybrid search with BM25, FAISS and Reciprocal Rank Fusion

### Planned

- [ ] Cross-encoder reranking and retrieval evaluation
- [ ] Automated citation checks against retrieved passages
- [ ] Agentic retrieval and corrective RAG
- [ ] Automated retrieval and persistence tests
- [ ] FastAPI backend and user authentication
- [ ] Docker packaging and deployment

l