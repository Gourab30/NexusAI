# NexusAI

NexusAI is a Streamlit assistant for chatting with multiple PDFs, comparing sources and using tools such as a calculator or web search. It uses LangGraph to manage conversations, Groq to generate answers and **hybrid search (BM25 + FAISS)** to find relevant passages. Each PDF citation is checked against the filename and page of the passages retrieved for that reply.

**Upload your notes once, then return to the same chat after a restart.** Each conversation has its own saved documents. You can add a PDF later without rebuilding embeddings for the others.

## Agentic RAG

In **Auto** mode the agent decides whether to look something up. With a PDF open, try “Hi”, “Calculate 12 × 5” and “According to my notes, what is B2B?” The caption under each new reply shows what ran, such as **Direct reply**, **Calculator** or **PDF search**. A second PDF search means the agent tried different wording.

Open **Documents** in the sidebar after processing a PDF to choose a mode.

| PDF search | Behaviour |
| --- | --- |
| **Auto** (default) | The model can call `search_pdfs` when it needs information from your files. It can turn a follow-up into a standalone query. |
| **Always** | LangGraph searches first with your exact question. Try this if Auto skipped your notes. |
| **Off** | Disables new PDF searches. Earlier questions and answers remain part of the chat. |

When you select documents, the model can propose a query but cannot choose a different chat or expand the set of files. The agent is asked to judge whether the passages support the answer and may try one different query. Each question allows at most two PDF searches. If the passages are insufficient, the agent should explain the gap. Web search still waits for approval.

A direct answer normally takes one Groq call. An Auto answer with one PDF search typically takes two calls, one to choose the tool and one to answer. Always skips that first decision. A retry, other tools and optional title generation can add calls. Embeddings run locally.

## Compare two PDFs

1. Click **New chat**. Open **Documents** in the sidebar and upload two or more PDFs with selectable text.
2. Click **Process documents**. Look for **PDF search ready** above the chat. To check the text before asking a question, select **Preview a PDF** and click **Preview**.
3. Under **Search or compare**, choose the files to include.
4. Ask a question about something both files cover. For example, try this with operating systems and database notes.

> Compare how OS.pdf and DBMS.pdf explain deadlock. Give one example from each PDF, cite the filename and page, and say if either document lacks an example.

| Document selection | Passages per PDF search |
| --- | --- |
| Leave it empty | Up to four passages across all saved PDFs in this chat |
| Select one PDF | Up to two passages from that PDF |
| Select several PDFs | Up to two passages from each selected PDF |

**Select both files explicitly when comparing them.** With an empty selection, all four matches could come from one PDF. Selection limits the new passages retrieved for the question. The model can still see earlier chat messages.

## Check an answer against the PDF

For example, if the answer cites `[OS.pdf, Page 5]`, expand **PDF sources** below the reply. Page 5 must have been retrieved from OS.pdf for that question. A match on page 5 of a different file, or a match from an earlier turn, does not count.

| What you see | What it means |
| --- | --- |
| **PDF sources** | A citation matched a retrieved filename and page. Open it to read the passages and check the claim. |
| **Unmatched reference warning** | A reference could not be matched. Check the filename, page and citation format before relying on it. |
| **Pages searched** | The model received excerpts but the reply had no matching citation. This can happen when the excerpts do not answer the question. |
| **Original passage unavailable** | The saved text was removed or changed. The old reply keeps its reference, but the app cannot show the original passage. |

A page match confirms retrieval. It does not establish that each statement is true. Page numbers start at the first page of the PDF, which may differ from printed numbering. When there is no answer in the excerpts, other parts of the PDF may still contain the information.

Citation checks run locally without another model call. Repeated references to the same page share a single preview. Overlapping passages are joined only when the page positions and text agree.

## Quick start

You need Python 3.11 or newer, Git and a Groq API key. These commands use PowerShell in VS Code.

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
| **Process documents** | Adds new PDFs to the current conversation. Existing documents remain available. |
| **Remove PDF** | Removes that file’s chunks and vectors. The other PDFs stay available. |
| **Remove all documents** → **Confirm removal** | Deletes the current chat’s document archive and keeps its messages. |
| **Delete** in the chat menu | Removes the archive, LangGraph checkpoints and conversation metadata. |

Duplicate detection compares filenames without matching capitalization. A newer file with the same name is skipped. Remove the previous version before processing its replacement. Identical content under a different filename can be added twice.

## How hybrid search works

NexusAI searches the saved PDF text in two ways. BM25 finds terms such as a course code, while FAISS can find passages that express a related idea in different words. The app combines both rankings before sending excerpts to Groq.

For example, ask *“What does PCCAIML602 cover about learning from errors?”* BM25 can find the exact course code. FAISS can bring in a passage about backpropagation even if it uses different wording.

```mermaid
flowchart TD
    A["Question"] --> B{"PDF mode"}
    B -->|"Always"| C["Search saved PDFs"]
    B -->|"Auto or Off"| D{"Agent decides"}
    D -->|"PDF tool available"| C
    C --> E["Combine BM25 and FAISS results"]
    E --> F{"Do the passages help?"}
    F -->|"Try different words once"| C
    F -->|"Yes or no retries left"| G["Answer or explain missing evidence"]
    D -->|"Direct reply"| G
    D -->|"Other local tool"| H["Run tool"]
    D -->|"Web search"| I{"User approves?"}
    I -->|"Yes"| H
    I -->|"No"| G
    H --> D
    G --> J["Check citations and show sources"]
```

### From upload to answer

1. **Process the PDFs.** pypdf extracts text by page. LangChain creates chunks of up to 1,000 characters with a target overlap of 150 characters. Each chunk keeps its filename and page number.
2. **Save and reuse embeddings.** `sentence-transformers/all-MiniLM-L6-v2` produces normalized 384-dimensional vectors. The app restores the FAISS index from the chat’s saved archive. Existing PDFs need no re-upload for hybrid search.
3. **Rank passages.** Each PDF search embeds its query once. FAISS uses inner product on normalized vectors for semantic similarity. BM25 scores matching terms in the saved text. Each search contributes up to 20 candidates per ranking.
4. **Combine rankings.** Reciprocal Rank Fusion (RRF) adds `1 / (60 + rank)` for each list where a passage appears. Ranks start at 1. A passage that ranks well in both lists can move ahead of a semantic match alone. If no keywords match, the FAISS order is preserved.
5. **Send the context.** With no selection, the app sends up to four passages overall. When you select PDFs, it sends up to two per selected file. The search result includes the text, filename, page, chunk ID and `rrf_score`. The chat model receives the passage, source, page and citation label. The score is used for ranking.
6. **Check the references.** Match each bracketed PDF reference to the retrieved file and page. Save the result and text fingerprints with the answer in the SQLite checkpoint. When reopening a chat, show a preview only if the saved text still matches.

## Storage and privacy

| Location | Contents |
| --- | --- |
| `nexusai.db` | SQLite conversation metadata and LangGraph checkpoints |
| `vector_db/*.npz` | One archive per chat containing text, metadata and vectors for its saved PDFs |
| `.env` | Local Groq configuration |

Keep your original PDFs. NexusAI processes temporary copies and stores extracted text and embeddings locally in unencrypted archives. Removing a PDF can leave excerpts in earlier messages and checkpoints. Conversation deletion uses separate file and database operations, so a failure can leave some data behind.

Groq receives prompts, chat history, available filenames when PDF search is enabled and retrieved excerpts when a search runs. Approved web searches send the displayed query to an external search service. Review the query for private information before allowing a search.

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
├── agentic_rag.py         # PDF tool, file selection, retry limits and activity labels
├── langgraph_chatbot.py   # Agent workflow, tools and approval handling
├── chatbot.py             # Basic chatbot
├── database.py            # Conversation metadata and SQLite operations
├── tools.py               # Calculator, web search, time and conversion tools
├── document_processor.py  # PDF extraction and text splitting
├── vector_store.py        # Multi-PDF indexing, selection and retrieval
├── hybrid_search.py       # BM25, FAISS and Reciprocal Rank Fusion
├── citation_checker.py    # Check PDF citations and rebuild matching previews
├── test_agentic_rag.py    # Offline graph and tool tests
├── test_citation_checker.py  # Offline citation and preview tests
├── requirements.txt       # Python dependencies
├── .env.example           # Configuration template
├── .gitignore
├── README.md
└── LICENSE
```

The app creates `vector_db/` automatically when you save your first PDF.

## Test the agent and citations

With the project dependencies installed, run both suites from the project folder. The graph tests use an in-memory SQLite database, temporary FAISS archives, fixed vectors and scripted model replies. They need no Groq key, model download or upload. They check the graph and retrieval code. Try real questions separately to evaluate your chosen Groq model.

```powershell
python -m unittest -v test_citation_checker test_agentic_rag
```

The tests cover tool routing, file selection, approval, retries, mismatched filenames and pages, repeated references, missing evidence, changed documents, malformed citations and overlapping chunks.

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

1. Process both PDFs in one chat. Check that **Search or compare** lists both filenames.
2. Select one PDF and ask about a fact it contains. Then select both and ask for a comparison with page references.
3. Add a third PDF. Confirm the first two remain available. Upload the third filename again and check that NexusAI skips it.
4. Stop Streamlit with **Ctrl+C**, restart it and reopen the same chat from **Chat history**. Ask about a different section without uploading again.
5. Remove one PDF. Confirm the other files remain available. Open **New chat** and check that it starts with no documents.
6. Reopen an answer with a PDF citation. Expand **PDF sources** and check that it shows the passage from the expected file. After removing that file, verify that the old preview becomes unavailable.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Auto answered without checking my PDF | Choose **Always** in **Documents** and ask again. Check the caption and open the source preview. |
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
- [x] Per-answer PDF citation checks, source previews and unmatched reference warnings
- [x] Agentic PDF search with Auto, Always and Off modes and one optional retry
- [x] Offline tests for routing, approval, document isolation, citations and previews

### Planned

- [ ] Cross-encoder reranking and retrieval evaluation
- [ ] Independent evidence grading and corrective RAG
- [ ] End-to-end retrieval benchmarks and restart tests
- [ ] FastAPI backend and user authentication
- [ ] Docker packaging and deployment
