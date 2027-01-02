# NexusAI

NexusAI is a Streamlit assistant for comparing PDFs and checking answers against the original passages. Each chat keeps its own documents and history, so you can restart the app and pick up where you left off.

With e-commerce notes open in **Auto** mode, ask **“What is B2B according to my PDF?”** and then **“How is it different from B2C?”** The first question goes straight to document search. For the follow-up, the model can use the conversation to work out what “it” refers to before choosing a search query.

[Quick start](#quick-start) · [Try a PDF](#try-a-pdf) · [How routing works](#how-routing-works) · [Run the tests](#run-the-tests) · [Apply a patch](#apply-a-patch)

## Quick start

Use Python 3.12, Git and a Groq API key. The commands below use PowerShell in VS Code.

### 1. Set up the project

For a fresh checkout, run the following commands. If you already have NexusAI open, start in the folder containing `app.py` and reuse your virtual environment.

```powershell
git clone https://github.com/Gourab30/NexusAI.git
Set-Location NexusAI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure Groq

Create a local configuration file if you do not already have one.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env` and set `GROQ_API_KEY` to your key from the [Groq console](https://console.groq.com/). Set `GROQ_MODEL` to a model ID available to your account that supports tool calling. Keep your real key in `.env` only.

### 3. Start the app

```powershell
python -m streamlit run app.py --server.port 8502
```

Open [localhost:8502](http://localhost:8502). Stop the server with **Ctrl+C**. On the first PDF search or upload, the app may need to download the embedding model.

## Try a PDF

1. Choose **New chat** and open **Documents** in the sidebar.
2. Upload a PDF with selectable text and click **Process documents**. Once the chunk count appears, open **Preview** to check the extracted text.
3. Leave **PDF search** on **Auto**. Ask a question about a specific term in the file, such as “According to my PDF, how does e-commerce differ from e-business?”
4. Expand **PDF sources** below the answer. Compare the claim with the passage on the cited page.
5. Ask a follow-up, then open **Response timing** to see how NexusAI handled it.

To compare two PDFs, upload both in the same conversation and select both names under **Search or compare**. For example, with operating systems and database notes, try the following question.

> Compare how OS.pdf and DBMS.pdf explain deadlock. Cite a page from each file. If either excerpt lacks an example, say so.

| Selection | Passages retrieved per search |
| --- | --- |
| Leave the selection empty | Up to four across all PDFs in the chat, possibly all from one file |
| Select one or more PDFs | Up to two from each selected file |

The selection controls new searches. Earlier conversation messages can still mention other documents.

### What the citations mean

A citation such as `[OS.pdf, Page 5]` passes the local check only if that exact filename and page were retrieved for the current question. Page numbers count from the first page of the PDF and may differ from printed page numbers.

- **PDF sources** shows the retrieved text for matching citations. Read it to check whether it supports the claim.
- **Pages searched** lists pages sent to the model when the answer has no matching citation. Other pages might still contain the answer.
- **Unmatched references** trigger a warning. If a file was removed or replaced, a saved citation can remain visible even when the original passage is unavailable.

## How routing works

NexusAI uses LangGraph for agentic retrieval-augmented generation (RAG). LangChain connects the Groq model to tools for PDF search, arithmetic, unit conversion, date and time, and web search.

The workflow separates two decisions. **Hybrid query routing** decides what to do with a question. **Hybrid search** ranks passages when the chosen action is PDF retrieval.

| PDF mode | Behaviour |
| --- | --- |
| **Auto** | Handle clear requests with Python rules. Let Groq choose tools for other questions. |
| **Always** | Search the available PDFs first, even for greetings or calculations. |
| **Off** | Disable new PDF searches while keeping the conversation history. |

A recognized instruction such as “Explain this without using my PDF” overrides **Always** for that turn. NexusAI withholds the PDF tool and omits earlier answers with PDF citation reports from the model input. The next question uses the sidebar setting again. Choose **Off** when you need to disable retrieval regardless of phrasing.

```mermaid
flowchart TD
    Q["Question and PDF mode"] --> R{"Routing rules"}
    R -->|"Greeting or arithmetic"| L["Local reply"]
    R -->|"Explicit PDF request or Always"| P["Search selected PDFs"]
    R -->|"Follow-up or other request"| M{"Groq chooses next action"}
    R -->|"PDFs excluded"| X["Disable PDF tool for this turn"]
    X --> M
    M -->|"PDF tool available"| P
    P -->|"Ranked passages"| M
    M -->|"Other local tool"| T["Run tool"]
    M -->|"Web search"| A{"User approves?"}
    A -->|"Allow"| T
    A -->|"Deny"| M
    T --> M
    M -->|"Answer ready"| F["Stream answer and check PDF citations"]
```

### Examples in Auto mode

| Prompt | First action | Typical Groq calls for the answer |
| --- | --- | ---: |
| `Hello!` | Reply locally | 0 |
| `Calculate 25 × 12` | Return `300` from the calculator | 0 |
| `What is B2B according to my PDF?` | Search the PDF before asking Groq to answer | 1 |
| `What are its advantages?` | Interpret the follow-up using chat history | 1–2 |
| `Explain this without using my PDF.` | Exclude PDFs for this turn | 1 |

The shortcuts recognize common English phrases and simple two-number arithmetic. A request such as “Explain how to calculate 25 × 12” goes to the model because the user asked for an explanation. Web searches pause for approval. Review the exact query before choosing **Allow** or **Deny**.

### How PDF search works

1. **Extract and index.** pypdf reads text page by page. LangChain splits it into chunks of up to 1,000 characters with a target overlap of 150. Each chunk retains its filename and page.
2. **Search by meaning and keywords.** The local `sentence-transformers/all-MiniLM-L6-v2` model creates normalized 384-dimensional vectors. FAISS finds similar passages, while BM25 matches terms such as `B2B` or a course code.
3. **Combine rankings.** Reciprocal Rank Fusion adds `1 / (60 + rank)` for each list containing a passage. Both lists contribute up to 20 candidates. The combined ranking determines which passages reach Groq.
4. **Check the evidence.** Groq can try a different query once if the first passages are insufficient. The two-search limit includes any search started by a rule. NexusAI checks the final PDF references locally and saves the report with the reply.

### Reading response timing

Expand **Response timing** below the latest answer in the current session. **First text** measures how long the agent took to produce the first visible text. **Answer finished** measures the active stream through completion, including model and tool calls. Parallel calls can overlap, so their durations may add up to more than the elapsed time.

The timer excludes time spent waiting for web approval and reports chat title generation separately. A chat that begins with a local greeting or calculation keeps its fallback title to avoid another model call. Use **Rename** in the chat menu to change it.

## Storage and privacy

NexusAI is designed for one local user. **New chat** starts a separate conversation. **Search chats** looks through titles and message text. Reopen an earlier chat to restore its saved PDFs.

| Location or service | Data |
| --- | --- |
| `nexusai.db` | SQLite conversation metadata and LangGraph checkpoints, including messages |
| `vector_db/*.npz` | Extracted text, chunk metadata and vectors for each chat |
| `.env` | Local Groq configuration and API key |
| Groq | Model requests can include questions, chat history, available filenames and retrieved passages |
| Web search through DDGS | The query you approve |

Keep original PDFs separately. Local archives are unencrypted. **Remove PDF** removes a file from future searches, but older messages and checkpoints may retain excerpts. Deleting a chat removes its archive and database records in separate operations. Keep `.env`, `venv/`, `nexusai.db` and `vector_db/` out of Git.

## Run the tests

The four suites cover 42 tests in this version. Run them from the repository root after installing the dependencies.

```powershell
python -m unittest -v test_query_router test_agentic_rag test_citation_checker test_response_timing
```

The tests use scripted model replies, fixed vectors, temporary FAISS archives and an in-memory SQLite database. They cover routing, retrieval limits, document isolation, web approval, citation previews and timing. They require no live Groq key or personal PDFs. To evaluate real answer quality, compare a cited response with the text in your own PDF.

## Apply a patch

This optional workflow is for changes shared as a `.patch` file. A fresh clone that already contains the change needs no patch.

Save the patch in **Downloads**. From the project folder, check your current changes and preview which files the patch will touch.

```powershell
git status --short
$name = Read-Host "Enter the patch filename including .patch"
$patch = Join-Path "$HOME\Downloads" $name
git apply --stat "$patch"
git apply --check "$patch"
```

If the check finishes without errors and the file list looks right, apply the patch **once**.

```powershell
git apply "$patch"
git status --short
git diff
```

Review any new files listed by `git status` in your editor. Run the tests before committing. Git leaves the changes uncommitted. The app runs from the updated source files, so you can remove the downloaded patch after verification.

If Git reports `patch does not apply`, check whether the changes are already present with `git apply --reverse --check "$patch"`. This checks reversibility without editing files. If both checks fail, compare your current version with the version the patch expects before proceeding.

## Code guide

| File | Responsibility |
| --- | --- |
| [app.py](app.py) | Streamlit chat, uploads, source previews, approval controls and timing display |
| [query_router.py](query_router.py) | Match explicit PDF instructions, greetings and arithmetic |
| [langgraph_chatbot.py](langgraph_chatbot.py) | Connect routing, Groq, tools, approval and SQLite checkpoints |
| [agentic_rag.py](agentic_rag.py) | Restrict searches to the current chat and selected PDFs, and enforce retry limits |
| [document_processor.py](document_processor.py) · [vector_store.py](vector_store.py) | Extract text, build FAISS indexes and restore saved documents |
| [hybrid_search.py](hybrid_search.py) · [citation_checker.py](citation_checker.py) | Rank passages and match citations to retrieved evidence |
| [tools.py](tools.py) · [response_timing.py](response_timing.py) | Run tools and measure model and tool execution |
| [database.py](database.py) | Manage conversation titles and timestamps |

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| PDF preview is empty | Use a PDF with selectable text. Scanned pages need OCR first. Encrypted PDFs are unsupported. |
| A replacement file is skipped | Duplicate detection ignores filename capitalization. Remove the old file before processing its replacement. |
| A comparison cites one file | Select both filenames explicitly and confirm each preview contains readable text. |
| A PDF seems missing after restart | Reopen the original chat and check that its archive still exists in `vector_db/`. |
| The model request fails | Check `GROQ_API_KEY`, `GROQ_MODEL` and your account limits. For a context-length error, select fewer PDFs or start a shorter conversation. |

## Roadmap

- Limit the amount of older chat history sent with each request.
- Evaluate retrieval quality on a repeatable set of questions and compare reranking methods.
- Add independent evidence grading and corrective retrieval.
- Explore a FastAPI backend, authentication and containerized deployment.

## License

[MIT](LICENSE) · Gourab30
