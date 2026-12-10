# Python_RAG review: how it works, what was wrong, how to improve it

## 1. What your app does (in plain words)

RAG means **Retrieval-Augmented Generation**: instead of asking an LLM a question cold, you first *retrieve* the relevant parts of your own document and hand them to the LLM along with the question, so it answers from your data.

Your `main.py` does this in two phases.

**Phase A: prepare the PDF (indexing)**
1. `load_dotenv()` reads secrets (the API key) from a `.env` file into environment variables.
2. `HuggingFaceEmbeddings("all-MiniLM-L6-v2")` loads a small model that runs on your computer. It turns any text into a list of 384 numbers (an *embedding*). Texts with similar meaning get similar numbers.
3. `PyPDFLoader` reads `chess_rules.pdf`, giving one `Document` per page (text + metadata such as the page number).
4. `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)` cuts pages into ~1000-character pieces. The 100-character overlap stops a sentence from being lost at a cut. Small chunks make search precise and keep the prompt short.
5. `FAISS.from_documents(chunks, embeddings)` embeds every chunk and stores the vectors in FAISS, a fast "find the nearest vectors" library. This is your search engine.

**Phase B: answer questions (retrieval + generation)**
6. You type a question. `similarity_search(query, k=3)` embeds the question and returns the 3 chunks whose vectors are closest to it.
7. Those chunks are glued into a prompt: "Use this context... Question: ...".
8. `ChatGroq(model="qwen/qwen3-32b")` sends the prompt to the Qwen3 32B model hosted by Groq, and you print the answer.

```
PDF -> pages -> chunks -> embeddings -> FAISS index
                                            |
question -> embedding -> top-k similar chunks -> prompt -> LLM -> answer
```

## 2. Bugs and mistakes found (and fixed)

| # | Problem | Why it matters | Fix |
|---|---------|----------------|-----|
| 1 | **An OpenRouter API key is public in your git history.** Commit `eec3e18` added a file named `.env ` (with a trailing space), so `.gitignore`'s `.env` rule did not match it. It was deleted later in `22218b6`, but deleting doesn't remove it from history. | Anyone can read and use that key. | **Revoke it on openrouter.ai now.** New `.gitignore` uses `.env*`. Optional: rewrite history with `git filter-repo` (revoking is what really matters). |
| 2 | `requirements.txt` doesn't match the code. It's missing `langchain-groq`, `langchain-huggingface`, `langchain-text-splitters`, `pypdf` and `python-dotenv`, and lists unused `langchain-openai`, `openai`, `tiktoken`. | `pip install -r requirements.txt` then `python main.py` crashes with `ModuleNotFoundError`. | Rewritten to list exactly what `main.py` imports. |
| 3 | No check for `GROQ_API_KEY` (the old OpenRouter check was removed, leaving an empty "DEBUG" comment). | Missing key gives a confusing error only after the PDF is indexed. | Checked at start with a clear message; added `.env.example`. |
| 4 | Qwen3 is a "thinking" model; its replies start with a long `<think>...</think>` block. | Answers are cluttered with the model's internal reasoning. | `reasoning_format="hidden"` in `ChatGroq`. |
| 5 | Comment says "QWEN via OpenRouter" but it uses Groq. | Misleading when you re-read the code. | Comments fixed. |
| 6 | `input("ask a question about your pdf")` has no space or prompt marker; empty input is sent to the LLM; Ctrl+C / Ctrl+D crash with a traceback; only `quit` exits. | Rough to use. | `You: ` prompt, empty input skipped, `quit`/`exit`/`q`, clean Ctrl+C. |
| 7 | No error handling around `llm.invoke`. | One network hiccup or rate limit kills the whole session. | `try/except` prints the error and keeps the loop going. |
| 8 | `pdf_path = "chess_rules.pdf"` is relative to where you *run* the command. | Running `python Python_RAG/main.py` from another folder says "not found". | Paths are now relative to `main.py`. |
| 9 | The index is rebuilt on every start. | Slow startup, wasted work. | Index saved to `faiss_index/` and reloaded; rebuilt automatically if the PDF changes. |
| 10 | Everything is one plain string prompt; no temperature set. | Less reliable instruction-following, more random answers. | System message holds instructions + context, user message holds the question; `temperature=0`. |
| 11 | Small things: `k=3` retrieval, no page numbers shown, misnumbered comments (`3` twice). | Hard to check where an answer came from. | `k=4`, chunks labelled `[page N]`, pages printed after each answer. |

## 3. How to run the fixed version

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then paste your Groq key into .env
python main.py
```

Note: Qwen3 32B on Groq was current when this was written; if Groq retires it, set `GROQ_MODEL=` in `.env` to any model listed at console.groq.com/docs/models.

## 4. Ideas to improve it (roughly easiest first)

1. **Multiple PDFs**: load every PDF in a `data/` folder (`PyPDFDirectoryLoader`) and let the user pass a file path as an argument (`argparse`).
2. **Better retrieval**: try `max_marginal_relevance_search` (fewer duplicate chunks), tune `chunk_size`/`k`, or use a stronger embedding model like `BAAI/bge-small-en-v1.5`.
3. **Hybrid search**: combine keyword search (BM25) with vector search; helps with exact terms like "en passant".
4. **Re-ranking**: retrieve 10-20 chunks, then re-rank with a cross-encoder and keep the top 4.
5. **Chat memory**: keep the last few Q&A turns and rewrite follow-ups ("what about the king?") into standalone questions before searching.
6. **Streaming**: `llm.stream(messages)` prints the answer word by word.
7. **A UI**: wrap it in Streamlit or Gradio (about 30 lines) for a chat page with file upload.
8. **Evaluation**: write 10-20 questions with known answers and check retrieval hits the right page; tools like RAGAS automate this.
9. **Future-proofing**: the latest `langchain-community` prints a warning that it is being phased out in favour of standalone integration packages. It still works today; when you next update, check LangChain's docs for the replacement PDF loader and vector store packages (for example `langchain-chroma`).
