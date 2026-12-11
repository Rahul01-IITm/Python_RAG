# Python RAG: ask questions about a chess rules PDF

A small command-line **RAG** (Retrieval-Augmented Generation) app. It reads
`chess_rules.pdf`, builds a searchable vector index of it, and answers your
questions using an LLM that only sees the parts of the PDF relevant to each
question. Every answer cites the page numbers it came from.

```
PDF -> pages -> chunks (1000 chars) -> embeddings -> FAISS index (saved to faiss_index/)
                                                        |
your question -> embedding -> top 4 similar chunks -> prompt -> LLM -> answer + pages
```

## How it works

All the logic is in [`main.py`](main.py).

1. **Load the PDF.** `PyPDFLoader` reads `chess_rules.pdf` page by page.
2. **Chunk it.** `RecursiveCharacterTextSplitter` splits pages into ~1000
   character chunks with 100 characters of overlap, so sentences at the edges
   are not lost.
3. **Embed it.** `sentence-transformers/all-MiniLM-L6-v2` (via
   `HuggingFaceEmbeddings`) turns each chunk into a vector. This model runs
   locally on your machine and needs no API key.
4. **Index it.** The vectors go into a **FAISS** index, which is saved to
   `faiss_index/`. Later runs load it from disk instead of rebuilding. If
   `chess_rules.pdf` is newer than the saved index, it is rebuilt automatically.
5. **Retrieve.** For each question, the 4 most similar chunks are found
   (`TOP_K = 4`).
6. **Generate.** Those chunks, labelled with their page numbers, go into a
   system prompt that tells the LLM to answer only from that context (and say
   "I don't know" otherwise). The LLM is called with `temperature=0`.

By default the LLM is **`qwen/qwen3-32b` served by [Groq](https://groq.com)**.
You can switch to **OpenRouter** to use almost any model; see
[Using OpenRouter](#using-openrouter-any-model) below.

### Settings you can change in `main.py`

| Constant | Default | Meaning |
|---|---|---|
| `PDF_PATH` | `chess_rules.pdf` | The document to index (relative to `main.py`) |
| `INDEX_DIR` | `faiss_index/` | Where the FAISS index is saved |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `100` | Chunk length and overlap, in characters |
| `TOP_K` | `4` | Chunks retrieved per question |

If you change the embedding model or chunk settings, delete the `faiss_index/`
folder so the index is rebuilt with the new settings.

## Requirements

- Python 3.10 or newer
- About 1 GB of disk for the Python packages (PyTorch comes with
  `sentence-transformers`)
- Internet on the first run, to download the embedding model (~90 MB, cached
  afterwards) and on every question, to call the LLM
- A free API key from [Groq](https://console.groq.com/keys) (default) or
  [OpenRouter](https://openrouter.ai/keys)

## Setup

```bash
git clone https://github.com/Rahul01-IITm/Python_RAG.git
cd Python_RAG

# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your .env file from the template
cp .env.example .env              # Windows: copy .env.example .env
```

Then open `.env` and paste your Groq key:

```env
GROQ_API_KEY=gsk_your_real_key_here
# Optional: any chat model Groq offers (default: qwen/qwen3-32b)
# GROQ_MODEL=qwen/qwen3-32b
```

> ### Never commit `.env`
> `.env` holds your secret API key. It is listed in `.gitignore` (as `.env*`,
> with `!.env.example` kept), so `git add .` will skip it, but always check
> `git status` before committing. An API key was leaked from this repository
> once before through a file named `.env ` (with a trailing space). If a key
> ever ends up in a commit, **revoke it immediately** on the provider's site and
> create a new one: deleting the file in a later commit does not remove it from
> git history.

## Running

```bash
python main.py
```

You can run it from any folder (`python path/to/main.py`); paths are resolved
relative to `main.py`.

The first run downloads the embedding model and builds the index, so it takes
a little longer. Later runs print `Loading saved vector store...` and start in
a few seconds.

Example session:

```
Loading embedding model...
Reading PDF...
Split 5 pages into 18 chunks.
Building vector store (first run only)...
Database ready!

Ask a question about your PDF (type 'quit' to exit).

You: How does castling work?
Thinking...

Answer:
Castling is a move of the king and either rook ... (page 5)
(Retrieved from pages: 4, 5)

You: quit
```

(The answer text and chunk count above are illustrative.)

- Type `quit`, `exit` or `q`, or press Ctrl+C / Ctrl+D, to leave.
- Empty input is ignored.
- If the LLM call fails (network, bad key, rate limit), the error is printed
  and you can ask again.

### Using your own PDF

Replace `chess_rules.pdf` with your file, or change `PDF_PATH` in `main.py`.
The index rebuilds automatically when the PDF is newer than the saved index;
to force a rebuild, delete the `faiss_index/` folder. Scanned PDFs with no
text layer will not work (the app exits with "no text could be extracted").

## Using OpenRouter (any model)

[OpenRouter](https://openrouter.ai) is one API, compatible with OpenAI's, that
gives access to hundreds of models (OpenAI, Anthropic, Google, Meta, Qwen,
DeepSeek, Mistral and more), including some free ones. Switching takes four
steps.

### 1. Get an API key

1. Sign up at [openrouter.ai](https://openrouter.ai).
2. Go to [openrouter.ai/keys](https://openrouter.ai/keys) and create a key
   (it starts with `sk-or-`).
3. For paid models, add credits at
   [openrouter.ai/credits](https://openrouter.ai/credits). Models whose id ends
   in `:free` work without credits, with lower rate limits.

### 2. Pick a model id

Browse [openrouter.ai/models](https://openrouter.ai/models) and copy the id
shown under the model name. Ids look like `provider/model-name`, for example:

| Model id (examples) | Notes |
|---|---|
| `qwen/qwen3-32b` | Same model as the Groq default |
| `openai/gpt-4o-mini` | Cheap and fast |
| `google/gemini-2.5-flash` | Long context |
| `deepseek/deepseek-chat` | Strong and cheap |
| `meta-llama/llama-3.3-70b-instruct:free` | Free tier (`:free` suffix) |

Model ids change over time, so always copy the current id from the models page.

### 3. Add your settings to `.env`

```env
OPENROUTER_API_KEY=sk-or-your_real_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=openai/gpt-4o-mini
```

You can keep `GROQ_API_KEY` in the file too; it is ignored once you make the
code change below. The same "never commit `.env`" rule applies.

### 4. Change the code to use OpenRouter

The app currently uses `ChatGroq`, which only talks to Groq. OpenRouter speaks
the OpenAI API, so use LangChain's `ChatOpenAI` with OpenRouter's base URL.

**a) Install the OpenAI integration** (and add it to `requirements.txt`):

```bash
pip install langchain-openai
```

```text
# requirements.txt
langchain-openai>=0.3.0
```

**b) Edit `main.py`.** Replace the Groq import:

```python
from langchain_groq import ChatGroq
```

with:

```python
from langchain_openai import ChatOpenAI
```

Replace the key check at the start of `main()`:

```python
if not os.getenv("GROQ_API_KEY"):
    sys.exit("Error: GROQ_API_KEY is missing. Put it in a .env file (see .env.example).")
```

with:

```python
if not os.getenv("OPENROUTER_API_KEY"):
    sys.exit("Error: OPENROUTER_API_KEY is missing. Put it in a .env file (see README).")
```

And replace the LLM block (step 4 in `main()`):

```python
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "qwen/qwen3-32b"),
    temperature=0,
    reasoning_format="hidden",
)
```

with:

```python
llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    temperature=0,
    # Optional: lets your app show up in OpenRouter's rankings/dashboard
    default_headers={"X-Title": "Python RAG"},
)
```

`reasoning_format="hidden"` is a Groq-only option, so it is removed. Nothing
else in `main.py` changes: retrieval, the prompt and `llm.invoke(messages)`
work the same with any chat model. Run `python main.py` as before. To try a
different model, change only `OPENROUTER_MODEL` in `.env`.

### Optional: switch between Groq and OpenRouter with one setting

If you want to keep both, choose the provider from `.env` instead of editing
code each time. Keep both imports and use this instead of the key check and
LLM block above:

```python
provider = os.getenv("LLM_PROVIDER", "groq").lower()

if provider == "openrouter":
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("Error: OPENROUTER_API_KEY is missing in .env")
    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=0,
    )
else:
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Error: GROQ_API_KEY is missing in .env")
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "qwen/qwen3-32b"),
        temperature=0,
        reasoning_format="hidden",
    )
```

Then set `LLM_PROVIDER=openrouter` or `LLM_PROVIDER=groq` in `.env`. Move the
key check before the slow steps (loading the embedding model) if you want a
missing key to fail fast, as the current code does.

### Notes for OpenRouter

- **Thinking models** (Qwen3, DeepSeek R1 and similar) may include their
  reasoning in the reply. On OpenRouter the reasoning is normally returned in a
  separate field, so `response.content` holds just the answer; if you still
  see `<think>...</think>` text, pick a non-reasoning model or strip it.
- **Errors:** `401` means a wrong or revoked key; `402` means you are out of
  credits (use a `:free` model or add credits); `429` means rate limited, wait
  and retry; `404`/`400` about the model usually means a typo in the model id.
- **Cost:** check each model's price per million tokens on its OpenRouter page.
  This app sends about 4 chunks (~1,000 tokens) plus your question per request.
- LangChain also has a dedicated `langchain-openrouter` package
  (`ChatOpenRouter`). `ChatOpenAI` with the base URL, as above, works just as
  well and is the most widely documented approach.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Error: GROQ_API_KEY is missing` | Create `.env` from `.env.example` in the same folder as `main.py` and add your key. |
| `ModuleNotFoundError` | Activate the venv (`source venv/bin/activate`) and run `pip install -r requirements.txt`. |
| `Error: .../chess_rules.pdf not found` | Put the PDF next to `main.py`, or update `PDF_PATH`. |
| Groq says the model is decommissioned | Set `GROQ_MODEL=` in `.env` to a current model from [console.groq.com/docs/models](https://console.groq.com/docs/models). |
| Answers look wrong after changing chunk or embedding settings | Delete `faiss_index/` to rebuild the index. |
| `LangChainDeprecationWarning` from `langchain-community` | Harmless for now; see `REVIEW.md` section 4. |

## Project structure

```
.
├── main.py            # The whole app: indexing, retrieval, chat loop
├── chess_rules.pdf    # The document being queried
├── requirements.txt   # Python dependencies
├── .env.example       # Template for your .env (copy it; never commit .env)
├── .gitignore         # Ignores .env*, venv/, faiss_index/, caches
├── REVIEW.md          # Code review notes and improvement ideas
└── faiss_index/       # Created on first run (git-ignored)
```

## Ideas for next steps

See [`REVIEW.md`](REVIEW.md) section 4: multiple PDFs, better retrieval (MMR,
hybrid BM25 search, re-ranking), chat memory, streaming answers, a Streamlit or
Gradio UI, and an evaluation set.
