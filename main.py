"""
A simple RAG (Retrieval-Augmented Generation) app: ask questions about a PDF.

Flow:
  1. Load the PDF and split it into small overlapping chunks.
  2. Turn every chunk into a vector (embedding) with a local model.
  3. Store the vectors in a FAISS index (saved to disk so step 1-2 run only once).
  4. For each question: find the most similar chunks, paste them into a prompt,
     and ask the LLM (on Groq) to answer using only that context.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Paths are relative to this file, so the script works from any folder.
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "chess_rules.pdf"
INDEX_DIR = BASE_DIR / "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
TOP_K = 4  # how many chunks to give the LLM per question

SYSTEM_PROMPT = """You answer questions about a document.
Use ONLY the context below. If the answer is not in the context, say you don't know.
Mention the page number(s) you used.

Context:
{context}"""


def build_or_load_vector_store(embeddings):
    """Load the saved FAISS index, or build it from the PDF if needed."""
    index_file = INDEX_DIR / "index.faiss"
    pdf_changed = (
        index_file.exists()
        and PDF_PATH.stat().st_mtime > index_file.stat().st_mtime
    )

    if index_file.exists() and not pdf_changed:
        print("Loading saved vector store...")
        # Safe here: we only load an index this script created itself.
        return FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )

    print("Reading PDF...")
    documents = PyPDFLoader(str(PDF_PATH)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        sys.exit("Error: no text could be extracted from the PDF.")
    print(f"Split {len(documents)} pages into {len(chunks)} chunks.")

    print("Building vector store (first run only)...")
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(str(INDEX_DIR))
    return vector_db


def format_context(docs):
    """Join retrieved chunks, labelling each with its page number."""
    parts = []
    for d in docs:
        page = d.metadata.get("page")
        label = f"[page {page + 1}]" if isinstance(page, int) else "[page ?]"
        parts.append(f"{label}\n{d.page_content}")
    return "\n\n".join(parts)


def main():
    # 1. Load settings from .env (GROQ_API_KEY, and optionally GROQ_MODEL)
    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Error: GROQ_API_KEY is missing. Put it in a .env file (see .env.example).")

    if not PDF_PATH.exists():
        sys.exit(f"Error: {PDF_PATH} not found.")

    # 2. Local embedding model (runs on your machine, no API key needed)
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 3. Vector store (the "search engine" over the PDF)
    vector_db = build_or_load_vector_store(embeddings)
    print("Database ready!")

    # 4. The LLM, served by Groq
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "qwen/qwen3-32b"),
        temperature=0,              # factual answers, less randomness
        reasoning_format="hidden",  # Qwen3 "thinks" first; hide the <think> text
    )

    print("\nAsk a question about your PDF (type 'quit' to exit).")
    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            break

        # A. Retrieve the most relevant chunks
        docs = vector_db.similarity_search(query, k=TOP_K)

        # B. Build the prompt: instructions + context, then the question
        messages = [
            ("system", SYSTEM_PROMPT.format(context=format_context(docs))),
            ("human", query),
        ]

        # C. Ask the LLM
        print("Thinking...")
        try:
            response = llm.invoke(messages)
        except Exception as e:  # network errors, bad key, rate limits...
            print(f"Error talking to the LLM: {e}")
            continue

        print(f"\nAnswer:\n{response.content}")
        pages = sorted({d.metadata.get("page", -1) + 1 for d in docs})
        print(f"(Retrieved from pages: {', '.join(map(str, pages))})")


if __name__ == "__main__":
    main()
