import logging
import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _load_faq_docs() -> list[Document]:
    csv_path = DATA_DIR / "faq.csv"
    df = pd.read_csv(csv_path)
    docs: list[Document] = []
    for _, row in df.iterrows():
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        content = f"Q: {question}\nA: {answer}".strip()
        if content:
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "faq",
                        "category": str(row.get("category", "")),
                        "faq_id": str(row.get("id", "")),
                    },
                )
            )
    return docs


def _load_ticket_docs() -> list[Document]:
    db_path = DATA_DIR / "tickets.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM tickets WHERE status = 'resolved'"
        ).fetchall()
    finally:
        conn.close()

    docs: list[Document] = []
    for row in rows:
        content = (
            f"Issue: {row['issue_type']}\n"
            f"Description: {row['description']}\n"
            f"Resolution: {row['resolution']}"
        ).strip()
        if content:
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "ticket",
                        "ticket_id": str(row["ticket_id"]),
                        "category": str(row["category"]),
                        "status": str(row["status"]),
                    },
                )
            )
    return docs


def _load_guide_docs() -> list[Document]:
    pdf_path = DATA_DIR / "telecom_guide.pdf"
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "],
    )
    raw_chunks = splitter.split_documents(pages)
    chunks: list[Document] = []
    for chunk in raw_chunks:
        cleaned = chunk.page_content.strip()
        if cleaned:
            chunk.page_content = cleaned
            chunk.metadata["source"] = "guide"
            chunk.metadata["chunk_index"] = len(chunks)
            chunks.append(chunk)
    return chunks


def _build_collection_store(
    docs: list[Document],
    embeddings: HuggingFaceEmbeddings,
    collection_name: str,
    store_dir: Path,
) -> Chroma | None:
    if not docs:
        print(f"[RETRIEVER] Skipping '{collection_name}': 0 documents.")
        return None

    store_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(store_dir),
    )
    print(f"[RETRIEVER] Indexed {len(docs)} docs into '{collection_name}'.")
    return store


def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> RunnableLambda:
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print("[RETRIEVER] Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="chroma_rag_"))

    faq_docs = _load_faq_docs()
    ticket_docs = _load_ticket_docs()
    guide_docs = _load_guide_docs()

    faq_store = _build_collection_store(faq_docs, embeddings, "faq", tmp_root / "faq")
    tickets_store = _build_collection_store(
        ticket_docs, embeddings, "tickets", tmp_root / "tickets"
    )
    guides_store = _build_collection_store(
        guide_docs, embeddings, "guides", tmp_root / "guides"
    )

    faq_retriever = (
        faq_store.as_retriever(search_kwargs={"k": max(1, min(k_faq, len(faq_docs)))})
        if faq_store and faq_docs
        else None
    )
    tickets_retriever = (
        tickets_store.as_retriever(
            search_kwargs={"k": max(1, min(k_tickets, len(ticket_docs)))}
        )
        if tickets_store and ticket_docs
        else None
    )
    guides_retriever = (
        guides_store.as_retriever(
            search_kwargs={"k": max(1, min(k_guides, len(guide_docs)))}
        )
        if guides_store and guide_docs
        else None
    )

    def retrieve(query: str) -> list[Document]:
        results: list[Document] = []
        if faq_retriever:
            results.extend(faq_retriever.invoke(query))
        if tickets_retriever:
            results.extend(tickets_retriever.invoke(query))
        if guides_retriever:
            results.extend(guides_retriever.invoke(query))
        print(f"[RETRIEVER] Query '{query}' -> {len(results)} docs retrieved.")
        return results

    return RunnableLambda(retrieve)
