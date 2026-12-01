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

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _load_faq_docs() -> list[Document]:
    csv_path = DATA_DIR / "faq.csv"
    df = pd.read_csv(csv_path)
    docs: list[Document] = []
    for _, row in df.iterrows():
        content = f"Q: {row['question']}\nA: {row['answer']}"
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
        )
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
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        chunk.metadata["source"] = "guide"
        chunk.metadata["chunk_index"] = i
    return chunks


def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> RunnableLambda:
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # Fresh temporary directory per chain initialization avoids stale HNSW disk files
    tmp_dir = tempfile.mkdtemp(prefix="chroma_rag_")

    faq_docs = _load_faq_docs()
    ticket_docs = _load_ticket_docs()
    guide_docs = _load_guide_docs()

    faq_store = Chroma.from_documents(
        documents=faq_docs,
        embedding=embeddings,
        collection_name="faq",
        persist_directory=tmp_dir,
    )
    tickets_store = Chroma.from_documents(
        documents=ticket_docs,
        embedding=embeddings,
        collection_name="tickets",
        persist_directory=tmp_dir,
    )
    guides_store = Chroma.from_documents(
        documents=guide_docs,
        embedding=embeddings,
        collection_name="guides",
        persist_directory=tmp_dir,
    )

    faq_retriever = faq_store.as_retriever(search_kwargs={"k": max(1, min(k_faq, len(faq_docs) or 1))})
    tickets_retriever = tickets_store.as_retriever(
        search_kwargs={"k": max(1, min(k_tickets, len(ticket_docs) or 1))}
    )
    guides_retriever = guides_store.as_retriever(
        search_kwargs={"k": max(1, min(k_guides, len(guide_docs) or 1))}
    )

    def retrieve(query: str) -> list[Document]:
        results: list[Document] = []
        if faq_docs:
            results.extend(faq_retriever.invoke(query))
        if ticket_docs:
            results.extend(tickets_retriever.invoke(query))
        if guide_docs:
            results.extend(guides_retriever.invoke(query))
        return results

    return RunnableLambda(retrieve)
