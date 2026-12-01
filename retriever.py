"""
Builds a merged retriever across all three Chroma collections:
- faq     : FAQ entries (no chunking — 1 row = 1 doc)
- tickets : resolved support tickets (no chunking — 1 ticket = 1 doc)
- guides  : PDF guide chunks (RecursiveCharacterTextSplitter applied at ingest)
"""
import os
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings

from ingest_faq import main as run_ingest_faq
from ingest_pdf import main as run_ingest_pdf
from ingest_tickets import main as run_ingest_tickets

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = str(BASE_DIR / "chroma_store")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_store(collection_name: str, embeddings: HuggingFaceEmbeddings) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def _needs_rebuild(embeddings: HuggingFaceEmbeddings) -> bool:
    store_path = Path(CHROMA_DIR)
    if not store_path.exists():
        return True
    try:
        faq_store = _get_store("faq", embeddings)
        tickets_store = _get_store("tickets", embeddings)
        guides_store = _get_store("guides", embeddings)
        return (
            faq_store._collection.count() == 0
            or tickets_store._collection.count() == 0
            or guides_store._collection.count() == 0
        )
    except Exception:
        return True


def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
) -> RunnableLambda:
    original_cwd = os.getcwd()
    os.chdir(BASE_DIR)
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

        if _needs_rebuild(embeddings):
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)
            run_ingest_faq()
            run_ingest_tickets()
            run_ingest_pdf()

        faq_store = _get_store("faq", embeddings)
        tickets_store = _get_store("tickets", embeddings)
        guides_store = _get_store("guides", embeddings)
    finally:
        os.chdir(original_cwd)

    faq_retriever = faq_store.as_retriever(search_kwargs={"k": k_faq})
    tickets_retriever = tickets_store.as_retriever(search_kwargs={"k": k_tickets})
    guides_retriever = guides_store.as_retriever(search_kwargs={"k": k_guides})

    def retrieve(query: str) -> list[Document]:
        return (
            faq_retriever.invoke(query)
            + tickets_retriever.invoke(query)
            + guides_retriever.invoke(query)
        )

    return RunnableLambda(retrieve)
