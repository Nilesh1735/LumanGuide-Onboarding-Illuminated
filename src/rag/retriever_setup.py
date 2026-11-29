"""
FAISS vector store backed by Google Gemini embeddings.

The index is loaded from disk once and kept in memory. All reads and writes go
through one lock so concurrent uploads cannot lose each other's documents.
"""

import logging
import os
import threading

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

logger = logging.getLogger(__name__)

FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", os.path.join("data", "faiss_index"))

_embeddings = None
_vectorstore = None
_lock = threading.RLock()


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return the shared Gemini embeddings client, creating it on first call."""
    global _embeddings
    with _lock:
        if _embeddings is None:
            api_key = os.getenv("GOOGLE_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("GOOGLE_API_KEY is not set; it is needed for document embeddings.")
            logger.info("Initializing Gemini embeddings.")
            _embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=api_key)
        return _embeddings


def _load_vectorstore():
    """Return the in-memory index, loading it from disk the first time."""
    global _vectorstore
    with _lock:
        if _vectorstore is None and os.path.exists(FAISS_INDEX_PATH):
            try:
                # The index directory is written only by this app; never point it at untrusted files.
                _vectorstore = FAISS.load_local(FAISS_INDEX_PATH, get_embeddings(), allow_dangerous_deserialization=True)
            except Exception:
                logger.exception("Failed to load the FAISS index from %s", FAISS_INDEX_PATH)
        return _vectorstore


def get_all_documents() -> list:
    """Return every stored chunk (Document) in insertion order."""
    vectorstore = _load_vectorstore()
    if not vectorstore:
        return []
    return list(vectorstore.docstore._dict.values())


def add_documents_to_retriever(documents, tenant_id: str = "default_tenant") -> None:
    """Add documents to the index and persist it."""
    global _vectorstore
    if not documents:
        return
    with _lock:
        vectorstore = _load_vectorstore()
        if vectorstore:
            vectorstore.add_documents(documents)
        else:
            vectorstore = FAISS.from_documents(documents, get_embeddings())
        os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
        vectorstore.save_local(FAISS_INDEX_PATH)
        _vectorstore = vectorstore
    logger.info("Added %d documents to the FAISS index.", len(documents))


def get_retriever():
    """Return a retriever over the index, or None when nothing is indexed yet."""
    vectorstore = _load_vectorstore()
    return vectorstore.as_retriever() if vectorstore else None
