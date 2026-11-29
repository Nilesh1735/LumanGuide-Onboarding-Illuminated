"""
Turn an uploaded file into redacted, chunked documents in the FAISS index.
"""

import io
import logging

from fastapi import HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.retriever_setup import add_documents_to_retriever
from src.security.secret_scanner import scan_document_for_secrets

logger = logging.getLogger(__name__)

_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def _extract_text(filename: str, data: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            return "".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            raise HTTPException(status_code=400, detail="That PDF couldn't be read.")
    return data.decode("utf-8", errors="ignore")


def documents(description: str, filename: str, data: bytes) -> int:
    """Index one uploaded file and return the number of chunks stored. Runs in a worker thread."""
    text = _extract_text(filename, data)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the document.")

    # Redact credentials before anything is embedded or stored.
    text = scan_document_for_secrets(text).text

    chunks = _splitter.split_text(text)
    docs = [Document(page_content=chunk, metadata={"source": filename, "description": description}) for chunk in chunks]
    try:
        add_documents_to_retriever(docs)
    except Exception:
        logger.exception("Indexing %s failed.", filename)
        raise HTTPException(status_code=500, detail="Couldn't index the document. Please try again.")
    logger.info("Indexed %d chunks from %s", len(docs), filename)
    return len(docs)
