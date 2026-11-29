"""
HTTP routes. Every /api/rag route requires a signed-in user.
"""

import asyncio
import logging
import os
import re
import tempfile

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from langchain_core.messages import AIMessage, HumanMessage

from src.api.auth import auth_router, get_current_user_id
from src.memory.chat_history_mongo import ChatHistory
from src.models.query_request import QueryRequest
from src.navigator.team_loader import load_team_config, team_config_to_documents
from src.rag.document_upload import documents
from src.rag.graph_builder import builder
from src.rag.retriever_setup import add_documents_to_retriever, get_all_documents

logger = logging.getLogger(__name__)

router = APIRouter()
router.include_router(auth_router, tags=["auth"])
rag = APIRouter(prefix="/rag", tags=["rag"], dependencies=[Depends(get_current_user_id)])

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
DOCUMENT_TYPES = (".pdf", ".txt", ".md")
TEAM_CONFIG_TYPES = (".yaml", ".yml")
_FILE_PHRASE = re.compile(
    r"\b(from this file|provide answer from this file|answer from this file|from the uploaded file)\b", re.I
)
# Keep references to fire-and-forget history writes so they are not garbage-collected mid-flight.
_pending_writes: set[asyncio.Task] = set()


def _remember(history, message) -> None:
    task = asyncio.create_task(history.add_message(message))
    _pending_writes.add(task)
    task.add_done_callback(_pending_writes.discard)


def _answer(content: str, sources: list[dict] | None = None) -> dict:
    return {"result": {"content": content, "retrieved_context": sources or []}}


async def _read_upload(file: UploadFile, allowed: tuple[str, ...], limit: int) -> bytes:
    if not (file.filename or "").lower().endswith(allowed):
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Use {', '.join(allowed)}.")
    data = await file.read(limit + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"Files can be at most {limit // (1024 * 1024)} MB.")
    return data


def _stored_passage(req: QueryRequest) -> dict:
    """Answer an explicit "from this file" request with a stored passage, verbatim."""
    docs = get_all_documents()
    if not docs:
        return _answer("No documents have been uploaded yet.")
    if req.persisted_doc_index is not None and not req.use_latest:
        index = req.persisted_doc_index + (len(docs) if req.persisted_doc_index < 0 else 0)
        if not 0 <= index < len(docs):
            return _answer("That document index is out of range.")
        doc = docs[index]
    else:
        doc = docs[-1]
    text = doc.page_content.replace("﻿", "").strip()[:4000]
    source = (doc.metadata or {}).get("source", "unknown")
    return _answer(f"From the stored passage in {source}:\n\n{text}", [{"source": source, "snippet": text[:250]}])


@rag.post("/query")
async def rag_query(req: QueryRequest, user_id: str = Depends(get_current_user_id)):
    """Answer a question with the LangGraph pipeline."""
    history = ChatHistory.for_user(user_id, req.session_id)
    try:
        previous = await asyncio.wait_for(history.get_messages(), timeout=3.0)
    except Exception:
        logger.warning("Could not load chat history; answering without it.")
        previous = []

    question = HumanMessage(content=req.query)
    _remember(history, question)

    if req.use_latest or req.persisted_doc_index is not None or _FILE_PHRASE.search(req.query):
        reply = await asyncio.to_thread(_stored_passage, req)
        _remember(history, AIMessage(content=reply["result"]["content"]))
        return reply

    try:
        # The graph makes several blocking model calls; keep them off the event loop.
        result = await asyncio.to_thread(
            builder.invoke,
            {"messages": [*previous, question], "latest_query": req.query, "consecutive_errors": 0, "rewrites": 0},
            {"recursion_limit": 30},
        )
    except Exception:
        logger.exception("RAG pipeline failed.")
        content = "Something went wrong while answering. Please try again."
        _remember(history, AIMessage(content=content))
        return _answer(content)

    content = result["messages"][-1].content
    _remember(history, AIMessage(content=content))
    return _answer(content, result.get("sources", [])[:4])


@rag.get("/persisted_docs")
async def list_persisted_docs():
    """Stored chunks with short snippets, for the UI's source list."""
    docs = await asyncio.to_thread(get_all_documents)
    return {
        "documents": [
            {"index": i, "snippet": d.page_content.replace("﻿", "").strip()[:400], "metadata": d.metadata or {}}
            for i, d in enumerate(docs)
        ]
    }


@rag.post("/documents/upload")
async def upload_file(
    file: UploadFile = File(...),
    description: str = Header(..., alias="X-Description", max_length=300),
):
    """Index a PDF, text or Markdown document."""
    data = await _read_upload(file, DOCUMENT_TYPES, MAX_UPLOAD_BYTES)
    chunks = await asyncio.to_thread(documents, description, file.filename, data)
    return {"status": True, "chunks": chunks}


@rag.post("/team/upload")
async def upload_team_config(file: UploadFile = File(...)):
    """Add the members in a team_config.yaml file to the team navigator."""
    data = await _read_upload(file, TEAM_CONFIG_TYPES, 1024 * 1024)
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".yaml", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        try:
            team = load_team_config(path=tmp_path)
            docs = team_config_to_documents(team, tenant_id="default_tenant")
        except Exception as exc:
            logger.warning("Rejected team config: %s", exc)
            raise HTTPException(status_code=400, detail="Couldn't read that team config. Check it has a 'team:' list.")
        if not docs:
            raise HTTPException(status_code=400, detail="The team config has no members.")
        try:
            await asyncio.to_thread(add_documents_to_retriever, docs, "default_tenant")
        except Exception:
            logger.exception("Team config ingestion failed.")
            raise HTTPException(status_code=500, detail="Couldn't index the team config. Please try again.")
        return {"status": "ok", "members_ingested": len(team), "documents_ingested": len(docs)}
    finally:
        os.unlink(tmp_path)


@rag.get("/team/status")
async def team_status():
    """Whether the team navigator has data, and who is in it."""
    docs = await asyncio.to_thread(get_all_documents)
    team_docs = [d for d in docs if (d.metadata or {}).get("doc_type") == "team_profile"]
    members = sorted({(d.metadata or {}).get("team_member_name", "Unknown") for d in team_docs})
    return {
        "navigator_loaded": bool(team_docs),
        "team_doc_count": len(team_docs),
        "member_count": len(members),
        "members": members,
    }


router.include_router(rag)
