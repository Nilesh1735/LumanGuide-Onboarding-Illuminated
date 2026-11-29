"""HTTP client for the LumanGuide FastAPI backend.

Every call returns a plain dict with ``ok`` plus either ``data`` or ``error``,
so pages never need their own try/except around network failures.
"""

import logging
import os
from typing import Any, Optional

import requests
import streamlit as st

logger = logging.getLogger(__name__)


def _backend_url() -> str:
    try:
        url = st.secrets.get("BACKEND_URL", "")
    except Exception:  # no secrets.toml
        url = ""
    return (url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).rstrip("/")


BASE_URL = _backend_url()
API_URL = f"{BASE_URL}/api"


def _error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300] or f"HTTP {response.status_code}"
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message") or payload.get("error")
        if isinstance(detail, list):  # FastAPI validation errors
            return "; ".join(str(item.get("msg", item)) for item in detail if isinstance(item, dict))
        return str(detail or payload)
    return str(payload)


def _request(method: str, path: str, *, token: Optional[str] = None, timeout: float = 30, **kwargs: Any) -> dict:
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.request(method, f"{API_URL}/{path.lstrip('/')}", headers=headers, timeout=timeout, **kwargs)
    except requests.ConnectionError:
        return {"ok": False, "status": 0, "error": f"Can't reach the backend at {BASE_URL}."}
    except requests.Timeout:
        return {"ok": False, "status": 0, "error": "The backend took too long to respond. Please try again."}
    except requests.RequestException as exc:
        logger.error("Request to %s failed: %s", path, exc)
        return {"ok": False, "status": 0, "error": str(exc)}

    if response.ok:
        try:
            data = response.json()
        except ValueError:
            data = {}
        return {"ok": True, "status": response.status_code, "data": data}
    return {"ok": False, "status": response.status_code, "error": _error_detail(response)}


def backend_online() -> bool:
    try:
        return requests.get(f"{BASE_URL}/health", timeout=5).ok
    except requests.RequestException:
        return False


def signup(username: str, email: str, password: str) -> dict:
    return _request("POST", "auth/signup", json={"username": username, "email": email, "password": password})


def login(login_id: str, password: str) -> dict:
    result = _request("POST", "auth/login", json={"login_id": login_id, "password": password})
    if result["ok"] and not result["data"].get("token"):
        return {"ok": False, "status": result["status"], "error": "The server did not return a session token."}
    return result


def ask(query: str, session_id: str, token: str) -> dict:
    """Send a question to the RAG pipeline. Returns content and the retrieved context on success."""
    result = _request(
        "POST",
        "rag/query",
        token=token,
        timeout=180,
        json={"query": query, "session_id": session_id},
    )
    if not result["ok"]:
        return result
    answer = result["data"].get("result", {})
    return {
        "ok": True,
        "status": result["status"],
        "content": answer.get("content", ""),
        "context": answer.get("retrieved_context", []),
    }


def upload_document(file, description: str, token: str) -> dict:
    file.seek(0)
    return _request(
        "POST",
        "rag/documents/upload",
        token=token,
        timeout=180,
        headers={"X-Description": description},
        files={"file": (file.name, file, file.type or "application/octet-stream")},
    )


def upload_team_config(file, token: str) -> dict:
    file.seek(0)
    return _request(
        "POST",
        "rag/team/upload",
        token=token,
        timeout=180,
        files={"file": (file.name, file, file.type or "application/x-yaml")},
    )


def team_status(token: str) -> dict:
    return _request("GET", "rag/team/status", token=token, timeout=15)


def list_documents(token: str) -> dict:
    return _request("GET", "rag/persisted_docs", token=token, timeout=15)
