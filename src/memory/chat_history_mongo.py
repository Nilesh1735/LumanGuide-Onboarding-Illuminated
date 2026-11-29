"""
Chat history stored in MongoDB, with an in-memory fallback when the database
is unreachable (useful in local development).
"""

import logging
from datetime import datetime, timezone
from typing import List

from langchain_core.messages import BaseMessage, messages_from_dict

from src.db.mongo_client import db

logger = logging.getLogger(__name__)

_IN_MEMORY_STORE: dict[str, list[dict]] = {}
collection = db["chat_history"]


class MongoDBChatMessageHistory:
    """History for one conversation. ``session_id`` must already be scoped to the user."""

    def __init__(self, session_id: str):
        self.session_id = session_id

    async def add_message(self, message: BaseMessage) -> None:
        doc = {
            "session_id": self.session_id,
            "type": message.type,
            "content": message.content,
            "additional_kwargs": message.additional_kwargs,
            "timestamp": datetime.now(timezone.utc),
        }
        try:
            await collection.insert_one(doc)
        except Exception:
            logger.warning("MongoDB unavailable; keeping chat history in memory.")
            _IN_MEMORY_STORE.setdefault(self.session_id, []).append(doc)

    async def get_messages(self, limit: int = 12) -> List[BaseMessage]:
        """Return the most recent ``limit`` messages, oldest first."""
        try:
            cursor = collection.find({"session_id": self.session_id}).sort("timestamp", -1).limit(limit)
            docs = list(reversed(await cursor.to_list(length=limit)))
        except Exception:
            docs = _IN_MEMORY_STORE.get(self.session_id, [])[-limit:]
        return messages_from_dict(
            [
                {"type": d["type"], "data": {"content": d["content"], "additional_kwargs": d.get("additional_kwargs", {})}}
                for d in docs
            ]
        )

    async def clear(self) -> None:
        try:
            await collection.delete_many({"session_id": self.session_id})
        except Exception:
            _IN_MEMORY_STORE.pop(self.session_id, None)


class ChatHistory:
    @classmethod
    def for_user(cls, user_id: str, session_id: str) -> MongoDBChatMessageHistory:
        """History keyed by the authenticated user, so one user can never read another's."""
        return MongoDBChatMessageHistory(f"{user_id}:{session_id}")
