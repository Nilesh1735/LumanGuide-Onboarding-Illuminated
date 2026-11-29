"""
DeepSeek chat model used by every LLM step of the LangGraph pipeline.

DeepSeek exposes an OpenAI-compatible API, so it is driven through ChatOpenAI.
The client is created on first use, so the API can start (and /health can
answer) before the key is configured; requests then fail with a clear error.
"""

import logging
import os
import threading

from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

_llm = None
_lock = threading.Lock()


def get_llm() -> ChatOpenAI:
    """Return the shared DeepSeek client, creating it on first call."""
    global _llm
    with _lock:
        if _llm is None:
            api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set.")
            logger.info("Initializing DeepSeek chat model.")
            _llm = ChatOpenAI(
                model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                api_key=api_key,
                base_url="https://api.deepseek.com/v1",
                temperature=0.3,
                max_retries=1,
                timeout=45,
            )
        return _llm
