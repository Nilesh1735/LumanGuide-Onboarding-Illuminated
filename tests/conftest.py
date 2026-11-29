"""
Test setup: the real FastAPI app and LangGraph pipeline, with the paid or
remote services replaced before the app is imported:

  * Gemini embeddings -> deterministic fake embeddings (no network)
  * DeepSeek chat     -> a small rule-based fake chat model
  * MongoDB (motor)   -> mongomock in-memory client
"""

import os
import re
import tempfile
from typing import ClassVar

import pytest

os.environ["GOOGLE_API_KEY"] = "test"
os.environ["DEEPSEEK_API_KEY"] = "test"
os.environ["TAVILY_API_KEY"] = ""
os.environ["JWT_SECRET"] = "test-secret-that-is-long-enough-for-hs256-0123456789"
os.environ["FAISS_INDEX_PATH"] = os.path.join(tempfile.mkdtemp(prefix="lumanguide-test-"), "faiss_index")

import langchain_google_genai  # noqa: E402
import langchain_openai  # noqa: E402
import motor.motor_asyncio  # noqa: E402
import mongomock_motor  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402


class FakeEmbeddings(DeterministicFakeEmbedding):
    def __init__(self, **_):
        super().__init__(size=64)


class FakeChat(BaseChatModel):
    """Answers each pipeline prompt the way the real model is asked to."""

    grade: ClassVar[str] = "yes"
    calls: ClassVar[int] = 0

    def __init__(self, **_):
        super().__init__()

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        FakeChat.calls += 1
        text = messages[-1].content if messages else ""
        if "routing agent" in text:
            out = "index"
        elif "grader assessing" in text:
            out = FakeChat.grade
        elif "optimizing search queries" in text:
            out = text.split("Original query:")[-1].strip().splitlines()[0]
        elif "Context:" in text and "User Question:" in text:
            sources = re.findall(r"\[Source:\s*(.*?)\]", text)
            out = f"Answer from context.\n\n[Source: {sources[0] if sources else 'unknown'}]"
        else:
            out = "General answer."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=out))])


langchain_google_genai.GoogleGenerativeAIEmbeddings = FakeEmbeddings
langchain_openai.ChatOpenAI = FakeChat
motor.motor_asyncio.AsyncIOMotorClient = mongomock_motor.AsyncMongoMockClient

from fastapi.testclient import TestClient  # noqa: E402

from src.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:  # runs the lifespan, which indexes data/team_config.yaml
        yield test_client


@pytest.fixture(autouse=True)
def reset_fake_model():
    FakeChat.grade = "yes"
    FakeChat.calls = 0
    yield


def make_user(client, name: str, password: str = "correct-horse-9") -> dict:
    response = client.post("/api/auth/signup", json={"username": name, "email": f"{name}@example.com", "password": password})
    assert response.status_code == 200, response.text
    login = client.post("/api/auth/login", json={"login_id": name, "password": password})
    assert login.status_code == 200, login.text
    body = login.json()
    return {"id": body["user_id"], "headers": {"Authorization": f"Bearer {body['token']}"}}


@pytest.fixture(scope="session")
def user(client):
    return make_user(client, "tester")
