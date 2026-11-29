"""
FastAPI entry point: python -m uvicorn src.main:app --port 8000
"""

import logging
import os

from dotenv import load_dotenv

# Load .env before any module below reads its settings (MongoDB reads them at import).
load_dotenv()
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

import asyncio  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI  # noqa: E402

from src.api.routes import router  # noqa: E402
from src.security.headers_middleware import SecurityHeadersMiddleware  # noqa: E402

logger = logging.getLogger(__name__)


def _ingest_bundled_team_config() -> None:
    """Load data/team_config.yaml into the index once, so the team navigator works out of the box."""
    from src.navigator.team_loader import DEFAULT_TEAM_CONFIG_PATH, ingest_team_config
    from src.rag.retriever_setup import get_all_documents

    if not os.path.exists(DEFAULT_TEAM_CONFIG_PATH):
        logger.info("No team config at %s; the team navigator starts empty.", DEFAULT_TEAM_CONFIG_PATH)
        return
    if any((d.metadata or {}).get("doc_type") == "team_profile" for d in get_all_documents()):
        logger.info("Team profiles already indexed; skipping the bundled team config.")
        return
    count = ingest_team_config(tenant_id="default_tenant")
    logger.info("Indexed %d team profile documents.", count)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await asyncio.to_thread(_ingest_bundled_team_config)
    except Exception as exc:  # non-fatal: the navigator stays empty until a config is uploaded
        logger.warning("Skipped loading the bundled team config: %s", exc)
    yield


app = FastAPI(title="LumanGuide API", lifespan=lifespan)
app.add_middleware(SecurityHeadersMiddleware)
app.include_router(router, prefix="/api")


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/")
async def root():
    return {"message": "LumanGuide API is running"}
