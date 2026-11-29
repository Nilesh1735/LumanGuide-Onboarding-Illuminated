"""
Sign-up, login and token verification.

Users live in MongoDB. Login returns a signed JWT (HS256) that expires; every
/api/rag route requires it via ``get_current_user_id``.
"""

import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

from src.db.mongo_client import db

auth_router = APIRouter()
logger = logging.getLogger(__name__)

JWT_ALGORITHM = "HS256"
TOKEN_TTL = timedelta(minutes=int(os.getenv("JWT_EXPIRES_MINUTES", "720")))
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_bearer = HTTPBearer(auto_error=False)
_fallback_secret = None


def _jwt_secret() -> str:
    """JWT_SECRET from the environment, or a random per-process secret (tokens then reset on restart)."""
    global _fallback_secret
    secret = os.getenv("JWT_SECRET", "").strip()
    if secret:
        return secret
    if _fallback_secret is None:
        logger.warning("JWT_SECRET is not set; using a random secret. Sessions will end when the server restarts.")
        _fallback_secret = secrets.token_urlsafe(48)
    return _fallback_secret


class UserSignup(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    email: str = Field(max_length=254)
    password: str = Field(min_length=8)

    @field_validator("email")
    @classmethod
    def _valid_email(cls, value: str) -> str:
        if not _EMAIL_RE.match(value):
            raise ValueError("Enter a valid email address.")
        return value.lower()

    @field_validator("password")
    @classmethod
    def _bcrypt_limit(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Passwords can be at most 72 bytes long.")
        return value


class UserLogin(BaseModel):
    login_id: str  # username or email
    password: str


def create_token(user_id: str) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": user_id, "iat": now, "exp": now + TOKEN_TTL}, _jwt_secret(), algorithm=JWT_ALGORITHM)


async def get_current_user_id(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    """FastAPI dependency: the user id from a valid bearer token, otherwise 401."""
    if credentials is None:
        raise HTTPException(status_code=401, detail="Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(
            credentials.credentials,
            _jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "exp"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Your session has expired. Sign in again.")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid session. Sign in again.")
    return str(payload["sub"])


@auth_router.post("/auth/signup")
async def signup(user: UserSignup):
    """Create a new user account."""
    try:
        existing = await db.users.find_one({"$or": [{"username": user.username}, {"email": user.email}]})
        if existing:
            raise HTTPException(status_code=400, detail="That username or email is already registered.")
        hashed = bcrypt.hashpw(user.password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        result = await db.users.insert_one({"username": user.username, "email": user.email, "hashed_password": hashed})
    except HTTPException:
        raise
    except Exception:
        logger.exception("Signup failed.")
        raise HTTPException(status_code=503, detail="Couldn't create the account right now. Please try again.")
    return {"ok": True, "message": "User created successfully", "user_id": str(result.inserted_id)}


@auth_router.post("/auth/login")
async def login(user: UserLogin):
    """Verify credentials and issue a session token."""
    login_id = user.login_id.strip()
    try:
        db_user = await db.users.find_one(
            {"$or": [{"username": login_id}, {"email": login_id}, {"email": login_id.lower()}]}
        )
    except Exception:
        logger.exception("Login lookup failed.")
        raise HTTPException(status_code=503, detail="Couldn't reach the user database. Please try again.")

    hashed = (db_user or {}).get("hashed_password")
    if not hashed or not bcrypt.checkpw(user.password.encode("utf-8")[:72], hashed.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid credentials. Access denied.")

    user_id = str(db_user["_id"])
    return {"ok": True, "token": create_token(user_id), "user_id": user_id}
