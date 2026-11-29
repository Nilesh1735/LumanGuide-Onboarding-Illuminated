<div align="center">
<a href="https://github.com/Nilesh1735/LumanGuide-Onboarding-Illuminated">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:10b981,100:059669&height=120&section=header" width="100%" />
</a>
</div>

# LumanGuide - Onboarding, Illuminated

<div align="center">
<p>An onboarding assistant that answers questions from your own documents, points you to the right person on the team, and shows the sources behind every answer.</p>

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
<img src="https://img.shields.io/badge/LangGraph-35495E?style=for-the-badge&logo=langchain&logoColor=white" alt="LangGraph" />
<img src="https://img.shields.io/badge/FAISS-222222?style=for-the-badge&logo=facebook&logoColor=white" alt="FAISS" />
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
<img src="https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white" alt="MongoDB" />

</div>

## Overview

New engineers spend their first weeks asking the same questions: where is the runbook, how does this service deploy, who owns that code. LumanGuide answers them from material your team already has.

A LangGraph pipeline decides how to answer each question:

- **Your documents.** PDFs, text and Markdown files are split, embedded with Google Gemini and stored in a FAISS index. Answers cite the file they came from, and the passages used are shown under each answer.
- **Your team.** A `team_config.yaml` roster is indexed alongside the documents, so questions like "who owns the payment gateway?" go to the right person.
- **The web.** Questions about recent events go to Tavily web search instead of being guessed.
- **The model alone.** Greetings and general questions go straight to the model.

DeepSeek (through its OpenAI-compatible API) handles routing, relevance grading, query rewriting and the final answer.

## Tech stack

| Layer | Technology |
|---|---|
| Pipeline | LangGraph, LangChain, DeepSeek chat, Google Gemini embeddings, FAISS, Tavily |
| API | FastAPI, Pydantic, MongoDB (Motor), JWT + bcrypt |
| Frontend | Streamlit (light and dark themes) |
| Quality | pytest, pip-audit in GitHub Actions |

## How a question is answered

```text
Streamlit app ──HTTPS + JWT──> FastAPI  /api/rag/query
                                  │
                                  ▼
                 ┌──────────── LangGraph ────────────┐
                 │ guardrail ── blocks prompt         │
                 │    │         injection attempts    │
                 │    ▼                               │
                 │ classify ─┬─> retriever ─┐         │
                 │           ├─> team nav  ─┤         │
                 │           │              ▼         │
                 │           │      grade ── rewrite  │
                 │           │        │   (at most 2) │
                 │           ├─> web search           │
                 │           │        ▼               │
                 │           │     generate           │
                 │           └─> general model        │
                 └────────────────────────────────────┘
                                  │
            MongoDB: users and per-user chat history · FAISS: documents and team roster
```

## Security

- **Sign-in required.** Every `/api/rag` endpoint needs a JWT from `/api/auth/login`. Tokens expire (12 hours by default) and chat history is stored per user.
- **Prompt-injection guardrail.** A pattern-based node runs before classification and stops known injection phrasings.
- **Secret redaction.** Uploaded documents are scanned for credentials (AWS keys, tokens, private-key headers and more) and the matches are replaced with `[REDACTED_SECRET]` before anything is embedded.
- **Upload limits.** Only `.pdf`, `.txt` and `.md` files are accepted for documents (`.yaml` for the team roster), up to 10 MB each.
- **Security headers.** API responses carry CSP, HSTS, X-Frame-Options and related headers.

## Project structure

```text
LumanGuide/
├── data/
│   └── team_config.yaml         # Team roster for the navigator (indexed on startup)
├── src/
│   ├── main.py                  # FastAPI app, startup, middleware
│   ├── api/
│   │   ├── auth.py              # Sign-up, login, JWT verification
│   │   └── routes.py            # /api/rag endpoints
│   ├── config/
│   │   ├── prompts.yaml         # Prompts for routing, grading, rewriting and answers
│   │   └── settings.py          # Prompt loader
│   ├── db/mongo_client.py       # MongoDB client
│   ├── llms/openai.py           # DeepSeek chat model
│   ├── memory/chat_history_mongo.py
│   ├── models/                  # Request and graph state models
│   ├── navigator/team_loader.py # team_config.yaml -> documents
│   ├── rag/
│   │   ├── graph_builder.py     # The LangGraph pipeline
│   │   ├── guardrail_node.py    # Prompt-injection checks
│   │   ├── retriever_setup.py   # FAISS index and Gemini embeddings
│   │   └── document_upload.py   # Text extraction, redaction, chunking
│   ├── security/
│   │   ├── headers_middleware.py
│   │   └── secret_scanner.py
│   └── tools/graph_tools.py     # Routing between graph nodes
├── streamlit_app/
│   ├── Home.py                  # Landing page and sign-in
│   ├── pages/Chat.py            # Workspace: chat, uploads, team
│   └── utils/                   # API client and theme
├── tests/                       # pytest suite (no API keys needed)
├── .env.example
├── requirements.txt             # Pinned runtime dependencies
└── requirements-dev.txt         # Adds pytest and test doubles
```

## Getting started

You need Python 3.12, a MongoDB connection string (local or Atlas), and API keys for DeepSeek and Google Gemini. Tavily is optional.

1. **Clone and install**
   ```bash
   git clone https://github.com/Nilesh1735/LumanGuide-Onboarding-Illuminated.git
   cd LumanGuide-Onboarding-Illuminated
   python -m venv venv
   ```
   Activate the environment (`.\venv\Scripts\Activate.ps1` on Windows, `source venv/bin/activate` elsewhere), then:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure.** Copy `.env.example` to `.env` and fill in the keys. Set `JWT_SECRET` to a long random string; without it, everyone is signed out whenever the API restarts.

3. **Run the API** (first terminal)
   ```bash
   python -m uvicorn src.main:app --reload --port 8000
   ```
   On first start it indexes `data/team_config.yaml` so the team navigator works straight away.

4. **Run the app** (second terminal)
   ```bash
   python -m streamlit run streamlit_app/Home.py
   ```
   Open http://localhost:8501, create an account and start asking questions. If the API runs elsewhere, set `BACKEND_URL`.

## Tests

The suite runs the real FastAPI app and LangGraph pipeline. Only the paid services and MongoDB are swapped for local stand-ins, so no keys are needed.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

It covers sign-up and login, token expiry, per-user chat history, the guardrail, the cap on query rewrites, source citations, upload limits and secret redaction. GitHub Actions runs it on every push, along with `pip-audit`.

## Connect With Me

<div align="center">
<a href="https://www.linkedin.com/in/nilesh-raj-nr1735/">
<img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" />
</a>
<a href="mailto:nileshraj1735@gmail.com">
<img src="https://img.shields.io/badge/Email-Contact-D14836?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" />
</a>
</div>

<br>

<div align="center">
<a href="https://github.com/Nilesh1735">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:10b981,100:059669&height=120&section=footer" width="100%" />
</a>
</div>
