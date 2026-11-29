import html
import re
import uuid
from collections import Counter

import streamlit as st

from utils import api_client
from utils.theme import ICON_PATH, apply_theme, brand

st.set_page_config(
    page_title="LumanGuide · Workspace",
    page_icon=str(ICON_PATH),
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, tucked away on phones
)

if not st.session_state.get("jwt_token"):
    st.switch_page("Home.py")

apply_theme("chat")

TOKEN = st.session_state["jwt_token"]
st.session_state.setdefault("chat_id", uuid.uuid4().hex)
st.session_state.setdefault("messages", [])

SOURCE_TAG = re.compile(r"\[Source:\s*(.*?)\]")
SUGGESTIONS = [
    ("Find an owner", "Who owns the payment gateway?"),
    ("Summarize a document", "Summarize my latest upload"),
    ("Search the web", "What's new in LangGraph?"),
]
AVATARS = {"user": ":material/person:", "assistant": str(ICON_PATH)}


def sign_out(message: str | None = None) -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if message:
        st.session_state["flash"] = message
    st.switch_page("Home.py")


def check_session(result: dict) -> dict:
    """An expired or invalid token ends the session instead of failing every request."""
    if not result["ok"] and result.get("status") == 401:
        sign_out("Your session expired. Please log in again.")
    return result


@st.cache_data(ttl=30, show_spinner=False)
def load_team(token: str) -> dict:
    return api_client.team_status(token)


@st.cache_data(ttl=30, show_spinner=False)
def load_documents(token: str) -> dict:
    return api_client.list_documents(token)


def source_label(metadata: dict) -> str:
    if metadata.get("source"):
        return metadata["source"]
    # Team profiles carry no file name; answers cite them as team_config.yaml.
    return "team_config.yaml" if metadata.get("doc_type") == "team_profile" else "untitled"


def refresh_sidebar_data() -> None:
    load_team.clear()
    load_documents.clear()


# --- Sidebar -----------------------------------------------------------------

with st.sidebar:
    brand()
    st.caption(f"Signed in as **{st.session_state.get('username', 'you')}**")
    new_chat_col, sign_out_col = st.columns(2)
    if new_chat_col.button("New chat", width="stretch"):
        st.session_state["messages"] = []
        st.session_state["chat_id"] = uuid.uuid4().hex
        st.rerun()
    if sign_out_col.button("Sign out", width="stretch"):
        sign_out()

    st.divider()
    st.markdown('<p class="lg-side-label">Add to the knowledge base</p>', unsafe_allow_html=True)
    with st.form("upload", clear_on_submit=True, border=False):
        uploaded = st.file_uploader(
            "Document",
            type=["pdf", "txt", "md", "yaml", "yml"],
            help="PDF, text or Markdown files are indexed for search. A team_config.yaml updates the team navigator.",
        )
        description = st.text_input("Description (optional)", max_chars=300, placeholder="e.g. Payments on-call runbook")
        submitted = st.form_submit_button("Add to knowledge base", width="stretch")
    if submitted:
        if uploaded is None:
            st.warning("Choose a file first.")
        else:
            is_team_config = uploaded.name.lower().endswith((".yaml", ".yml"))
            with st.spinner(f"Indexing {uploaded.name}…"):
                if is_team_config:
                    result = check_session(api_client.upload_team_config(uploaded, TOKEN))
                else:
                    label = description.strip() or uploaded.name
                    result = check_session(api_client.upload_document(uploaded, label, TOKEN))
            if result["ok"]:
                refresh_sidebar_data()
                st.success(f"Indexed {uploaded.name}.")
            else:
                st.error(f"Couldn't index {uploaded.name}: {result['error']}")

    st.divider()
    st.markdown('<p class="lg-side-label">Indexed sources</p>', unsafe_allow_html=True)
    docs = check_session(load_documents(TOKEN))
    if docs["ok"]:
        sources = Counter(source_label(d.get("metadata") or {}) for d in docs["data"].get("documents", []))
        if sources:
            for name, chunks in sources.most_common():
                st.caption(f"{name} · {chunks} {'passage' if chunks == 1 else 'passages'}")
        else:
            st.caption("Nothing indexed yet. Upload a document to get started.")
    else:
        st.caption(f"Couldn't load sources: {docs['error']}")

    st.divider()
    st.markdown('<p class="lg-side-label">Team</p>', unsafe_allow_html=True)
    team = check_session(load_team(TOKEN))
    members = team["data"].get("members", []) if team["ok"] else []
    if members:
        st.caption("Ask the navigator about someone:")
        for name in members:
            if st.button(name, key=f"member_{name}", width="stretch"):
                st.session_state["pending_prompt"] = f"Who is {name} and what do they work on?"
                st.rerun()
    elif team["ok"]:
        st.caption("No team loaded. Upload a team_config.yaml to enable the navigator.")
    else:
        st.caption(f"Couldn't load the team: {team['error']}")


# --- Conversation --------------------------------------------------------------

def render_answer(message: dict) -> None:
    if message.get("error"):
        st.error(message["content"])
        return
    st.markdown(message["content"])
    if message.get("sources"):
        pills = "".join(f'<span class="lg-pill">{html.escape(s)}</span>' for s in message["sources"])
        st.markdown(f'<div class="lg-sources">{pills}</div>', unsafe_allow_html=True)
    context = message.get("context") or []
    if context:
        with st.expander(f"Sources ({len(context)} passages)"):
            for i, chunk in enumerate(context):
                if i:
                    st.divider()
                st.caption(chunk.get("source", "unknown"))
                st.markdown(chunk.get("snippet", ""))


messages = st.session_state["messages"]
prompt = st.chat_input("Ask about your docs, code or team…")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if not messages and not prompt:
    st.markdown(
        '<div class="lg-empty"><h2>What do you want to know?</h2>'
        "<p>Ask about your documents, find who owns something, or search the web.</p></div>",
        unsafe_allow_html=True,
    )
    for column, (label, text) in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
        with column:
            if st.button(f"**{label}**  \n{text}", key=f"suggest_{label}", width="stretch"):
                st.session_state["pending_prompt"] = text
                st.rerun()

for message in messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message["role"] == "assistant":
            render_answer(message)
        else:
            st.markdown(message["content"])

if prompt:
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Searching your knowledge base…"):
            result = check_session(api_client.ask(prompt, st.session_state["chat_id"], TOKEN))
        if result["ok"]:
            content = result["content"] or "No answer was returned."
            reply = {
                "role": "assistant",
                "content": SOURCE_TAG.sub("", content).strip(),
                "sources": list(dict.fromkeys(SOURCE_TAG.findall(content))),
                "context": result.get("context", []),
            }
        else:
            reply = {"role": "assistant", "content": f"Couldn't get an answer: {result['error']}", "error": True}
        render_answer(reply)
    messages.append(reply)
