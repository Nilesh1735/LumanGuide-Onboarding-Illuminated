import re
import uuid

import streamlit as st

from utils import api_client
from utils.theme import ICON_PATH, apply_theme, brand

st.set_page_config(
    page_title="LumanGuide · Onboarding answers from your own docs",
    page_icon=str(ICON_PATH),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Signed-in visitors go straight to the workspace.
if st.session_state.get("jwt_token"):
    st.switch_page("pages/Chat.py")

apply_theme("landing")

CHECK = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 6 9 17l-5-5"/></svg>'
)
FEATURES = [
    ("Ask your documents", "Upload PDFs and text files. Answers name the file they came from, and you can open the passages used."),
    ("Find the right person", "The team navigator reads your team config and points you to the owner or subject-matter expert."),
    ("Search the web when it has to", "Questions about recent events go to web search instead of being guessed."),
]
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def start_session(token: str, username: str) -> None:
    st.session_state["jwt_token"] = token
    st.session_state["username"] = username
    st.session_state["chat_id"] = uuid.uuid4().hex
    st.session_state["messages"] = []
    st.switch_page("pages/Chat.py")


brand()
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    features = "".join(
        f'<li>{CHECK}<div><div class="t">{title}</div><div class="d">{body}</div></div></li>'
        for title, body in FEATURES
    )
    online = api_client.backend_online()
    status = (
        '<span class="lg-status"><span class="lg-dot"></span>Backend connected</span>'
        if online
        else f'<span class="lg-status"><span class="lg-dot off"></span>Can\'t reach the backend at {api_client.BASE_URL}</span>'
    )
    st.markdown(
        f"""
        <h1 class="lg-h1">Onboarding answers, <span class="lg-soft">grounded in your own docs.</span></h1>
        <p class="lg-lead">LumanGuide searches your runbooks and design docs, tells you who owns what,
        and shows the sources behind every answer.</p>
        <ul class="lg-features">{features}</ul>
        {status}
        """,
        unsafe_allow_html=True,
    )

with right:
    st.markdown('<div class="lg-auth-gap"></div>', unsafe_allow_html=True)
    if flash := st.session_state.pop("flash", None):
        st.info(flash)
    with st.container(border=True):
        login_tab, signup_tab = st.tabs(["Log in", "Create account"])

        with login_tab:
            with st.form("login", border=False):
                login_id = st.text_input("Email or username", autocomplete="username")
                password = st.text_input("Password", type="password", autocomplete="current-password")
                log_in = st.form_submit_button("Log in", type="primary", width="stretch")
            if log_in:
                if not login_id.strip() or not password:
                    st.error("Enter your email or username and your password.")
                else:
                    with st.spinner("Signing in…"):
                        result = api_client.login(login_id.strip(), password)
                    if result["ok"]:
                        start_session(result["data"]["token"], login_id.strip())
                    else:
                        st.error(result["error"])

        with signup_tab:
            with st.form("signup", border=False):
                new_username = st.text_input("Username", autocomplete="username", help="3–32 letters, numbers, dots, dashes or underscores.")
                new_email = st.text_input("Email", autocomplete="email")
                new_password = st.text_input("Password", type="password", autocomplete="new-password", help="At least 8 characters.")
                create = st.form_submit_button("Create account", type="primary", width="stretch")
            if create:
                username = new_username.strip()
                email = new_email.strip()
                if not USERNAME_RE.match(username):
                    st.error("Usernames need 3–32 letters, numbers, dots, dashes or underscores.")
                elif not EMAIL_RE.match(email):
                    st.error("Enter a valid email address.")
                elif len(new_password) < 8:
                    st.error("Use a password with at least 8 characters.")
                else:
                    with st.spinner("Creating your account…"):
                        created = api_client.signup(username, email, new_password)
                        signed_in = api_client.login(username, new_password) if created["ok"] else None
                    if not created["ok"]:
                        st.error(created["error"])
                    elif signed_in and signed_in["ok"]:
                        start_session(signed_in["data"]["token"], username)
                    else:
                        st.success("Account created. Log in to continue.")
