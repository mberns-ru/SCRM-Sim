"""The chat assistant's Streamlit layout: a sidebar button on every page opens a side drawer where visitors
ask questions about the project. Answers are grounded in the technical reference (assistant/) and cite
the sections they use, with links to the pages."""

import os

import streamlit as st

import ui
from assistant import chat
from assistant.retrieval import CHUNKS_FILE, Retriever, load_chunks
from risk import simulator as sim

HISTORY = "chat_history"
SOURCES_SHOWN = 6

# Starter questions: a few for every page, then the page's own.
GENERAL = [
    "What is the bottom line of this analysis?",
    "Which mitigation helps most, and by how much?",
]
PAGE_QUESTIONS = {
    "pages/3_Problem.py": ["Why is SUP_INT the key risk?"],
    "pages/4_Data.py": ["Which supplier was disrupted the most in the history?"],
    "pages/8_Data_Generation.py": ["Which risk drivers are real public data?", "How was the GDACS hazard radius chosen?"],
    "pages/5_Approaches.py": ["Why a Bayesian network and a Monte Carlo simulation?"],
    "pages/6_Bayesian_Network.py": ["How well does the Bayesian network match the ground truth?",
                                    "Which driver moves the disruption chance most?"],
    "pages/7_Monte_Carlo.py": ["What do VaR and CVaR mean here?", "What happens if SUP_INT is down for 6 weeks?"],
    "pages/9_Simulator.py": ["How does the simulator choose a recommendation?",
                             "Why is safety stock recommended first for the excipient failure?"],
    "pages/10_Executive_Summary.py": ["How far can these results be trusted?"],
    "pages/1_Personal_Bio.py": ["What is Madeline's background?"],
    "pages/2_Workflow.py": ["How was Claude Code used to build this?"],
}


@st.cache_resource(show_spinner=False)
def _retriever(mtime: int) -> Retriever:
    return Retriever(load_chunks())


def retriever() -> Retriever:
    return _retriever(CHUNKS_FILE.stat().st_mtime_ns)


def secret(name: str) -> str | None:
    """A setting from .streamlit/secrets.toml, or else the environment."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml
        value = None
    return value or os.environ.get(name)


def api_key() -> str | None:
    return secret("ANTHROPIC_API_KEY")


def _unlock() -> None:
    ss = st.session_state
    ss["chat_attempts"] = ss.get("chat_attempts", 0) + 1
    if chat.password_ok(ss.get("chat_password", ""), secret("CHAT_PASSWORD")):
        ss["chat_unlocked"] = True
    ss["chat_password"] = ""


def password_gate() -> bool:
    """True once this session has entered the chat password. The assistant spends API credits, so it is
    for the hiring team only; the rest of the dashboard stays open."""
    ss = st.session_state
    if ss.get("chat_unlocked"):
        return True
    if not secret("CHAT_PASSWORD"):
        st.info("The assistant is locked: set `CHAT_PASSWORD` in `.streamlit/secrets.toml` to enable it.",
                icon=":material/lock:")
        return False
    st.markdown(":material/lock: **The assistant is available to the hiring team.** Enter the password you "
                "received to ask questions about the analysis.")
    attempts = ss.get("chat_attempts", 0)
    if attempts >= chat.MAX_PASSWORD_ATTEMPTS:
        st.error("Too many attempts. Reload the page to try again.", icon=":material/block:")
        return False
    with st.form("chat_login", border=False):
        st.text_input("Password", type="password", key="chat_password")
        st.form_submit_button("Unlock", icon=":material/lock_open:", type="primary", on_click=_unlock)
    if attempts:
        st.error("That password is not right.", icon=":material/error:")
    return False


@st.cache_resource(show_spinner=False)
def _client(key: str):
    import anthropic

    return anthropic.Anthropic(api_key=key)


def page_context(page_path: str) -> str:
    """The page the reader is on, plus the settings they have chosen there, in plain words."""
    title, summary = next(((t, s) for p, t, s in ui.PAGES if p == page_path), ("", ""))
    parts = [f"{title} ({summary})"] if title else []
    ss = st.session_state
    if page_path == "pages/9_Simulator.py":
        if ss.get("sim_mode") == "Custom":
            parts.append("Scenario: a custom threat built with the manual controls.")
        elif ss.get("sim_threat") in sim.THREAT_BY_KEY:
            key = ss["sim_threat"]
            applied = ss.get("sim_plans", {}).get(key, [])
            parts.append(f"Selected threat: {sim.THREAT_BY_KEY[key].name}. Mitigations applied: "
                         f"{', '.join(applied) or 'none'}.")
        if ss.get("sim_week"):
            parts.append(f"Map shows week {ss['sim_week']} of the forecast year.")
    elif page_path == "pages/7_Monte_Carlo.py" and ss.get("shocked"):
        parts.append(f"Geopolitical risk held high for: {', '.join(ss['shocked'])}.")
    elif page_path == "pages/6_Bayesian_Network.py" and ss.get("pessimistic") is not None:
        parts.append(f"Pessimistic forecast scenario for: {', '.join(ss['pessimistic']) or 'no supplier'}.")
    return " ".join(parts)


def _sources(chunks) -> None:
    if not chunks:
        return
    with st.expander(f"Sources ({len(chunks)})", type="compact", icon=":material/menu_book:"):
        for n, c in enumerate(chunks[:SOURCES_SHOWN], 1):
            if c.page:
                st.page_link(c.page, label=f"[{n}] {c.page_title} › {c.title}", icon=":material/arrow_forward:")
            else:
                st.markdown(f"[{n}] {c.page_title} › {c.title}")


def _replay(history: list[chat.Turn]) -> None:
    for turn in history:
        with st.chat_message(turn.role):
            st.markdown(turn.content)
            if turn.role == "assistant":
                _sources(turn.sources)


def _clear() -> None:
    st.session_state[HISTORY] = []
    st.session_state.pop("chat_suggestion", None)


@st.dialog("Ask about this project", width="medium", position="right", icon=":material/forum:")
def chat_drawer(page_path: str) -> None:
    key = api_key()
    if not key:
        st.info(
            "The assistant needs an Anthropic API key. Add `ANTHROPIC_API_KEY` to `.streamlit/secrets.toml` "
            "(or set it as an environment variable) and reload.",
            icon=":material/key:",
        )
        return
    if not password_gate():
        return

    history: list[chat.Turn] = st.session_state.setdefault(HISTORY, [])
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            "Answers come from the project's technical reference, generated from the live models, and cite the "
            "sections they use. Product X and its network are fictional."
        )
        if history:
            st.button("Clear", icon=":material/delete_sweep:", type="tertiary", key="chat_clear", on_click=_clear)

    conversation = st.container()  # above the input, so the input stays at the bottom of the drawer
    question = st.chat_input("Ask a question about the analysis", submit_mode="disable", key="chat_input")
    if not history:
        suggestions = conversation.empty()
        picked = suggestions.pills("Try asking", PAGE_QUESTIONS.get(page_path, []) + GENERAL,
                                   label_visibility="collapsed", key="chat_suggestion")
        if picked and not question:
            question = picked
        if question:
            suggestions.empty()
    with conversation:
        _replay(history)
    if not question:
        return

    with conversation.chat_message("user"):
        st.markdown(question)
    with conversation.chat_message("assistant"):
        query = chat.retrieval_query(history, question)
        chunks = chat.with_candidate_sections(question, retriever().search(query, page=page_path),
                                              retriever().chunks)
        with st.status(":shimmer[Searching the technical reference]", type="compact") as status:
            st.markdown("\n".join(f"- {c.page_title} › {c.title}" for c in chunks))
            status.update(label=f"Read {len(chunks)} sections of the technical reference", state="complete")
        answer = chat.Answer(chunks)
        try:
            st.write_stream(chat.stream_answer(_client(key), history, question, chunks,
                                               page_context(page_path), answer))
        except Exception as e:  # network, auth or rate-limit problems: say so, keep the conversation
            st.error(f"The assistant could not answer just now ({type(e).__name__}). Please try again.",
                     icon=":material/error:")
            return
        _sources(answer.cited)

    history += [chat.Turn("user", question), chat.Turn("assistant", answer.text, answer.cited)]


def launcher(page_path: str) -> None:
    """The sidebar button that opens the assistant; call once per run from app.py."""
    with st.sidebar:
        if st.button("Ask about this project", icon=":material/forum:", type="primary", width="stretch",
                     key="chat_open", help="Questions about the data, models, results or author, answered "
                                           "from the project's technical reference with sources."):
            chat_drawer(page_path)
