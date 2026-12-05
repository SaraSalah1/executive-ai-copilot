from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import streamlit as st
from pypdf import PdfReader

from src.executive_copilot.documents import ingest_pdfs
from src.executive_copilot.graph import answer_question
from src.executive_copilot.settings import GROQ_API_KEY, PDF_DIR
from src.executive_copilot.vectorstore import get_vector_store

st.set_page_config(page_title="Executive AI Copilot", page_icon="◈", layout="wide", initial_sidebar_state="expanded")


def configured_groq_api_key() -> str:
    """Read a host-managed Streamlit secret, falling back to local .env."""
    try:
        cloud_secret = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        cloud_secret = ""
    return str(cloud_secret or GROQ_API_KEY).strip()


GROQ_API_KEY_FOR_APP = configured_groq_api_key()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid4().hex
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = uuid4().hex
if "conversations" not in st.session_state:
    st.session_state.conversations = []


def save_current_conversation() -> None:
    messages = st.session_state.messages
    if not messages:
        return
    first_question = next((item["content"] for item in messages if item["role"] == "user"), "New conversation")
    conversations = [item for item in st.session_state.conversations if item["id"] != st.session_state.conversation_id]
    conversations.append({
        "id": st.session_state.conversation_id,
        "title": first_question[:48] + ("…" if len(first_question) > 48 else ""),
        "messages": list(messages),
        "latest_result": st.session_state.latest_result,
    })
    st.session_state.conversations = conversations
dark = st.session_state.get("dark_mode", False)
background = "#101827" if dark else "#f8fafc"
surface = "#172338" if dark else "#ffffff"
text_color = "#f1f5f9" if dark else "#101827"
muted = "#bac7d8" if dark else "#40516b"
border = "#34445d" if dark else "#cfdae8"
subtle = "#1d2b42" if dark else "#eff6ff"
accent = "#93c5fd" if dark else "#2563eb"
success = "#6ee7b7" if dark else "#0f766e"
warning = "#fbbf24" if dark else "#b45309"
card_border = "#3b82f6" if dark else "#bfdbfe"
input_background = "#111c2e" if dark else "#ffffff"
widget_border = "#43536c" if dark else "#cbd5e1"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{{font-family:Inter,Arial,sans-serif}}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{{background:{background};color:{text_color}}}
[data-testid="stAppViewContainer"]{{overflow-x:hidden}}
[data-testid="stMainBlockContainer"]{{width:100%;max-width:1100px;padding:1.5rem clamp(1rem,3vw,3rem) 3rem;color:{text_color}}}
[data-testid="stHeader"]{{background:transparent}}
[data-testid="stToolbarActions"]{{display:none!important}}
[data-testid="stSidebar"]{{background:#101827}}
[data-testid="stSidebar"] *{{color:#f1f5f9}}
[data-testid="stFileUploader"] section{{background:{surface};border:1px solid {widget_border};color:{text_color}}}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{{background:#1d2b42;border-color:#34445d}}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stChatInput"] textarea{{background:{input_background};color:{text_color};border-color:{widget_border}}}
[data-testid="stTextInput"] input::placeholder,[data-testid="stTextArea"] textarea::placeholder,[data-testid="stChatInput"] textarea::placeholder{{color:{muted};opacity:1}}
[data-testid="stBottom"], [data-testid="stBottom"] > div, .stChatFloatingInputContainer{{background:{background}!important}}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb="textarea"], [data-testid="stChatInput"] [data-baseweb="textarea"] > div{{background:{surface}!important;border-color:{widget_border}}}
[data-testid="stChatInput"] textarea{{background:{input_background}!important;color:{text_color}!important}}
[data-testid="stChatInput"] button{{background:#2563eb!important;color:#fff!important;border:0}}
[data-testid="stChatInput"] button:hover{{background:#1d4ed8!important;color:#fff!important}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div{{background:{input_background};color:{text_color};border-color:{widget_border}}}
[data-testid="stExpander"],[data-testid="stAlert"]{{background:{surface};border-color:{border};color:{text_color}}}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p{{color:{text_color}}}
[data-testid="stCaptionContainer"]{{color:{muted}}}
a{{color:{accent}}}
.brand{{font-weight:800;line-height:1.2;font-size:1.04rem;letter-spacing:.02em;margin:.35rem 0 1rem}}
.brand span{{color:#93c5fd}}.crumb{{font-size:.83rem;color:{muted};margin:.25rem 0 1.4rem}}
.welcome{{max-width:720px;margin:12vh auto 2rem;text-align:center}}
.welcome h1{{font-size:2rem;font-weight:750;margin:0 0 .6rem}}
.welcome p{{font-size:1.02rem;line-height:1.5}}
.hero{{padding:2rem 2.2rem;border-radius:18px;color:white;background:#101827;margin:.3rem 0 1.35rem}}
.hero h1{{font-size:2.15rem;font-weight:800;color:white;margin:0 0 .5rem}}.hero p{{color:#dbe4f0;font-size:1.02rem;margin:0;max-width:820px}}
.eyebrow{{color:{accent};text-transform:uppercase;letter-spacing:.12em;font-size:.72rem;font-weight:800;margin-bottom:.45rem}}
.tile{{background:{surface};border:1px solid {border};border-radius:14px;padding:1rem 1.1rem;min-height:92px;color:{text_color}}}
.tile-blue{{background:{subtle};border:1px solid {card_border};border-radius:14px;padding:1rem 1.1rem;min-height:92px;color:{text_color}}}
.tile-title{{font-size:1rem;font-weight:700;margin-bottom:.3rem}}.tile-copy{{font-size:.87rem;color:{muted};line-height:1.45}}
.stat{{font-size:1.15rem;font-weight:800;color:{text_color};margin-top:.25rem}}
.status-ok{{color:{success};font-weight:700}}.status-warn{{color:{warning};font-weight:700}}
div[data-testid="stChatMessage"]{{background:{surface};border:1px solid {border};border-radius:14px}}
div.stButton>button[kind="primary"]{{background:#2563eb;border-color:#2563eb}}
div.stButton>button{{border-radius:9px;background:{surface};border-color:{widget_border};color:{text_color}}}
div.stButton>button[kind="primary"]{{background:#2563eb;border-color:#2563eb;color:#ffffff}}
.workflow-progress{{padding:.65rem .8rem;border:1px solid {border};border-radius:12px;background:{surface};margin:.5rem 0}}
.workflow-progress-title{{font-size:.78rem;color:{muted};font-weight:700;margin-bottom:.35rem}}
.workflow-step{{font-size:.8rem;line-height:1.4;color:{text_color};overflow-wrap:anywhere}}
@media(max-width:900px){{
  [data-testid="stMainBlockContainer"]{{padding:1.1rem 1rem 2rem}}
  .hero{{padding:1.5rem}}
  .hero h1{{font-size:1.8rem}}
  .welcome{{margin:8vh auto 1.5rem}}
  [data-testid="stHorizontalBlock"]{{flex-wrap:wrap;gap:.75rem}}
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{{min-width:calc(50% - .5rem)!important;flex:1 1 calc(50% - .5rem)!important}}
}}
@media(max-width:600px){{
  [data-testid="stMainBlockContainer"]{{padding:.8rem .75rem 1.5rem}}
  .crumb{{margin:.15rem 0 1rem}}
  .hero{{padding:1.15rem;border-radius:14px;margin:.2rem 0 1rem}}
  .hero h1{{font-size:1.45rem;line-height:1.2}}
  .hero p{{font-size:.94rem}}
  .welcome h1{{font-size:1.55rem}}
  .welcome p{{font-size:.94rem}}
  h1{{font-size:1.55rem!important;line-height:1.2!important}}
  h2{{font-size:1.25rem!important}}
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{{min-width:100%!important;flex:1 1 100%!important;width:100%!important}}
  div[data-testid="stChatMessage"]{{padding:.65rem;border-radius:11px}}
  [data-testid="stSidebar"] [data-testid="stRadio"] label{{padding:.35rem 0}}
  .tile,.tile-blue{{padding:.85rem;min-height:0}}
  .workflow-step{{font-size:.76rem}}
}}
@media(prefers-reduced-motion:reduce){{*,*::before,*::after{{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}}}
</style>""", unsafe_allow_html=True)


def local_pdfs() -> list[Path]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(PDF_DIR.glob("*.pdf"))


def session_upload_dir() -> Path:
    upload_dir = PDF_DIR.parent / "uploads" / st.session_state.session_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def session_pdfs() -> list[Path]:
    return sorted(session_upload_dir().glob("*.pdf"))


def available_pdfs() -> list[Path]:
    return local_pdfs() + session_pdfs()


@st.cache_resource(show_spinner=False)
def vector_store(session_id: str):
    index_dir = PDF_DIR.parent / "session_chroma" / session_id
    return get_vector_store(persist_directory=index_dir, collection_name=f"exec-{session_id}")


def indexed_chunk_count() -> int:
    try:
        return int(vector_store(st.session_state.session_id)._collection.count())
    except Exception:
        return 0


def index_documents(uploads=None) -> tuple[int, int]:
    if uploads:
        for upload in uploads:
            safe_name = Path(upload.name).name
            (session_upload_dir() / safe_name).write_bytes(upload.getvalue())
    paths = available_pdfs()
    if not paths:
        return 0, 0
    count = ingest_pdfs(paths, store=vector_store(st.session_state.session_id))
    return count, len(paths)


with st.sidebar:
    st.markdown("<div class='brand'>EXECUTIVE<br><span>AI COPILOT</span></div>", unsafe_allow_html=True)
    if st.button("＋ New chat", type="primary", use_container_width=True):
        save_current_conversation()
        st.session_state.conversation_id = uuid4().hex
        st.session_state.messages = []
        st.session_state.latest_result = None
        st.rerun()
    if st.session_state.conversations:
        with st.expander("Recent chats", expanded=True):
            for conversation in reversed(st.session_state.conversations):
                row = st.columns([5, 1])
                with row[0]:
                    if st.button(conversation["title"], key=f"chat-{conversation['id']}", use_container_width=True):
                        save_current_conversation()
                        selected = next((item for item in st.session_state.conversations if item["id"] == conversation["id"]), conversation)
                        st.session_state.conversation_id = selected["id"]
                        st.session_state.messages = list(selected["messages"])
                        st.session_state.latest_result = selected.get("latest_result")
                        st.rerun()
                with row[1]:
                    if st.button("×", key=f"delete-{conversation['id']}", help="Delete this conversation"):
                        st.session_state.conversations = [item for item in st.session_state.conversations if item["id"] != conversation["id"]]
                        if st.session_state.conversation_id == conversation["id"]:
                            st.session_state.conversation_id = uuid4().hex
                            st.session_state.messages = []
                            st.session_state.latest_result = None
                        st.rerun()
    with st.expander(f"Your documents · {len(available_pdfs())}", expanded=not bool(available_pdfs())):
        uploads = st.file_uploader("Add PDF files", type=["pdf"], accept_multiple_files=True, key="knowledge_upload")
        if st.button("Save documents", type="primary", key="save_documents", use_container_width=True):
            try:
                with st.spinner("Preparing documents…"):
                    count, docs = index_documents(uploads)
                if count:
                    st.success(f"{docs} document(s) ready.")
                    st.rerun()
                else:
                    st.warning("Choose one or more PDF files first.")
            except Exception as exc:
                st.error(f"Could not prepare documents: {exc}")
        for file in available_pdfs():
            st.caption(file.name)
    st.toggle("Dark mode", key="dark_mode")

has_documents = bool(available_pdfs())
has_index = indexed_chunk_count() > 0

if not st.session_state.messages:
    st.markdown("<div class='welcome'><h1 style='color:" + text_color + "'>What would you like to know?</h1><p style='color:" + muted + "'>Ask a question about your documents and get an answer with sources you can check.</p></div>", unsafe_allow_html=True)
    if not has_documents:
        st.info("Add a PDF from **Your documents** in the sidebar to get started.")
    elif not has_index:
        st.info("Your documents are not ready yet. Open **Your documents** in the sidebar and choose **Save documents**.")
    else:
        suggestions = [
            "Summarize the key findings",
            "What are the main risks?",
            "Compare the main themes",
        ]
        prompt_cols = st.columns(len(suggestions))
        for idx, (col, prompt) in enumerate(zip(prompt_cols, suggestions)):
            with col:
                if st.button(prompt, key=f"prompt-{idx}", use_container_width=True):
                    st.session_state.pending_question = prompt
                    st.rerun()
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander(f"Sources · {len(message['sources'])}"):
                    for source in message["sources"]:
                        st.markdown(f"**[{source['id']}] {source['source']} · page {source['page']}**")
                        st.write(source["excerpt"])

question = st.chat_input("Ask about your documents…", disabled=not (has_documents and has_index))
question = question or st.session_state.pop("pending_question", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Reviewing your documents…"):
                result = answer_question(
                    question,
                    store=vector_store(st.session_state.session_id),
                    api_key=GROQ_API_KEY_FOR_APP,
                )
        except Exception:
            result = {"answer": "I couldn't create an answer right now. Please try again.", "status": "error", "sources": [], "workflow": []}
        status_labels = {
            "reviewed": ("Sources checked", "ok"),
            "unverified": ("Review answer", "warn"),
            "evidence_preview": ("Review sources", "warn"),
            "insufficient_evidence": ("Not enough information", "warn"),
            "empty_index": ("Add documents", "warn"),
            "invalid_api_key": ("Service unavailable", "warn"),
            "error": ("Please retry", "warn"),
        }
        label, kind = status_labels.get(result["status"], ("Review answer", "warn"))
        cls = "status-ok" if kind == "ok" else "status-warn"
        st.markdown(f"<span class='{cls}'>● {label}</span>", unsafe_allow_html=True)
        st.markdown("#### Answer")
        st.markdown(result["answer"])
        if result.get("sources"):
            st.markdown("#### Sources")
            for source in result["sources"]:
                with st.expander(f"[{source['id']}] {source['source']} · p. {source['page']}"):
                    st.write(source["excerpt"])
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])})
    st.session_state.latest_result = result
    save_current_conversation()
    st.rerun()

st.caption("AI can make mistakes. Questions and relevant passages are processed by AI; avoid sensitive files.")

