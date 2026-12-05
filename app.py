from __future__ import annotations

import hashlib
import html
import json
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st
from streamlit_local_storage import LocalStorage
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
if "upload_widget_version" not in st.session_state:
    st.session_state.upload_widget_version = 0
if "upload_notice" not in st.session_state:
    st.session_state.upload_notice = None


def persist_conversation_history() -> None:
    try:
        payload = {
            "conversations": st.session_state.conversations,
            "active_id": st.session_state.conversation_id,
        }
        browser_storage.setItem(
            "executive_ai_copilot_history_v1",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            key="persist-chat-history",
        )
    except Exception:
        st.session_state.history_persist_error = True


def save_current_conversation() -> None:
    messages = st.session_state.messages
    if not messages:
        return
    first_question = next((item["content"] for item in messages if item["role"] == "user"), "New conversation")
    existing = next((item for item in st.session_state.conversations if item["id"] == st.session_state.conversation_id), {})
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    conversations = [item for item in st.session_state.conversations if item["id"] != st.session_state.conversation_id]
    conversations.append({
        "id": st.session_state.conversation_id,
        "title": existing.get("title") or (first_question[:48] + ("…" if len(first_question) > 48 else "")),
        "created_at": existing.get("created_at", now),
        "updated_at": now,
        "pinned": bool(existing.get("pinned", False)),
        "messages": list(messages),
        "latest_result": st.session_state.latest_result,
    })
    st.session_state.conversations = conversations
    persist_conversation_history()


def chat_timestamp(conversation: dict) -> datetime:
    value = conversation.get("created_at") or conversation.get("updated_at")
    if not value:
        return datetime.now().astimezone()
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone() if parsed.tzinfo else parsed.astimezone()
    except (TypeError, ValueError):
        return datetime.now().astimezone()


def remove_conversations(conversation_ids: set[str]) -> None:
    st.session_state.conversations = [
        item for item in st.session_state.conversations if item["id"] not in conversation_ids
    ]
    if st.session_state.conversation_id in conversation_ids:
        st.session_state.conversation_id = uuid4().hex
        st.session_state.messages = []
        st.session_state.latest_result = None
    persist_conversation_history()


def message_direction(text: str) -> str:
    return "rtl" if any(
        ("\u0600" <= char <= "\u06ff")
        or ("\u0750" <= char <= "\u08ff")
        or ("\ufb50" <= char <= "\ufdff")
        or ("\ufe70" <= char <= "\ufeff")
        for char in text
    ) else "ltr"


def clean_pdf_display_text(text: str) -> str:
    """Remove replacement/private-use glyphs from older saved PDF passages."""
    return "".join(
        " " if char == "\ufffd" else "" if (
            0xE000 <= ord(char) <= 0xF8FF
            or 0xF0000 <= ord(char) <= 0xFFFFD
            or 0x100000 <= ord(char) <= 0x10FFFD
        ) else char
        for char in text
    )


def workflow_markup(workflow: list[dict[str, str]]) -> str:
    if not workflow:
        return ""
    rows = []
    for step in workflow:
        status = str(step.get("status", "pending"))
        icon = "✓" if status == "complete" else "…" if status in {"working", "reviewing"} else "·" if status in {"pending", "not run"} else "!"
        rows.append(
            "<div class='workflow-step'>"
            f"<span class='workflow-icon'>{icon}</span> "
            f"<strong>{html.escape(str(step.get('agent', 'Agent')))}</strong> "
            f"<span>{html.escape(status.replace('_', ' ').capitalize())}</span>"
            "</div>"
        )
    return "<div class='workflow-progress'><div class='workflow-progress-title'>Agent workflow</div>" + "".join(rows) + "</div>"


def render_workflow(workflow: list[dict[str, str]], placeholder=None) -> None:
    markup = workflow_markup(workflow)
    if markup:
        if placeholder is None:
            st.markdown(markup, unsafe_allow_html=True)
        else:
            placeholder.markdown(markup, unsafe_allow_html=True)


def render_message(message: dict, index: str | int) -> None:
    role = message["role"]
    direction = message_direction(message["content"])
    with st.container(key=f"chat-{role}-{direction}-{index}"):
        st.markdown(clean_pdf_display_text(message["content"]))
        if role == "assistant":
            render_workflow(message.get("workflow", []))
        if role == "assistant" and message.get("sources"):
            with st.expander(f"Sources · {len(message['sources'])}"):
                for source in message["sources"]:
                    st.markdown(f"**[{source['id']}] {source['source']} · page {source['page']}**")
                    render_source_excerpt(clean_pdf_display_text(source["excerpt"]))


def render_source_excerpt(excerpt: str) -> None:
    direction = message_direction(excerpt)
    st.markdown(
        f"<div dir='{direction}' style='text-align:start;unicode-bidi:plaintext;white-space:pre-wrap;line-height:1.8'>"
        f"{html.escape(excerpt)}</div>",
        unsafe_allow_html=True,
    )
dark = st.session_state.get("dark_mode", False)
background = "#101827" if dark else "#f7f9fc"
surface = "#1e293b" if dark else "#ffffff"
text_color = "#f4f7fc" if dark else "#172033"
muted = "#c4cedd" if dark else "#52627a"
sidebar_background = "#0f172a" if dark else "#f7f9fc"
sidebar_text = "#f1f5f9" if dark else "#172033"
sidebar_muted = "#94a3b8" if dark else "#64748b"
sidebar_border = "#334155" if dark else "#d8e0eb"
border = "#46566c" if dark else "#d8e0eb"
subtle = "#26364c" if dark else "#edf4ff"
chat_bubble = "#273952" if dark else "#eaf2ff"
chat_bubble_border = "#435a78" if dark else "#d2e1f5"
code_background = "#111a29" if dark else "#f1f5f9"
accent = "#93c5fd" if dark else "#2563eb"
success = "#86efac" if dark else "#0f766e"
warning = "#fde68a" if dark else "#a6530c"
card_border = "#526b8a" if dark else "#c6dbff"
input_background = "#172338" if dark else "#ffffff"
widget_border = "#52647c" if dark else "#cbd5e1"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{{font-family:Inter,Arial,sans-serif}}
html,body{{color-scheme:{'dark' if dark else 'light'}}}
/* Keep Streamlit's hover-only block toolbar from appearing beside the welcome heading. */
[data-testid="stElementToolbar"],[data-testid="stHeaderActionElements"]{{display:none!important}}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stSidebar"],[data-testid="stExpander"],[data-testid="stChatMessage"],[data-testid="stChatInput"],[data-testid="stFileUploaderDropzone"],[data-testid="stMarkdownContainer"] *,[data-testid="stCaptionContainer"] *,[role="status"],[role="status"] *,[role="alert"],[role="alert"] *,button,input,textarea{{transition:background-color 220ms ease,color 220ms ease,border-color 220ms ease,box-shadow 220ms ease}}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{{background:{background};color:{text_color}}}
html,body,.stApp,[data-testid="stAppViewContainer"]{{min-height:100%;height:auto;overflow-x:hidden}}
.stMain,[data-testid="stAppScrollToBottomContainer"]{{height:100vh;min-height:100vh;overflow-y:auto!important;overflow-x:hidden;overscroll-behavior-y:auto;scroll-behavior:smooth;scroll-padding-bottom:12rem;touch-action:pan-y}}
[data-testid="stMainBlockContainer"]{{width:100%;max-width:1100px;height:auto!important;min-height:100vh;flex:0 0 auto!important;padding:1.5rem clamp(1rem,3vw,3rem) 12rem;color:{text_color}}}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]{{height:auto!important;min-height:max-content!important;flex:0 0 auto!important}}
[data-testid="stHeader"]{{background:transparent}}
[data-testid="stToolbarActions"]{{display:none!important}}
.st-key-history-storage-bridge{{position:absolute!important;width:1px!important;height:1px!important;min-height:1px!important;padding:0!important;margin:0!important;overflow:hidden!important;opacity:0!important;pointer-events:none!important}}
.st-key-history-storage-bridge iframe{{width:1px!important;height:1px!important;border:0!important}}
[data-testid="stSidebar"]{{background:{sidebar_background}}}
[data-testid="stSidebar"] *{{color:{sidebar_text}}}
[data-testid="stFileUploaderDropzone"]{{background:{surface}!important;border:1.5px dashed {widget_border}!important;border-radius:16px!important;padding:1.1rem!important;transition:border-color .15s ease,background .15s ease}}
[data-testid="stFileUploaderDropzone"] *{{color:{muted}!important;opacity:1!important}}
[data-testid="stFileUploaderDropzone"]:hover{{border-color:{accent}!important;background:{subtle}!important}}
[data-testid="stFileUploaderDropzone"] button{{border-radius:9px!important;background:{subtle}!important;color:{text_color}!important;border-color:{widget_border}!important}}
[data-testid="stFileUploaderDropzone"] button:hover{{border-color:{accent}!important;color:{accent}!important}}
[data-testid="stFileUploaderFile"]{{background:{surface}!important;border:1px solid {border}!important;border-radius:10px!important}}
[data-testid="stFileUploader"] small,[data-testid="stFileUploader"] p{{color:{muted}!important}}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stChatInput"] textarea{{background:{input_background};color:{text_color};border-color:{widget_border}}}
[data-testid="stTextInput"] input::placeholder,[data-testid="stTextArea"] textarea::placeholder,[data-testid="stChatInput"] textarea::placeholder{{color:{muted};opacity:1}}
[data-testid="stBottom"]{{position:fixed!important;bottom:0!important;z-index:120!important;width:100%;pointer-events:auto;background:{background}!important}}
[data-testid="stBottom"] > div,[data-testid="stBottom"] [data-testid="stBottomBlockContainer"]{{background:{background}!important}}
[data-testid="stBottom"] [data-testid="stBottomBlockContainer"]{{pointer-events:auto}}
.stChatFloatingInputContainer{{position:relative!important;inset:auto!important;width:100%;z-index:121!important;pointer-events:auto;padding:.7rem max(1rem,calc((100vw - 820px)/2)) 1rem!important;background:linear-gradient(180deg,transparent 0%,{background} 28%)!important}}
[data-testid="stChatInput"]{{display:flex;align-items:stretch!important;gap:.4rem;width:min(100%,700px);margin:0 auto!important;padding:.32rem .45rem .32rem .9rem!important;border:1px solid {widget_border}!important;border-radius:22px!important;background:{surface}!important;box-shadow:0 8px 28px #0f172a22;transition:border-color .18s ease,box-shadow .18s ease,background-color .18s ease}}
[data-testid="stChatInput"] > div{{width:100%!important;min-width:0!important}}
[data-testid="stChatInput"] > div > div:has([data-testid="stChatInputTextArea"]){{display:flex!important;flex:1 1 auto!important;flex-direction:row!important;align-items:flex-end!important;gap:.35rem;width:100%!important;min-width:0!important}}
[data-testid="stChatInput"] > div > div:has([data-testid="stChatInputTextArea"]) > div:first-child{{flex:1 1 0%!important;width:0!important;min-width:0!important}}
[data-testid="stChatInput"] > div > div:has([data-testid="stChatInputTextArea"]) > div:last-child{{flex:0 0 auto!important;width:auto!important}}
[data-testid="stChatInput"]:focus-within{{border-color:{accent}!important;box-shadow:0 0 0 3px {accent}2a,0 10px 30px #0f172a1c}}
[data-testid="stChatInput"] > div,[data-testid="stChatInput"] [data-baseweb="textarea"],[data-testid="stChatInput"] [data-baseweb="textarea"] > div{{background:transparent!important;border:0!important;box-shadow:none!important}}
[data-testid="stChatInput"] textarea{{height:40px!important;min-height:40px!important;max-height:160px!important;width:100%!important;padding:.3rem .1rem!important;border:0!important;outline:0!important;box-shadow:none!important;background:transparent!important;color:{text_color}!important;font-family:inherit!important;font-size:.96rem!important;line-height:1.45!important;resize:none!important;white-space:pre-wrap;overflow-wrap:anywhere;text-align:start}}
[data-testid="stChatInput"] textarea::placeholder{{color:{muted}!important;opacity:1!important}}
[data-testid="stChatInput"] textarea:disabled{{background:transparent!important;color:{muted}!important;-webkit-text-fill-color:{muted}!important;opacity:1!important}}
[data-testid="stChatInput"] textarea:disabled::placeholder{{color:{muted}!important;opacity:1!important}}
[data-testid="stChatInput"] button{{flex:0 0 38px;width:38px;height:38px;min-width:38px;margin:0 0 .05rem!important;padding:0!important;border-radius:50%!important;background:#2563eb!important;color:#fff!important;border:0!important;box-shadow:0 2px 8px #2563eb40}}
[data-testid="stChatInput"] button:disabled{{background:{widget_border}!important;color:{text_color}!important;opacity:.8!important;box-shadow:none}}
[data-testid="stChatInput"] button:hover{{background:#1d4ed8!important;color:#fff!important;transform:translateY(-1px)}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div{{background:{input_background};color:{text_color};border-color:{widget_border}}}
[data-testid="stExpander"],[data-testid="stExpander"] details,[data-testid="stExpander"] summary,[data-testid="stExpander"] [data-testid="stExpanderDetails"]{{background:{surface}!important;border-color:{border}!important;color:{text_color}!important}}
[data-testid="stExpander"] summary *{{color:{text_color}!important}}
[data-testid="stExpander"] summary:hover{{background:{subtle}!important}}
[data-testid="stPopoverBody"],div[data-baseweb="popover"]>div{{background:{surface}!important;border:1px solid {border}!important;color:{text_color}!important}}
[data-testid="stPopoverBody"] *{{color:{text_color}!important}}
[data-testid="stPopoverBody"] input,[data-testid="stPopoverBody"] textarea,[data-testid="stPopoverBody"] [data-baseweb="select"]>div{{background:{input_background}!important;color:{text_color}!important;border-color:{widget_border}!important}}
[data-testid="stPopoverBody"] [data-testid="stDateInput"],[data-testid="stPopoverBody"] [data-testid="stTimeInput"],[data-testid="stPopoverBody"] [data-baseweb="input"]>div,[data-baseweb="popover"],[data-baseweb="popover"]>div,[data-baseweb="datepicker"],[data-baseweb="calendar"],[data-baseweb="calendar"]>div,[data-baseweb="calendar"] [role="grid"],[data-baseweb="calendar"] [role="row"],[data-baseweb="calendar"] [role="gridcell"]{{background:{surface}!important;color:{text_color}!important;border-color:{widget_border}!important;color-scheme:{'dark' if dark else 'light'}!important}}
[data-testid="stDateInput"] input,[data-testid="stTimeInput"] input{{background:{input_background}!important;color:{text_color}!important;-webkit-text-fill-color:{text_color}!important;border-color:{widget_border}!important;color-scheme:{'dark' if dark else 'light'}}}
[data-testid="stDateInput"] input::-webkit-calendar-picker-indicator,[data-testid="stTimeInput"] input::-webkit-calendar-picker-indicator{{filter:{'invert(1)' if dark else 'none'};opacity:.85}}
[data-baseweb="calendar"] *,[data-baseweb="datepicker"] *,[data-testid="stPopoverBody"] [data-testid="stDateInput"] *{{color:{text_color}!important}}
[data-baseweb="calendar"] button{{background:transparent!important;color:{text_color}!important}}
[data-baseweb="calendar"] button:hover,[data-baseweb="calendar"] [aria-selected="true"]{{background:{subtle}!important;color:{text_color}!important}}
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"],[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] *{{color:{muted}!important}}
[data-testid="stPopoverBody"] button{{background:{surface}!important;color:{text_color}!important;border-color:{widget_border}!important}}
[data-testid="stAlert"]{{background:{subtle}!important;border-color:{border}!important;color:{text_color}!important}}
[data-testid="stAlert"] *{{color:{text_color}!important}}
[role="status"],[role="alert"]{{background:{subtle}!important;border-color:{border}!important;color:{text_color}!important}}
[role="status"] *,[role="alert"] *{{color:{text_color}!important}}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{{color:{text_color}}}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p{{color:{text_color}}}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{{color:{muted}!important;opacity:1!important}}
[data-testid="stToggle"]{{background:{surface};border:1px solid {border};border-radius:12px;padding:.3rem .7rem}}
[data-testid="stToggle"] label,[data-testid="stToggle"] label p{{color:{text_color}!important;font-weight:600}}
[data-testid="stToggle"] [role="switch"]{{background:#aab7c8!important}}
[data-testid="stToggle"] [role="switch"][aria-checked="true"]{{background:#2563eb!important}}
a{{color:{accent}}}
.brand{{display:flex;align-items:center;margin:.45rem .1rem 1.25rem;line-height:1}}
.brand-type{{display:flex;flex-direction:column;gap:.28rem;white-space:nowrap}}
.brand-type strong{{font-size:.91rem;font-weight:800;letter-spacing:.115em;color:#f8fafc}}
.brand-type span{{font-size:.69rem;font-weight:700;letter-spacing:.2em;color:#93c5fd}}
[data-testid="stSidebar"] .brand-type strong{{color:{sidebar_text}}}
.history-heading{{font-size:.72rem;font-weight:700;letter-spacing:.035em;color:{sidebar_muted};margin:1.15rem .45rem .45rem}}
.history-group{{font-size:.74rem;font-weight:600;color:{sidebar_muted};margin:1rem .55rem .25rem}}
[data-testid="stSidebar"] [class*="st-key-open-chat-"] button{{display:flex;justify-content:flex-start;text-align:left;background:transparent!important;border:0!important;padding:.38rem .55rem!important;min-height:2rem;color:{sidebar_text}!important;font-size:.87rem;font-weight:500;box-shadow:none!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
[data-testid="stSidebar"] [class*="st-key-open-chat-"] button p{{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
[data-testid="stSidebar"] [class*="st-key-open-chat-"] button:hover,[data-testid="stSidebar"] [class*="st-key-open-chat-active-"] button{{background:transparent!important;color:{accent}!important;font-weight:650}}
[data-testid="stSidebar"] [class*="st-key-pin-chat-"] button,[data-testid="stSidebar"] [class*="st-key-options-chat-"] button{{background:transparent!important;border:0!important;box-shadow:none!important;color:{sidebar_muted}!important;padding:.25rem!important;min-height:2rem}}
[data-testid="stSidebar"] [class*="st-key-pin-chat-"] button:hover,[data-testid="stSidebar"] [class*="st-key-options-chat-"] button:hover{{background:transparent!important;color:{accent}!important}}
[data-testid="stSidebar"] [class*="st-key-history-row-"] [class*="st-key-pin-chat-"],[data-testid="stSidebar"] [class*="st-key-history-row-"] [class*="st-key-options-chat-"]{{opacity:0;transition:opacity .15s ease}}
[data-testid="stSidebar"] [class*="st-key-history-row-"]:hover [class*="st-key-pin-chat-"],[data-testid="stSidebar"] [class*="st-key-history-row-"]:hover [class*="st-key-options-chat-"],[data-testid="stSidebar"] [class*="st-key-history-row-"]:focus-within [class*="st-key-pin-chat-"],[data-testid="stSidebar"] [class*="st-key-history-row-"]:focus-within [class*="st-key-options-chat-"],[data-testid="stSidebar"] [class*="st-key-pin-chat-pinned-"]{{opacity:1}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{{padding-left:.55rem;font-size:.72rem}}
[data-testid="stSidebar"] [data-testid="stPopover"]{{width:100%}}
[data-testid="stSidebar"] [data-testid="stPopover"]>button{{width:100%;justify-content:flex-start;background:transparent!important;border-color:{sidebar_border}!important;color:{sidebar_text}!important}}
.history-divider{{height:1px;background:#263447;margin:.35rem .4rem .5rem}}
.crumb{{font-size:.83rem;color:{muted};margin:.25rem 0 1.4rem}}
.welcome{{max-width:720px;margin:12vh auto 2rem;text-align:center;position:relative}}
.welcome h1{{font-size:clamp(2rem,4vw,2.65rem);font-weight:750;letter-spacing:-.045em;line-height:1.14;margin:0 0 .8rem}}
.welcome p{{font-size:1.02rem;line-height:1.5}}
.hero{{padding:2rem 2.2rem;border-radius:18px;color:white;background:#101827;margin:.3rem 0 1.35rem}}
.hero h1{{font-size:2.15rem;font-weight:800;color:white;margin:0 0 .5rem}}.hero p{{color:#dbe4f0;font-size:1.02rem;margin:0;max-width:820px}}
.eyebrow{{color:{accent};text-transform:uppercase;letter-spacing:.12em;font-size:.72rem;font-weight:800;margin-bottom:.45rem}}
.tile{{background:{surface};border:1px solid {border};border-radius:14px;padding:1rem 1.1rem;min-height:92px;color:{text_color}}}
.tile-blue{{background:{subtle};border:1px solid {card_border};border-radius:14px;padding:1rem 1.1rem;min-height:92px;color:{text_color}}}
.tile-title{{font-size:1rem;font-weight:700;margin-bottom:.3rem}}.tile-copy{{font-size:.87rem;color:{muted};line-height:1.45}}
.stat{{font-size:1.15rem;font-weight:800;color:{text_color};margin-top:.25rem}}
.status-ok{{color:{success};font-weight:700}}.status-warn{{color:{warning};font-weight:700}}
div[data-testid="stChatMessage"]{{background:transparent;border:0;border-radius:0;max-width:820px;margin:.5rem auto;padding:.4rem 0}}
div[class*="st-key-chat-user-"]{{display:flex;flex-direction:column;align-items:flex-end;max-width:820px;margin:.6rem auto 1rem}}
div[class*="st-key-chat-user-"] [data-testid="stMarkdownContainer"]{{width:fit-content;max-width:min(86%,680px);padding:.7rem 1rem;border:1px solid {chat_bubble_border};border-radius:20px 20px 6px 20px;background:{chat_bubble};color:{text_color}!important;line-height:1.7;overflow-wrap:anywhere;box-shadow:0 4px 16px #02061718}}
div[class*="st-key-chat-user-"] [data-testid="stMarkdownContainer"] *{{color:{text_color}!important}}
div[class*="st-key-chat-user-rtl-"] [data-testid="stMarkdownContainer"]{{direction:rtl;text-align:right}}
div[class*="st-key-chat-assistant-"]{{max-width:820px;margin:.5rem auto 1.6rem;line-height:1.78;overflow-wrap:anywhere}}
div[class*="st-key-chat-assistant-rtl-"]{{direction:rtl;text-align:right}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] p{{margin-bottom:.8rem}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"]{{color:{text_color};font-size:1rem;line-height:1.78}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] h1,div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] h2,div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] h3{{color:{text_color};letter-spacing:-.02em;line-height:1.35;margin-top:1.1em}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] code{{background:{code_background};color:{text_color};border:1px solid {border};border-radius:5px;padding:.12em .34em}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] pre{{background:{code_background}!important;border:1px solid {border};border-radius:12px;padding:.9rem!important;overflow-x:auto}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] pre code{{background:transparent!important;border:0;padding:0}}
div[class*="st-key-chat-assistant-"] [data-testid="stMarkdownContainer"] blockquote{{border-left:3px solid {accent};background:{subtle};padding:.55rem .85rem;border-radius:0 10px 10px 0;margin:.8rem 0}}
div.stButton>button[kind="primary"]{{background:#2563eb;border-color:#2563eb}}
div.stButton>button{{border-radius:9px;background:{surface};border-color:{widget_border};color:{text_color}}}
div.stButton>button[kind="primary"]{{background:#2563eb;border-color:#2563eb;color:#ffffff}}
.upload-intro{{padding:.2rem .1rem .8rem}}
.upload-intro strong{{display:block;font-size:1rem;color:{text_color};margin-bottom:.2rem}}
.upload-intro span{{font-size:.88rem;color:{muted}}}
.upload-summary{{padding:.65rem .8rem;border:1px solid {border};border-radius:10px;background:{subtle};margin:.5rem 0;color:{text_color};font-size:.9rem}}
.upload-file-list{{max-height:230px;overflow:auto;border:1px solid {border};border-radius:10px;padding:.55rem .8rem}}
.upload-file-list div{{padding:.3rem 0;border-bottom:1px solid {border};overflow-wrap:anywhere;color:{muted};font-size:.84rem}}
.workflow-progress{{padding:.65rem .8rem;border:1px solid {border};border-radius:12px;background:{surface};margin:.5rem 0}}
.workflow-progress-title{{font-size:.78rem;color:{muted};font-weight:700;margin-bottom:.35rem}}
.workflow-step{{font-size:.8rem;line-height:1.4;color:{text_color};overflow-wrap:anywhere}}
.workflow-icon{{display:inline-block;width:1.2rem;font-weight:800;color:{accent}}}
.app-footer{{max-width:820px;margin:2rem auto 1rem;padding:1rem 0 0;border-top:1px solid {border};color:{muted};font-size:.78rem;text-align:center}}
@media(max-width:900px){{
  [data-testid="stMainBlockContainer"]{{padding:1.1rem 1rem 12rem}}
  .hero{{padding:1.5rem}}
  .hero h1{{font-size:1.8rem}}
  .welcome{{margin:8vh auto 1.5rem}}
  [data-testid="stHorizontalBlock"]{{flex-wrap:wrap;gap:.75rem}}
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{{min-width:calc(50% - .5rem)!important;flex:1 1 calc(50% - .5rem)!important}}
}}
@media(max-width:600px){{
  [data-testid="stMainBlockContainer"]{{padding:.8rem .75rem calc(12rem + env(safe-area-inset-bottom))}}
  .stChatFloatingInputContainer{{padding:.65rem .75rem calc(.75rem + env(safe-area-inset-bottom))!important}}
  [data-testid="stChatInput"]{{gap:.35rem;padding:.3rem .4rem .3rem .85rem!important;border-radius:21px!important}}
  [data-testid="stChatInput"] textarea{{height:40px!important;min-height:40px!important;padding:.3rem .1rem!important;font-size:.94rem!important}}
  [data-testid="stChatInput"] button{{flex-basis:38px;width:38px;height:38px;min-width:38px}}
  .crumb{{margin:.15rem 0 1rem}}
  .hero{{padding:1.15rem;border-radius:14px;margin:.2rem 0 1rem}}
  .hero h1{{font-size:1.45rem;line-height:1.2}}
  .hero p{{font-size:.94rem}}
  .welcome h1{{font-size:1.75rem;letter-spacing:-.035em}}
  .welcome p{{font-size:.94rem}}
  h1{{font-size:1.55rem!important;line-height:1.2!important}}
  h2{{font-size:1.25rem!important}}
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{{min-width:100%!important;flex:1 1 100%!important;width:100%!important}}
  div[class*="st-key-chat-user-"],div[class*="st-key-chat-assistant-"]{{max-width:100%;margin:.4rem auto .9rem}}
  div[class*="st-key-chat-user-"] [data-testid="stMarkdownContainer"]{{max-width:92%;padding:.65rem .85rem}}
  [data-testid="stSidebar"] [data-testid="stRadio"] label{{padding:.35rem 0}}
  .tile,.tile-blue{{padding:.85rem;min-height:0}}
  .workflow-step{{font-size:.76rem}}
}}
@media(prefers-reduced-motion:reduce){{*,*::before,*::after{{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}}}
</style>""", unsafe_allow_html=True)

with st.container(key="history-storage-bridge"):
    browser_storage = LocalStorage(key="executive-ai-copilot-storage-init")

stored_history = browser_storage.getItem("executive_ai_copilot_history_v1")
if not st.session_state.get("history_restored") and stored_history is not None:
    try:
        restored = json.loads(stored_history) if isinstance(stored_history, str) and stored_history else {}
        if isinstance(restored, dict) and isinstance(restored.get("conversations"), list):
            st.session_state.conversations = restored["conversations"]
            active_id = restored.get("active_id")
            active_chat = next((chat for chat in st.session_state.conversations if chat.get("id") == active_id), None)
            if active_chat is None and st.session_state.conversations:
                active_chat = max(
                    st.session_state.conversations,
                    key=lambda chat: chat.get("updated_at", chat.get("created_at", "")),
                )
            if active_chat:
                st.session_state.conversation_id = active_chat["id"]
                st.session_state.messages = list(active_chat.get("messages", []))
                st.session_state.latest_result = active_chat.get("latest_result")
    except (TypeError, ValueError):
        pass
    st.session_state.history_restored = True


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
    # New extractor version intentionally rebuilds older indexes so repaired OCR
    # passages replace any previously stored broken Arabic text.
    index_dir = PDF_DIR.parent / "session_chroma_v3" / session_id
    return get_vector_store(persist_directory=index_dir, collection_name=f"exec-{session_id}-v3")


def indexed_chunk_count() -> int:
    try:
        return int(vector_store(st.session_state.session_id)._collection.count())
    except Exception:
        return 0


def index_documents(uploads=None, on_progress=None) -> tuple[int, int, list[str]]:
    if uploads:
        for upload in uploads:
            safe_name = Path(upload.name).name
            content = upload.getbuffer()
            target = session_upload_dir() / safe_name
            if target.exists() and hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(content).digest():
                digest = hashlib.sha256(content).hexdigest()[:10]
                target = target.with_name(f"{target.stem}-{digest}{target.suffix}")
            target.write_bytes(content)
    paths = available_pdfs()
    if not paths:
        return 0, 0, []
    count, failures = ingest_pdfs(
        paths,
        store=vector_store(st.session_state.session_id),
        on_progress=on_progress,
    )
    return count, len(paths), failures


with st.sidebar:
    st.markdown("<div class='brand'><span class='brand-type'><strong>EXECUTIVE</strong><span>AI COPILOT</span></span></div>", unsafe_allow_html=True)
    if st.button("＋ New chat", type="primary", use_container_width=True):
        save_current_conversation()
        st.session_state.conversation_id = uuid4().hex
        st.session_state.messages = []
        st.session_state.latest_result = None
        st.rerun()
    if st.session_state.conversations:
        st.markdown("<div class='history-heading'>Recent chats</div>", unsafe_allow_html=True)
        ordered_chats = sorted(
            st.session_state.conversations,
            key=lambda item: (bool(item.get("pinned", False)), item.get("updated_at", item.get("created_at", ""))),
            reverse=True,
        )
        today = datetime.now().astimezone().date()
        history_groups: dict[str, list[dict]] = {name: [] for name in ("Pinned", "Today", "Yesterday", "Previous 7 days", "Older")}
        for conversation in ordered_chats:
            if conversation.get("pinned"):
                group_name = "Pinned"
            else:
                age_days = max(0, (today - chat_timestamp(conversation).date()).days)
                group_name = "Today" if age_days == 0 else "Yesterday" if age_days == 1 else "Previous 7 days" if age_days <= 7 else "Older"
            history_groups[group_name].append(conversation)

        for group_name, group_chats in history_groups.items():
            if not group_chats:
                continue
            st.markdown(f"<div class='history-group'>{group_name}</div>", unsafe_allow_html=True)
            for conversation in group_chats:
                chat_id = conversation["id"]
                title = conversation.get("title") or "New chat"
                is_active = chat_id == st.session_state.conversation_id
                with st.container(key=f"history-row-{chat_id}"):
                    row = st.columns([8, 1, 1], gap="small", vertical_alignment="center")
                    with row[0]:
                        open_key = f"open-chat-active-{chat_id}" if is_active else f"open-chat-{chat_id}"
                        if st.button(title, key=open_key, type="tertiary", use_container_width=True):
                            save_current_conversation()
                            selected = next((item for item in st.session_state.conversations if item["id"] == chat_id), conversation)
                            st.session_state.conversation_id = selected["id"]
                            st.session_state.messages = list(selected["messages"])
                            st.session_state.latest_result = selected.get("latest_result")
                            persist_conversation_history()
                            st.rerun()
                    with row[1]:
                        pinned_key = f"pin-chat-pinned-{chat_id}" if conversation.get("pinned") else f"pin-chat-{chat_id}"
                        pin_label = "📌" if conversation.get("pinned") else "☆"
                        if st.button(pin_label, key=pinned_key, type="tertiary", help="Unpin chat" if conversation.get("pinned") else "Pin chat"):
                            for item in st.session_state.conversations:
                                if item["id"] == chat_id:
                                    item["pinned"] = not bool(item.get("pinned", False))
                            persist_conversation_history()
                            st.rerun()
                    with row[2]:
                        with st.popover("⋯", key=f"options-chat-{chat_id}", help="Chat options", type="tertiary", use_container_width=True):
                            shown_date = chat_timestamp(conversation).strftime("%b %d, %Y · %I:%M %p")
                            st.caption(f"Created {shown_date}")
                            new_title = st.text_input("Rename chat", value=title, key=f"rename-value-{chat_id}", max_chars=80)
                            if st.button("Save name", key=f"save-rename-{chat_id}", use_container_width=True):
                                clean_title = new_title.strip()
                                if clean_title:
                                    for item in st.session_state.conversations:
                                        if item["id"] == chat_id:
                                            item["title"] = clean_title
                                    persist_conversation_history()
                                    st.rerun()
                            st.divider()
                            if st.button("Delete chat", key=f"delete-chat-{chat_id}", use_container_width=True):
                                remove_conversations({chat_id})
                                st.rerun()
        with st.expander("Manage history", expanded=False):
            st.markdown("**Delete by date**")
            dated_chats = [(item, chat_timestamp(item).date()) for item in st.session_state.conversations]
            earliest = min((day for _, day in dated_chats), default=date.today())
            latest = max((day for _, day in dated_chats), default=date.today())
            date_fields = st.columns(2)
            with date_fields[0]:
                start_text = st.text_input(
                    "From (YYYY-MM-DD)", value=earliest.isoformat(), key="history-start-date"
                )
            with date_fields[1]:
                end_text = st.text_input(
                    "To (YYYY-MM-DD)", value=max(latest, date.today()).isoformat(), key="history-end-date"
                )
            try:
                start_date = date.fromisoformat(start_text.strip())
                end_date = date.fromisoformat(end_text.strip())
                if start_date > end_date:
                    raise ValueError("The start date must be on or before the end date.")
                in_range = {
                    item["id"] for item, created_day in dated_chats
                    if start_date <= created_day <= end_date
                }
                st.caption(f"{len(in_range):,} chat(s) in this range")
            except ValueError:
                in_range = set()
                st.caption("Enter valid dates in YYYY-MM-DD format, with the start date first.")
            version = st.session_state.get("history_action_version", 0)
            if in_range:
                confirm_range = st.checkbox("Confirm date-range deletion", key=f"confirm-range-{version}")
                if st.button("Delete chats in date range", key=f"delete-range-{version}", disabled=not confirm_range, use_container_width=True):
                    remove_conversations(in_range)
                    st.session_state.history_action_version = version + 1
                    st.rerun()
            st.divider()
            confirm_all = st.checkbox("Confirm deleting all chats", key=f"confirm-all-{version}")
            if st.button("Delete all chats", key=f"delete-all-{version}", disabled=not confirm_all, use_container_width=True):
                remove_conversations({item["id"] for item in st.session_state.conversations})
                st.session_state.history_action_version = version + 1
                st.rerun()

has_documents = bool(available_pdfs())
has_index = indexed_chunk_count() > 0
files = available_pdfs()

theme_spacer, theme_control = st.columns([5, 1])
with theme_control:
    st.toggle("Dark mode", key="dark_mode")

if not st.session_state.messages:
    st.markdown("<div class='welcome'><h1 style='color:" + text_color + "'>What would you like to know?</h1><p style='color:" + muted + "'>Ask a question about your documents and get an answer with sources you can check.</p></div>", unsafe_allow_html=True)

with st.expander(f"Your documents ({len(files)})", expanded=not bool(files)):
    notice = st.session_state.pop("upload_notice", None)
    if notice:
        if notice["failures"]:
            st.warning(f"{notice['ready']:,} of {notice['total']:,} documents are ready. {len(notice['failures']):,} need attention.")
            with st.expander("Files that need attention"):
                for failure in notice["failures"]:
                    st.caption(failure)
        else:
            st.success(f"{notice['total']:,} document(s) ready.")
    st.markdown("<div class='upload-intro'><strong>Drop PDF files here or browse</strong></div>", unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        max_upload_size=200,
        key=f"knowledge_upload_{st.session_state.upload_widget_version}",
        label_visibility="collapsed",
    )
    if uploads:
        total_upload_mb = sum(upload.size for upload in uploads) / (1024 * 1024)
        st.markdown(
            f"<div class='upload-summary'><b>{len(uploads):,} PDF(s) selected</b> · {total_upload_mb:,.1f} MB total</div>",
            unsafe_allow_html=True,
        )
        if total_upload_mb >= 700:
            st.warning("This is a large upload. For a more reliable transfer, add the files in smaller batches.")
    if uploads or (files and not has_index):
        action_label = f"Add and prepare {len(uploads):,} PDF(s)" if uploads else "Prepare documents"
        if st.button(action_label, type="primary", key="prepare_documents", use_container_width=True):
            progress = st.progress(0, text="Getting documents ready…")
            try:
                def update_progress(current: int, total: int, filename: str) -> None:
                    progress.progress(current / total, text=f"Preparing {current:,} of {total:,}: {filename}")

                _, document_count, failed_files = index_documents(uploads, on_progress=update_progress)
                st.session_state.upload_notice = {
                    "ready": document_count - len(failed_files),
                    "total": document_count,
                    "failures": failed_files,
                }
                st.session_state.upload_widget_version += 1
                st.rerun()
            except Exception as exc:
                st.error(f"Could not prepare the documents: {exc}")
    if files:
        st.caption(f"{len(files):,} document(s) in this workspace")
        with st.expander(f"View documents ({len(files):,})"):
            names = "".join(f"<div>{html.escape(file.name)}</div>" for file in files)
            st.markdown(f"<div class='upload-file-list'>{names}</div>", unsafe_allow_html=True)

if has_documents and not has_index:
    st.info("Your documents need to be prepared before you can ask questions.")
elif st.session_state.messages:
    for index, message in enumerate(st.session_state.messages):
        render_message(message, index)

question = st.chat_input("Ask a question about your documents…")
question = question or st.session_state.pop("pending_question", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    save_current_conversation()
    if not has_documents or not has_index:
        if uploads and not has_documents:
            guidance = "Your PDFs are selected. Choose Add and prepare PDFs first, then ask again."
        elif not has_documents:
            guidance = "Add a PDF in Your documents and prepare it before asking me to summarize findings."
        else:
            guidance = "Your PDF is uploaded but not ready to search yet. Choose Prepare documents, then ask again."
        st.session_state.messages.append({"role": "assistant", "content": guidance, "sources": [], "setup_prompt": True})
        save_current_conversation()
        st.rerun()
    with st.container(key=f"chat-user-{message_direction(question)}-pending"):
        st.markdown(question)
    initial_workflow = [
        {"agent": "Research Agent", "status": "working"},
        {"agent": "Analysis Agent", "status": "pending"},
        {"agent": "Review Agent", "status": "pending"},
    ]
    st.session_state.active_workflow = [dict(step) for step in initial_workflow]
    workflow_placeholder = st.empty()
    render_workflow(initial_workflow, workflow_placeholder)

    def update_workflow(node_name: str, node_result: dict) -> None:
        updated = node_result.get("workflow")
        if not updated:
            return
        workflow = [dict(step) for step in updated]
        next_agent = {"research": "Analysis Agent", "analysis": "Review Agent"}.get(node_name)
        if next_agent:
            for step in workflow:
                if step.get("agent") == next_agent and step.get("status") in {"pending", "reviewing"}:
                    step["status"] = "working"
        st.session_state.active_workflow = workflow
        render_workflow(workflow, workflow_placeholder)

    try:
        with st.spinner("Reviewing your documents…"):
            result = answer_question(
                question,
                store=vector_store(st.session_state.session_id),
                api_key=GROQ_API_KEY_FOR_APP,
                on_update=update_workflow,
            )
    except Exception:
        failed_workflow = [dict(step) for step in st.session_state.get("active_workflow", initial_workflow)]
        for step in failed_workflow:
            if step.get("status") == "working":
                step["status"] = "unavailable"
            elif step.get("status") == "pending":
                step["status"] = "not run"
        result = {"answer": "I couldn't create an answer right now. Please try again.", "status": "error", "sources": [], "workflow": failed_workflow}
    workflow_placeholder.empty()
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
    with st.container(key=f"chat-assistant-{message_direction(result['answer'])}-pending"):
        st.markdown(f"<span class='{cls}'>● {label}</span>", unsafe_allow_html=True)
        st.markdown(result["answer"])
        render_workflow(result.get("workflow", []))
        if result.get("sources"):
            with st.expander(f"Sources · {len(result['sources'])}"):
                for source in result["sources"]:
                    st.markdown(f"**[{source['id']}] {source['source']} · page {source['page']}**")
                    render_source_excerpt(clean_pdf_display_text(source["excerpt"]))
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result.get("sources", []), "workflow": result.get("workflow", [])})
    st.session_state.latest_result = result
    save_current_conversation()
    st.rerun()

st.markdown("<div class='app-footer'>AI-assisted insights. Human-led decisions.</div>", unsafe_allow_html=True)


