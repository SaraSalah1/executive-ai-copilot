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

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid4().hex
if "user_groq_api_key" not in st.session_state:
    # Local VS Code demo convenience. On Streamlit Cloud, leave GROQ_API_KEY
    # unset so visitors can supply their own key for their own session.
    st.session_state.user_groq_api_key = GROQ_API_KEY
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "nav_target" in st.session_state:
    st.session_state.navigation = st.session_state.pop("nav_target")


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
[data-testid="stMainBlockContainer"]{{width:100%;max-width:1500px;padding:1.5rem clamp(1rem,3vw,3rem) 3rem;color:{text_color}}}
[data-testid="stHeader"]{{background:transparent}}[data-testid="stSidebar"]{{background:#101827}}
[data-testid="stSidebar"] *{{color:#f1f5f9}}
[data-testid="stFileUploader"] section{{background:{surface};border:1px solid {widget_border};color:{text_color}}}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section{{background:#1d2b42;border-color:#34445d}}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stChatInput"] textarea{{background:{input_background};color:{text_color};border-color:{widget_border}}}
[data-testid="stTextInput"] input::placeholder,[data-testid="stTextArea"] textarea::placeholder,[data-testid="stChatInput"] textarea::placeholder{{color:{muted};opacity:1}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div{{background:{input_background};color:{text_color};border-color:{widget_border}}}
[data-testid="stExpander"],[data-testid="stAlert"]{{background:{surface};border-color:{border};color:{text_color}}}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p{{color:{text_color}}}
[data-testid="stCaptionContainer"]{{color:{muted}}}
a{{color:{accent}}}
.brand{{font-weight:800;line-height:1.2;font-size:1.04rem;letter-spacing:.02em;margin:.35rem 0 1rem}}
.brand span{{color:#93c5fd}}.crumb{{font-size:.83rem;color:{muted};margin:.25rem 0 1.4rem}}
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
  [data-testid="stHorizontalBlock"]{{flex-wrap:wrap;gap:.75rem}}
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{{min-width:calc(50% - .5rem)!important;flex:1 1 calc(50% - .5rem)!important}}
}}
@media(max-width:600px){{
  [data-testid="stMainBlockContainer"]{{padding:.8rem .75rem 1.5rem}}
  .crumb{{margin:.15rem 0 1rem}}
  .hero{{padding:1.15rem;border-radius:14px;margin:.2rem 0 1rem}}
  .hero h1{{font-size:1.45rem;line-height:1.2}}
  .hero p{{font-size:.94rem}}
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


def metric_tile(label: str, value: str, detail: str) -> None:
    st.markdown(f"<div class='tile'><div class='tile-copy'>{label}</div><div class='stat'>{value}</div><div class='tile-copy'>{detail}</div></div>", unsafe_allow_html=True)


def render_workflow_progress(container, workflow: list[dict[str, str]], heading: str = "Agent progress") -> None:
    """Render concise stage state without exposing model chain-of-thought."""
    if not workflow:
        return
    with container.container():
        st.markdown(f"<div class='workflow-progress-title'>{heading}</div>", unsafe_allow_html=True)
        columns = st.columns(len(workflow))
        for column, step in zip(columns, workflow):
            status = step.get("status", "pending")
            symbol = "✓" if status == "complete" else "…" if status in {"pending", "reviewing"} else "!"
            color = "#15803d" if status == "complete" else "#b45309" if symbol == "!" else "#2563eb"
            with column:
                st.markdown(
                    f"<div class='workflow-step'><b style='color:{color}'>{symbol} {step.get('agent','Agent')}</b><br>{status}</div>",
                    unsafe_allow_html=True,
                )


with st.sidebar:
    st.markdown("<div class='brand'>EXECUTIVE<br><span>AI COPILOT</span></div>", unsafe_allow_html=True)
    if st.button("＋ New chat", type="primary", use_container_width=True):
        st.session_state.messages = []
        st.session_state.latest_result = None
        st.session_state.nav_target = "AI Copilot"
        st.rerun()
    navigation = ["Overview", "AI Copilot", "Knowledge Base", "Agent Workflow", "Evaluation", "Chat History"]
    if "navigation" not in st.session_state:
        st.session_state.navigation = "AI Copilot"
    st.radio("Workspace", navigation, key="navigation", label_visibility="collapsed")
    st.divider()
    st.text_input(
        "Your Groq API key",
        type="password",
        key="user_groq_api_key",
        help="Held in this app session while used. It is not saved to chat history or project files.",
        placeholder="gsk_…",
    )
    st.caption("Your key is sent to Groq to generate answers. The app does not save it to chat history or project files.")
    st.caption(f"{len(available_pdfs())} PDF(s) available in this session")
    has_api_key = bool(st.session_state.get("user_groq_api_key", "").strip())
    st.caption("Your Groq key is ready" if has_api_key else "Add your Groq key to generate answers")
    st.toggle("Dark mode", key="dark_mode")

page = st.session_state.navigation
st.markdown(f"<div class='crumb'>Workspace&nbsp; / &nbsp;{page}</div>", unsafe_allow_html=True)

if page == "Overview":
    st.markdown("<div class='hero'><div style='color:#93c5fd;font-size:.76rem;font-weight:800;letter-spacing:.12em'>EXECUTIVE KNOWLEDGE WORKSPACE</div><h1>From documents to decisions.</h1><p>Ask questions, compare evidence, receive structured insights and inspect the source behind each claim.</p></div>", unsafe_allow_html=True)
    cols = st.columns(3)
    with cols[0]: st.markdown("<div class='tile'><div class='tile-title'>Executives</div><div class='tile-copy'>Concise summaries and evidence-based recommendations.</div></div>", unsafe_allow_html=True)
    with cols[1]: st.markdown("<div class='tile'><div class='tile-title'>Analysts</div><div class='tile-copy'>Cross-document comparison and granular citations.</div></div>", unsafe_allow_html=True)
    with cols[2]: st.markdown("<div class='tile'><div class='tile-title'>Reviewers</div><div class='tile-copy'>Original excerpts, page references and review status.</div></div>", unsafe_allow_html=True)
    st.write("")
    a, b, c = st.columns(3)
    with a: st.markdown("<div class='tile-blue'><div class='tile-title'>Answer first</div><div class='tile-copy'>Lead with a concise, structured response.</div></div>", unsafe_allow_html=True)
    with b: st.markdown("<div class='tile-blue'><div class='tile-title'>Every claim traceable</div><div class='tile-copy'>Document name and page beside each citation.</div></div>", unsafe_allow_html=True)
    with c: st.markdown("<div class='tile-blue'><div class='tile-title'>Honest about limits</div><div class='tile-copy'>Say when the documents do not contain the answer.</div></div>", unsafe_allow_html=True)
    st.write("")
    x, y, z = st.columns(3)
    with x: metric_tile("Knowledge base", f"{len(available_pdfs())} PDFs", "Available to this session")
    with y: metric_tile("Answer engine", "Groq" if has_api_key else "Your key needed", "Model-generated answers" if has_api_key else "Add your Groq key in the sidebar")
    with z: metric_tile("Vector index", "Chroma", "Local document retrieval")
    st.caption("AI-assisted insights. Human-led decisions.")
    if st.button("Ask Copilot →", type="primary"):
        st.session_state.nav_target = "AI Copilot"
        st.rerun()

elif page == "AI Copilot":
    st.markdown("<div class='eyebrow'>AI COPILOT</div><h1 style='margin:0;color:" + text_color + "'>Intelligence for better decisions.</h1><p style='color:" + muted + "'>Search, analyze and verify your business knowledge.</p>", unsafe_allow_html=True)
    suggestions = [
        ("Summarize documents", "Get executive insights", "Summarize the key insights across the available documents."),
        ("Compare documents", "Discover key differences", "Compare the main sustainability and impact themes across the available documents."),
        ("Analyze information", "Explore strategic insights", "What recurring strategic themes appear across the documents?"),
        ("Verify a claim", "Find supporting evidence", "What evidence in the documents supports a key claim? Include source pages."),
    ]
    buttons = st.columns(2)
    for idx, (title, subtitle, prompt_text) in enumerate(suggestions):
        with buttons[idx % 2]:
            if st.button(f"{title}\n{subtitle}", key=f"suggestion-{idx}", use_container_width=True):
                st.session_state.pending_question = prompt_text

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander(f"Evidence & sources · {len(message['sources'])}"):
                    for source in message["sources"]:
                        st.markdown(f"**[{source['id']}] {source['source']} · page {source['page']}**")
                        st.write(source["excerpt"])
    typed_question = st.chat_input("Ask anything about your documents…")
    question = typed_question or st.session_state.pop("pending_question", None)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"): st.markdown(question)
        with st.chat_message("assistant"):
            live_progress = st.empty()
            try:
                with st.spinner("Researching approved documents, analyzing evidence, and reviewing citations…"):
                    result = answer_question(
                        question,
                        store=vector_store(st.session_state.session_id),
                        api_key=st.session_state.get("user_groq_api_key", ""),
                        on_update=lambda _node, update: render_workflow_progress(
                            live_progress, update.get("workflow", [])
                        ),
                    )
            except Exception as exc:
                result = {"answer": f"The copilot could not complete this request ({type(exc).__name__}). Confirm the documents are indexed, then retry.", "status": "error", "sources": [], "workflow": []}
            status_labels = {"reviewed": ("Reviewed", "ok"), "unverified": ("Needs review", "warn"), "evidence_preview": ("Evidence preview", "warn"), "insufficient_evidence": ("Insufficient evidence", "warn"), "error": ("Retry available", "warn")}
            label, kind = status_labels.get(result["status"], (result["status"].replace("_", " ").title(), "warn"))
            cls = "status-ok" if kind == "ok" else "status-warn"
            st.markdown(f"<span class='{cls}'>● {label}</span>", unsafe_allow_html=True)
            c_answer, c_evidence = st.columns([1.55, 1])
            with c_answer:
                st.markdown("#### Executive response")
                st.markdown(result["answer"])
            with c_evidence:
                st.markdown("#### Evidence & sources")
                if result.get("sources"):
                    for source in result["sources"]:
                        with st.expander(f"[{source['id']}] {source['source']} · p. {source['page']}"):
                            st.write(source["excerpt"])
                            st.caption(f"Retrieval relevance: {source['score']:.0%}")
                else:
                    st.caption("No supporting passages were retrieved.")
            if result.get("workflow"):
                with st.expander("Agent workflow status"):
                    for step in result["workflow"]:
                        status = step["status"]
                        icon = "✓" if status == "complete" else "!" if "evidence" in status or "verified" in status else "·"
                        st.write(f"{icon} **{step['agent']}** — {status}")
            st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])})
            st.session_state.latest_result = result
    st.caption("AI-assisted insights. Human-led decisions.")

elif page == "Knowledge Base":
    st.markdown("<div class='eyebrow'>APPROVED DOCUMENTS</div><h1 style='margin:0;color:" + text_color + "'>Knowledge base & source viewer</h1><p style='color:" + muted + "'>Review the PDFs used for retrieval and inspect source passages.</p>", unsafe_allow_html=True)
    uploads = st.file_uploader("Add approved PDF documents", type=["pdf"], accept_multiple_files=True, key="knowledge_upload")
    if st.button("Index / refresh knowledge base", type="primary"):
        try:
            with st.spinner("Extracting text, preserving pages and building the local index…"):
                count, docs = index_documents(uploads)
            if count:
                st.success(f"Indexed {count} passages from {docs} PDFs.")
            else:
                st.warning("Add approved PDF documents first.")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
    files = available_pdfs()
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### Approved knowledge base")
        st.caption(f"{len(files)} PDF(s) available in this session · uploaded PDFs and indexes are isolated by browser session")
        if files:
            for file in files:
                try:
                    reader = PdfReader(str(file))
                    pages = len(reader.pages)
                except Exception:
                    pages = "Unreadable"
                st.markdown(f"<div class='tile' style='min-height:0;padding:.8rem 1rem;margin:.45rem 0'><b>{file.name}</b><span style='float:right;color:{muted}'>{pages} pages</span></div>", unsafe_allow_html=True)
        else:
            st.info("No documents yet. Upload approved PDFs above.")
    with right:
        st.markdown("### Source viewer")
        latest = st.session_state.latest_result or {}
        sources = latest.get("sources", [])
        if sources:
            for source in sources:
                st.markdown(f"**{source['source']} · page {source['page']}**")
                st.info(source["excerpt"])
                st.caption("Retrieved for the latest question")
        else:
            st.info("Ask a question in AI Copilot to see original supporting passages and page references here.")

elif page == "Agent Workflow":
    st.markdown("<div class='eyebrow'>ORCHESTRATION</div><h1 style='margin:0;color:" + text_color + "'>Research, analyze, review.</h1><p style='color:" + muted + "'>The workflow exposes status and evidence, not internal model reasoning.</p>", unsafe_allow_html=True)
    with st.form("agent_workflow_form"):
        workflow_question = st.text_input(
            "Question for the agents",
            placeholder="For example: What climate goals does Microsoft report?",
            key="workflow_question",
        )
        run_workflow = st.form_submit_button("Run agent workflow", type="primary", use_container_width=True)
    if run_workflow:
        if not workflow_question.strip():
            st.warning("Enter a question so the agents know what to research.")
        else:
            progress = st.empty()
            try:
                with st.spinner("Running Research, Analysis, and Review in LangGraph…"):
                    result = answer_question(
                        workflow_question,
                        store=vector_store(st.session_state.session_id),
                        api_key=st.session_state.get("user_groq_api_key", ""),
                        on_update=lambda _node, update: render_workflow_progress(
                            progress, update.get("workflow", [])
                        ),
                    )
            except Exception as exc:
                result = {
                    "answer": f"The workflow could not complete ({type(exc).__name__}). Check the knowledge index and retry.",
                    "status": "error",
                    "sources": [],
                    "workflow": [
                        {"agent": "Research Agent", "status": "not run"},
                        {"agent": "Analysis Agent", "status": "not run"},
                        {"agent": "Review Agent", "status": "not run"},
                    ],
                }
            st.session_state.latest_result = result
            st.session_state.messages.extend([
                {"role": "user", "content": workflow_question},
                {"role": "assistant", "content": result["answer"], "sources": result.get("sources", [])},
            ])
            st.rerun()
    workflow = (st.session_state.latest_result or {}).get("workflow", [])
    defaults = [
        ("01", "Ask a question", "Enter a question for the approved documents."),
        ("02", "Research Agent", "Retrieve relevant evidence and page metadata."),
        ("03", "Analysis Agent", "Synthesize findings from retrieved passages."),
        ("04", "Review Agent", "Check source references and evidence coverage."),
    ]
    status_by_agent = {item["agent"]: item["status"] for item in workflow}
    cols = st.columns(4)
    names = {"Research Agent": "Research Agent", "Analysis Agent": "Analysis Agent", "Review Agent": "Review Agent"}
    for i, (number, title, description) in enumerate(defaults):
        with cols[i]:
            status = ("Submitted" if workflow else "Ready") if i == 0 else status_by_agent.get(names.get(title, ""), "Ready")
            st.markdown(f"<div class='tile' style='min-height:135px'><div class='eyebrow'>{number}</div><div class='tile-title'>{title}</div><div class='tile-copy'>{description}</div><div style='margin-top:.55rem;color:{'#0f766e' if status=='complete' else '#b45309' if status not in ('Ready','pending') else muted};font-weight:700'>● {status}</div></div>", unsafe_allow_html=True)
    latest_result = st.session_state.latest_result or {}
    if latest_result:
        st.markdown("### Latest workflow result")
        label = latest_result.get("status", "unknown").replace("_", " ").title()
        st.caption(f"Outcome: {label}")
        st.markdown(latest_result.get("answer", "No answer was produced."))
        for source in latest_result.get("sources", []):
            with st.expander(f"[{source['id']}] {source['source']} · p. {source['page']}"):
                st.write(source["excerpt"])
    st.write("")
    good, limited = st.columns(2)
    with good:
        st.markdown("<div class='tile'><div class='tile-title' style='color:#0f766e'>Supported answer</div><div class='tile-copy'>Show a concise response, findings, and source excerpts.</div></div>", unsafe_allow_html=True)
    with limited:
        st.markdown("<div class='tile'><div class='tile-title' style='color:#b45309'>Insufficient evidence</div><div class='tile-copy'>Explain the limit, suggest a narrower question, and never invent an answer.</div></div>", unsafe_allow_html=True)
    st.caption("Additional states: searching, analyzing, reviewing, API unavailable, empty knowledge base, and retry. Only show completion when returned by the workflow.")

elif page == "Evaluation":
    st.markdown("<div class='eyebrow'>QUALITY & RELIABILITY</div><h1 style='margin:0;color:" + text_color + "'>Evaluation</h1><p style='color:" + muted + "'>Measure retrieval and grounding against a fixed, versioned question set.</p>", unsafe_allow_html=True)
    st.info("No evaluation results have been recorded yet. The project plan's 90% figure is a proposed target, not a measured result.")
    measures = [
        ("Retrieval relevance", "Did retrieved passages contain evidence needed to answer?"),
        ("Answer correctness", "Did the response match the reference answer?"),
        ("Grounding", "Was each factual statement supported by source text?"),
        ("Citation accuracy", "Did document and page references support the claim?"),
        ("Unsupported questions", "Did the copilot abstain when the answer was absent?"),
        ("Workflow reliability", "Did ingestion and question answering finish cleanly?"),
    ]
    cols = st.columns(3)
    for i, (title, desc) in enumerate(measures):
        with cols[i % 3]:
            st.markdown(f"<div class='tile' style='margin:.35rem 0'><div class='tile-title'>{title}</div><div class='tile-copy'>{desc}</div><div class='status-warn' style='margin-top:.6rem'>Not measured</div></div>", unsafe_allow_html=True)
    st.caption("Use the fixed document versions and evaluation checklist in docs/evaluation.md before making quality claims.")

elif page == "Chat History":
    st.markdown("<div class='eyebrow'>SESSION HISTORY</div><h1 style='margin:0;color:" + text_color + "'>Chat history</h1><p style='color:" + muted + "'>Conversations remain in this browser session only.</p>", unsafe_allow_html=True)
    if st.button("Clear session history"):
        st.session_state.messages = []
        st.session_state.latest_result = None
        st.rerun()
    if not st.session_state.messages:
        st.info("No questions in this session yet. Start a conversation from AI Copilot.")
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    st.caption(f"{len(message['sources'])} supporting source passage(s)")

