from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from .settings import GROQ_MODEL, MIN_RELEVANCE_SCORE, TOP_K


class CopilotState(TypedDict, total=False):
    question: str
    sources: list[dict[str, Any]]
    indexed_count: int
    answer: str
    status: str
    workflow: list[dict[str, str]]
    cited_ids: list[int]


def _source_record(index: int, document, score: float) -> dict[str, Any]:
    metadata = document.metadata
    return {
        "id": index,
        "source": str(metadata.get("source", "Unknown document")),
        "page": metadata.get("page", "?"),
        "score": round(float(score), 3),
        "excerpt": document.page_content.strip(),
    }


def _is_document_overview_question(question: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    return (
        any(
            phrase in normalized
            for phrase in (
                "summar",
                "overview",
                "key insight",
                "main point",
                "talk about",
                "what is it about",
            )
        )
        or any(
            phrase in question
            for phrase in (
                "لخص",
                "ملخص",
                "أهم النقاط",
                "اهم النقاط",
                "عن ماذا",
                "يتحدث عن",
            )
        )
        or ("explain" in normalized and "about" in normalized)
    )


def _valid_utf8_text(value: str) -> str:
    return value.encode("utf-8", errors="replace").decode("utf-8")


_CITATION_BRACKETS = str.maketrans({
    "［": "[",
    "］": "]",
    "【": "[",
    "】": "]",
    "〔": "[",
    "〕": "]",
    "〖": "[",
    "〗": "]",
    "﹝": "[",
    "﹞": "]",
})
_CITATION_GROUP_PATTERN = re.compile(r"\[([^\[\]]{1,48})\]")


def _canonicalize_citations(
    answer: str, allowed_ids: set[str]
) -> tuple[str, set[str]]:
    """Normalize localized citation digits and keep only retrieved source IDs."""
    cited: set[str] = set()

    def canonicalize_group(match: re.Match[str]) -> str:
        body = "".join(
            str(unicodedata.decimal(char)) if char.isdecimal() else char
            for char in match.group(1)
        )
        body = body.replace("،", ",").replace("，", ",").replace("؛", ",").replace("；", ",")
        if not re.fullmatch(r"\s*\d+(?:\s*[,;]\s*\d+)*\s*", body):
            return match.group(0)

        numbers = re.findall(r"\d+", body)
        kept = list(dict.fromkeys(number for number in numbers if number in allowed_ids))
        cited.update(kept)
        return f"[{', '.join(kept)}]" if kept else ""

    normalized = answer.translate(_CITATION_BRACKETS)
    return _CITATION_GROUP_PATTERN.sub(canonicalize_group, normalized), cited


def _contains_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]", text))


def _resolve_target_language(question: str) -> str:
    return "Arabic" if _contains_arabic(question) else "English"


def _translate_query_for_search(question: str, api_key: str | None) -> str:
    api_key = (api_key or "").strip()
    if (
        not _contains_arabic(question)
        or not api_key
        or not api_key.isascii()
        or not api_key.isprintable()
    ):
        return question
    try:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Translate the user's question into a concise English search query for document retrieval. "
                "Preserve all numbers, years, company names, and financial or technical terms. "
                "Output exclusively the English search query.",
            ),
            ("human", "{question}"),
        ])
        response = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key).invoke(
            prompt.format_messages(question=_valid_utf8_text(question))
        )
        translated = str(response.content).strip()
        return translated or question
    except Exception:
        return question


def _enforce_language_if_needed(
    answer: str,
    question: str,
    context: str,
    target_language: str,
    api_key: str,
) -> str:
    if _contains_cjk(answer):
        try:
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You are an executive editor. Rewrite the draft into a clear, constructive, and concise answer "
                    f"written exclusively in {target_language} using standard {target_language} script only. "
                    "Ground every statement strictly in the provided passages and keep exact square-bracket citations such as [1] or [2, 3].",
                ),
                (
                    "human",
                    "Question: {question}\n\nRetrieved passages:\n{context}\n\nDraft:\n{draft}",
                ),
            ])
            rewritten = ChatGroq(
                model=GROQ_MODEL, temperature=0, api_key=api_key
            ).invoke(
                prompt.format_messages(
                    question=_valid_utf8_text(question),
                    context=_valid_utf8_text(context),
                    draft=_valid_utf8_text(answer),
                )
            )
            cleaned = str(rewritten.content).strip()
            return cleaned or answer
        except Exception:
            return answer
    return answer


def _research(
    state: CopilotState, *, store, api_key: str | None = None
) -> CopilotState:
    indexed_count = int(store._collection.count())
    if not indexed_count:
        return {
            "sources": [],
            "indexed_count": 0,
            "workflow": [
                {"agent": "Research Agent", "status": "no documents indexed"},
                {"agent": "Analysis Agent", "status": "pending"},
                {"agent": "Review Agent", "status": "pending"},
            ],
        }
    question = state["question"]
    overview_question = _is_document_overview_question(question)
    result_limit = min(indexed_count, 20) if overview_question else TOP_K

    search_query = _translate_query_for_search(question, api_key)
    matches = store.similarity_search_with_relevance_scores(
        search_query, k=result_limit
    )

    if search_query != question:
        original_matches = store.similarity_search_with_relevance_scores(
            question, k=result_limit
        )
        merged: dict[tuple[str, Any, str], tuple[Any, float]] = {}
        for doc, score in matches + original_matches:
            key = (
                str(doc.metadata.get("source", "")),
                doc.metadata.get("page", "?"),
                doc.page_content.strip(),
            )
            if key not in merged or float(score) > float(merged[key][1]):
                merged[key] = (doc, float(score))
        matches = sorted(
            merged.values(), key=lambda item: float(item[1]), reverse=True
        )[:result_limit]

    relevant = [
        (doc, score) for doc, score in matches if float(score) >= MIN_RELEVANCE_SCORE
    ]
    if overview_question:
        relevant = matches
    elif not relevant and matches:
        relevant = matches[: min(3, len(matches))]

    sources = [
        _source_record(i, doc, score)
        for i, (doc, score) in enumerate(relevant, start=1)
    ]
    return {
        "sources": sources,
        "indexed_count": indexed_count,
        "workflow": [
            {
                "agent": "Research Agent",
                "status": "complete" if sources else "insufficient evidence",
            },
            {"agent": "Analysis Agent", "status": "pending"},
            {"agent": "Review Agent", "status": "pending"},
        ],
    }


def _analysis(state: CopilotState, *, api_key: str | None = None) -> CopilotState:
    sources = state.get("sources", [])
    workflow = list(state.get("workflow", []))
    if not sources:
        workflow[1]["status"] = "not run"
        workflow[2]["status"] = "not run"
        if state.get("indexed_count", 0) == 0:
            return {
                "answer": "Your PDFs are not ready to search yet. Open **Your documents**, prepare the files, and try again.",
                "status": "empty_index",
                "workflow": workflow,
            }
        return {
            "answer": "I couldn't find enough relevant evidence in the indexed documents to answer that. Try a more specific question or add the document that contains the information.",
            "status": "insufficient_evidence",
            "workflow": workflow,
        }
    api_key = (api_key or "").strip()
    if not api_key:
        workflow[1]["status"] = "generation unavailable"
        workflow[2]["status"] = "not run"
        return {
            "answer": "**Evidence preview:** Relevant passages were found, but AI answer generation is not configured for this deployment. Open the source passages to review the evidence. For a local setup, add your own key to `.env` and restart the app.",
            "status": "evidence_preview",
            "workflow": workflow,
        }
    if not api_key.isascii() or not api_key.isprintable():
        workflow[1]["status"] = "invalid key characters"
        workflow[2]["status"] = "not run"
        return {
            "answer": "The Groq API key contains unsupported characters. Clear the key field and paste your key again as plain text, without quotes or spaces.",
            "status": "invalid_api_key",
            "workflow": workflow,
        }

    question = _valid_utf8_text(state["question"])
    target_language = _resolve_target_language(question)
    context = _valid_utf8_text(
        "\n\n".join(
            f"[{source['id']}] {source['source']}, page {source['page']}\n{source['excerpt']}"
            for source in sources
        )
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            f"You are a helpful, clear, and precise executive knowledge assistant. "
            f"LANGUAGE REQUIREMENT: Respond exclusively in {target_language}. "
            f"Every word, heading, bullet point, and explanation must be written strictly in {target_language} using standard {target_language} script only. "
            f"EVIDENCE AND TONE: Provide a constructive, well-structured, and direct answer grounded entirely in the provided document passages. "
            f"Lead with the confirmed facts, figures, and insights available in the sources. "
            f"When a detail is partially covered or absent from the passages, clearly state in {target_language} what the sources show and calmly note which specific information would require additional documents. "
            f"Attach exact square-bracket citations such as [1] or [2, 3] to every factual statement and table row, matching only the provided passage numbers. "
            f"Always write citation IDs with ASCII digits 0-9, even in Arabic answers; do not translate or localize source IDs. "
            f"Keep the response concise, accurate, and executive-ready.",
        ),
        ("human", "Question: {question}\n\nRetrieved passages:\n{context}"),
    ])
    try:
        response = ChatGroq(
            model=GROQ_MODEL, temperature=0, api_key=api_key
        ).invoke(prompt.format_messages(question=question, context=context))
    except Exception as exc:
        workflow[1]["status"] = (
            "request encoding error"
            if isinstance(exc, UnicodeEncodeError)
            else "API unavailable"
        )
        workflow[2]["status"] = "not run"
        answer = "The AI service couldn't complete this request. Please try again in a moment."
        return {
            "answer": answer,
            "status": "error",
            "workflow": workflow,
        }

    answer = _enforce_language_if_needed(
        str(response.content).strip(),
        question=question,
        context=context,
        target_language=target_language,
        api_key=api_key,
    )
    workflow[1]["status"] = "complete"
    workflow[2]["status"] = "reviewing"
    return {
        "answer": answer,
        "status": "generated",
        "workflow": workflow,
    }


def _review(state: CopilotState, *, api_key: str | None = None) -> CopilotState:
    workflow = list(state.get("workflow", []))
    if state.get("status") != "generated":
        return {"workflow": workflow}
    answer = state.get("answer", "")
    sources = state.get("sources", [])
    allowed = {str(source["id"]) for source in sources}
    answer, valid = _canonicalize_citations(answer, allowed)

    question = _valid_utf8_text(state.get("question", ""))
    target_language = _resolve_target_language(question)
    context = _valid_utf8_text(
        "\n\n".join(
            f"[{source['id']}] {source['source']}, page {source['page']}\n{source['excerpt']}"
            for source in sources
        )
    )

    if not valid and api_key and sources:
        try:
            repair_prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    f"You are an executive editor. Rewrite the draft into a clear, constructive, and concise answer "
                    f"written exclusively in {target_language} using standard {target_language} script only. "
                    f"Base every statement strictly on the supplied passages and cite each factual claim with its exact source number in square brackets, such as [1] or [2, 3]. "
                    f"Always write citation IDs with ASCII digits 0-9, even in Arabic answers; do not translate or localize source IDs. "
                    f"When the passages only cover part of the question, highlight the supported facts first and clearly note in {target_language} what additional detail is outside the current sources.",
                ),
                (
                    "human",
                    "Question: {question}\n\nAllowed sources and passages:\n{context}\n\nDraft to repair:\n{draft}",
                ),
            ])
            repaired = ChatGroq(
                model=GROQ_MODEL, temperature=0, api_key=api_key
            ).invoke(
                repair_prompt.format_messages(
                    question=question,
                    context=context,
                    draft=_valid_utf8_text(answer),
                )
            )
            answer = str(repaired.content).strip()
            answer, valid = _canonicalize_citations(answer, allowed)
        except Exception:
            pass

    if api_key and sources:
        answer = _enforce_language_if_needed(
            answer,
            question=question,
            context=context,
            target_language=target_language,
            api_key=api_key,
        )

    answer, valid = _canonicalize_citations(answer, allowed)
    is_abstention = re.search(
        r"(?:\b(?:not enough (?:relevant )?evidence|insufficient evidence|cannot find|can't find|not mentioned|not present|(?:does not|doesn't|do not|don't) (?:state|mention|provide|include|contain|find))\b|لا توجد أدلة كافية|لا يوجد دليل كاف|غير مذكور|غير متوفر|لا يتوفر|لا تحتوي المصادر|غير وارد في المصادر)",
        answer,
        flags=re.IGNORECASE,
    )
    if is_abstention and not valid:
        workflow[2]["status"] = "complete"
        return {
            "answer": answer,
            "status": "insufficient_evidence",
            "workflow": workflow,
            "sources": sources,
        }
    if not answer or not valid:
        workflow[2]["status"] = "not verified"
        return {
            "answer": (
                "تعذّر التحقق من مراجع الإجابة. راجع المقاطع المصدرية أدناه أو اسأل سؤالاً أكثر تحديداً."
                if _contains_arabic(question)
                else "I couldn't verify the generated response against the retrieved source references. Review the passages below or ask a narrower question."
            ),
            "status": "unverified",
            "workflow": workflow,
            "sources": sources,
        }
    workflow[2]["status"] = "complete"
    return {
        "answer": answer,
        "status": "reviewed",
        "workflow": workflow,
        "sources": [source for source in sources if str(source["id"]) in valid],
        "cited_ids": [int(source_id) for source_id in valid],
    }


def build_graph(*, store, api_key: str | None = None):
    graph = StateGraph(CopilotState)
    graph.add_node(
        "research", lambda state: _research(state, store=store, api_key=api_key)
    )
    graph.add_node("analysis", lambda state: _analysis(state, api_key=api_key))
    graph.add_node("review", lambda state: _review(state, api_key=api_key))
    graph.set_entry_point("research")
    graph.add_edge("research", "analysis")
    graph.add_edge("analysis", "review")
    graph.add_edge("review", END)
    return graph.compile()


def answer_question(
    question: str,
    *,
    store,
    api_key: str | None = None,
    on_update: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    result: CopilotState = {}
    graph = build_graph(store=store, api_key=api_key)
    for update in graph.stream(
        {"question": question.strip()}, stream_mode="updates"
    ):
        for node_name, node_result in update.items():
            result.update(node_result)
            if on_update:
                on_update(node_name, node_result)
    return {
        "answer": result.get("answer", "No answer was produced."),
        "status": result.get("status", "unknown"),
        "sources": result.get("sources", []),
        "workflow": result.get("workflow", []),
    }
