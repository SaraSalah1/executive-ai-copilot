from __future__ import annotations

import re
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
    return any(
        phrase in normalized
        for phrase in ("summar", "overview", "key insight", "main point", "talk about", "what is it about")
    ) or any(phrase in question for phrase in ("لخص", "ملخص", "أهم النقاط", "اهم النقاط", "عن ماذا", "يتحدث عن")) or (
        "explain" in normalized and "about" in normalized
    )


def _valid_utf8_text(value: str) -> str:
    """Replace unpaired surrogate code points before sending PDF text to Groq."""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _research(state: CopilotState, *, store) -> CopilotState:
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
    overview_question = _is_document_overview_question(state["question"])
    result_limit = min(indexed_count, 20) if overview_question else TOP_K
    matches = store.similarity_search_with_relevance_scores(state["question"], k=result_limit)
    relevant = [(doc, score) for doc, score in matches if float(score) >= MIN_RELEVANCE_SCORE]
    # For broad summary requests against a small corpus, lexical scores tend to
    # under-rank useful introductory passages. Include the full small corpus so
    # the answer model can summarize only what the indexed source actually says.
    if overview_question:
        relevant = matches
    elif not relevant and matches:
        # Keep the best passages as context so a sparse or imperfect index does
        # not reject a useful query before the answer model can judge evidence.
        relevant = matches[: min(3, len(matches))]
    sources = [_source_record(i, doc, score) for i, (doc, score) in enumerate(relevant, start=1)]
    return {
        "sources": sources,
        "indexed_count": indexed_count,
        "workflow": [
            {"agent": "Research Agent", "status": "complete" if sources else "insufficient evidence"},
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

    context = _valid_utf8_text("\n\n".join(
        f"[{source['id']}] {source['source']}, page {source['page']}\n{source['excerpt']}"
        for source in sources
    ))
    question = _valid_utf8_text(state["question"])
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an executive knowledge assistant. Answer in the same language as the user's question. "
            "Answer ONLY from the supplied document passages. Do not infer, extrapolate, or connect topics "
            "unless the connection is explicitly stated in the passages. If the passages do not support an answer, "
            "state clearly in the user's language that there is not enough evidence in the sources. "
            "Cite EVERY factual claim and table row using a passage number in square brackets exactly, such as [1] or [2, 3]. "
            "Do not use other citation styles. Never invent a source, page number, metric, or missing detail. "
            "Be concise and distinguish facts from uncertainty. Do not make decisions or perform actions.",
        ),
        ("human", "Question: {question}\n\nRetrieved passages:\n{context}"),
    ])
    try:
        response = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key).invoke(
            prompt.format_messages(question=question, context=context)
        )
    except Exception as exc:
        workflow[1]["status"] = "request encoding error" if isinstance(exc, UnicodeEncodeError) else "API unavailable"
        workflow[2]["status"] = "not run"
        if isinstance(exc, UnicodeEncodeError):
            answer = "The AI service couldn't process this request. Please try again in a moment."
        else:
            answer = "The AI service couldn't complete this request. Please try again in a moment."
        return {
            "answer": answer,
            "status": "error",
            "workflow": workflow,
        }
    workflow[1]["status"] = "complete"
    workflow[2]["status"] = "reviewing"
    return {"answer": str(response.content).strip(), "status": "generated", "workflow": workflow}


def _review(state: CopilotState, *, api_key: str | None = None) -> CopilotState:
    workflow = list(state.get("workflow", []))
    if state.get("status") != "generated":
        return {"workflow": workflow}
    answer = state.get("answer", "")
    sources = state.get("sources", [])
    allowed = {str(source["id"]) for source in sources}
    citation_pattern = r"(?:\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+(?:\s*,\s*\d+)*)】)"
    citation_groups = [next(group for group in match if group) for match in re.findall(citation_pattern, answer)]
    cited = {number for group in citation_groups for number in re.findall(r"\d+", group)}
    valid = cited & allowed

    # Models occasionally ignore the requested citation format. Give the
    # reviewer one constrained repair pass using the same retrieved evidence.
    if not valid and api_key and sources:
        try:
            repair_prompt = ChatPromptTemplate.from_messages([
                ("system", "Repair the draft into a concise answer to the question using only the supplied evidence. Cite every factual claim with a valid source number in square brackets, for example [1]. Use only the listed source IDs. If evidence is insufficient, say so plainly and do not add unsupported claims."),
                ("human", "Question: {question}\n\nAllowed sources and passages:\n{context}\n\nDraft to repair:\n{draft}"),
            ])
            context = _valid_utf8_text("\n\n".join(
                f"[{source['id']}] {source['source']}, page {source['page']}\n{source['excerpt']}"
                for source in sources
            ))
            repaired = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key).invoke(
                repair_prompt.format_messages(
                    question=_valid_utf8_text(state.get("question", "")),
                    context=context,
                    draft=_valid_utf8_text(answer),
                )
            )
            answer = str(repaired.content).strip()
            citation_groups = [next(group for group in match if group) for match in re.findall(citation_pattern, answer)]
            cited = {number for group in citation_groups for number in re.findall(r"\d+", group)}
            valid = cited & allowed
        except Exception:
            # The original response remains subject to the same strict checks.
            pass

    def keep_allowed_citations(match: re.Match[str]) -> str:
        numbers = re.findall(r"\d+", next(group for group in match.groups() if group))
        kept = [number for number in numbers if number in allowed]
        return f"[{', '.join(kept)}]" if kept else ""

    answer = re.sub(citation_pattern, keep_allowed_citations, answer)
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
            "answer": "I couldn't verify the generated response against the retrieved source references. Review the passages below or ask a narrower question.",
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
    graph.add_node("research", lambda state: _research(state, store=store))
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
    """Run the LangGraph workflow, optionally reporting each completed node."""
    result: CopilotState = {}
    graph = build_graph(store=store, api_key=api_key)
    for update in graph.stream({"question": question.strip()}, stream_mode="updates"):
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

