from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .settings import CHUNK_OVERLAP, CHUNK_SIZE


def load_and_split_pdfs(paths: list[Path]) -> list[Document]:
    """Extract page-aware text and split it while preserving source metadata."""
    pages: list[Document] = []
    failures: list[str] = []
    for path in paths:
        try:
            loaded = PyPDFLoader(str(path)).load()
            for page in loaded:
                page.metadata["source"] = path.name
                page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
                page.page_content = " ".join(page.page_content.split())
                if page.page_content:
                    pages.append(page)
        except Exception as exc:
            failures.append(f"{path.name}: {exc}")
    if not pages:
        detail = "; ".join(failures) if failures else "the PDFs contain no extractable text"
        raise ValueError(f"No readable PDF text was found ({detail}).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for chunk in chunks:
        key = "|".join(
            [chunk.metadata["source"], str(chunk.metadata["page"]),
             str(chunk.metadata.get("start_index", 0)), chunk.page_content]
        )
        chunk.metadata["chunk_id"] = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return chunks


def ingest_pdfs(paths: list[Path], *, store) -> int:
    chunks = load_and_split_pdfs(paths)
    store.add_documents(chunks, ids=[chunk.metadata["chunk_id"] for chunk in chunks])
    return len(chunks)

