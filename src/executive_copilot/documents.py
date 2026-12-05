from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .settings import CHUNK_OVERLAP, CHUNK_SIZE


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def load_and_split_pdfs(paths: list[Path]) -> list[Document]:
    """Load and split page-aware text. Intended for small previews and tooling."""
    splitter = _splitter()
    chunks: list[Document] = []
    failures: list[str] = []
    for path in paths:
        try:
            for page in PyPDFLoader(str(path)).lazy_load():
                page.metadata["source"] = path.name
                page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
                page.page_content = " ".join(page.page_content.split())
                if page.page_content:
                    chunks.extend(splitter.split_documents([page]))
        except Exception as exc:
            failures.append(f"{path.name}: {exc}")
    if not chunks:
        detail = "; ".join(failures) if failures else "the PDFs contain no extractable text"
        raise ValueError(f"No readable PDF text was found ({detail}).")
    _assign_chunk_ids(chunks)
    return chunks


def _assign_chunk_ids(chunks: list[Document]) -> None:
    for chunk in chunks:
        key = "|".join(
            [chunk.metadata["source"], str(chunk.metadata["page"]),
             str(chunk.metadata.get("start_index", 0)), chunk.page_content]
        )
        chunk.metadata["chunk_id"] = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_pdfs(
    paths: list[Path],
    *,
    store,
    on_progress: Callable[[int, int, str], None] | None = None,
    chunks_per_batch: int = 128,
) -> tuple[int, list[str]]:
    """Index PDFs sequentially and write small vector batches to limit peak memory."""
    if not paths:
        return 0, []

    splitter = _splitter()
    failures: list[str] = []
    total_chunks = 0
    ready_files = 0
    pending: list[Document] = []
    for file_number, path in enumerate(paths, start=1):
        file_has_chunks = False
        try:
            content_hash = _file_hash(path)
            stored = store.get(where={"source": path.name}, limit=1)
            metadata = next(iter(stored.get("metadatas", []) or []), None)
            if metadata and metadata.get("file_hash") == content_hash:
                ready_files += 1
                if on_progress:
                    on_progress(file_number, len(paths), path.name)
                continue
            store.delete(where={"source": path.name})
        except Exception as exc:
            failures.append(f"{path.name}: couldn't check existing index ({type(exc).__name__})")
            if on_progress:
                on_progress(file_number, len(paths), path.name)
            continue
        try:
            for page in PyPDFLoader(str(path)).lazy_load():
                page.metadata["source"] = path.name
                page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
                page.metadata["file_hash"] = content_hash
                page.page_content = " ".join(page.page_content.split())
                if not page.page_content:
                    continue
                for chunk in splitter.split_documents([page]):
                    _assign_chunk_ids([chunk])
                    pending.append(chunk)
                    file_has_chunks = True
                    if len(pending) >= chunks_per_batch:
                        store.add_documents(pending, ids=[item.metadata["chunk_id"] for item in pending])
                        total_chunks += len(pending)
                        pending.clear()
            if not file_has_chunks:
                failures.append(f"{path.name}: no searchable text found")
            else:
                ready_files += 1
        except Exception as exc:
            failures.append(f"{path.name}: {type(exc).__name__}")
            if file_has_chunks:
                ready_files += 1
        if on_progress:
            on_progress(file_number, len(paths), path.name)

    if pending:
        store.add_documents(pending, ids=[item.metadata["chunk_id"] for item in pending])
        total_chunks += len(pending)
    if not ready_files:
        detail = "; ".join(failures) or "the PDFs contain no extractable text"
        raise ValueError(f"No readable PDF text was found ({detail}).")
    return total_chunks, failures

