from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from sklearn.feature_extraction.text import HashingVectorizer

from .settings import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_BACKEND, EMBEDDING_MODEL


class LocalHashEmbeddings(Embeddings):
    """Fast offline lexical vectors; useful for a zero-download demo."""

    def __init__(self) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=4096,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            stop_words="english",
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.vectorizer.transform([text]).toarray()[0].tolist()


def get_vector_store(*, persist_directory=None, collection_name: str | None = None) -> Chroma:
    if EMBEDDING_BACKEND == "sentence-transformers":
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        embeddings = LocalHashEmbeddings()
    index_dir = persist_directory or CHROMA_DIR
    index_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name or COLLECTION_NAME,
        persist_directory=str(index_dir),
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

