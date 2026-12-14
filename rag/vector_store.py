
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from rag.embeddings import get_embedding_model


DEFAULT_INDEX_PATH = Path("storage/faiss_index")


def create_vector_store(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """Create a FAISS index from document chunks."""

    if not chunks:
        raise ValueError("Cannot create a vector store from empty chunks.")

    if embedding_model is None:
        embedding_model = get_embedding_model()

    return FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )


def save_vector_store(
    vector_store: FAISS,
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> None:
    """Save the FAISS index locally."""

    vector_store.save_local(str(index_path))


def load_vector_store(
    embedding_model: HuggingFaceEmbeddings | None = None,
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> FAISS:
    """Load a previously saved FAISS index."""

    index_path = Path(index_path)

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    if embedding_model is None:
        embedding_model = get_embedding_model()

    return FAISS.load_local(
        str(index_path),
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )
