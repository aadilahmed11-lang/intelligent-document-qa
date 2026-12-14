
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import FAISS

from rag.vector_store import load_vector_store


def create_retriever(
    vector_store: FAISS,
    k: int = 4,
) -> BaseRetriever:
    """Create a retriever from an existing FAISS index."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve_documents(
    retriever: BaseRetriever,
    query: str,
) -> list[Document]:
    """Retrieve relevant document chunks for a query."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    return retriever.invoke(query)


def load_retriever(
    index_path: str = "storage/faiss_index",
    k: int = 4,
) -> BaseRetriever:
    """Load a saved FAISS index and create its retriever."""

    vector_store = load_vector_store(index_path=index_path)

    return create_retriever(vector_store, k=k)
