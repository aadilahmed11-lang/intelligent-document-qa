
import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.vector_store import create_vector_store
from rag.retriever import create_retriever, retrieve_documents


class FakeEmbeddings(Embeddings):

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        text = text.lower()

        if "machine" in text:
            return [1.0, 0.0, 0.0]

        if "database" in text:
            return [0.0, 1.0, 0.0]

        return [0.0, 0.0, 1.0]


@pytest.fixture
def retriever():
    documents = [
        Document(
            page_content="Machine learning is a branch of artificial intelligence.",
            metadata={"source": "AI.pdf", "page": 1},
        ),
        Document(
            page_content="Databases organize and store information.",
            metadata={"source": "DB.pdf", "page": 2},
        ),
        Document(
            page_content="Machine learning models learn from data.",
            metadata={"source": "ML.pdf", "page": 3},
        ),
    ]

    embeddings = FakeEmbeddings()
    vector_store = create_vector_store(documents, embeddings)

    return create_retriever(vector_store, k=2)


def test_create_retriever(retriever):
    assert retriever is not None


def test_retrieve_relevant_documents(retriever):
    results = retrieve_documents(retriever, "machine learning")

    assert len(results) == 2
    assert all("Machine learning" in doc.page_content for doc in results)


def test_retrieved_metadata_is_preserved(retriever):
    results = retrieve_documents(retriever, "machine learning")

    assert all("source" in doc.metadata for doc in results)
    assert all("page" in doc.metadata for doc in results)


def test_empty_query_rejected(retriever):
    with pytest.raises(ValueError):
        retrieve_documents(retriever, "   ")


def test_invalid_k_rejected():
    with pytest.raises(ValueError):
        create_retriever(None, k=0)
