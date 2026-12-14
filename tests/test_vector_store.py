
import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
)


class FakeEmbeddings(Embeddings):
    """Small deterministic embedding model for testing."""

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
def sample_chunks():
    return [
        Document(
            page_content="Machine learning is a branch of AI.",
            metadata={"source": "AI.pdf", "page": 1},
        ),
        Document(
            page_content="Databases store organized information.",
            metadata={"source": "DB.pdf", "page": 2},
        ),
    ]


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()


def test_create_vector_store(sample_chunks, fake_embeddings):
    vector_store = create_vector_store(
        sample_chunks,
        fake_embeddings,
    )

    assert vector_store.index.ntotal == 2


def test_similarity_search(sample_chunks, fake_embeddings):
    vector_store = create_vector_store(
        sample_chunks,
        fake_embeddings,
    )

    results = vector_store.similarity_search("machine learning", k=1)

    assert len(results) == 1
    assert "Machine learning" in results[0].page_content


def test_document_metadata_is_preserved(sample_chunks, fake_embeddings):
    vector_store = create_vector_store(
        sample_chunks,
        fake_embeddings,
    )

    results = vector_store.similarity_search("machine learning", k=1)

    assert results[0].metadata["source"] == "AI.pdf"
    assert results[0].metadata["page"] == 1


def test_save_and_load_vector_store(
    sample_chunks,
    fake_embeddings,
    tmp_path,
):
    vector_store = create_vector_store(
        sample_chunks,
        fake_embeddings,
    )

    index_path = tmp_path / "faiss_index"

    save_vector_store(vector_store, index_path)

    loaded_store = load_vector_store(
        fake_embeddings,
        index_path,
    )

    assert loaded_store.index.ntotal == 2


def test_empty_chunks_rejected(fake_embeddings):
    with pytest.raises(ValueError):
        create_vector_store([], fake_embeddings)
