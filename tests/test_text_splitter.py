
from langchain_core.documents import Document

from rag.text_splitter import split_documents


def test_split_documents_creates_chunks():
    document = Document(
        page_content="Artificial intelligence is transforming technology. " * 100,
        metadata={"source": "sample.pdf", "page": 1},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1


def test_chunk_size_is_respected():
    document = Document(
        page_content="Machine learning and artificial intelligence. " * 100,
        metadata={"source": "sample.pdf", "page": 1},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=40)

    assert all(len(chunk.page_content) <= 200 for chunk in chunks)


def test_metadata_is_preserved():
    document = Document(
        page_content="Deep learning is a subset of machine learning. " * 50,
        metadata={"source": "AI.pdf", "page": 3},
    )

    chunks = split_documents([document])

    assert all(chunk.metadata["source"] == "AI.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 3 for chunk in chunks)


def test_invalid_chunk_size():
    document = Document(page_content="Sample document.")

    try:
        split_documents([document], chunk_size=0)
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_invalid_overlap():
    document = Document(page_content="Sample document.")

    try:
        split_documents([document], chunk_size=100, chunk_overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        pass
