
import pytest

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag.chain import create_rag_chain, answer_question


class FakeRetriever:

    def invoke(self, query):
        return [
            Document(
                page_content="Machine learning is a subset of artificial intelligence.",
                metadata={"source": "AI.pdf", "page": 2},
            ),
            Document(
                page_content="Machine learning models learn from data.",
                metadata={"source": "ML.pdf", "page": 5},
            ),
        ]


def fake_llm(prompt_value):
    """Simulate an LLM response without making an API request."""

    messages = prompt_value.to_messages()

    assert "Machine learning" in messages[0].content
    assert "AI.pdf" in messages[0].content

    return "Machine learning is a subset of artificial intelligence. [AI.pdf, page 2]"


@pytest.fixture
def rag_chain():
    return create_rag_chain(
        llm=RunnableLambda(fake_llm)
    )


@pytest.fixture
def retriever():
    return FakeRetriever()


def test_create_rag_chain(rag_chain):
    assert rag_chain is not None


def test_answer_question(rag_chain, retriever):
    result = answer_question(
        "What is machine learning?",
        retriever,
        rag_chain,
    )

    assert "Machine learning" in result["answer"]


def test_sources_are_returned(rag_chain, retriever):
    result = answer_question(
        "What is machine learning?",
        retriever,
        rag_chain,
    )

    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "AI.pdf"
    assert result["sources"][0]["page"] == 2


def test_empty_question_rejected(rag_chain, retriever):
    with pytest.raises(ValueError):
        answer_question("   ", retriever, rag_chain)


def test_no_documents_returns_fallback(rag_chain):
    class EmptyRetriever:
        def invoke(self, query):
            return []

    result = answer_question(
        "What is machine learning?",
        EmptyRetriever(),
        rag_chain,
    )

    assert result["sources"] == []
    assert "couldn't find" in result["answer"]
