
import pytest

from rag.embeddings import get_embedding_model, generate_embedding


def test_embedding_model_loads():
    model = get_embedding_model()

    assert model is not None


def test_embedding_dimensions():
    embedding = generate_embedding("Artificial intelligence is fascinating.")

    assert len(embedding) == 384


def test_embedding_values_are_valid():
    embedding = generate_embedding("Machine learning is a branch of AI.")

    assert all(isinstance(value, float) for value in embedding)


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        generate_embedding("   ")


def test_similar_sentences_have_high_similarity():
    model = get_embedding_model()

    first = model.embed_query("How does a car work?")
    second = model.embed_query("Explain how an automobile functions.")

    similarity = sum(a * b for a, b in zip(first, second))

    assert similarity > 0.5
