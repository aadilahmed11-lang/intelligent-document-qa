
from langchain_huggingface import HuggingFaceEmbeddings


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load the local Sentence Transformers embedding model.
    """

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def generate_embedding(text: str) -> list[float]:
    """
    Convert a single text string into a numerical vector.
    """

    if not text.strip():
        raise ValueError("Cannot generate embeddings for empty text.")

    model = get_embedding_model()

    return model.embed_query(text)
