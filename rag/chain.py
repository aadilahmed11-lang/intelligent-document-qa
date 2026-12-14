
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from rag.prompt import RAG_PROMPT


load_dotenv()


def create_llm():
    """Initialize the Gemini language model."""

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Add it to your .env file."
        )

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0,
        google_api_key=api_key,
    )


def create_rag_chain(llm=None):
    """Create the LangChain prompt-to-LLM pipeline."""

    if llm is None:
        llm = create_llm()

    return RAG_PROMPT | llm | StrOutputParser()


def answer_question(query: str, retriever, rag_chain) -> dict:
    """
    Retrieve relevant chunks and generate a grounded answer.
    """

    if not query.strip():
        raise ValueError("Question cannot be empty.")

    documents = retriever.invoke(query)
    print("\n========== RETRIEVED DOCUMENTS ==========")

    for i, document in enumerate(documents, start=1):
        print(f"\nResult {i}")
        print(f"Source: {document.metadata.get('source')}")
        print(f"Page: {document.metadata.get('page')}")
        print(f"Content: {document.page_content[:500]}")

    print("=========================================\n")

    if not documents:
        return {
            "answer": "I couldn't find the answer in the uploaded documents.",
            "sources": [],
        }

    context_parts = []
    sources = []

    for document in documents:
        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        context_parts.append(
            f"[Source: {source}, Page: {page}]\n"
            f"{document.page_content}"
        )

        source_info = {
            "source": source,
            "page": page,
        }

        if source_info not in sources:
            sources.append(source_info)

    context = "\n\n".join(context_parts)

    answer = rag_chain.invoke(
        {
            "context": context,
            "question": query,
        }
    )

    return {
        "answer": answer,
        "sources": sources,
    }
