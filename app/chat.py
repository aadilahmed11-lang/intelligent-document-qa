
from pathlib import Path
import re

from rag.document_loader import load_multiple_pdfs
from rag.text_splitter import split_documents
from rag.vector_store import create_vector_store
from rag.retriever import create_retriever
from rag.chain import create_rag_chain, answer_question


UPLOAD_DIR = Path("data/uploads")


def process_uploaded_pdfs(uploaded_files):
    """Process uploaded PDFs and prepare the RAG pipeline."""

    if not uploaded_files:
        raise ValueError("Please upload at least one PDF.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    file_paths = []

    for uploaded_file in uploaded_files:
        safe_name = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            Path(uploaded_file.name).name,
        )

        if not safe_name.lower().endswith(".pdf"):
            raise ValueError(f"Invalid PDF file: {uploaded_file.name}")

        file_path = UPLOAD_DIR / safe_name
        file_path.write_bytes(uploaded_file.getvalue())

        file_paths.append(file_path)

    documents = load_multiple_pdfs(file_paths)

    chunks = split_documents(documents)

    vector_store = create_vector_store(chunks)

    retriever = create_retriever(vector_store, k=4)

    rag_chain = create_rag_chain()

    return retriever, rag_chain, len(documents), len(chunks)


def ask_question(query, retriever, rag_chain):
    """Answer a question using the prepared RAG pipeline."""

    return answer_question(query, retriever, rag_chain)
