
from pathlib import Path

import pymupdf
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Extract text from a PDF and return one LangChain Document
    per page, preserving the source filename and page number.
    """
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    documents = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                )
            )

    if not documents:
        raise ValueError(
            f"No extractable text found in PDF: {pdf_path.name}"
        )

    return documents


def load_multiple_pdfs(file_paths: list[str | Path]) -> list[Document]:
    """Load multiple PDFs and combine their page documents."""
    all_documents = []

    for file_path in file_paths:
        all_documents.extend(load_pdf(file_path))

    return all_documents
