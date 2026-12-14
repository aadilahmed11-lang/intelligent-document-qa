
import pymupdf
import pytest

from rag.document_loader import load_pdf, load_multiple_pdfs


@pytest.fixture
def sample_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Artificial Intelligence is transforming technology.")

        page = pdf.new_page()
        page.insert_text((72, 72), "Machine learning is a branch of AI.")

        pdf.save(pdf_path)

    return pdf_path


def test_load_pdf_extracts_pages(sample_pdf):
    documents = load_pdf(sample_pdf)

    assert len(documents) == 2
    assert "Artificial Intelligence" in documents[0].page_content
    assert "Machine learning" in documents[1].page_content


def test_load_pdf_preserves_metadata(sample_pdf):
    documents = load_pdf(sample_pdf)

    assert documents[0].metadata["source"] == "sample.pdf"
    assert documents[0].metadata["page"] == 1
    assert documents[1].metadata["page"] == 2


def test_load_pdf_missing_file():
    with pytest.raises(FileNotFoundError):
        load_pdf("missing.pdf")


def test_load_pdf_rejects_non_pdf(tmp_path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        load_pdf(text_file)


def test_load_multiple_pdfs(sample_pdf, tmp_path):
    second_pdf = tmp_path / "second.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Natural language processing.")
        pdf.save(second_pdf)

    documents = load_multiple_pdfs([sample_pdf, second_pdf])

    assert len(documents) == 3
    assert documents[2].metadata["source"] == "second.pdf"
