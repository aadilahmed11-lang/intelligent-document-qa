# Intelligent Document Q&A Assistant

An AI-powered Document Question Answering application built using **Retrieval-Augmented Generation (RAG)**. It allows users to upload PDF documents and ask questions in natural language, receiving context-aware answers based on the uploaded content.

The application retrieves relevant information from documents and generates answers using Google's Gemini model, along with source references indicating the document and page number.

## Features

- **Multiple PDF Upload:** Upload and process multiple PDF documents.
- **Document Processing:** Extract text from PDFs while preserving page-level metadata.
- **Text Chunking:** Split documents into smaller overlapping chunks for efficient retrieval.
- **Local Text Embeddings:** Generate semantic embeddings using Sentence Transformers.
- **Vector Database:** Store and retrieve document embeddings using FAISS.
- **Semantic Retrieval:** Find relevant document sections based on natural-language questions.
- **RAG-Based Question Answering:** Generate answers using retrieved document context and Gemini.
- **Source Citations:** Display the source filename and page number for answers.
- **Hallucination Reduction:** Instruct the LLM to answer using the provided document context and acknowledge when information is unavailable.
- **Interactive Interface:** Chat with uploaded documents through Streamlit.

## Technology Stack

| Category             | Technologies                   |
| -------------------- | ------------------------------ |
| Programming Language | Python                         |
| LLM Framework        | LangChain                      |
| LLM                  | Google Gemini                  |
| Embedding Model      | Sentence Transformers          |
| Embedding Model Used | all-MiniLM-L6-v2               |
| Vector Database      | FAISS                          |
| PDF Processing       | PyMuPDF                        |
| Text Splitting       | RecursiveCharacterTextSplitter |
| User Interface       | Streamlit                      |
| Testing              | Pytest                         |

## Project Architecture

```text
User uploads PDF documents
          |
          v
     PDF Loader
          |
          v
    Text Extraction
          |
          v
     Text Splitting
          |
          v
   Embedding Generation
          |
          v
    FAISS Vector Store
          |
          v
    User asks a question
          |
          v
    Semantic Retrieval
          |
          v
    Retrieved Context
          |
          v
     RAG Prompt
          |
          v
      Gemini LLM
          |
          v
   Generated Answer
          |
          v
    Source Citations
```

## Project Structure

```text
intelligent-document-qa/
│
├── app/
│   ├── chat.py
│   ├── ui.py
│   └── __init__.py
│
├── rag/
│   ├── chain.py
│   ├── config.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── prompt.py
│   ├── retriever.py
│   ├── text_splitter.py
│   ├── vector_store.py
│   └── __init__.py
│
├── data/
│   ├── uploads/
│   └── processed/
│
├── storage/
│   └── faiss_index/
│
├── tests/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/intelligent-document-qa.git
cd intelligent-document-qa
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_available_gemini_model
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

Never upload your `.env` file or expose your API key publicly.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## How It Works

1. Users upload one or more PDF documents.
2. PyMuPDF extracts text from each document page.
3. RecursiveCharacterTextSplitter divides the extracted text into overlapping chunks.
4. Sentence Transformers converts the chunks into vector embeddings.
5. FAISS stores the embeddings and enables similarity-based retrieval.
6. When a user asks a question, the retriever identifies relevant document chunks.
7. The retrieved context is passed to Gemini through a RAG prompt.
8. Gemini generates an answer grounded in the retrieved content.
9. The application displays the answer with source document and page references.

## Running Tests

Run the test suite from the project root:

```bash
python -m pytest -v
```

## Learning Outcomes

This project demonstrates practical implementation of:

- Large Language Model (LLM) integration
- Retrieval-Augmented Generation (RAG)
- Document ingestion and preprocessing
- Text chunking and overlap strategies
- Text embeddings and vector representations
- Semantic similarity search
- FAISS vector database operations
- LangChain chains and prompts
- Context-grounded question answering
- Source attribution
- Python application testing

## Future Improvements

Potential extensions include:

- Hybrid search using keyword and semantic retrieval.
- Reranking retrieved document chunks.
- Conversation memory and improved follow-up handling.
- Retrieval evaluation using standard metrics.

## Author

**Aadil Ahmed I**

B.Tech Information Technology Student

Interested in Artificial Intelligence, Generative AI, LLMs, RAG Systems, and AI Engineering.

---

⭐ If you find this project useful, consider giving the repository a star.
