
import streamlit as st

from app.chat import process_uploaded_pdfs, ask_question


def run_app():
    st.set_page_config(
        page_title="Document Q&A System",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 Document Question Answering System")

    st.write(
        "Upload PDF documents and ask questions based on their content."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing your documents..."):
                try:
                    retriever, rag_chain, page_count, chunk_count = (
                        process_uploaded_pdfs(uploaded_files)
                    )

                    st.session_state.retriever = retriever
                    st.session_state.rag_chain = rag_chain
                    st.session_state.messages = []

                    st.success("Documents processed successfully!")

                    st.write(f"Pages extracted: {page_count}")
                    st.write(f"Chunks created: {chunk_count}")

                except Exception as error:
                    st.error(f"Document processing failed: {error}")

    if (
        "retriever" in st.session_state
        and "rag_chain" in st.session_state
    ):
        st.divider()
        st.subheader("Ask questions about your documents")

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if message.get("sources"):
                    with st.expander("View sources"):
                        for source in message["sources"]:
                            st.write(
                                f'{source["source"]} — '
                                f'Page {source["page"]}'
                            )

        query = st.chat_input("Ask a question about your PDFs...")

        if query:
            st.session_state.messages.append(
                {"role": "user", "content": query}
            )

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Searching documents and generating answer..."):
                    try:
                        result = ask_question(
                            query,
                            st.session_state.retriever,
                            st.session_state.rag_chain,
                        )

                        st.markdown(result["answer"])

                        if result["sources"]:
                            with st.expander("View sources"):
                                for source in result["sources"]:
                                    st.write(
                                        f'{source["source"]} — '
                                        f'Page {source["page"]}'
                                    )

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": result["answer"],
                                "sources": result["sources"],
                            }
                        )

                    except Exception as error:
                        st.error(f"Question answering failed: {error}")
