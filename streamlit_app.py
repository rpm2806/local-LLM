import streamlit as st
import tempfile
import os
from pathlib import Path

# Import everything from your pipeline
from pipeline import (
    process_pdf,
    split_documents,
    EmbeddingManager,
    VectorStore,
    RAGRetriever,
    rag_simple,
)
from langchain_ollama import OllamaLLM

# -------------------- Streamlit Page Setup --------------------
st.set_page_config(page_title="PDF Chat (RAG + Ollama)", layout="wide")
st.title("📘 Chat with your PDF — Local RAG + Ollama")

# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None
if "embedding_manager" not in st.session_state:
    st.session_state["embedding_manager"] = None
if "retriever" not in st.session_state:
    st.session_state["retriever"] = None
if "history" not in st.session_state:
    st.session_state["history"] = []
if "llm" not in st.session_state:
    st.session_state["llm"] = OllamaLLM(model="phi3", temperature=0.7)

# Sidebar for conversation history
with st.sidebar:
    st.header("🕘 Conversation History")
    if st.session_state["history"]:
        for q, a in reversed(st.session_state["history"]):
            st.markdown(f"**Q:** {q}")
            st.markdown(f"**A:** {a}")
            st.markdown("---")
    else:
        st.info("No questions yet.")

    if st.button("Clear history"):
        st.session_state["history"] = []
        st.rerun()

# -------------------- PDF Upload --------------------
uploaded_pdf = st.file_uploader("📂 Upload a PDF to process", type=["pdf"])

if uploaded_pdf:
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, uploaded_pdf.name)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_pdf.read())

    st.success(f"✅ Uploaded: {uploaded_pdf.name}")

    if st.button("⚙️ Process PDF"):
        with st.spinner("Processing and embedding your PDF..."):
            try:
                # 1️⃣ Load and chunk PDF
                docs = process_pdf(tmp_dir)
                chunks = split_documents(docs)
                if not chunks:
                    raise ValueError("No text found. Scanned PDFs need OCR first.")

                # 2️⃣ Initialize embedding manager
                st.session_state["embedding_manager"] = EmbeddingManager()

                # 3️⃣ Generate embeddings
                texts = [doc.page_content for doc in chunks]
                embeddings = st.session_state["embedding_manager"].generate_embeddings(texts)

                # 4️⃣ Create vector store and add documents
                st.session_state["vectorstore"] = VectorStore()
                st.session_state["vectorstore"].add_documents(chunks, embeddings)

                # 5️⃣ Create retriever
                st.session_state["retriever"] = RAGRetriever(
                    st.session_state["vectorstore"],
                    st.session_state["embedding_manager"]
                )

                st.success("✅ Processing complete! You can now ask questions.")
            except Exception as e:
                st.error(f"❌ Error during processing: {e}")

# -------------------- Q&A Section --------------------
st.markdown("---")
st.header("💬 Ask a question")

if st.session_state["retriever"] is None:
    st.info("Please upload and process a PDF first.")
else:
    query = st.text_input("Enter your question:")
    if st.button("🔍 Get Answer"):
        if query.strip() == "":
            st.warning("Please enter a valid question.")
        else:
            with st.spinner("Generating answer using Ollama..."):
                try:
                    response = rag_simple(
                        query,
                        st.session_state["retriever"],
                        st.session_state["llm"],
                        top_k=3
                    )

                    answer_text = response if isinstance(response, str) else str(response)
                    st.markdown("### 🧠 Answer")
                    st.write(answer_text)

                    # Save to history
                    st.session_state["history"].append((query, answer_text))
                except Exception as e:
                    st.error(f"❌ Error generating answer: {e}")
