"""Load PDFs, embed them, and answer questions from the most relevant chunks."""

import uuid
from pathlib import Path
from typing import Any, Dict, List

import chromadb
import numpy as np
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

NO_MATCH = "No relevant text was found in the PDF."


def process_pdf(pdf_directory):
    """Load every PDF in a directory, one document per page."""
    documents = []
    for pdf_file in sorted(Path(pdf_directory).glob("**/*.pdf")):
        pages = PyMuPDFLoader(str(pdf_file)).load()
        for page in pages:
            page.metadata["source_file"] = pdf_file.name
            page.metadata["file_type"] = "pdf"
        documents.extend(pages)
    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


class EmbeddingManager:
    """Turns text into embeddings with a SentenceTransformer model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts)


class VectorStore:
    """In-memory ChromaDB collection.

    Each store gets its own collection, so answers never mix two uploads.
    """

    def __init__(self):
        self.collection = chromadb.EphemeralClient().create_collection(
            name=f"pdf_{uuid.uuid4().hex}",
            # ChromaDB defaults to L2 distance; the retriever needs cosine.
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        self.collection.add(
            ids=[str(i) for i in range(len(documents))],
            embeddings=[embedding.tolist() for embedding in embeddings],
            metadatas=[doc.metadata for doc in documents],
            documents=[doc.page_content for doc in documents],
        )


class RAGRetriever:
    """Finds the chunks closest to a question."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Return up to top_k chunks, best first, with cosine similarity scores."""
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )
        matches = zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
        return [
            {"content": content, "metadata": metadata, "similarity_score": 1 - distance}
            for content, metadata, distance in matches
            if 1 - distance >= score_threshold
        ]


def rag_simple(query, retriever, llm, top_k=3):
    """Answer a question using only the retrieved chunks as context."""
    results = retriever.retrieve(query, top_k=top_k)
    if not results:
        return NO_MATCH

    context = "\n\n".join(doc["content"] for doc in results)
    return llm.invoke(
        "You are a knowledgeable assistant. Use the following context to answer the question.\n"
        f"Context:\n{context}\n"
        f"Question: {query}\n"
        "Answer:"
    )
