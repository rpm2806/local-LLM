import pymupdf
import pytest

from pipeline import NO_MATCH, EmbeddingManager, RAGRetriever, VectorStore, process_pdf, rag_simple, split_documents


class EchoLLM:
    """Stands in for Ollama and returns the prompt it was given."""

    def invoke(self, prompt):
        return prompt


@pytest.fixture(scope="module")
def embedder():
    return EmbeddingManager()


def index(folder, embedder, *pages):
    folder.mkdir()
    pdf = pymupdf.open()
    for text in pages:
        pdf.new_page().insert_text((50, 72), text)
    pdf.save(folder / "sample.pdf")
    chunks = split_documents(process_pdf(folder))
    store = VectorStore()
    store.add_documents(chunks, embedder.generate_embeddings([c.page_content for c in chunks]))
    return RAGRetriever(store, embedder)


def test_finds_the_right_page(tmp_path, embedder):
    retriever = index(tmp_path / "a", embedder, "Mangoes ripen in early summer.", "The turbine spins at 3000 rpm.")
    best = retriever.retrieve("How fast does the turbine turn?")[0]
    assert "3000 rpm" in best["content"]
    assert 0 < best["similarity_score"] <= 1


def test_uploads_do_not_mix(tmp_path, embedder):
    index(tmp_path / "a", embedder, "The turbine spins at 3000 rpm.")
    second = index(tmp_path / "b", embedder, "Mangoes ripen in early summer.")
    assert all("turbine" not in r["content"] for r in second.retrieve("turbine speed", score_threshold=-1))


def test_braces_in_the_pdf_reach_the_prompt(tmp_path, embedder):
    retriever = index(tmp_path / "a", embedder, 'The config is {"speed": 3000}.')
    assert '{"speed": 3000}' in rag_simple("What is the config speed?", retriever, EchoLLM())


def test_no_match_skips_the_model(tmp_path, embedder):
    retriever = index(tmp_path / "a", embedder, "Mangoes ripen in early summer.")
    retriever.retrieve = lambda *args, **kwargs: []
    assert rag_simple("anything", retriever, EchoLLM()) == NO_MATCH
