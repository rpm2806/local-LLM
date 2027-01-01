# Local PDF Chat

Upload a PDF and ask questions about it. Both the embeddings and the language model run on your own machine.

## How it works

1. PyMuPDF reads the PDF, page by page.
2. The text is split into 1,000-character chunks with a 200-character overlap.
3. `all-MiniLM-L6-v2` turns each chunk into an embedding, stored in ChromaDB.
4. For each question, the three closest chunks are passed to `phi3` through Ollama, which writes the answer.

## Run locally

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
ollama pull phi3
uv run streamlit run streamlit_app.py
```

The first run downloads the embedding model. PDFs need selectable text; scanned pages need OCR first.

## Files

| File | Contents |
|---|---|
| `streamlit_app.py` | Upload, chat and history interface |
| `pipeline.py` | Loading, chunking, embedding, storage and retrieval |
| `test_pipeline.py` | Tests, run with `uv run pytest` |
| `notebook/` | Experiments behind the pipeline |

## Stack

Python, Streamlit, LangChain, Sentence Transformers, ChromaDB, Ollama

## Author

[Rupam Kumar](https://github.com/rpm2806)
