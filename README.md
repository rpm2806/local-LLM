# Local PDF Chat

Upload a PDF and ask questions about it. Both the embeddings and the language model run on your own machine.

## How it works

1. PyMuPDF reads the PDF, page by page.
2. The text is split into 1,000-character chunks with a 200-character overlap.
3. `all-MiniLM-L6-v2` turns each chunk into an embedding, stored in ChromaDB.
4. For each question, the three closest chunks are passed to `phi3` through Ollama, which writes the answer.

## Files

| File | Contents |
|---|---|
| `streamlit_app.py` | Upload, chat and history interface |
| `pipeline.py` | Loading, chunking, embedding, storage and retrieval |
| `notebook/` | Experiments behind the pipeline |

## Stack

Python, Streamlit, LangChain, Sentence Transformers, ChromaDB, Ollama

## Author

[Rupam Kumar](https://github.com/rpm2806)
