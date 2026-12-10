# Architecture

```mermaid
flowchart TD
    F[CSV / JSON file] --> L[data_loader: validate] --> P[preprocessing: clean, deduplicate]
    P --> D[document_builder: row to text, chunk] --> E[embeddings: MiniLM, normalised, cached]
    E --> V[vector_store: FAISS IndexFlatIP]
    Q[User question] --> QE[query embedding] --> R[retriever: top-k]
    V --> R
    R --> T{score >= threshold?}
    T -- none --> X[Fixed fallback sentence]
    T -- yes --> I[withhold instruction-like records] --> G[llm_service: Groq, temperature 0, JSON]
    G --> C{grounding checks}
    C -- fail --> X
    C -- pass --> A[Answer with cited rows] --> UI[Streamlit]
```

## Layers

| Module | Responsibility |
|---|---|
| `src/config.py` | Settings from environment, logging, fallback sentence |
| `src/data_loader.py`, `preprocessing.py` | File validation and cleaning |
| `src/document_builder.py` | Documents, IDs, metadata, chunking |
| `src/embeddings.py` | Embedding backends and caching |
| `src/vector_store.py`, `retriever.py` | Cosine search, persistence, threshold |
| `src/llm_service.py` | Prompt and Groq client; offline stand-in |
| `src/grounding.py` | Validation of model output |
| `src/rag_pipeline.py` | Orchestration |
| `src/evaluation.py` | Scoring and report |
| `ui/`, `app.py` | Presentation only |

## Design decisions

- **Stale indexes:** each index is stored under a fingerprint of the model name and every document. Changed data gets a new fingerprint, and a pipeline is bound to one index. Replacing a dataset also clears the chat.
- **Persistence:** indexes are written to a temporary folder and then renamed. Documents are stored as JSON, not pickle.
- **Values as text:** `007` and `1,50,000` reach the model exactly as written. Column types are inferred only for display.
- **Missing values:** left out of documents, never filled in.

## Grounding layers

1. No record above the threshold: the model is not called.
2. Instruction-like records are withheld (pattern match).
3. Records are JSON-encoded and declared untrusted in the system prompt.
4. The model must return a support flag and verbatim quotes.
5. Code checks that sources exist, quotes appear in them, numbers in the answer appear in the cited records or question, and at least half the answer's keywords do too.

These reduce hallucination but do not eliminate it. A wrong statement built from words and numbers that are in the evidence (for example a reversed negation, or two fees swapped) can pass.
