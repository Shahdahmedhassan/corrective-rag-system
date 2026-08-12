# Corrective RAG System
🔗 **Live App:** [([https://course-qa-rag.streamlit.app](https://course-q-a-rag-zmvpvntiqpydq3rysdutj5.streamlit.app/](https://corrective-rag-system-5l7a5jg6zanzc2z94urdbp.streamlit.app/)))

An end-to-end Corrective Retrieval-Augmented Generation (Corrective RAG) pipeline:
retrieve → grade relevance → rewrite the query and re-retrieve if the context is weak →
generate the answer only from verified context.

Runs fully free and local — no OpenAI (or any paid) API key required. Embeddings use
`sentence-transformers/all-MiniLM-L6-v2` and the language model uses `google/flan-t5-base`
via Hugging Face `transformers`, both downloaded and run locally.

## Files
- `rag_pipeline.py` — core pipeline: ingestion, embeddings, vector store, grading, rewriting, generation.
- `build_index_notebook.ipynb` — notebook to ingest your documents and **build + save** the FAISS vector store (the "saved model" used at deployment).
- `app.py` — Streamlit app for deployment; loads the saved vector store and answers questions.
- `requirements.txt` — Python dependencies.
- `documents/` — sample text files to test the pipeline with.
- `vectorstore/` — created after running the notebook (or building it inside the app); contains the saved FAISS index.

## 1. Install dependencies
```bash
pip install -r requirements.txt
```

## 2. Build the vector store (one-time, or whenever your documents change)
- Put your `.pdf` / `.docx` / `.txt` files in a folder named `documents/` (sample files already included).
- Open and run `build_index_notebook.ipynb` top to bottom.
- This saves the FAISS index into the `vectorstore/` folder — this is what makes deployment fast, since the app doesn't need to re-embed documents every time it starts.

## 3. Run the Streamlit app
```bash
streamlit run app.py
```
- No API key needed — the app loads the free local model automatically (first run downloads it, which can take a minute).
- The app auto-loads `vectorstore/` if it exists. You can also upload new documents from the sidebar and click "Build / Rebuild vector store" to update the knowledge base directly from the app.

## Notes
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (free, local, no API key).
- LLM (grading, rewriting, generation): `google/flan-t5-base` via Hugging Face `transformers` (free, local, no API key). You can swap the model name in `get_llm()` inside `rag_pipeline.py` for a larger/smaller model depending on your hardware.
- When deploying (e.g. Streamlit Community Cloud), include the `vectorstore/` folder in your repo so the app starts ready to use.
- Running on Kaggle/Colab: upload `rag_pipeline.py` (and `documents/`) as a Dataset or utility script, then `sys.path.append(...)` to their mounted path before importing.
