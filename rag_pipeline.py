"""
Corrective RAG Pipeline
========================
Core logic for a Corrective Retrieval-Augmented Generation (Corrective RAG) system.

Pipeline stages:
    1. Document ingestion  -> load, clean, split raw documents into chunks
    2. Vector store         -> embed chunks and store them in FAISS (saved to disk for deployment)
    3. Retrieval             -> fetch the top-k most similar chunks for a question
    4. Relevance grading      -> use the LLM to grade each retrieved chunk as relevant / irrelevant
    5. Query rewriting        -> if context is weak, rewrite the question and retrieve again
    6. Answer generation      -> generate the final answer using ONLY verified (relevant) chunks

This module is imported by:
    - build_index_notebook.ipynb  (to build and save the vector store)
    - app.py                      (the Streamlit deployment app)
"""

import os
import re
from typing import Dict, List, Tuple

try:
    # Newer langchain versions
    from langchain_core.documents import Document
except ImportError:
    # Older langchain versions
    from langchain.schema import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS

try:
    # Newer, dedicated package
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # Older langchain versions
    from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # free, local embeddings (no API key needed)
VECTORSTORE_DIR = "vectorstore"          # folder where the FAISS index is saved for deployment
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4
RELEVANCE_THRESHOLD = 0.5                # min fraction of chunks that must be graded "relevant"
MAX_REWRITE_ATTEMPTS = 2                 # how many times to rewrite the query and retry retrieval


LLM_MODEL_NAME = "google/flan-t5-base"   # free, local instruction-following model (no API key needed)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load the sentence-transformers embedding model (used for both indexing and querying)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


class _SimpleSeq2SeqLLM:
    """
    Minimal LLM wrapper around a Hugging Face seq2seq model (e.g. flan-t5), used instead
    of transformers' `pipeline("text2text-generation", ...)` helper. Some transformers
    versions/environments don't register that pipeline task, so this calls the model's
    `generate()` directly, which works everywhere.
    """

    def __init__(self, model_name: str, max_new_tokens: int = 256):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.max_new_tokens = max_new_tokens

    def invoke(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


def get_llm(model_name: str = LLM_MODEL_NAME, max_new_tokens: int = 256):
    """
    Load a free, local Hugging Face model for grading, query rewriting, and answer
    generation. Runs fully offline once the model is downloaded — no API key needed.
    """
    return _SimpleSeq2SeqLLM(model_name, max_new_tokens=max_new_tokens)


def llm_text(response) -> str:
    """
    Extract plain text from an LLM response, regardless of provider.
    Chat models (e.g. ChatOpenAI) return an object with a `.content` attribute;
    plain LLMs (e.g. HuggingFacePipeline) return a string directly.
    """
    return response.content.strip() if hasattr(response, "content") else str(response).strip()


# ---------------------------------------------------------------------------
# 1) Document ingestion: upload, extract, clean, split
# ---------------------------------------------------------------------------
def load_document(file_path: str) -> List[Document]:
    """Load a single document (pdf, docx, or txt) into LangChain Document objects."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


def load_documents_from_folder(folder_path: str) -> List[Document]:
    """Load every supported document inside a folder."""
    docs: List[Document] = []
    for filename in os.listdir(folder_path):
        full_path = os.path.join(folder_path, filename)
        if os.path.splitext(filename)[1].lower() in (".pdf", ".docx", ".txt"):
            file_docs = load_document(full_path)
            for d in file_docs:
                d.metadata["source"] = filename
            docs.extend(file_docs)
    return docs


def clean_text(text: str) -> str:
    """Basic text cleaning: collapse whitespace, strip leading/trailing spaces."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_documents(documents: List[Document]) -> List[Document]:
    """Clean and split documents into overlapping chunks ready for embedding."""
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


# ---------------------------------------------------------------------------
# 2) Build & save the vector store (this is what makes deployment fast:
#    the Streamlit app loads this saved index instead of re-embedding documents)
# ---------------------------------------------------------------------------
def build_vectorstore(chunks: List[Document], save_path: str = VECTORSTORE_DIR) -> FAISS:
    """Embed the chunks and build a FAISS vector store, then persist it to disk."""
    embeddings = get_embedding_model()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(save_path)
    print(f"Vector store saved to: {save_path}")
    return vectorstore


def load_vectorstore(save_path: str = VECTORSTORE_DIR) -> FAISS:
    """Load a previously saved FAISS vector store from disk (used at deployment time)."""
    embeddings = get_embedding_model()
    return FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)


# ---------------------------------------------------------------------------
# 3) Retrieval
# ---------------------------------------------------------------------------
def retrieve_chunks(vectorstore: FAISS, query: str, k: int = TOP_K) -> List[Document]:
    """Retrieve the top-k most similar chunks to the query."""
    return vectorstore.similarity_search(query, k=k)


# ---------------------------------------------------------------------------
# 4) Grade retrieved chunks for relevance using the LLM
# ---------------------------------------------------------------------------
GRADE_PROMPT = """You are a grader assessing the relevance of a retrieved document chunk to a user question.

Question: {question}
Retrieved chunk: {chunk}

Is this chunk relevant to answering the question? Respond with only one word: "yes" or "no"."""


def grade_chunk(llm, question: str, chunk: Document) -> bool:
    """Ask the LLM whether a single chunk is relevant to the question."""
    prompt = GRADE_PROMPT.format(question=question, chunk=chunk.page_content)
    response = llm.invoke(prompt)
    answer = llm_text(response).lower()
    return answer.startswith("y")


def grade_chunks(llm, question: str, chunks: List[Document]) -> Tuple[List[Document], List[Document]]:
    """Split retrieved chunks into relevant and irrelevant lists."""
    relevant, irrelevant = [], []
    for chunk in chunks:
        if grade_chunk(llm, question, chunk):
            relevant.append(chunk)
        else:
            irrelevant.append(chunk)
    return relevant, irrelevant


# ---------------------------------------------------------------------------
# 5) Query rewriting (triggered when retrieved context is weak)
# ---------------------------------------------------------------------------
REWRITE_PROMPT = """You are a query rewriter that improves a user question so it retrieves better results
from a vector database. Rewrite the question to be clearer and more specific, while keeping its original intent.

Original question: {question}

Rewritten question:"""


def rewrite_query(llm, question: str) -> str:
    """Rewrite the user question to improve retrieval quality."""
    response = llm.invoke(REWRITE_PROMPT.format(question=question))
    return llm_text(response)


# ---------------------------------------------------------------------------
# 6) Answer generation using verified context only
# ---------------------------------------------------------------------------
ANSWER_PROMPT = """Answer the question using ONLY the context below. If the answer cannot be found in the
context, say "I could not find this information in the provided documents." Do not use outside knowledge.

Context:
{context}

Question: {question}

Answer:"""


def generate_answer(llm, question: str, context_chunks: List[Document]) -> str:
    """Generate the final answer strictly from the verified (relevant) chunks."""
    context = "\n\n".join(c.page_content for c in context_chunks)
    response = llm.invoke(ANSWER_PROMPT.format(context=context, question=question))
    return llm_text(response)


# ---------------------------------------------------------------------------
# 7) Full Corrective RAG pipeline
# ---------------------------------------------------------------------------
def corrective_rag_answer(vectorstore: FAISS, llm, question: str, k: int = TOP_K) -> Dict:
    """
    Run the full Corrective RAG flow:
      1. Retrieve chunks for the current question
      2. Grade each chunk's relevance
      3. If too few chunks are relevant, rewrite the question and retry (up to MAX_REWRITE_ATTEMPTS)
      4. Generate the answer using only the verified relevant chunks collected across attempts
      5. Return the answer, its sources, and a trace of what happened (for debugging/UI display)
    """
    trace = []
    current_question = question
    all_relevant: List[Document] = []

    for attempt in range(MAX_REWRITE_ATTEMPTS + 1):
        chunks = retrieve_chunks(vectorstore, current_question, k=k)
        relevant, irrelevant = grade_chunks(llm, question, chunks)

        trace.append(
            {
                "attempt": attempt + 1,
                "query_used": current_question,
                "retrieved": len(chunks),
                "relevant": len(relevant),
            }
        )

        for c in relevant:
            if c not in all_relevant:
                all_relevant.append(c)

        ratio = len(relevant) / max(len(chunks), 1)
        if ratio >= RELEVANCE_THRESHOLD or attempt == MAX_REWRITE_ATTEMPTS:
            break

        # Retrieved context was too weak -> rewrite the query and try again
        current_question = rewrite_query(llm, current_question)

    if not all_relevant:
        return {
            "answer": "I could not find this information in the provided documents.",
            "sources": [],
            "trace": trace,
        }

    answer = generate_answer(llm, question, all_relevant)
    sources = [
        {
            "source": c.metadata.get("source", "unknown"),
            "page": c.metadata.get("page", None),
            "snippet": c.page_content[:200],
        }
        for c in all_relevant
    ]
    return {"answer": answer, "sources": sources, "trace": trace}
