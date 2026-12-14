# Smart Document & Policy Assistant (RAG)

A full-stack Retrieval-Augmented Generation (RAG) web application built with **Django, LangChain, FAISS, HuggingFace Embeddings, and Google Gemini**. Users can upload any PDF document, index its contents locally into a vector database, and ask natural-language questions answered strictly from the document with exact page citations.

## Architecture & Workflow

1. **Document Ingestion (`ingest.py`):** Extracts text page-by-page using `pypdf` while preserving page numbers in metadata, then splits content into overlapping chunks (`chunk_size=800`, `chunk_overlap=150`) via `RecursiveCharacterTextSplitter`.
2. **Vector Indexing & Retrieval (`vector_store.py`):** Generates dense semantic embeddings locally using `sentence-transformers/all-MiniLM-L6-v2` and stores them in a local **FAISS** vector index for fast similarity search.
3. **Grounded Answer Generation (`rag_chain.py`):** Retrieves the top-$k$ relevant chunks and queries **Gemini (`gemini-3.5-flash-lite`)** with a strict grounding prompt that prevents hallucination and cites exact page numbers.
4. **Web Application (`config/`, `assistant/`):** Django backend and Bootstrap 5 frontend supporting live PDF uploads, on-the-fly FAISS re-indexing, and cited Q&A.

## Tech Stack

- **Backend & Web Framework:** Python, Django
- **AI & Orchestration:** LangChain, Google Gemini API (`langchain-google-genai`)
- **Embeddings & Vector Store:** HuggingFace (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`)
- **PDF Parsing:** `pypdf`

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/visakha-mohanan/smart-doc-rag-assistant.git](https://github.com/visakha-mohanan/smart-doc-rag-assistant.git)
   cd smart-doc-rag-assistant