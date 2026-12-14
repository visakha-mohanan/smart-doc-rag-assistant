from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from ingest import load_and_chunk_pdf

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "faiss_index"

def build_vector_store(pdf_path: str):
    print("1. Loading and chunking PDF...")
    chunks = load_and_chunk_pdf(pdf_path)

    print("2. Loading local embedding model (downloads ~90MB on first run)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("3. Creating FAISS vector index...")
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(INDEX_PATH)
    print(f"Vector index saved locally to '{INDEX_PATH}/'!")
    return vector_db

def search_documents(query: str, k: int = 3):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_db = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vector_db.similarity_search(query, k=k)

if __name__ == "__main__":
    build_vector_store("Sample.pdf")

    test_query = "What are the main Git commands I need to know?"
    print(f"\nQuery: {test_query}")
    matches = search_documents(test_query, k=2)

    for i, doc in enumerate(matches, start=1):
        print(f"\n--- Match {i} (Page {doc.metadata.get('page')}) ---")
        print(doc.page_content[:300], "...")