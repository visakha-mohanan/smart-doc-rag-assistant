from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_pdf(pdf_path: str):
    # 1. Read the PDF page by page
    reader = PdfReader(pdf_path)
    print(f"Total pages found: {len(reader.pages)}")

    # 2. Configure the text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    all_chunks = []

    # 3. Extract text per page and attach page numbers (metadata)
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text:
            continue
        
        chunks = splitter.create_documents(
            texts=[text],
            metadatas=[{"source": pdf_path, "page": page_num}]
        )
        all_chunks.extend(chunks)

    return all_chunks

if __name__ == "__main__":
    chunks = load_and_chunk_pdf("sample.pdf")
    print(f"Total chunks created: {len(chunks)}")
    
    if chunks:
        print("\n--- Sample Chunk 1 ---")
        print("Metadata:", chunks[0].metadata)
        print("Content preview:", chunks[0].page_content[:250], "...")