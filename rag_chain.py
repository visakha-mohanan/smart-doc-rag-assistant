import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from vector_store import search_documents

# Load GOOGLE_API_KEY from .env
load_dotenv()

PROMPT_TEMPLATE = """
You are a helpful document and policy assistant. Answer the user's question strictly using ONLY the provided context below.
If the answer is not present in the context, reply with: "I couldn't find that information in the uploaded document."
Always cite the page number(s) where you found the information (e.g., [Page 1]).

Context:
{context}

Question:
{question}

Answer:
"""


def ask_document(question: str, k: int = 3):
    # 1. Retrieve top-k relevant chunks from FAISS
    docs = search_documents(question, k=k)
    if not docs:
        return {"answer": "No relevant content found.", "sources": []}

    # 2. Format retrieved chunks with page numbers
    context_parts = []
    sources = []
    for doc in docs:
        page = doc.metadata.get("page", "Unknown")
        source = doc.metadata.get("source", "Document")
        context_parts.append(f"[Page {page}]: {doc.page_content}")
        sources.append({"source": source, "page": page})

    context_text = "\n\n".join(context_parts)

    # 3. Call Gemini LLM with strict grounding prompt
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = prompt | llm

    response = chain.invoke({"context": context_text, "question": question})

    # Extract clean text when Gemini returns structured content blocks
    if isinstance(response.content, list):
        answer_text = "".join(
            block.get("text", "") for block in response.content if isinstance(block, dict)
        )
    else:
        answer_text = str(response.content)

    return {
        "answer": answer_text,
        "sources": sources,
    }


if __name__ == "__main__":
    sample_q = "How many hours a day is the study plan split into, and what are the blocks?"
    print(f"Question: {sample_q}\n")
    result = ask_document(sample_q)
    print("AI Answer:\n", result["answer"])
    print("\nRetrieved Sources:", result["sources"])