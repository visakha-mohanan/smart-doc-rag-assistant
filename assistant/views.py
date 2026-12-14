import os
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from vector_store import build_vector_store
from rag_chain import ask_document


def home(request):
    context = {
        "active_doc": request.session.get("active_doc", "Sample.pdf (Default)" if os.path.exists("faiss_index") else None),
        "status_msg": None,
        "error_msg": None,
        "question": "",
        "answer": None,
        "sources": [],
    }

    if request.method == "POST":
        action = request.POST.get("action")

        # 1. Handle PDF Upload & FAISS Indexing
        if action == "upload":
            uploaded_file = request.FILES.get("pdf_file")
            if not uploaded_file:
                context["error_msg"] = "Please select a PDF file before uploading."
            elif not uploaded_file.name.lower().endswith(".pdf"):
                context["error_msg"] = "Only PDF files (.pdf) are supported."
            else:
                fs = FileSystemStorage()
                filename = fs.save(uploaded_file.name, uploaded_file)
                saved_path = fs.path(filename)

                try:
                    build_vector_store(saved_path)
                    request.session["active_doc"] = uploaded_file.name
                    context["active_doc"] = uploaded_file.name
                    context["status_msg"] = f"Indexed '{uploaded_file.name}' successfully! Ask any question below."
                except Exception as e:
                    context["error_msg"] = f"Error indexing PDF: {str(e)}"

        # 2. Handle User Question via RAG Chain
        elif action == "ask":
            question = request.POST.get("question", "").strip()
            context["question"] = question

            if not question:
                context["error_msg"] = "Please enter a question."
            elif not os.path.exists("faiss_index"):
                context["error_msg"] = "Please upload and index a PDF document first."
            else:
                try:
                    result = ask_document(question, k=3)
                    context["answer"] = result["answer"]
                    # Deduplicate page citations cleanly
                    seen = set()
                    unique_sources = []
                    for src in result["sources"]:
                        page = src.get("page")
                        if page not in seen:
                            seen.add(page)
                            unique_sources.append(page)
                    context["sources"] = sorted(unique_sources)
                except Exception as e:
                    context["error_msg"] = f"Error generating answer: {str(e)}"

    return render(request, "assistant/home.html", context)