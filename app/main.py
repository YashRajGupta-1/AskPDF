import os
import re
import time
import uuid
from datetime import datetime  # today's date, for live web queries
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from pipeline.ingest import extract_pages
from pipeline.chunk import chunk_pages
from pipeline.embed import embed
from pipeline.store import index_document
from pipeline.retrieve import retrieve, clear_bm25_cache
from pipeline.router import route
from pipeline.grader import grade
from pipeline.web_search import search_web
from pipeline.generate import build_prompt, ask_llm

app = FastAPI(title="Agentic Corrective RAG")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

status = {}        # doc_id -> "processing" | "ready" | "error: ..."
doc_subjects = {}  # doc_id -> short 1-line summary for pronoun rewriting


class AskRequest(BaseModel):
    doc_id: str | None = None
    question: str


@app.get("/health")
def health():
    return {"ok": True}


def _slug(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-") or "doc"
    return f"{clean}-{uuid.uuid4().hex[:6]}"


def _extract_subject(pages: list[dict]) -> str:
    sample = "\n".join(p["text"] for p in pages[:2])[:2000]
    if not sample.strip():
        return ""
    prompt = (
        "Summarize the main subject/person/topic of this document in one short phrase "
        "(under 15 words), no extra text:\n\n" + sample
    )
    try:
        return ask_llm(prompt).strip()
    except Exception:
        return ""


def ingest_document(doc_id: str, path: str):
    try:
        pages = extract_pages(path)
        chunks = chunk_pages(pages)
        vectors = embed([c["text"] for c in chunks])
        index_document(doc_id, chunks, vectors)
        clear_bm25_cache(doc_id)
        doc_subjects[doc_id] = _extract_subject(pages)
        status[doc_id] = "ready"
    except Exception as e:
        status[doc_id] = f"error: {e}"


@app.post("/documents")
def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    doc_id = _slug(file.filename)
    path = os.path.join(UPLOAD_DIR, doc_id + ".pdf")
    with open(path, "wb") as f:
        f.write(file.file.read())
    status[doc_id] = "processing"
    background_tasks.add_task(ingest_document, doc_id, path)
    return {"doc_id": doc_id, "status": "processing"}


@app.get("/documents/{doc_id}/status")
def document_status(doc_id: str):
    if doc_id not in status:
        raise HTTPException(404, "unknown document")
    return {
        "doc_id": doc_id,
        "status": status[doc_id],
        "subject": doc_subjects.get(doc_id, ""),
    }


def _build_chat_prompt(question: str) -> str:
    prompt = (
        "You are AskPDF, a document question-answering assistant built by Yash Raj Gupta. "
        "The language model answering this chat is openai/gpt-oss-20b, served through Groq. "
        "The system uses all-MiniLM-L6-v2 embeddings and the BAAI/bge-reranker-base reranker. "
        "If the user asks about your identity, model, name, or capabilities, answer using only these facts. "
        "Never claim to be ChatGPT, GPT-4, a human, or any other model. "
        "For other chat questions, answer directly and helpfully.\n\n"
        f"Question: {question}"
    )
    return prompt


def _build_web_prompt(question: str, web_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] {c.get('title', 'Source')} ({c.get('link', '')}):\n{c['text']}"
        for i, c in enumerate(web_chunks)
    )
    prompt = (
        "Answer the question using ONLY the web search results below. "
        "If sources give different values for the same thing, first count how many "
        "independent sources support each value and prefer the value supported by "
        "the most sources. Use the most recent date only as a tiebreaker between "
        "values with equal support, because a recent date stamp on a page does not "
        "prove its data is fresh or correct. Mention the date of the value you use. "
        "If sources still conflict after this, say that sources disagree and give "
        "the main values with their dates instead of picking one silently. "
        "If the value varies by city or region, say so and list the main ones. "
        "Cite facts with inline source numbers like [1] or [2] only. "
        "If the results do not contain the answer, say you don't know.\n\n"
        f"Web Results:\n{context}\n\nQuestion: {question}"
    )
    return prompt


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    trace = []

    if req.doc_id:
        st = status.get(req.doc_id)
        if st != "ready":
            raise HTTPException(400, f"document not ready (status: {st})")

    subject = doc_subjects.get(req.doc_id, "") if req.doc_id else ""

    # Step 1: Binary Router (CHAT vs SEARCH) + Coreference Rewriting
    route_res = route(req.question, doc_subject=subject)
    decision = route_res["route"]
    rewritten = route_res["rewritten"]
    live = route_res.get("live", False)  # date goes on the web query only
    trace.append({"step": "router", "route": decision, "rewritten": rewritten, "live": live})

    # Branch 1: CHAT -> Direct LLM response
    if decision == "CHAT":
        answer = ask_llm(_build_chat_prompt(rewritten))
        trace.append({"step": "chat_generate"})
        return {
            "answer": answer,
            "citations": [],
            "trace": trace,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # Branch 2: SEARCH -> Check PDF first (if uploaded)
    if req.doc_id:
        pdf_chunks = retrieve(req.doc_id, rewritten)
        pdf_ok = bool(pdf_chunks) and grade(rewritten, pdf_chunks)
        trace.append({
            "step": "pdf_retrieve_and_grade",
            "chunks_retrieved": len(pdf_chunks),
            "relevant": pdf_ok,
        })

        if pdf_ok:
            answer = ask_llm(build_prompt(rewritten, pdf_chunks))
            return {
                "answer": answer,
                "citations": [
                    {
                        "n": i + 1,
                        "source": "pdf",
                        "page": c["page"],
                        "snippet": c["text"][:200],
                    }
                    for i, c in enumerate(pdf_chunks)
                ],
                "trace": trace,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        trace.append({"step": "web_fallback", "reason": "pdf_grade_rejected"})

    # Branch 3: Web Search Fallback (no PDF or PDF grader returned False)
    today = datetime.now().strftime("%B %d, %Y")  # date for live web queries only
    web_query = f"{rewritten} {today}" if live else rewritten
    web_chunks = search_web(web_query, max_results=10)
    web_ok = bool(web_chunks) and grade(rewritten, web_chunks, web=True)
    trace.append({
        "step": "web_search_and_grade",
        "web_query": web_query,
        "results_retrieved": len(web_chunks),
        "relevant": web_ok,
    })

    if web_ok:
        answer = ask_llm(_build_web_prompt(rewritten, web_chunks))
        return {
            "answer": answer,
            "citations": [
                {
                    "n": i + 1,
                    "source": "web",
                    "title": c.get("title", ""),
                    "link": c.get("link", ""),
                    "snippet": c["text"][:200],
                }
                for i, c in enumerate(web_chunks)
            ],
            "trace": trace,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    return {
        "answer": "I could not find reliable information in the document or on the web to answer that.",
        "citations": [],
        "trace": trace,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
def root():
    return FileResponse("app/static/index.html")