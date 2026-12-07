
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import ResearchRequest, ResearchResponse, WebSource
from app.agents.workflow import research_graph
from app.services.documents import extract_pdf_text
from app.services.vector_store import chunk_text, save_chunks


app = FastAPI(title="Agentic AI Research Assistant", version="0.1.0")

origins = [x.strip() for x in settings.cors_origins.split(",") if x.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "agentic-ai-research-assistant"
    }


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF.")

    content = await file.read()

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF must be 10 MB or smaller.")

    folder = Path(settings.upload_dir)
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"{uuid4().hex}.pdf"
    path.write_bytes(content)

    try:
        extracted = extract_pdf_text(str(path))

        if not extracted.strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable text. Scanned PDFs need OCR."
            )

        chunks = chunk_text(extracted)
        save_chunks(chunks)

        return {
            "message": "PDF indexed",
            "chunks_created": len(chunks)
        }

    finally:
        path.unlink(missing_ok=True)


@app.post("/api/research", response_model=ResearchResponse)
def research(request: ResearchRequest):
    try:
        result = research_graph.invoke({
            "question": request.question,
            "plan": [],
            "task_evidence": [],
            "context": "",
            "findings": [],
            "analysis": "",
            "verification": "",
            "answer": "",
            "workflow": [],
            "web_sources": [],
            "web_search_error": "",
        })

        return ResearchResponse(
    answer=result["answer"],
    plan=result.get("plan", []),
    findings=result.get("findings", []),
    analysis=result.get("analysis", ""),
    verification=result.get("verification", ""),
    sources=["Uploaded PDF context"] if result.get("context") else [],
    workflow=result.get("workflow", []),
    web_sources=[
        WebSource(**source)
        for source in result.get("web_sources", [])
    ],
    web_search_error=(
        "External web search was unavailable for this request."
        if result.get("web_search_error")
        else ""
    ),
)

    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Research failed: {exc}"
        )
