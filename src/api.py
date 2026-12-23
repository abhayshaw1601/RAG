"""Optional FastAPI wrapper exposing the RAG pipeline with Swagger UI at /docs.

Run with:
    uvicorn src.api:app --reload
Then open:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generate import answer, is_refusal
from src.llm import load_config
from src.retrieve import Retriever

app = FastAPI(
    title="RAG Answer Quality Lab API",
    description=(
        "Optional HTTP interface over the local FastAPI docs RAG pipeline. "
        "Use `/retrieve` for vector/hybrid search (0 LLM tokens) or `/ask` for "
        "grounded answers with citations."
    ),
    version="0.1.0",
)


class HitOut(BaseModel):
    id: str
    doc: str
    text: str
    score: float


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How do I configure CORS in FastAPI?"])
    k: int | None = Field(default=None, ge=1, le=20, description="Defaults to top_k in config.yaml")
    retriever: Literal["dense", "hybrid"] | None = Field(
        default=None, description="Defaults to retriever in config.yaml"
    )


class RetrieveResponse(BaseModel):
    question: str
    retriever: str
    k: int
    hits: list[HitOut]


class AskRequest(RetrieveRequest):
    pass


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    sources: list[HitOut]


class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int
    embed_model: str
    retriever: str
    top_k: int
    llm_provider: str
    llm_model: str


@lru_cache(maxsize=1)
def _get_retriever() -> Retriever:
    cfg = load_config()
    return Retriever(embed_model=cfg.get("embed_model", "BAAI/bge-small-en-v1.5"))


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    cfg = load_config()
    try:
        retriever = _get_retriever()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return HealthResponse(
        status="ok",
        chunks_indexed=len(retriever.chunks),
        embed_model=str(cfg.get("embed_model", "BAAI/bge-small-en-v1.5")),
        retriever=str(cfg.get("retriever", "dense")),
        top_k=int(cfg.get("top_k", 3)),
        llm_provider=str(cfg.get("llm_provider", "gemini")),
        llm_model=str(cfg.get("llm_model", "")),
    )


@app.post("/retrieve", response_model=RetrieveResponse, tags=["rag"])
def retrieve_endpoint(req: RetrieveRequest) -> RetrieveResponse:
    cfg = load_config()
    k = req.k if req.k is not None else int(cfg.get("top_k", 3))
    mode = req.retriever if req.retriever is not None else str(cfg.get("retriever", "dense"))

    try:
        retriever = _get_retriever()
        hits = retriever.retrieve(req.question, k=k, mode=mode)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return RetrieveResponse(
        question=req.question,
        retriever=mode,
        k=k,
        hits=[HitOut(id=h.id, doc=h.doc, text=h.text, score=h.score) for h in hits],
    )


@app.post("/ask", response_model=AskResponse, tags=["rag"])
def ask_endpoint(req: AskRequest) -> AskResponse:
    cfg = load_config()
    try:
        retriever = _get_retriever()
        text, hits = answer(
            req.question,
            k=req.k,
            mode=req.retriever,
            cfg=cfg,
            retriever=retriever,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return AskResponse(
        question=req.question,
        answer=text,
        refused=is_refusal(text),
        sources=[HitOut(id=h.id, doc=h.doc, text=h.text, score=h.score) for h in hits],
    )
