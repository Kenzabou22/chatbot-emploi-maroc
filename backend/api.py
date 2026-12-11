"""API REST (FastAPI) utilisée par l'application mobile.

Lancement :  uvicorn api:app --host 0.0.0.0 --port 8000
Documentation interactive :  http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import RagEngine

engine: RagEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = RagEngine()  # charge le modèle d'embeddings et ouvre ChromaDB
    yield


app = FastAPI(title="Chatbot Emploi & Chômage - Maroc", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Message(BaseModel):
    role: str  # "user" ou "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    history: list[Message] = []


@app.get("/health")
def health():
    return {"status": "ok", "chunks": engine.collection.count() if engine else 0}


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        return engine.answer(req.question, [m.model_dump() for m in req.history])
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erreur du moteur RAG : {exc}")
