import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "/app/data/document.pdf")
FAISS_DIR = os.getenv("FAISS_DIR", "/app/vectorstore")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

app = FastAPI(title="PDF RAG API", version="1.0.0")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer strictly using the provided PDF context. "
        "If the answer is not in the context, say you don't know.\n\nContext:\n{context}",
    ),
    ("human", "{question}"),
])

vectorstore: FAISS | None = None


def build_or_load_vectorstore(force_rebuild: bool = False) -> FAISS:
    index_file = Path(FAISS_DIR) / "index.faiss"

    if index_file.exists() and not force_rebuild:
        return FAISS.load_local(
            FAISS_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    pdf_file = Path(PDF_PATH)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}")

    loader = PyPDFLoader(str(pdf_file))
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(pages)

    store = FAISS.from_documents(chunks, embeddings)
    Path(FAISS_DIR).mkdir(parents=True, exist_ok=True)
    store.save_local(FAISS_DIR)
    return store


@app.on_event("startup")
def startup_event() -> None:
    global vectorstore
    vectorstore = build_or_load_vectorstore(force_rebuild=False)


class AskRequest(BaseModel):
    question: str
    k: int = 4


class SourceChunk(BaseModel):
    page: int | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "pdf_path": PDF_PATH,
        "indexed": vectorstore is not None,
    }


@app.post("/reindex")
def reindex() -> dict:
    global vectorstore
    try:
        vectorstore = build_or_load_vectorstore(force_rebuild=True)
        return {"status": "reindexed", "pdf_path": PDF_PATH}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if vectorstore is None:
        raise HTTPException(status_code=503, detail="Vector store is not ready")

    docs = vectorstore.similarity_search(payload.question, k=payload.k)
    context_text = "\n\n---\n\n".join(doc.page_content for doc in docs)

    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": payload.question})

    sources = [
        SourceChunk(
            page=doc.metadata.get("page"),
            snippet=doc.page_content[:300].replace("\n", " "),
        )
        for doc in docs
    ]
    return AskResponse(answer=response.content, sources=sources)