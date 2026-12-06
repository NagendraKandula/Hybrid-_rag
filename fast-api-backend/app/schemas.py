from typing import Any
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    documentId: str
    filename: str
    status: str = "queued"


class StatusResponse(BaseModel):
    documentId: str
    filename: str
    status: str
    stage: str
    pages: int = 0
    chunks: int = 0
    ocrUsed: bool = False
    meta: dict[str, Any] = {}
    error: str | None = None


class AskRequest(BaseModel):
    question: str
    documentIds: list[str]
    history: list[dict[str, str]] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str
    documentIds: list[str]
    k: int = 6
    route: str = "text"
    fiscalYear: int | None = None


class SqlRequest(BaseModel):
    sql: str
    documentIds: list[str]
