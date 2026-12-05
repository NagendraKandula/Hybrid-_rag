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


class MessageRequest(BaseModel):
    message: str
    onboardingData: dict[str, Any] = {}
    documentIds: list[str] = []


class SummaryRequest(BaseModel):
    transcript: list[str]
    onboardingData: dict[str, Any] = {}
    documentIds: list[str] = []


class SummaryResponse(BaseModel):
    score: str
    finalSummary: str
    strengths: list[str]
    concerns: list[str]
    actionPlan: list[str]


class ExecuteRequest(BaseModel):
    task: str
    startupContext: dict[str, Any] = {}
    documentIds: list[str] = []


class AgentSpec(BaseModel):
    id: str
    title: str
    focus: str
    persona: str


class DocProfile(BaseModel):
    business_name: str = ""
    industry: str = ""
    stage: str = ""
    key_topics: list[str] = []
    risks: list[str] = []
    missing_info: list[str] = []


class ComposeRequest(BaseModel):
    documentIds: list[str]
    onboardingData: dict[str, Any] = {}
