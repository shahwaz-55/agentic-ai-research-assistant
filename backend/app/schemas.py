
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=4000)


class ResearchResponse(BaseModel):
    answer: str
    plan: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    analysis: str = ""
    verification: str = ""
    sources: list[str] = Field(default_factory=list)
    workflow: list[str] = Field(default_factory=list)
