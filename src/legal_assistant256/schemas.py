# src/legal_assistant/schemas.py
from enum import StrEnum

from pydantic import BaseModel, Field


class Intent(StrEnum):
    ask = "ask"
    draft = "draft"
    analyze = "analyze"
    clarify = "clarify"
    out_of_scope = "out_of_scope"


class RouterOutput(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0, le=1)
    reason: str
