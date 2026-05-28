from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Priority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class MediaType(str, Enum):
    AUDIO = "audio"
    VIDEO = "video"
    IMAGE = "image"


class MediaAttachment(BaseModel):
    media_type: MediaType
    path: str | None = None
    transcript: str = ""
    duration_seconds: float | None = Field(default=None, ge=0)
    language: str | None = None


class Officer(BaseModel):
    officer_id: str
    name: str
    department: str
    zones: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    rank: Literal["junior", "senior", "lead"] = "senior"
    max_workload: int = Field(default=20, gt=0)
    open_case_count: int = Field(default=0, ge=0)

    @property
    def profile_text(self) -> str:
        parts = [self.department, self.rank]
        parts.extend(self.zones)
        parts.extend(self.languages)
        parts.extend(self.skills)
        return " ".join(parts)


class ComplaintRecord(BaseModel):
    complaint_id: str
    submitted_at: datetime
    text: str
    language: str = "en"
    zone: str = "central"
    channel: Literal["web", "mobile", "phone", "kiosk"] = "web"
    attachments: list[MediaAttachment] = Field(default_factory=list)
    category: str | None = None
    assigned_officer_id: str | None = None
    priority: Priority | None = None
    eta_days: float | None = None
    status: Literal["open", "in_progress", "resolved", "rejected"] = "open"

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("complaint text is required")
        return value

    @property
    def combined_text(self) -> str:
        media_text = " ".join(item.transcript for item in self.attachments if item.transcript)
        return f"{self.text} {media_text}".strip()


class OfficerRecommendation(BaseModel):
    officer_id: str
    name: str
    department: str
    score: float
    reasons: list[str]


class SimilarComplaint(BaseModel):
    complaint_id: str
    score: float
    category: str
    priority: Priority
    text: str


class PredictionResult(BaseModel):
    complaint_id: str
    predicted_category: str
    predicted_priority: Priority
    predicted_eta_days: float
    recommended_officers: list[OfficerRecommendation]
    similar_complaints: list[SimilarComplaint]
