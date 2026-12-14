from typing import Literal, Optional
from pydantic import BaseModel, Field


class Clarification(BaseModel):
    """LLM decides whether the request needs clarifying questions."""
    is_clear: bool = Field(description="True if role and location are specific enough to search")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions if not clear")
    refined_role: str = Field(default="", description="Role after using the user's answers, else empty")
    refined_location: str = Field(default="", description="Location after using the answers, else empty")
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search")
    location: str
    country_code: str = Field(description="Adzuna country code, e.g. in, us, gb")
    max_days_old: int = 30
    target_postings: int = 100


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int = Field(description="Number of postings supporting this finding")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One-line reason")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    summary: str = Field(description="2-3 sentences on the market")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class BatchSkills(BaseModel):
    """Per-posting skills extracted by the LLM (one list per posting id)."""
    postings: list["PostingSkills"]


class PostingSkills(BaseModel):
    id: str
    skills: list[str] = Field(description="Canonical skill names, e.g. PostgreSQL not Postgres")
    is_relevant: bool = True