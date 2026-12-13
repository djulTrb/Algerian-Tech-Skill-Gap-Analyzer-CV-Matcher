from pydantic import BaseModel, Field


class WeekPlan(BaseModel):
    """Single-week milestone plan inside a 4-week upskilling roadmap."""

    week: int = Field(ge=1, le=4)
    theme: str
    target_skills: list[str]
    milestone_deliverable: str
    tasks: list[str]
    verification_check: str


class FourWeekRoadmap(BaseModel):
    """Structured 4-week project roadmap grounded in canonical skill gaps."""

    target_role: str
    language: str
    mode: str
    summary: str
    weeks: list[WeekPlan] = Field(min_length=4, max_length=4)
    suggested_cv_bullets: list[str]
