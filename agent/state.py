"""State definitions and structured Pydantic schemas for the Newsletter Agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field


class NewsletterPlan(BaseModel):
    """Structured plan created from the user's plain-English goal."""

    topic: str = Field(description="Core topic focus for this newsletter issue.")
    target_audience: str = Field(description="Intended readers of the newsletter.")
    tone: str = Field(description="Editorial voice and tone (e.g., crisp, insightful, practical).")
    target_article_count: int = Field(
        default=6,
        ge=5,
        le=7,
        description="Number of top articles to include (strictly 5 to 7).",
    )
    search_queries: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Focused search queries to gather the latest relevant news.",
    )
    sections: list[str] = Field(
        default_factory=lambda: ["Editor's Note", "Top Stories", "Why It Matters"],
        description="Sections to include in the newsletter.",
    )


class RawArticle(BaseModel):
    """Candidate article returned by news/search tools."""

    title: str
    url: str
    source: str
    published_at: str = ""
    snippet: str = ""
    origin_tool: str = ""


class ArticleSummary(BaseModel):
    """Summarized article ready for inclusion in the newsletter."""

    title: str
    url: str
    source: str
    published_at: str = ""
    summary: str = Field(description="Concise 2-3 sentence factual summary grounded in the source.")
    why_it_matters: str = Field(description="Single crisp sentence explaining the practical takeaway.")


class NewsletterDraft(BaseModel):
    """Written newsletter content prior to rendering."""

    subject: str = Field(description="Compelling, concise email subject line (<= 65 chars).")
    preheader: str = Field(description="Short inbox preview text (<= 110 chars).")
    title: str = Field(description="Newsletter masthead title.")
    intro: str = Field(description="Warm, concise 2-3 sentence opening note.")
    trend_synthesis: str = Field(description="2-4 sentence 'Big Picture / Why It Matters' wrap-up.")
    sign_off: str = Field(description="Short closing line.")


class CritiqueResult(BaseModel):
    """Structured self-reflection / critique produced by the review node."""

    score: int = Field(ge=1, le=10, description="Overall quality score from 1 to 10.")
    passed: bool = Field(description="True if draft meets quality bar and is ready to send.")
    strengths: list[str] = Field(default_factory=list, description="What works well.")
    issues: list[str] = Field(default_factory=list, description="Specific defects or gaps.")
    revision_instructions: str = Field(
        default="",
        description="Actionable instructions for improving the draft if not passed.",
    )


class TraceEvent(TypedDict):
    """Observable execution trace item displayed in the UI."""

    step: str
    status: str
    message: str
    timestamp: str
    details: dict[str, Any]


class NewsletterState(TypedDict, total=False):
    """LangGraph state shared across every node in the Newsletter Agent."""

    # Inputs
    goal: str
    mode: Literal["autonomous", "hitl"]
    max_revisions: int

    # Multi-step outputs
    plan: dict[str, Any]
    raw_articles: list[dict[str, Any]]
    summarized_articles: list[dict[str, Any]]
    draft: dict[str, Any]
    html_content: str
    markdown_content: str

    # Self-reflection & revision control
    critique: dict[str, Any]
    revision_count: int
    human_feedback: str
    human_decision: Literal["", "approve", "revise", "cancel"]

    # Delivery output
    delivery: dict[str, Any]

    # Observability
    trace: list[TraceEvent]
    tool_calls: list[dict[str, Any]]
    status: str
    error: str
