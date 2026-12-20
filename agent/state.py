"""State definitions and structured Pydantic schemas for the topic-agnostic Newsletter Agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field


class NewsletterPlan(BaseModel):
    """Structured editorial & research plan dynamically extracted from the user's goal."""

    topic: str = Field(description="Exact core topic requested by the user (never substitute AI if another topic was requested).")
    domain: str = Field(
        description="Broad category such as agriculture, sports, cybersecurity, technology, ai, finance, health, etc."
    )
    target_audience: str = Field(description="Intended readers inferred from the goal.")
    tone: str = Field(description="Editorial voice and tone appropriate for the topic and audience.")
    timeframe: str = Field(
        default="past week",
        description="Requested freshness window, e.g. 'past 24 hours', 'past week', 'past month'.",
    )
    days_window: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Numeric lookback window in days matching timeframe (daily=2, weekly=7, monthly=30).",
    )
    target_article_count: int = Field(
        default=6,
        ge=5,
        le=7,
        description="Number of top articles to include (strictly 5 to 7).",
    )
    topic_keywords: list[str] = Field(
        min_length=3,
        max_length=12,
        description="Specific domain keywords, entities, and synonyms used to score article relevance strictly for this topic.",
    )
    exclude_keywords: list[str] = Field(
        default_factory=list,
        description="Off-topic buzzwords or unrelated terms to penalize if they commonly pollute search results.",
    )
    search_queries: list[str] = Field(
        min_length=3,
        max_length=5,
        description="Focused, concrete search queries for the exact requested topic and timeframe.",
    )
    sections: list[str] = Field(
        default_factory=lambda: ["Editor's Note", "Top Stories", "The Big Picture"],
        description="Sections to include in the newsletter.",
    )


class RawArticle(BaseModel):
    """Candidate article returned by topic-agnostic news/search tools."""

    title: str
    url: str
    source: str
    published_at: str = ""
    snippet: str = ""
    origin_tool: str = ""
    relevance_score: float = 0.0
    matched_keywords: list[str] = Field(default_factory=list)


class ArticleSummary(BaseModel):
    """Summarized article ready for inclusion in the newsletter."""

    title: str
    url: str
    source: str
    published_at: str = ""
    summary: str = Field(description="Concise 2-3 sentence factual summary grounded strictly in the provided text.")
    why_it_matters: str = Field(description="Single crisp sentence explaining why it matters to the target audience.")
    is_relevant: bool = Field(
        default=True,
        description="True ONLY if the article is genuinely about the requested newsletter topic and suitable for the audience.",
    )
    relevance_reason: str = Field(
        default="",
        description="Brief reason why this article does or does not match the requested topic.",
    )


class NewsletterDraft(BaseModel):
    """Written newsletter content prior to rendering."""

    kicker: str = Field(
        default="WEEKLY BRIEFING",
        description="Short uppercase edition kicker matching the timeframe and topic, e.g. 'WEEKLY BRIEFING' or 'DAILY DIGEST'.",
    )
    subject: str = Field(description="Compelling, concise email subject line (<= 65 chars) relevant to the requested topic.")
    preheader: str = Field(description="Short inbox preview text (<= 110 chars).")
    title: str = Field(description="Newsletter masthead title tailored to the requested topic (e.g. 'AgriTech Weekly' or 'Cyber Brief').")
    intro: str = Field(description="Warm, concise 2-3 sentence opening note written for the target audience.")
    trend_synthesis: str = Field(description="2-4 sentence 'Big Picture' wrap-up connecting the actual stories.")
    sign_off: str = Field(description="Short closing line fitting the topic and tone.")


class CritiqueResult(BaseModel):
    """Structured self-reflection / critique produced by the review node."""

    score: int = Field(ge=1, le=10, description="Overall quality score from 1 to 10.")
    topic_relevance_score: int = Field(
        ge=1,
        le=10,
        description="How strictly on-topic the selected articles and draft are (1=completely off-topic, 10=spot on).",
    )
    freshness_score: int = Field(
        ge=1,
        le=10,
        description="How well article dates match the requested timeframe.",
    )
    factual_grounding_score: int = Field(
        ge=1,
        le=10,
        description="Whether claims strictly match the summarized sources without hallucinations.",
    )
    audience_fit_score: int = Field(
        ge=1,
        le=10,
        description="Whether tone, framing, and takeaways suit the target audience.",
    )
    passed: bool = Field(
        description="True ONLY if overall score meets threshold, articles are genuinely on-topic, count is 5-7, and no re-research is needed."
    )
    needs_reresearch: bool = Field(
        default=False,
        description="True if articles are irrelevant, off-topic, stale, or fewer than 5 genuinely relevant stories exist — triggers fresh research instead of rewriting.",
    )
    irrelevant_article_titles: list[str] = Field(
        default_factory=list,
        description="Exact titles of any articles that do not belong to the requested topic or timeframe.",
    )
    suggested_queries: list[str] = Field(
        default_factory=list,
        description="Improved search queries to use when needs_reresearch is True.",
    )
    strengths: list[str] = Field(default_factory=list, description="What works well.")
    issues: list[str] = Field(default_factory=list, description="Specific defects or gaps.")
    revision_instructions: str = Field(
        default="",
        description="Actionable instructions for improving the draft (or refining research) if not passed.",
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
    max_research_attempts: int

    # Multi-step outputs
    plan: dict[str, Any]
    raw_articles: list[dict[str, Any]]
    summarized_articles: list[dict[str, Any]]
    rejected_articles: list[dict[str, Any]]
    draft: dict[str, Any]
    html_content: str
    markdown_content: str

    # Self-reflection, re-research & revision control
    critique: dict[str, Any]
    revision_count: int
    research_attempts: int
    research_feedback: str
    seen_urls: list[str]
    rejected_urls: list[str]
    human_feedback: str
    human_decision: Literal["", "approve", "revise", "cancel"]

    # Delivery output
    delivery: dict[str, Any]

    # Observability
    trace: list[TraceEvent]
    tool_calls: list[dict[str, Any]]
    status: str
    error: str
