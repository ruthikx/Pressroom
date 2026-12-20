"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_TEMPERATURE: float = float(os.getenv("GROQ_TEMPERATURE", "0.3"))

MAX_REVISIONS: int = int(os.getenv("MAX_REVISIONS", "2"))
MAX_RESEARCH_ATTEMPTS: int = int(os.getenv("MAX_RESEARCH_ATTEMPTS", "2"))
MIN_REVIEW_SCORE: int = int(os.getenv("MIN_REVIEW_SCORE", "7"))
MIN_ARTICLES: int = int(os.getenv("NEWSLETTER_MIN_ARTICLES", "5"))
MAX_ARTICLES: int = int(os.getenv("NEWSLETTER_MAX_ARTICLES", "7"))

SIMULATED_SUBSCRIBER_COUNT: int = int(os.getenv("SIMULATED_SUBSCRIBER_COUNT", "1250"))
NEWSLETTER_SENDER: str = os.getenv(
    "NEWSLETTER_SENDER", "The Pressroom <digest@example.com>"
).strip()

OUTPUT_DIR: Path = BASE_DIR / "output"
TEMPLATES_DIR: Path = BASE_DIR / "templates"

# Default example goal only — the agent supports any topic dynamically.
DEFAULT_GOAL: str = (
    "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
)

# Public, topic-agnostic search engines used by search_news.
# Hacker News is only queried for tech-adjacent domains; Google News RSS and DuckDuckGo work for any topic.
TECH_DOMAINS: tuple[str, ...] = (
    "ai",
    "artificial intelligence",
    "technology",
    "tech",
    "software",
    "programming",
    "developer",
    "cybersecurity",
    "security",
    "cloud",
    "data",
    "science",
    "startups",
    "robotics",
    "hardware",
)

SOURCE_PROVIDERS: list[str] = [
    "Google News RSS (dynamic per-query)",
    "DuckDuckGo News (dynamic per-query)",
    "Hacker News Algolia API (tech/AI/security topics only)",
]


def ensure_output_dir() -> Path:
    """Create and return the output directory for generated newsletters."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def is_groq_configured() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is available."""
    return bool(GROQ_API_KEY) and GROQ_API_KEY != "your_groq_api_key_here"
