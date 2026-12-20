"""Tools used by the autonomous Newsletter Agent.

Includes:
1. search_ai_news         — Free multi-source research (HN Algolia, DuckDuckGo, RSS feeds)
2. fetch_article_content  — Lightweight article text extraction for richer summaries
3. summarize_article      — Groq-powered grounded article summarization
4. render_newsletter_html — Clean inline-CSS email HTML generator (Jinja2)
5. render_newsletter_markdown — Clean Markdown newsletter generator
6. simulate_send_email    — Saves HTML, Markdown, and simulated delivery log to output/
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import feedparser
import httpx
from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader, select_autoescape
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

import config
from agent.state import ArticleSummary


HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; NewsletterAgent/1.0; +https://example.com/newsletter-agent)"
    )
}

AI_AGENT_KEYWORDS = (
    "agent",
    "agentic",
    "ai ",
    "llm",
    "mcp",
    "tool use",
    "langgraph",
    "langchain",
    "openai",
    "anthropic",
    "claude",
    "gemini",
    "groq",
    "automation",
    "workflow",
    "reasoning",
    "autonomous",
    "copilot",
    "multi-agent",
    "coding agent",
)


def _normalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return ""
    # Strip trailing slash and query noise for deduplication
    return f"{parsed.scheme}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}"


def _clean_text(text: str, max_len: int = 500) -> str:
    if not text:
        return ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def _relevance_score(title: str, snippet: str) -> int:
    haystack = f"{title} {snippet}".lower()
    score = 0
    for kw in AI_AGENT_KEYWORDS:
        if kw in haystack:
            score += 3 if kw in ("agent", "agentic", "mcp", "multi-agent", "autonomous", "langgraph") else 1
    return score


def _search_hacker_news(query: str, max_results: int = 8) -> list[dict[str, Any]]:
    """Query the public Hacker News Algolia API for recent stories."""
    since_ts = int((datetime.now(timezone.utc) - timedelta(days=30)).timestamp())
    url = "https://hn.algolia.com/api/v1/search_by_date"
    params = {
        "query": query,
        "tags": "story",
        "hitsPerPage": max_results,
        "numericFilters": f"created_at_i>{since_ts}",
    }
    results: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=10.0, headers=HTTP_HEADERS) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        for hit in data.get("hits", []):
            story_url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            title = _clean_text(hit.get("title", ""), max_len=180)
            if not title or not story_url:
                continue
            snippet = _clean_text(
                hit.get("story_text")
                or f"Hacker News discussion with {hit.get('points', 0)} points and {hit.get('num_comments', 0)} comments.",
                max_len=360,
            )
            results.append(
                {
                    "title": title,
                    "url": story_url,
                    "source": urlparse(story_url).netloc.replace("www.", "") or "Hacker News",
                    "published_at": (hit.get("created_at") or "")[:10],
                    "snippet": snippet,
                    "origin_tool": "hacker_news_api",
                }
            )
    except Exception:
        return []
    return results


def _search_duckduckgo(query: str, max_results: int = 8) -> list[dict[str, Any]]:
    """Query DuckDuckGo News / Web via ddgs (no API key required)."""
    results: list[dict[str, Any]] = []
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            hits = list(ddgs.news(query, max_results=max_results, timelimit="m"))
            if not hits:
                hits = list(ddgs.text(query, max_results=max_results, timelimit="m"))
        for hit in hits:
            link = hit.get("url") or hit.get("href") or ""
            title = _clean_text(hit.get("title", ""), max_len=180)
            if not title or not link:
                continue
            snippet = _clean_text(hit.get("body") or hit.get("snippet") or "", max_len=420)
            source = hit.get("source") or urlparse(link).netloc.replace("www.", "") or "Web"
            published = (hit.get("date") or "")[:10]
            results.append(
                {
                    "title": title,
                    "url": link,
                    "source": source,
                    "published_at": published,
                    "snippet": snippet,
                    "origin_tool": "duckduckgo_search",
                }
            )
    except Exception:
        return []
    return results


def _parse_feed_date(entry: Any) -> str:
    raw = entry.get("published") or entry.get("updated") or ""
    if not raw:
        return ""
    try:
        dt = parsedate_to_datetime(raw)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return str(raw)[:10]


def _fetch_rss_feeds(feeds: list[dict[str, str]] | None = None, per_feed: int = 5) -> list[dict[str, Any]]:
    """Fetch recent AI articles from curated RSS/Atom feeds."""
    feeds = feeds or config.DEFAULT_RSS_FEEDS
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=8.0, headers=HTTP_HEADERS, follow_redirects=True) as client:
        for feed in feeds:
            try:
                resp = client.get(feed["url"])
                resp.raise_for_status()
                parsed = feedparser.parse(resp.text)
                for entry in parsed.entries[:per_feed]:
                    title = _clean_text(entry.get("title", ""), max_len=180)
                    link = (entry.get("link") or "").strip()
                    snippet = _clean_text(
                        entry.get("summary") or entry.get("description") or "", max_len=420
                    )
                    if not title or not link:
                        continue
                    results.append(
                        {
                            "title": title,
                            "url": link,
                            "source": feed["name"],
                            "published_at": _parse_feed_date(entry),
                            "snippet": snippet,
                            "origin_tool": "rss_feeds",
                        }
                    )
            except Exception:
                continue
    return results


@tool
def search_ai_news(queries: list[str], max_articles: int = 15) -> list[dict[str, Any]]:
    """Search free public sources (Hacker News API, DuckDuckGo, and AI RSS feeds) for recent AI agent news."""
    candidates: list[dict[str, Any]] = []

    for q in queries[:4]:
        candidates.extend(_search_duckduckgo(q, max_results=6))
        candidates.extend(_search_hacker_news(q, max_results=6))

    candidates.extend(_fetch_rss_feeds(per_feed=5))

    # Deduplicate by normalized URL and title fingerprint
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in candidates:
        norm_url = _normalize_url(item.get("url", ""))
        norm_title = re.sub(r"[^a-z0-9]+", "", (item.get("title") or "").lower())
        if not norm_url or norm_url in seen_urls or norm_title in seen_titles:
            continue
        seen_urls.add(norm_url)
        seen_titles.add(norm_title)
        item["relevance_score"] = _relevance_score(item.get("title", ""), item.get("snippet", ""))
        unique.append(item)

    # Sort by relevance score, then recency (ISO date string)
    unique.sort(
        key=lambda x: (x.get("relevance_score", 0), x.get("published_at", "")),
        reverse=True,
    )
    return unique[:max_articles]


@tool
def fetch_article_content(url: str, max_chars: int = 2000) -> str:
    """Fetch readable body text from a public article URL for richer summarization."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        with httpx.Client(timeout=8.0, headers=HTTP_HEADERS, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            if "text/html" not in content_type:
                return ""
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
                tag.decompose()
            article_tag = soup.find("article") or soup.find("main") or soup.body
            if not article_tag:
                return ""
            paragraphs = [p.get_text(" ", strip=True) for p in article_tag.find_all("p")]
            text = " ".join(p for p in paragraphs if len(p) > 40)
            return _clean_text(text, max_len=max_chars)
    except Exception:
        return ""


def get_llm(temperature: float | None = None) -> ChatGroq:
    """Instantiate the configured Groq chat model."""
    if not config.is_groq_configured():
        raise ValueError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your key from https://console.groq.com/keys."
        )
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        temperature=config.GROQ_TEMPERATURE if temperature is None else temperature,
    )


@tool
def summarize_article(
    title: str,
    url: str,
    source: str,
    published_at: str,
    content: str,
) -> dict[str, Any]:
    """Summarize a single news article into a grounded 2-3 sentence summary plus a takeaway."""
    llm = get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(ArticleSummary)
    prompt = (
        f"Title: {title}\n"
        f"Source: {source}\n"
        f"Published: {published_at or 'Recent'}\n"
        f"URL: {url}\n"
        f"Provided excerpt/content:\n{content or '(No excerpt available — rely strictly on the title and source without inventing facts.)'}"
    )
    result: ArticleSummary = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a crisp AI newsletter editor. Write a strictly factual, grounded "
                    "2-3 sentence summary and a one-sentence 'why_it_matters' takeaway. "
                    "Preserve the exact title, url, source, and published_at provided. "
                    "Do NOT invent statistics, quotes, or claims not supported by the text."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    data = result.model_dump()
    # Enforce exact provenance fields so URLs can never drift
    data["title"] = title
    data["url"] = url
    data["source"] = source
    data["published_at"] = published_at
    return data


@tool
def render_newsletter_html(
    draft: dict[str, Any],
    articles: list[dict[str, Any]],
    issue_date: str = "",
) -> str:
    """Render the newsletter draft and summarized articles into clean, responsive email HTML."""
    env = Environment(
        loader=FileSystemLoader(str(config.TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("newsletter.html")
    return template.render(
        draft=draft,
        articles=articles,
        issue_date=issue_date or datetime.now().strftime("%B %d, %Y"),
        sender=config.NEWSLETTER_SENDER,
    )


@tool
def render_newsletter_markdown(
    draft: dict[str, Any],
    articles: list[dict[str, Any]],
    issue_date: str = "",
) -> str:
    """Render the newsletter draft and summarized articles into clean Markdown."""
    date_label = issue_date or datetime.now().strftime("%B %d, %Y")
    lines = [
        f"# {draft.get('title', 'AI Agent Weekly')}",
        f"**Subject:** {draft.get('subject', '')}  ",
        f"**Preheader:** {draft.get('preheader', '')}  ",
        f"**Date:** {date_label}",
        "",
        "---",
        "",
        draft.get("intro", ""),
        "",
        "## Top Stories",
        "",
    ]
    for idx, art in enumerate(articles, start=1):
        meta_parts = [art.get("source", "")]
        if art.get("published_at"):
            meta_parts.append(art["published_at"])
        meta = " • ".join(p for p in meta_parts if p)
        lines.extend(
            [
                f"### {idx}. [{art.get('title', 'Untitled')}]({art.get('url', '')})",
                f"*{meta}*",
                "",
                art.get("summary", ""),
                "",
                f"**Why it matters:** {art.get('why_it_matters', '')}",
                "",
            ]
        )
    lines.extend(
        [
            "---",
            "",
            "## Big Picture",
            "",
            draft.get("trend_synthesis", ""),
            "",
            f"*{draft.get('sign_off', 'See you next week!')}*",
            "",
        ]
    )
    return "\n".join(lines)


@tool
def simulate_send_email(
    subject: str,
    preheader: str,
    html_content: str,
    markdown_content: str,
    subscriber_count: int = 0,
) -> dict[str, Any]:
    """Simulate sending the newsletter by saving HTML, Markdown, and a delivery log JSON to output/."""
    out_dir: Path = config.ensure_output_dir()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = out_dir / f"newsletter_{stamp}.html"
    md_path = out_dir / f"newsletter_{stamp}.md"
    log_path = out_dir / f"sent_log_{stamp}.json"

    html_path.write_text(html_content, encoding="utf-8")
    md_path.write_text(markdown_content, encoding="utf-8")

    count = subscriber_count or config.SIMULATED_SUBSCRIBER_COUNT
    delivery_log = {
        "status": "simulated_sent",
        "sent_at": datetime.now(timezone.utc).isoformat(),
        "sender": config.NEWSLETTER_SENDER,
        "recipient_count": count,
        "recipients_preview": [
            "subscribers@example.com",
            f"(+ {count - 1} simulated subscribers)",
        ],
        "subject": subject,
        "preheader": preheader,
        "html_file": str(html_path),
        "markdown_file": str(md_path),
        "log_file": str(log_path),
    }
    log_path.write_text(json.dumps(delivery_log, indent=2), encoding="utf-8")
    return delivery_log
