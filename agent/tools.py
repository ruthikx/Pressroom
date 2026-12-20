"""Topic-agnostic tools used by the autonomous Newsletter Agent.

Includes:
1. search_news                — Free dynamic multi-source research (Google News RSS, DuckDuckGo News,
                                optional Hacker News Algolia API for tech-adjacent domains only)
2. fetch_article_content      — Lightweight article text extraction for richer summaries
3. summarize_article          — Groq-powered grounded summarization with topic-relevance validation
4. render_newsletter_html     — Clean inline-CSS email HTML generator (Jinja2)
5. render_newsletter_markdown — Clean Markdown newsletter generator
6. simulate_send_email        — Saves HTML, Markdown, and simulated delivery log to output/
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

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
        "Mozilla/5.0 (compatible; PressroomNewsletterAgent/2.0; +https://example.com/newsletter-agent)"
    )
}

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "latest", "news",
        "weekly", "daily", "monthly", "roundup", "digest", "briefing", "newsletter",
        "updates", "update", "recent", "new", "top", "best", "about", "into", "over",
        "last", "past", "week", "month", "day", "days", "today", "year", "2024",
        "2025", "2026", "2027", "create", "write", "send", "subscribers", "report",
    }
)


def _normalize_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return ""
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


def _is_tech_domain(domain: str, topic: str) -> bool:
    haystack = f"{domain} {topic}".lower()
    for term in config.TECH_DOMAINS:
        if _term_matches(term, haystack):
            return True
    return False


def _term_matches(term: str, text: str) -> bool:
    term = term.strip().lower()
    if not term or not text:
        return False
    # Always use word-boundary matching for short/alphanumeric terms so 'ai' doesn't match 'grain'
    if len(term) <= 4 or " " not in term:
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
        return bool(re.search(pattern, text, flags=re.IGNORECASE))
    return term in text.lower()


def _extract_scoring_terms(
    topic: str,
    topic_keywords: list[str] | None,
    queries: list[str],
) -> tuple[list[str], list[str]]:
    """Return (primary_terms, secondary_terms) derived purely from the user's plan/queries."""
    primary: list[str] = []
    secondary: list[str] = []
    seen: set[str] = set()

    def _add(target: list[str], raw: str) -> None:
        cleaned = re.sub(r"\s+", " ", (raw or "").strip().lower())
        if len(cleaned) < 2 or cleaned in STOPWORDS or cleaned in seen:
            return
        seen.add(cleaned)
        target.append(cleaned)

    _add(primary, topic)
    for kw in topic_keywords or []:
        _add(primary, kw)

    for phrase in [topic, *(topic_keywords or [])]:
        for tok in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-+]*", phrase or ""):
            if len(tok) >= 2 and tok.lower() not in STOPWORDS:
                _add(secondary, tok)

    for q in queries:
        for tok in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-+]*", q or ""):
            if len(tok) >= 3 and tok.lower() not in STOPWORDS:
                _add(secondary, tok)

    return primary, secondary


def _parse_iso_date(date_str: str) -> datetime | None:
    if not date_str:
        return None
    clean = date_str.strip()[:10]
    try:
        return datetime.strptime(clean, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _score_article(
    title: str,
    snippet: str,
    published_at: str,
    primary_terms: list[str],
    secondary_terms: list[str],
    exclude_keywords: list[str] | None,
    days_window: int,
) -> tuple[float, list[str]]:
    """Score relevance strictly against the requested topic keywords and timeframe."""
    title_low = (title or "").lower()
    snippet_low = (snippet or "").lower()
    combined = f"{title_low} {snippet_low}"

    score = 0.0
    matched: list[str] = []

    for term in primary_terms:
        if _term_matches(term, title_low):
            score += 4.0
            matched.append(term)
        elif _term_matches(term, snippet_low):
            score += 2.0
            matched.append(term)

    for term in secondary_terms:
        if _term_matches(term, title_low):
            score += 1.5
            if term not in matched:
                matched.append(term)
        elif _term_matches(term, snippet_low):
            score += 0.75
            if term not in matched:
                matched.append(term)

    for bad in exclude_keywords or []:
        bad_clean = bad.strip().lower()
        if bad_clean and _term_matches(bad_clean, combined):
            score -= 4.0

    # Only award freshness boost if article is actually topically relevant (> 0)
    if score > 0:
        dt = _parse_iso_date(published_at)
        if dt:
            age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
            if age_days <= days_window:
                score += 2.0
            elif age_days <= days_window * 2:
                score += 0.5
            elif age_days > max(days_window * 3, 45):
                score -= 2.5

    return round(score, 2), matched[:6]


def _ddg_timelimit(days_window: int) -> str:
    if days_window <= 2:
        return "d"
    if days_window <= 10:
        return "w"
    return "m"


def _parse_feed_date(entry: Any) -> str:
    raw = entry.get("published") or entry.get("updated") or ""
    if not raw:
        return ""
    try:
        dt = parsedate_to_datetime(raw)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return str(raw)[:10]


def _search_google_news_rss(
    query: str,
    days_window: int = 7,
    max_results: int = 8,
) -> list[dict[str, Any]]:
    """Query Google News RSS search for fresh, topic-agnostic articles (no API key required)."""
    window_days = max(1, min(90, int(days_window)))
    q = f"{query} when:{window_days}d"
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
    results: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=10.0, headers=HTTP_HEADERS, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.text)
        for entry in parsed.entries[:max_results]:
            raw_title = _clean_text(entry.get("title", ""), max_len=200)
            link = (entry.get("link") or "").strip()
            if not raw_title or not link:
                continue
            # Google News titles typically end with " - Source Name"
            source = ""
            if isinstance(entry.get("source"), dict):
                source = _clean_text(entry["source"].get("title", ""), max_len=60)
            if " - " in raw_title:
                head, tail = raw_title.rsplit(" - ", 1)
                if len(tail) <= 45:
                    raw_title = head.strip()
                    source = source or tail.strip()
            snippet = _clean_text(
                entry.get("summary") or entry.get("description") or "", max_len=420
            )
            # Strip duplicate title echo from Google News summary when present
            if snippet.lower().startswith(raw_title.lower()[:40]):
                snippet = _clean_text(snippet[len(raw_title):], max_len=420)
            results.append(
                {
                    "title": raw_title,
                    "url": link,
                    "source": source or urlparse(link).netloc.replace("www.", "") or "Google News",
                    "published_at": _parse_feed_date(entry),
                    "snippet": snippet,
                    "origin_tool": "google_news_rss",
                }
            )
    except Exception:
        return []
    return results


def _search_duckduckgo(
    query: str,
    days_window: int = 7,
    max_results: int = 8,
) -> list[dict[str, Any]]:
    """Query DuckDuckGo News (with fallback to DuckDuckGo Web text) for the exact query."""
    results: list[dict[str, Any]] = []
    timelimit = _ddg_timelimit(days_window)
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            hits = list(ddgs.news(query, max_results=max_results, timelimit=timelimit))
            if not hits:
                hits = list(ddgs.text(query, max_results=max_results, timelimit=timelimit))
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


def _search_hacker_news(
    query: str,
    days_window: int = 7,
    max_results: int = 6,
) -> list[dict[str, Any]]:
    """Query Hacker News Algolia API — called only for tech, software, AI, security, or science topics."""
    lookback = max(days_window, 7)
    since_ts = int((datetime.now(timezone.utc) - timedelta(days=lookback)).timestamp())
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
                or f"Hacker News discussion ({hit.get('points', 0)} points, {hit.get('num_comments', 0)} comments).",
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


@tool
def search_news(
    queries: list[str],
    topic: str = "",
    domain: str = "",
    topic_keywords: list[str] | None = None,
    exclude_keywords: list[str] | None = None,
    days_window: int = 7,
    max_articles: int = 15,
    exclude_urls: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Search dynamic, topic-agnostic public sources (Google News RSS, DuckDuckGo News, and Hacker News for tech topics only).

    Strictly filters out zero-relevance articles and NEVER falls back to unrelated topics.
    """
    clean_queries = [q.strip() for q in (queries or []) if q and q.strip()][:5]
    if not clean_queries:
        return []

    use_hn = _is_tech_domain(domain, topic)
    candidates: list[dict[str, Any]] = []

    for q in clean_queries:
        candidates.extend(_search_google_news_rss(q, days_window=days_window, max_results=7))
        candidates.extend(_search_duckduckgo(q, days_window=days_window, max_results=7))
        if use_hn:
            candidates.extend(_search_hacker_news(q, days_window=days_window, max_results=5))

    primary_terms, secondary_terms = _extract_scoring_terms(topic, topic_keywords, clean_queries)
    blocked_urls = {_normalize_url(u) for u in (exclude_urls or []) if u}

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    relevant: list[dict[str, Any]] = []

    for item in candidates:
        norm_url = _normalize_url(item.get("url", ""))
        norm_title = re.sub(r"[^a-z0-9]+", "", (item.get("title") or "").lower())
        if not norm_url or norm_url in seen_urls or norm_url in blocked_urls:
            continue
        if not norm_title or norm_title in seen_titles:
            continue
        seen_urls.add(norm_url)
        seen_titles.add(norm_title)

        score, matched = _score_article(
            title=item.get("title", ""),
            snippet=item.get("snippet", ""),
            published_at=item.get("published_at", ""),
            primary_terms=primary_terms,
            secondary_terms=secondary_terms,
            exclude_keywords=exclude_keywords,
            days_window=days_window,
        )
        # Drop clearly off-topic items instead of polluting the newsletter
        if score <= 0:
            continue

        item["relevance_score"] = score
        item["matched_keywords"] = matched
        relevant.append(item)

    relevant.sort(
        key=lambda x: (x.get("relevance_score", 0.0), x.get("published_at", "")),
        reverse=True,
    )
    return relevant[:max_articles]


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
            "GROQ_API_KEY is missing. Add your key from https://console.groq.com/keys to your .env file."
        )
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        temperature=config.GROQ_TEMPERATURE if temperature is None else temperature,
    )


def invoke_structured(
    schema: type[Any],
    messages: list[Any],
    temperature: float | None = None,
) -> Any:
    """Invoke Groq with structured JSON output, avoiding flaky tool-name typos on gpt-oss models.

    Uses JSON mode with explicit schema instructions + Pydantic validation and retries once on error.
    """
    llm = get_llm(temperature=temperature)
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    system_msg = SystemMessage(
        content=(
            f"Respond ONLY with a valid JSON object matching this exact JSON Schema (no markdown fences, no commentary):\n{schema_json}"
        )
    )
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            structured = llm.with_structured_output(schema, method="json_mode")
            return structured.invoke([system_msg, *messages])
        except Exception as exc:
            last_err = exc
            # Fallback: raw JSON parse with Pydantic validation
            try:
                raw_resp = llm.invoke([system_msg, *messages])
                text = str(raw_resp.content or "").strip()
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
                start = text.find("{")
                end = text.rfind("}")
                if start != -1 and end != -1:
                    text = text[start : end + 1]
                return schema.model_validate_json(text)
            except Exception as inner:
                last_err = inner
    raise RuntimeError(f"Structured output failed for {schema.__name__}: {last_err}")


@tool
def summarize_article(
    title: str,
    url: str,
    source: str,
    published_at: str,
    content: str,
    topic: str = "",
    target_audience: str = "general readers",
    timeframe: str = "recent",
) -> dict[str, Any]:
    """Summarize a single article and verify it is genuinely relevant to the newsletter's topic and audience."""
    prompt = (
        f"Newsletter Topic: {topic}\n"
        f"Target Audience: {target_audience}\n"
        f"Requested Timeframe: {timeframe}\n\n"
        f"Article Title: {title}\n"
        f"Source: {source}\n"
        f"Published: {published_at or 'Unknown date'}\n"
        f"URL: {url}\n"
        f"Provided excerpt/content:\n{content or '(No excerpt available — rely strictly on the title and source without inventing facts.)'}"
    )
    result: ArticleSummary = invoke_structured(
        ArticleSummary,
        [
            SystemMessage(
                content=(
                    "You are a crisp, domain-adaptable newsletter editor. Write a strictly factual, "
                    "grounded 2-3 sentence summary and a one-sentence 'why_it_matters' takeaway "
                    "tailored to the specified target audience.\n"
                    "CRITICAL RELEVANCE CHECK: Set is_relevant=False if the article is NOT genuinely "
                    "about the requested Newsletter Topic (for example, do not force unrelated tech or "
                    "AI stories into an agriculture, sports, or finance newsletter).\n"
                    "Preserve the exact title, url, source, and published_at provided. "
                    "Do NOT invent statistics, quotes, or claims not supported by the text."
                )
            ),
            HumanMessage(content=prompt),
        ],
        temperature=0.15,
    )
    data = result.model_dump()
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
        f"# {draft.get('title', 'Weekly Briefing')}",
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
            f"*{draft.get('sign_off', 'Thanks for reading!')}*",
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
