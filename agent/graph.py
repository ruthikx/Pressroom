"""Topic-agnostic LangGraph state machine for the autonomous Newsletter Agent.

Workflow:
    plan -> research -> summarize -> (re-research if 0 relevant) -> write -> review
    review --(irrelevant / stale / insufficient)--> research (bounded by max_research_attempts)
    review --(copy/tone/structure issues)----------> write    (bounded by max_revisions)
    review --(passed, autonomous)------------------> send -> END
    review --(passed, hitl)------------------------> human_review -> (write | send | END)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

import config
from agent.state import CritiqueResult, NewsletterDraft, NewsletterPlan, NewsletterState, TraceEvent
from agent.tools import (
    fetch_article_content,
    invoke_structured,
    render_newsletter_html,
    render_newsletter_markdown,
    search_news,
    simulate_send_email,
    summarize_article,
)


class RefinedQueries(BaseModel):
    """Alternative search queries generated when initial research was off-topic or insufficient."""

    search_queries: list[str] = Field(min_length=3, max_length=5)
    reason: str = Field(default="")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def _append_trace(
    state: NewsletterState,
    step: str,
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> list[TraceEvent]:
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "step": step,
            "status": status,
            "message": message,
            "timestamp": _now_iso(),
            "details": details or {},
        }
    )
    return trace


def _append_tool_call(
    state: NewsletterState,
    tool_name: str,
    summary: str,
) -> list[dict[str, Any]]:
    calls = list(state.get("tool_calls") or [])
    calls.append({"tool": tool_name, "summary": summary, "timestamp": _now_iso()})
    return calls


def _generate_refined_queries(
    topic: str,
    domain: str,
    timeframe: str,
    previous_queries: list[str],
    issue_summary: str,
) -> list[str]:
    """Generate fresh, broader or better-targeted queries strictly for the same topic."""
    result: RefinedQueries = invoke_structured(
        RefinedQueries,
        [
            SystemMessage(
                content=(
                    "You are a research editor improving news search queries after an earlier "
                    "search returned too few or irrelevant articles. Produce 3-5 fresh, clean "
                    "search queries strictly about the SAME requested topic (never switch topics "
                    "or add AI terms unless the topic itself is AI). Use concrete industry terms "
                    "and major news angles."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {topic}\n"
                    f"Domain: {domain}\n"
                    f"Timeframe: {timeframe}\n"
                    f"Previous queries: {previous_queries}\n"
                    f"What went wrong: {issue_summary}"
                )
            ),
        ],
        temperature=0.35,
    )
    return [q.strip() for q in result.search_queries if q.strip()]


def plan_node(state: NewsletterState) -> dict[str, Any]:
    """Step 1: Dynamically extract topic, domain, audience, timeframe, keywords, and search queries."""
    goal = state["goal"]
    plan: NewsletterPlan = invoke_structured(
        NewsletterPlan,
        [
            SystemMessage(
                content=(
                    "You are an autonomous Newsletter Editor for ANY subject area (agriculture, "
                    "sports, cybersecurity, finance, health, technology, science, AI, etc.).\n"
                    "Analyze the user's plain-English goal and dynamically extract:\n"
                    "- topic: the exact core subject requested (NEVER drift into AI unless the user asked for AI)\n"
                    "- domain: broad category name\n"
                    "- target_audience: who will read this\n"
                    "- tone: appropriate editorial voice\n"
                    "- timeframe & days_window: daily=2, weekly=7, biweekly=14, monthly=30 (default weekly/7)\n"
                    "- topic_keywords: 6-10 specific domain terms/synonyms for strict relevance filtering\n"
                    "- exclude_keywords: terms from unrelated domains that might pollute results (e.g. for agriculture, avoid unrelated generic software buzzwords unless agri-tech was requested)\n"
                    "- search_queries: 3-5 crisp, focused news search queries strictly about the requested topic\n"
                    "- target_article_count: strictly between 5 and 7."
                )
            ),
            HumanMessage(content=f"Goal: {goal}\nToday's date: {datetime.now().strftime('%B %d, %Y')}"),
        ],
        temperature=0.2,
    )
    plan_dict = plan.model_dump()
    return {
        "plan": plan_dict,
        "research_attempts": 0,
        "seen_urls": [],
        "rejected_urls": [],
        "rejected_articles": [],
        "summarized_articles": [],
        "status": "planned",
        "error": "",
        "trace": _append_trace(
            state,
            "plan",
            "done",
            (
                f"Topic: {plan.topic} ({plan.timeframe}) · Audience: {plan.target_audience} · "
                f"{len(plan.search_queries)} search queries."
            ),
            plan_dict,
        ),
    }


def research_node(state: NewsletterState) -> dict[str, Any]:
    """Step 2: Run topic-agnostic search_news using the extracted plan (or refined re-research queries)."""
    plan = state.get("plan") or {}
    topic = (plan.get("topic") or state.get("goal") or "").strip()
    domain = (plan.get("domain") or "").strip()
    timeframe = (plan.get("timeframe") or "past week").strip()
    days_window = int(plan.get("days_window") or 7)
    topic_keywords = list(plan.get("topic_keywords") or [])
    exclude_keywords = list(plan.get("exclude_keywords") or [])
    target_count = int(plan.get("target_article_count") or config.MAX_ARTICLES)

    attempt = int(state.get("research_attempts") or 0) + 1
    critique = state.get("critique") or {}
    rejected_urls = list(state.get("rejected_urls") or [])
    base_queries = list(plan.get("search_queries") or [topic])

    # On re-research, exclude irrelevant URLs flagged by critique and use refined queries
    if attempt > 1:
        irrelevant_titles = {t.strip().lower() for t in (critique.get("irrelevant_article_titles") or [])}
        if irrelevant_titles:
            for art in (state.get("summarized_articles") or []) + (state.get("raw_articles") or []):
                if (art.get("title") or "").strip().lower() in irrelevant_titles and art.get("url"):
                    if art["url"] not in rejected_urls:
                        rejected_urls.append(art["url"])

        suggested = [q.strip() for q in (critique.get("suggested_queries") or []) if q.strip()]
        if suggested:
            queries = suggested[:4]
        else:
            issue_msg = (
                state.get("research_feedback")
                or critique.get("revision_instructions")
                or "; ".join(critique.get("issues") or [])
                or f"Need at least {config.MIN_ARTICLES} genuinely relevant {topic} articles."
            )
            queries = _generate_refined_queries(topic, domain, timeframe, base_queries, issue_msg)

        # Widen lookback slightly on retry while still respecting freshness tracking
        effective_days = min(max(days_window * 2, 14), 45)
        updated_plan = {**plan, "search_queries": queries}
    else:
        queries = base_queries
        effective_days = days_window
        updated_plan = plan

    found = search_news.invoke(
        {
            "queries": queries,
            "topic": topic,
            "domain": domain,
            "topic_keywords": topic_keywords,
            "exclude_keywords": exclude_keywords,
            "days_window": effective_days,
            "max_articles": max(target_count * 3, 18),
            "exclude_urls": rejected_urls,
        }
    )

    # Preserve previously validated articles when re-researching so good stories aren't lost
    existing_relevant: list[dict[str, Any]] = []
    if attempt > 1:
        blocked = {u.rstrip("/").lower() for u in rejected_urls}
        irrelevant_titles = {t.strip().lower() for t in (critique.get("irrelevant_article_titles") or [])}
        for art in state.get("summarized_articles") or []:
            if (
                art.get("is_relevant", True)
                and (art.get("url") or "").rstrip("/").lower() not in blocked
                and (art.get("title") or "").strip().lower() not in irrelevant_titles
            ):
                existing_relevant.append(art)

    seen_urls = list(state.get("seen_urls") or [])
    for art in found:
        if art.get("url") and art["url"] not in seen_urls:
            seen_urls.append(art["url"])

    # Merge any newly found articles with kept candidate URLs so summarize can fill 5-7 slots
    raw_by_url: dict[str, dict[str, Any]] = {}
    for art in existing_relevant + found:
        u = (art.get("url") or "").rstrip("/").lower()
        if u and u not in raw_by_url:
            raw_by_url[u] = art
    merged_raw = list(raw_by_url.values())

    tool_calls = _append_tool_call(
        state,
        "search_news",
        (
            f"Attempt #{attempt}: searched '{topic}' ({len(queries)} queries, {effective_days}d window) "
            f"→ {len(merged_raw)} relevant candidates"
        ),
    )
    status_icon = "done" if len(merged_raw) >= config.MIN_ARTICLES else "warn"
    msg = (
        f"Research pass #{attempt}: found {len(merged_raw)} on-topic candidates for '{topic}'."
        if merged_raw
        else f"Research pass #{attempt}: 0 relevant articles found for '{topic}' (no fallback applied)."
    )

    return {
        "plan": updated_plan,
        "raw_articles": merged_raw,
        "research_attempts": attempt,
        "research_feedback": "",
        "rejected_urls": rejected_urls,
        "seen_urls": seen_urls,
        "tool_calls": tool_calls,
        "status": "researched" if merged_raw else "research_empty",
        "trace": _append_trace(
            state,
            "research",
            status_icon,
            msg,
            {
                "attempt": attempt,
                "topic": topic,
                "domain": domain,
                "days_window": effective_days,
                "queries": queries,
                "count": len(merged_raw),
            },
        ),
    }


def summarize_node(state: NewsletterState) -> dict[str, Any]:
    """Step 3: Summarize and strictly validate relevance for top 5-7 articles."""
    plan = state.get("plan") or {}
    topic = (plan.get("topic") or state.get("goal") or "").strip()
    target_audience = (plan.get("target_audience") or "general readers").strip()
    timeframe = (plan.get("timeframe") or "past week").strip()
    target_count = max(
        config.MIN_ARTICLES,
        min(config.MAX_ARTICLES, int(plan.get("target_article_count") or 6)),
    )

    raw_articles = list(state.get("raw_articles") or [])
    rejected_articles = list(state.get("rejected_articles") or [])
    rejected_urls = list(state.get("rejected_urls") or [])
    tool_calls = list(state.get("tool_calls") or [])

    summarized: list[dict[str, Any]] = []
    # Keep already-verified summaries if they came from a prior pass
    seen_summary_urls: set[str] = set()
    for art in raw_articles:
        if len(summarized) >= target_count:
            break
        url = (art.get("url") or "").strip()
        if not url or url.lower() in seen_summary_urls:
            continue
        if art.get("summary") and art.get("why_it_matters") and art.get("is_relevant", True):
            summarized.append(art)
            seen_summary_urls.add(url.lower())
            continue

        content = art.get("snippet", "")
        if len(content) < 200 and url:
            fetched = fetch_article_content.invoke({"url": url, "max_chars": 1600})
            if fetched:
                content = fetched
                tool_calls.append(
                    {
                        "tool": "fetch_article_content",
                        "summary": f"Extracted body text from {art.get('source', 'article')}",
                        "timestamp": _now_iso(),
                    }
                )

        summary_dict = summarize_article.invoke(
            {
                "title": art.get("title", "Untitled"),
                "url": url,
                "source": art.get("source", "Web"),
                "published_at": art.get("published_at", ""),
                "content": content,
                "topic": topic,
                "target_audience": target_audience,
                "timeframe": timeframe,
            }
        )
        if summary_dict.get("is_relevant", True):
            summarized.append(summary_dict)
            seen_summary_urls.add(url.lower())
        else:
            rejected_articles.append(
                {
                    "title": summary_dict.get("title"),
                    "url": url,
                    "reason": summary_dict.get("relevance_reason", "Off-topic"),
                }
            )
            if url not in rejected_urls:
                rejected_urls.append(url)

    tool_calls.append(
        {
            "tool": "summarize_article",
            "summary": (
                f"Verified {len(summarized)} relevant summaries for '{topic}'"
                + (f" ({len(rejected_articles)} off-topic filtered)" if rejected_articles else "")
            ),
            "timestamp": _now_iso(),
        }
    )

    feedback = ""
    if len(summarized) < config.MIN_ARTICLES:
        feedback = (
            f"Only {len(summarized)} relevant articles found for '{topic}' "
            f"(minimum required: {config.MIN_ARTICLES}). Search with broader, topic-specific queries."
        )

    return {
        "summarized_articles": summarized,
        "rejected_articles": rejected_articles,
        "rejected_urls": rejected_urls,
        "research_feedback": feedback,
        "tool_calls": tool_calls,
        "status": "summarized" if summarized else "insufficient_articles",
        "trace": _append_trace(
            state,
            "summarize",
            "done" if len(summarized) >= config.MIN_ARTICLES else "warn",
            (
                f"Selected {len(summarized)} verified on-topic stories"
                + (f" (filtered {len(rejected_articles)} off-topic)." if rejected_articles else ".")
            ),
            {
                "titles": [a["title"] for a in summarized],
                "rejected_count": len(rejected_articles),
            },
        ),
    }


def _route_after_summarize(state: NewsletterState) -> Literal["research", "write", "__end__"]:
    articles = state.get("summarized_articles") or []
    attempts = int(state.get("research_attempts") or 0)
    max_attempts = int(state.get("max_research_attempts") or config.MAX_RESEARCH_ATTEMPTS)

    if len(articles) < config.MIN_ARTICLES and attempts < max_attempts:
        return "research"
    if len(articles) == 0:
        return END
    return "write"


def write_node(state: NewsletterState) -> dict[str, Any]:
    """Step 4: Draft (or revise) the topic-specific newsletter and render HTML + Markdown."""
    plan = state.get("plan") or {}
    topic = (plan.get("topic") or state.get("goal") or "Weekly Briefing").strip()
    target_audience = (plan.get("target_audience") or "readers").strip()
    tone = (plan.get("tone") or "clear, engaging, and informative").strip()
    timeframe = (plan.get("timeframe") or "past week").strip()

    articles = state.get("summarized_articles") or []
    critique = state.get("critique") or {}
    human_feedback = (state.get("human_feedback") or "").strip()
    revision_count = int(state.get("revision_count") or 0)
    is_revision = bool(
        (not critique.get("needs_reresearch") and critique.get("revision_instructions"))
        or human_feedback
    )

    articles_text = "\n\n".join(
        f"{i}. {a['title']} ({a['source']}, {a.get('published_at') or 'Recent'})\n"
        f"   Summary: {a['summary']}\n"
        f"   Why it matters: {a['why_it_matters']}"
        for i, a in enumerate(articles, start=1)
    )

    feedback_block = ""
    if not critique.get("needs_reresearch") and critique.get("revision_instructions"):
        feedback_block += (
            f"\nSelf-review critique to address:\n{critique['revision_instructions']}\n"
            f"Issues flagged: {critique.get('issues', [])}\n"
        )
    if human_feedback:
        feedback_block += f"\nHuman editor feedback (MUST apply):\n{human_feedback}\n"

    draft: NewsletterDraft = invoke_structured(
        NewsletterDraft,
        [
            SystemMessage(
                content=(
                    "You are a skilled newsletter writer adapting seamlessly to ANY topic and audience. "
                    "Craft:\n"
                    "- kicker: uppercase label matching the timeframe and topic (e.g. 'WEEKLY BRIEFING', 'SPORTS DIGEST')\n"
                    "- title: memorable masthead title specific to the topic (never say 'AI' unless the topic is AI)\n"
                    "- subject: compelling subject line (<= 65 chars)\n"
                    "- preheader: short inbox preview (<= 110 chars)\n"
                    "- intro: concise 2-3 sentence opener written for the target audience\n"
                    "- trend_synthesis: 2-4 sentence 'Big Picture' wrap-up connecting the actual stories\n"
                    "- sign_off: brief closing line matching the topic and tone.\n"
                    "Stay strictly faithful to the provided articles — do NOT invent facts or shoehorn unrelated themes."
                )
            ),
            HumanMessage(
                content=(
                    f"Goal: {state['goal']}\n"
                    f"Topic: {topic}\n"
                    f"Timeframe: {timeframe}\n"
                    f"Tone: {tone}\n"
                    f"Target Audience: {target_audience}\n\n"
                    f"Curated Articles ({len(articles)}):\n{articles_text}\n"
                    f"{feedback_block}"
                )
            ),
        ],
        temperature=0.4,
    )
    draft_dict = draft.model_dump()
    issue_date = datetime.now().strftime("%B %d, %Y")

    html_content = render_newsletter_html.invoke(
        {"draft": draft_dict, "articles": articles, "issue_date": issue_date}
    )
    markdown_content = render_newsletter_markdown.invoke(
        {"draft": draft_dict, "articles": articles, "issue_date": issue_date}
    )

    tool_calls = _append_tool_call(
        state,
        "render_newsletter_html",
        f"Rendered email HTML ({len(html_content):,} chars)",
    )
    tool_calls.append(
        {
            "tool": "render_newsletter_markdown",
            "summary": f"Rendered Markdown ({len(markdown_content):,} chars)",
            "timestamp": _now_iso(),
        }
    )

    new_revision_count = revision_count + 1 if is_revision else revision_count
    label = f"Revised draft (#{new_revision_count})" if is_revision else "Created newsletter draft"
    return {
        "draft": draft_dict,
        "html_content": html_content,
        "markdown_content": markdown_content,
        "revision_count": new_revision_count,
        "human_feedback": "",
        "human_decision": "",
        "tool_calls": tool_calls,
        "status": "drafted",
        "trace": _append_trace(
            state,
            "write",
            "done",
            f"{label}: \"{draft_dict['subject']}\"",
            {"subject": draft_dict["subject"], "revision_count": new_revision_count},
        ),
    }


def review_node(state: NewsletterState) -> dict[str, Any]:
    """Step 5: Validate topic relevance, freshness, factual grounding, and audience suitability."""
    plan = state.get("plan") or {}
    topic = (plan.get("topic") or state.get("goal") or "").strip()
    target_audience = (plan.get("target_audience") or "general readers").strip()
    timeframe = (plan.get("timeframe") or "past week").strip()
    days_window = int(plan.get("days_window") or 7)
    draft = state.get("draft") or {}
    articles = state.get("summarized_articles") or []
    revision_count = int(state.get("revision_count") or 0)
    attempts = int(state.get("research_attempts") or 0)

    articles_audit = "\n".join(
        f"- [{i}] {a.get('title')} | {a.get('source')} | date: {a.get('published_at') or 'unknown'}\n"
        f"  Summary: {a.get('summary')}"
        for i, a in enumerate(articles, start=1)
    )

    critique: CritiqueResult = invoke_structured(
        CritiqueResult,
        [
            SystemMessage(
                content=(
                    "You are a strict senior editor reviewing a newsletter draft.\n"
                    "Score each dimension from 1 to 10:\n"
                    "1. topic_relevance_score: Are ALL articles genuinely about the requested topic?\n"
                    "2. freshness_score: Do publication dates match the requested timeframe relative to today?\n"
                    "3. factual_grounding_score: Does the draft stay strictly grounded in the source summaries with zero invented claims?\n"
                    "4. audience_fit_score: Is the tone, framing, and 'why it matters' right for the target audience?\n"
                    "5. score: Overall quality (1-10).\n\n"
                    "CRITICAL ROUTING RULE:\n"
                    "- Set needs_reresearch=True if ANY articles are off-topic, if dates are severely stale, "
                    "or if fewer than 5 genuinely relevant stories are present. List exact off-topic titles in "
                    "irrelevant_article_titles and provide 3-5 improved search queries for the EXACT SAME topic in suggested_queries.\n"
                    "- Only set needs_reresearch=False if the articles themselves are solid and only copy/tone/subject edits are needed.\n"
                    f"- Set passed=True ONLY if score >= {config.MIN_REVIEW_SCORE}, topic_relevance_score >= 7, "
                    f"factual_grounding_score >= 7, needs_reresearch=False, and article count is between {config.MIN_ARTICLES} and {config.MAX_ARTICLES}."
                )
            ),
            HumanMessage(
                content=(
                    f"Today's date: {datetime.now().strftime('%B %d, %Y')}\n"
                    f"User Goal: {state['goal']}\n"
                    f"Requested Topic: {topic}\n"
                    f"Target Audience: {target_audience}\n"
                    f"Requested Timeframe: {timeframe} (~{days_window} days)\n"
                    f"Research Attempt: #{attempts} | Draft Revision: #{revision_count}\n"
                    f"Article Count: {len(articles)}\n\n"
                    f"Articles Included:\n{articles_audit}\n\n"
                    f"Draft metadata:\n"
                    f"- Title: {draft.get('title')}\n"
                    f"- Subject: {draft.get('subject')}\n"
                    f"- Preheader: {draft.get('preheader')}\n\n"
                    f"Markdown preview:\n{state.get('markdown_content', '')}"
                )
            ),
        ],
        temperature=0.1,
    )
    critique_dict = critique.model_dump()

    # Deterministic safety guardrails so off-topic or insufficient batches cannot slip through
    if len(articles) < config.MIN_ARTICLES:
        critique_dict["passed"] = False
        critique_dict["needs_reresearch"] = True
        note = f"Only {len(articles)} relevant articles included (minimum is {config.MIN_ARTICLES})."
        if note not in critique_dict["issues"]:
            critique_dict["issues"].append(note)

    if critique_dict["topic_relevance_score"] < 6:
        critique_dict["passed"] = False
        critique_dict["needs_reresearch"] = True

    if critique_dict["irrelevant_article_titles"]:
        remaining = len(articles) - len(critique_dict["irrelevant_article_titles"])
        if remaining < config.MIN_ARTICLES:
            critique_dict["passed"] = False
            critique_dict["needs_reresearch"] = True

    if critique_dict["needs_reresearch"]:
        status_label = "needs_reresearch"
        msg = (
            f"Self-review {critique_dict['score']}/10 (relevance {critique_dict['topic_relevance_score']}/10) "
            "— triggering re-research for better sources."
        )
    elif critique_dict["passed"]:
        status_label = "passed"
        msg = (
            f"Self-review {critique_dict['score']}/10 "
            f"(relevance {critique_dict['topic_relevance_score']}/10, "
            f"freshness {critique_dict['freshness_score']}/10) — Passed."
        )
    else:
        status_label = "needs_revision"
        msg = f"Self-review {critique_dict['score']}/10 — rewriting draft to improve editorial quality."

    return {
        "critique": critique_dict,
        "status": f"reviewed_{status_label}",
        "trace": _append_trace(
            state,
            "review",
            "done" if critique_dict["passed"] else "warn",
            msg,
            critique_dict,
        ),
    }


def human_review_node(state: NewsletterState) -> dict[str, Any]:
    """Step 6 (HITL only): Record the human decision after resuming from interrupt."""
    decision = state.get("human_decision") or "approve"
    feedback = (state.get("human_feedback") or "").strip()
    message = f"Human decision: {decision}"
    if feedback:
        message += f" — Feedback: {feedback}"
    return {
        "trace": _append_trace(state, "human_review", "done", message, {"decision": decision}),
    }


def send_node(state: NewsletterState) -> dict[str, Any]:
    """Step 7: Simulate sending by persisting HTML, Markdown, and a JSON delivery receipt."""
    draft = state.get("draft") or {}
    delivery = simulate_send_email.invoke(
        {
            "subject": draft.get("subject", "Weekly Newsletter"),
            "preheader": draft.get("preheader", ""),
            "html_content": state.get("html_content", ""),
            "markdown_content": state.get("markdown_content", ""),
            "subscriber_count": config.SIMULATED_SUBSCRIBER_COUNT,
        }
    )
    tool_calls = _append_tool_call(
        state,
        "simulate_send_email",
        f"Saved HTML, Markdown & send log for {delivery['recipient_count']} subscribers",
    )
    return {
        "delivery": delivery,
        "tool_calls": tool_calls,
        "status": "sent",
        "trace": _append_trace(
            state,
            "send",
            "done",
            f"Simulated send complete → saved to {delivery['html_file']}",
            delivery,
        ),
    }


def _route_after_review(state: NewsletterState) -> Literal["research", "write", "human_review", "send", "__end__"]:
    critique = state.get("critique") or {}
    revision_count = int(state.get("revision_count") or 0)
    max_revisions = int(
        state.get("max_revisions") if state.get("max_revisions") is not None else config.MAX_REVISIONS
    )
    attempts = int(state.get("research_attempts") or 0)
    max_attempts = int(state.get("max_research_attempts") or config.MAX_RESEARCH_ATTEMPTS)
    passed = bool(critique.get("passed", False))
    needs_reresearch = bool(critique.get("needs_reresearch", False))

    if needs_reresearch and attempts < max_attempts:
        return "research"
    if not passed and revision_count < max_revisions:
        return "write"
    if not (state.get("summarized_articles") or []):
        return END
    if state.get("mode") == "hitl":
        return "human_review"
    return "send"


def _route_after_human(state: NewsletterState) -> Literal["write", "send", "__end__"]:
    decision = state.get("human_decision") or "approve"
    if decision == "revise":
        return "write"
    if decision == "cancel":
        return END
    return "send"


def build_newsletter_graph(checkpointer: MemorySaver | None = None):
    """Compile and return the topic-agnostic Newsletter Agent LangGraph."""
    builder = StateGraph(NewsletterState)

    builder.add_node("plan", plan_node)
    builder.add_node("research", research_node)
    builder.add_node("summarize", summarize_node)
    builder.add_node("write", write_node)
    builder.add_node("review", review_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("send", send_node)

    builder.set_entry_point("plan")
    builder.add_edge("plan", "research")
    builder.add_edge("research", "summarize")
    builder.add_conditional_edges(
        "summarize",
        _route_after_summarize,
        {"research": "research", "write": "write", END: END},
    )
    builder.add_edge("write", "review")
    builder.add_conditional_edges(
        "review",
        _route_after_review,
        {
            "research": "research",
            "write": "write",
            "human_review": "human_review",
            "send": "send",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "human_review",
        _route_after_human,
        {"write": "write", "send": "send", END: END},
    )
    builder.add_edge("send", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory, interrupt_before=["human_review"])
