"""LangGraph state machine for the autonomous Newsletter Agent."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

import config
from agent.state import CritiqueResult, NewsletterDraft, NewsletterPlan, NewsletterState, TraceEvent
from agent.tools import (
    fetch_article_content,
    get_llm,
    render_newsletter_html,
    render_newsletter_markdown,
    search_ai_news,
    simulate_send_email,
    summarize_article,
)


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


def plan_node(state: NewsletterState) -> dict[str, Any]:
    """Step 1: Decompose the plain-English goal into an editorial & search plan."""
    goal = state["goal"]
    llm = get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(NewsletterPlan)
    plan: NewsletterPlan = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are an autonomous AI Newsletter Editor. Turn the user's goal into a "
                    "concrete weekly newsletter plan. Generate 3-4 crisp web/news search queries "
                    "focused on the latest AI agent news, frameworks, launches, and research. "
                    "Set target_article_count between 5 and 7."
                )
            ),
            HumanMessage(content=f"Goal: {goal}\nToday's date: {datetime.now().strftime('%B %d, %Y')}"),
        ]
    )
    plan_dict = plan.model_dump()
    return {
        "plan": plan_dict,
        "status": "planned",
        "trace": _append_trace(
            state,
            "plan",
            "done",
            f"Planned {plan.target_article_count} articles with {len(plan.search_queries)} search queries.",
            plan_dict,
        ),
    }


def research_node(state: NewsletterState) -> dict[str, Any]:
    """Step 2: Call search_ai_news tool to gather real, recent AI agent articles."""
    plan = state.get("plan") or {}
    queries = plan.get("search_queries") or ["latest AI agent news", "autonomous AI agents framework"]
    target_count = int(plan.get("target_article_count") or config.MAX_ARTICLES)
    raw_articles = search_ai_news.invoke(
        {"queries": queries, "max_articles": max(target_count * 2, 12)}
    )
    tool_calls = _append_tool_call(
        state,
        "search_ai_news",
        f"Queried HN Algolia, DuckDuckGo & RSS feeds ({len(queries)} queries) → {len(raw_articles)} articles",
    )
    return {
        "raw_articles": raw_articles,
        "tool_calls": tool_calls,
        "status": "researched",
        "trace": _append_trace(
            state,
            "research",
            "done",
            f"Collected {len(raw_articles)} deduplicated candidate articles.",
            {"queries": queries, "count": len(raw_articles)},
        ),
    }


def summarize_node(state: NewsletterState) -> dict[str, Any]:
    """Step 3: Select top 5-7 articles, optionally fetch text, and summarize with Groq."""
    plan = state.get("plan") or {}
    target_count = max(
        config.MIN_ARTICLES,
        min(config.MAX_ARTICLES, int(plan.get("target_article_count") or 6)),
    )
    raw_articles = list(state.get("raw_articles") or [])[:target_count]
    summarized: list[dict[str, Any]] = []
    tool_calls = list(state.get("tool_calls") or [])

    for art in raw_articles:
        content = art.get("snippet", "")
        if len(content) < 180 and art.get("url"):
            fetched = fetch_article_content.invoke({"url": art["url"], "max_chars": 1600})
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
                "url": art.get("url", ""),
                "source": art.get("source", "Web"),
                "published_at": art.get("published_at", ""),
                "content": content,
            }
        )
        summarized.append(summary_dict)

    tool_calls.append(
        {
            "tool": "summarize_article",
            "summary": f"Generated grounded summaries for {len(summarized)} articles",
            "timestamp": _now_iso(),
        }
    )
    return {
        "summarized_articles": summarized,
        "tool_calls": tool_calls,
        "status": "summarized",
        "trace": _append_trace(
            state,
            "summarize",
            "done",
            f"Summarized top {len(summarized)} articles.",
            {"titles": [a["title"] for a in summarized]},
        ),
    }


def write_node(state: NewsletterState) -> dict[str, Any]:
    """Step 4: Draft (or revise) the newsletter and render HTML + Markdown."""
    plan = state.get("plan") or {}
    articles = state.get("summarized_articles") or []
    critique = state.get("critique") or {}
    human_feedback = (state.get("human_feedback") or "").strip()
    revision_count = int(state.get("revision_count") or 0)
    is_revision = bool(critique.get("revision_instructions") or human_feedback)

    articles_text = "\n\n".join(
        f"{i}. {a['title']} ({a['source']}, {a.get('published_at') or 'Recent'})\n"
        f"   Summary: {a['summary']}\n"
        f"   Why it matters: {a['why_it_matters']}"
        for i, a in enumerate(articles, start=1)
    )

    feedback_block = ""
    if critique.get("revision_instructions"):
        feedback_block += (
            f"\nSelf-review critique to address:\n{critique['revision_instructions']}\n"
            f"Issues flagged: {critique.get('issues', [])}\n"
        )
    if human_feedback:
        feedback_block += f"\nHuman editor feedback (MUST apply):\n{human_feedback}\n"

    llm = get_llm(temperature=0.45)
    structured_llm = llm.with_structured_output(NewsletterDraft)
    draft: NewsletterDraft = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a sharp, readable AI newsletter writer. Craft an engaging subject line "
                    "(<= 65 chars), preheader (<= 110 chars), masthead title, concise intro, "
                    "big-picture trend synthesis connecting the stories, and brief sign-off. "
                    "Stay strictly faithful to the provided articles — do not fabricate details."
                )
            ),
            HumanMessage(
                content=(
                    f"Goal: {state['goal']}\n"
                    f"Tone: {plan.get('tone', 'crisp, insightful, practical')}\n"
                    f"Audience: {plan.get('target_audience', 'AI builders and tech leaders')}\n\n"
                    f"Curated Articles ({len(articles)}):\n{articles_text}\n"
                    f"{feedback_block}"
                )
            ),
        ]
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
    label = f"Revised draft (#{new_revision_count})" if is_revision else "Created initial newsletter draft"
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
    """Step 5: Self-reflection / critique the draft against an editorial quality rubric."""
    draft = state.get("draft") or {}
    articles = state.get("summarized_articles") or []
    revision_count = int(state.get("revision_count") or 0)

    llm = get_llm(temperature=0.1)
    structured_llm = llm.with_structured_output(CritiqueResult)
    critique: CritiqueResult = structured_llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a senior newsletter editor performing a strict quality review. "
                    "Evaluate the draft on:\n"
                    "1. Subject line punchiness and clarity (<= 65 chars)\n"
                    "2. Preheader quality and relevance (<= 110 chars)\n"
                    "3. Coverage & grounding across the 5-7 summarized articles (no hallucinations)\n"
                    "4. Cohesion of the intro and big-picture trend synthesis\n"
                    "5. Crisp, scannable tone free of hype/fluff\n"
                    f"Set passed=True only if score >= {config.MIN_REVIEW_SCORE} and there are no major issues."
                )
            ),
            HumanMessage(
                content=(
                    f"Goal: {state['goal']}\n"
                    f"Revision #{revision_count}\n"
                    f"Article count: {len(articles)}\n\n"
                    f"Draft metadata:\n"
                    f"- Title: {draft.get('title')}\n"
                    f"- Subject: {draft.get('subject')}\n"
                    f"- Preheader: {draft.get('preheader')}\n\n"
                    f"Markdown preview:\n{state.get('markdown_content', '')}"
                )
            ),
        ]
    )
    critique_dict = critique.model_dump()
    status_label = "passed" if critique_dict["passed"] else "needs_revision"
    return {
        "critique": critique_dict,
        "status": f"reviewed_{status_label}",
        "trace": _append_trace(
            state,
            "review",
            "done" if critique_dict["passed"] else "warn",
            f"Self-review score: {critique_dict['score']}/10 ({'Passed' if critique_dict['passed'] else 'Needs revision'})",
            critique_dict,
        ),
    }


def human_review_node(state: NewsletterState) -> dict[str, Any]:
    """Step 6 (HITL only): Records the human decision after LangGraph resumes from interrupt."""
    decision = state.get("human_decision") or "approve"
    feedback = (state.get("human_feedback") or "").strip()
    message = f"Human decision: {decision}"
    if feedback:
        message += f" — Feedback: {feedback}"
    return {
        "trace": _append_trace(state, "human_review", "done", message, {"decision": decision}),
    }


def send_node(state: NewsletterState) -> dict[str, Any]:
    """Step 7: Simulate sending the newsletter by persisting HTML, Markdown, and a delivery log."""
    draft = state.get("draft") or {}
    delivery = simulate_send_email.invoke(
        {
            "subject": draft.get("subject", "AI Agent Weekly"),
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


def _route_after_review(state: NewsletterState) -> Literal["write", "human_review", "send"]:
    critique = state.get("critique") or {}
    revision_count = int(state.get("revision_count") or 0)
    max_revisions = int(state.get("max_revisions") if state.get("max_revisions") is not None else config.MAX_REVISIONS)
    passed = bool(critique.get("passed", False))

    if not passed and revision_count < max_revisions:
        return "write"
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
    """Compile and return the Newsletter Agent LangGraph."""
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
    builder.add_edge("summarize", "write")
    builder.add_edge("write", "review")
    builder.add_conditional_edges(
        "review",
        _route_after_review,
        {"write": "write", "human_review": "human_review", "send": "send"},
    )
    builder.add_conditional_edges(
        "human_review",
        _route_after_human,
        {"write": "write", "send": "send", END: END},
    )
    builder.add_edge("send", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory, interrupt_before=["human_review"])
