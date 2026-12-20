"""FastAPI backend wrapping the autonomous Newsletter Agent with SSE pipeline streaming."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config
from agent import (
    resume_newsletter_agent,
    run_newsletter_agent,
    stream_newsletter_agent,
    stream_resume_newsletter_agent,
)


app = FastAPI(
    title="The Pressroom — Newsletter Agent API",
    version="1.2.0",
    description="REST + SSE streaming API for the LangGraph + Groq autonomous Newsletter Agent.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    goal: str = Field(..., min_length=1, description="Plain-English newsletter goal.")
    mode: Literal["autonomous", "hitl"] = Field(default="autonomous")
    max_revisions: int = Field(default=config.MAX_REVISIONS, ge=0, le=3)


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    decision: Literal["approve", "revise", "cancel"]
    feedback: str = Field(default="")


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _sse_generator(events: Generator[dict[str, Any], None, None]) -> Generator[str, None, None]:
    for item in events:
        yield _format_sse(item["event"], item["data"])


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return Groq configuration status and default settings for the UI."""
    return {
        "status": "ok",
        "groq_configured": config.is_groq_configured(),
        "model": config.GROQ_MODEL,
        "temperature": config.GROQ_TEMPERATURE,
        "sender": config.NEWSLETTER_SENDER,
        "subscriber_count": config.SIMULATED_SUBSCRIBER_COUNT,
        "min_review_score": config.MIN_REVIEW_SCORE,
        "min_articles": config.MIN_ARTICLES,
        "max_articles": config.MAX_ARTICLES,
        "rss_feed_count": len(config.SOURCE_PROVIDERS),
        "rss_feeds": config.SOURCE_PROVIDERS,
        "max_research_attempts": config.MAX_RESEARCH_ATTEMPTS,
        "default_goal": config.DEFAULT_GOAL,
        "default_max_revisions": config.MAX_REVISIONS,
    }


@app.get("/api/editions")
def list_editions() -> list[dict[str, Any]]:
    """List saved newsletter editions from output/ newest first."""
    out_dir = config.OUTPUT_DIR
    if not out_dir.exists():
        return []
    logs = sorted(out_dir.glob("sent_log_*.json"), reverse=True)
    editions: list[dict[str, Any]] = []
    for idx, log_path in enumerate(logs):
        try:
            data = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        edition_id = log_path.stem.replace("sent_log_", "")
        editions.append(
            {
                "id": edition_id,
                "issue_number": len(logs) - idx,
                "subject": data.get("subject", "Untitled Edition"),
                "preheader": data.get("preheader", ""),
                "sent_at": data.get("sent_at", ""),
                "sender": data.get("sender", config.NEWSLETTER_SENDER),
                "recipient_count": data.get("recipient_count", 0),
                "html_file": data.get("html_file", ""),
                "markdown_file": data.get("markdown_file", ""),
                "log_file": str(log_path),
            }
        )
    return editions


@app.get("/api/editions/{edition_id}")
def get_edition(edition_id: str) -> dict[str, Any]:
    """Return full HTML, Markdown, and delivery metadata for a saved edition."""
    # Guard against path traversal
    safe_id = Path(edition_id).name
    if safe_id != edition_id or "/" in edition_id or "\\" in edition_id:
        raise HTTPException(status_code=400, detail="Invalid edition ID.")

    out_dir = config.OUTPUT_DIR
    log_path = out_dir / f"sent_log_{safe_id}.json"
    html_path = out_dir / f"newsletter_{safe_id}.html"
    md_path = out_dir / f"newsletter_{safe_id}.md"

    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Edition not found.")

    delivery = json.loads(log_path.read_text(encoding="utf-8"))
    html_content = html_path.read_text(encoding="utf-8") if html_path.exists() else ""
    markdown_content = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    return {
        "id": safe_id,
        "delivery": delivery,
        "html_content": html_content,
        "markdown_content": markdown_content,
    }


@app.post("/api/run")
def run_agent(payload: RunRequest) -> dict[str, Any]:
    """Execute the Newsletter Agent pipeline synchronously."""
    if not config.is_groq_configured():
        raise HTTPException(
            status_code=400,
            detail="GROQ_API_KEY is missing. Add it to your .env file and restart the API server.",
        )
    try:
        return run_newsletter_agent(
            goal=payload.goal,
            mode=payload.mode,
            max_revisions=payload.max_revisions,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/run/stream")
def run_agent_stream(payload: RunRequest) -> StreamingResponse:
    """Stream real-time LangGraph node execution events as Server-Sent Events (SSE)."""
    if not config.is_groq_configured():
        raise HTTPException(
            status_code=400,
            detail="GROQ_API_KEY is missing. Add it to your .env file and restart the API server.",
        )
    return StreamingResponse(
        _sse_generator(
            stream_newsletter_agent(
                goal=payload.goal,
                mode=payload.mode,
                max_revisions=payload.max_revisions,
            )
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/resume")
def resume_agent(payload: ResumeRequest) -> dict[str, Any]:
    """Resume a paused Human-in-the-Loop run synchronously."""
    if payload.decision == "revise" and not payload.feedback.strip():
        raise HTTPException(
            status_code=400,
            detail="Please provide revision feedback before requesting revisions.",
        )
    try:
        return resume_newsletter_agent(
            thread_id=payload.thread_id,
            decision=payload.decision,
            feedback=payload.feedback,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/resume/stream")
def resume_agent_stream(payload: ResumeRequest) -> StreamingResponse:
    """Stream real-time events while resuming a paused Human-in-the-Loop run."""
    if payload.decision == "revise" and not payload.feedback.strip():
        raise HTTPException(
            status_code=400,
            detail="Please provide revision feedback before requesting revisions.",
        )
    return StreamingResponse(
        _sse_generator(
            stream_resume_newsletter_agent(
                thread_id=payload.thread_id,
                decision=payload.decision,
                feedback=payload.feedback,
            )
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
