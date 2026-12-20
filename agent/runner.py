"""Single-function autonomous entry point, streaming generator, and HITL resume helpers."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, Literal
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver

import config
from agent.graph import build_newsletter_graph


# Shared in-memory checkpointer keyed by thread_id so HITL runs can pause and resume cleanly.
_DEFAULT_CHECKPOINTER = MemorySaver()
_DEFAULT_GRAPH = build_newsletter_graph(checkpointer=_DEFAULT_CHECKPOINTER)


def _predict_next_node(
    node: str,
    full_state: dict[str, Any],
) -> tuple[str | None, bool]:
    """Return (next_node, is_loop_back) so streaming UIs can animate transitions immediately."""
    if node == "plan":
        return "research", False
    if node == "research":
        return "summarize", False
    if node == "summarize":
        return "write", False
    if node == "write":
        return "review", False
    if node == "review":
        critique = full_state.get("critique") or {}
        revision_count = int(full_state.get("revision_count") or 0)
        max_revisions = int(
            full_state.get("max_revisions")
            if full_state.get("max_revisions") is not None
            else config.MAX_REVISIONS
        )
        passed = bool(critique.get("passed", False))
        if not passed and revision_count < max_revisions:
            return "write", True
        if full_state.get("mode") == "hitl":
            return "human_review", False
        return "send", False
    if node == "human_review":
        decision = full_state.get("human_decision") or "approve"
        if decision == "revise":
            return "write", True
        if decision == "cancel":
            return None, False
        return "send", False
    return None, False


def _node_badge_text(node: str, full_state: dict[str, Any]) -> str:
    """Return a short human-friendly metric label for a completed pipeline node."""
    if node == "plan":
        queries = (full_state.get("plan") or {}).get("search_queries") or []
        return f"{len(queries)} queries"
    if node == "research":
        return f"{len(full_state.get('raw_articles') or [])} articles"
    if node == "summarize":
        return f"{len(full_state.get('summarized_articles') or [])} summaries"
    if node == "write":
        rev = int(full_state.get("revision_count") or 0)
        return f"Revision #{rev}" if rev > 0 else "Draft v1"
    if node == "review":
        critique = full_state.get("critique") or {}
        score = critique.get("score")
        if score is not None:
            return f"{score}/10 {'Pass' if critique.get('passed') else 'Revise'}"
        return "Reviewed"
    if node == "human_review":
        decision = (full_state.get("human_decision") or "approved").title()
        return decision
    if node == "send":
        count = (full_state.get("delivery") or {}).get("recipient_count")
        return f"{count:,} sent" if count else "Saved"
    return "Done"


def _stream_graph(
    input_payload: dict[str, Any] | None,
    graph_config: dict[str, Any],
    thread_id: str,
    mode: str,
    initial_next: str | None,
    decision: str | None = None,
) -> Generator[dict[str, Any], None, None]:
    yield {
        "event": "start",
        "data": {
            "thread_id": thread_id,
            "mode": mode,
            "next_node": initial_next,
        },
    }

    try:
        for chunk in _DEFAULT_GRAPH.stream(
            input_payload,
            config=graph_config,
            stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                if node_name.startswith("__"):
                    continue
                snapshot = _DEFAULT_GRAPH.get_state(graph_config)
                full_state = dict(snapshot.values or {})
                next_node, is_loop_back = _predict_next_node(node_name, full_state)
                latest_trace = (update.get("trace") or [])[-1:] if isinstance(update, dict) else []

                yield {
                    "event": "step",
                    "data": {
                        "thread_id": thread_id,
                        "node": node_name,
                        "next_node": next_node,
                        "loop_back": is_loop_back,
                        "badge": _node_badge_text(node_name, full_state),
                        "latest_trace": latest_trace[0] if latest_trace else None,
                        "state": full_state,
                    },
                }

        final_snapshot = _DEFAULT_GRAPH.get_state(graph_config)
        final_state = dict(final_snapshot.values or {})
        awaiting_approval = bool(
            final_snapshot.next and "human_review" in final_snapshot.next
        )
        if decision == "cancel":
            final_state = {**final_state, "status": "cancelled"}

        yield {
            "event": "complete",
            "data": {
                "thread_id": thread_id,
                "awaiting_approval": awaiting_approval,
                "state": final_state,
            },
        }
    except Exception as exc:
        yield {
            "event": "error",
            "data": {
                "thread_id": thread_id,
                "message": str(exc),
            },
        }


def run_newsletter_agent(
    goal: str,
    mode: Literal["autonomous", "hitl"] = "autonomous",
    max_revisions: int | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Run the autonomous Newsletter Agent end-to-end from a plain-English goal."""
    if not goal or not goal.strip():
        raise ValueError("Please provide a non-empty newsletter goal.")

    tid = thread_id or str(uuid4())
    graph_config = {"configurable": {"thread_id": tid}}
    initial_state = {
        "goal": goal.strip(),
        "mode": mode,
        "max_revisions": config.MAX_REVISIONS if max_revisions is None else max_revisions,
        "revision_count": 0,
        "human_feedback": "",
        "human_decision": "",
        "trace": [],
        "tool_calls": [],
    }

    result = _DEFAULT_GRAPH.invoke(initial_state, config=graph_config)
    snapshot = _DEFAULT_GRAPH.get_state(graph_config)
    awaiting_approval = bool(snapshot.next and "human_review" in snapshot.next)

    return {
        "thread_id": tid,
        "awaiting_approval": awaiting_approval,
        "state": result,
    }


def stream_newsletter_agent(
    goal: str,
    mode: Literal["autonomous", "hitl"] = "autonomous",
    max_revisions: int | None = None,
    thread_id: str | None = None,
) -> Generator[dict[str, Any], None, None]:
    """Yield live node-by-node pipeline events as the Newsletter Agent runs."""
    if not goal or not goal.strip():
        yield {"event": "error", "data": {"message": "Please provide a non-empty newsletter goal."}}
        return

    tid = thread_id or str(uuid4())
    graph_config = {"configurable": {"thread_id": tid}}
    initial_state = {
        "goal": goal.strip(),
        "mode": mode,
        "max_revisions": config.MAX_REVISIONS if max_revisions is None else max_revisions,
        "revision_count": 0,
        "human_feedback": "",
        "human_decision": "",
        "trace": [],
        "tool_calls": [],
    }
    yield from _stream_graph(
        input_payload=initial_state,
        graph_config=graph_config,
        thread_id=tid,
        mode=mode,
        initial_next="plan",
    )


def resume_newsletter_agent(
    thread_id: str,
    decision: Literal["approve", "revise", "cancel"],
    feedback: str = "",
) -> dict[str, Any]:
    """Resume a paused Human-in-the-Loop newsletter run."""
    graph_config = {"configurable": {"thread_id": thread_id}}
    _DEFAULT_GRAPH.update_state(
        graph_config,
        {"human_decision": decision, "human_feedback": feedback.strip()},
    )
    result = _DEFAULT_GRAPH.invoke(None, config=graph_config)
    snapshot = _DEFAULT_GRAPH.get_state(graph_config)
    awaiting_approval = bool(snapshot.next and "human_review" in snapshot.next)

    if decision == "cancel":
        result = {**result, "status": "cancelled"}

    return {
        "thread_id": thread_id,
        "awaiting_approval": awaiting_approval,
        "state": result,
    }


def stream_resume_newsletter_agent(
    thread_id: str,
    decision: Literal["approve", "revise", "cancel"],
    feedback: str = "",
) -> Generator[dict[str, Any], None, None]:
    """Yield live pipeline events while resuming a paused HITL run."""
    graph_config = {"configurable": {"thread_id": thread_id}}
    _DEFAULT_GRAPH.update_state(
        graph_config,
        {"human_decision": decision, "human_feedback": feedback.strip()},
    )
    snapshot = _DEFAULT_GRAPH.get_state(graph_config)
    mode = str((snapshot.values or {}).get("mode") or "hitl")
    initial_next = "write" if decision == "revise" else ("send" if decision == "approve" else None)

    yield from _stream_graph(
        input_payload=None,
        graph_config=graph_config,
        thread_id=thread_id,
        mode=mode,
        initial_next=initial_next,
        decision=decision,
    )
