"""CLI entry point demonstrating single-function autonomous execution."""

from __future__ import annotations

import argparse

import config
from agent import run_newsletter_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the autonomous Newsletter Agent.")
    parser.add_argument(
        "goal",
        nargs="?",
        default=config.DEFAULT_GOAL,
        help="Plain-English newsletter goal.",
    )
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=config.MAX_REVISIONS,
        help="Max automatic self-reflection revision loops.",
    )
    args = parser.parse_args()

    print(f"Goal: {args.goal}")
    print(f"Model: {config.GROQ_MODEL} (Groq API)")
    print("Running autonomous pipeline (plan -> research -> summarize -> write -> review -> send)...\n")

    output = run_newsletter_agent(
        args.goal,
        mode="autonomous",
        max_revisions=args.max_revisions,
    )
    state = output["state"]

    print("=== Execution Trace ===")
    for event in state.get("trace", []):
        print(f"[{event['timestamp']}] {event['step'].upper():<10} | {event['message']}")

    print("\n=== Tool Calls ===")
    for call in state.get("tool_calls", []):
        print(f"- {call['tool']}: {call['summary']}")

    critique = state.get("critique") or {}
    draft = state.get("draft") or {}
    delivery = state.get("delivery") or {}

    print("\n=== Result Summary ===")
    print(f"Subject:   {draft.get('subject', '')}")
    print(f"Articles:  {len(state.get('summarized_articles', []))}")
    print(f"Review:    {critique.get('score', '?')}/10 (passed={critique.get('passed')})")
    print(f"Revisions: {state.get('revision_count', 0)}")
    print(f"HTML file: {delivery.get('html_file', '')}")
    print(f"MD file:   {delivery.get('markdown_file', '')}")
    print(f"Send log:  {delivery.get('log_file', '')}")


if __name__ == "__main__":
    main()
