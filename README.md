# The Pressroom — Autonomous Newsletter Agent

An autonomous AI newsletter agent built with **LangGraph**, **Groq API**, **FastAPI (SSE streaming)**, and **Angular** that plans editorial angles, researches live AI agent news, summarizes the top 5–7 stories, drafts and self-critiques an issue, supports an **Autonomous / Human review** toggle, and simulates dispatch by saving HTML, Markdown, and a JSON delivery receipt.

> **Note:** The assignment brief mentions "Grok" (xAI). Per preference, this project uses **Groq** (`langchain-groq`, fast inference via `api.groq.com`). The model is configurable via `GROQ_MODEL` in `.env` (default: `openai/gpt-oss-120b`).

## Workflow Architecture

```mermaid
flowchart LR
    A["Plan"] --> B["Research<br/>(HN, DDG, RSS)"]
    B --> C["Summarize<br/>(Top 5–7)"]
    C --> D["Write<br/>(HTML + MD)"]
    D --> E["Critique<br/>(Self-Reflection)"]
    E -->|"Needs revision"| D
    E -->|"Autonomous"| G["Dispatch<br/>(Save & Log)"]
    E -->|"Human review"| F["Editor Approval<br/>(HITL Gate)"]
    F -->|"Revise + notes"| D
    F -->|"Approve"| G
```

## Features

- **Editorial Angular UI (*The Pressroom*)**:
  - **Workspace**: Two-column newsroom layout with an **Editorial brief** composer (preset topic chips, **Autonomous / Human review** switch, **Self-critique passes** selector `0–3`), live-animated **Agent workflow** tracker, and **Preview / Markdown / Critique** panel with **Copy**, **Download**, and raw email HTML (`iframe`) inspection.
  - **Editions**: Archive view listing real saved issues from `output/` — click any edition to reopen it in the Workspace preview.
  - **Settings**: Read-only view of active Groq model, temperature, review threshold, simulated sender/subscribers, and configured RSS feeds.
- **Real-time animated pipeline (SSE)**: FastAPI streams LangGraph `stream_mode="updates"` events so every stage animates live with progress indicators, right-aligned metrics (e.g. `7 sources`, `8/10 · 2 passes`, `Saved locally`), elapsed timer, and an animated **Self-critique loopback** banner during revisions.
- **Single-function autonomous execution**: `run_newsletter_agent(goal)` executes the full pipeline end-to-end.
- **Explicit tool use** (`agent/tools.py`):
  - `search_ai_news` — Aggregates real articles from the Hacker News Algolia API, DuckDuckGo (`ddgs`), and curated AI RSS feeds (no paid search API key required).
  - `fetch_article_content` — Extracts body text when snippets are brief.
  - `summarize_article` — Generates grounded 2–3 sentence summaries and "Why it matters" takeaways via Groq.
  - `render_newsletter_html` / `render_newsletter_markdown` — Produces responsive inline-CSS email HTML (Jinja2) and Markdown.
  - `simulate_send_email` — Saves `newsletter_*.html`, `newsletter_*.md`, and `sent_log_*.json` to `output/`.
- **Self-reflection / critique loop**: Scores each draft (1–10) against an editorial rubric and automatically rewrites up to `MAX_REVISIONS` times.
- **Human-in-the-Loop (HITL)**: Powered by LangGraph's `MemorySaver` checkpointer and `interrupt_before=["human_review"]`, with inline **Approve & dispatch**, **Revise**, and **Cancel** controls.

## Setup

1. **Create a Python virtual environment and install backend dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Configure `.env`**
   Create `.env` in the project root with your Groq API key from https://console.groq.com/keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   GROQ_TEMPERATURE=0.3
   MAX_REVISIONS=2
   MIN_REVIEW_SCORE=7
   NEWSLETTER_MIN_ARTICLES=5
   NEWSLETTER_MAX_ARTICLES=7
   SIMULATED_SUBSCRIBER_COUNT=1250
   NEWSLETTER_SENDER=AI Agent Weekly <digest@example.com>
   ```
   > **Tip:** If your Groq account doesn't expose `openai/gpt-oss-120b`, other chat models available on Groq include `qwen/qwen3.8-27b` and `openai/gpt-oss-20b`.

3. **Install Angular frontend dependencies**
   ```powershell
   cd frontend
   npm install
   cd ..
   ```

## Usage

### 1. Start the FastAPI Backend
```powershell
.\.venv\Scripts\uvicorn.exe api:app --reload --port 8000
```

### 2. Start the Angular Frontend (second terminal)
```powershell
cd frontend
npm start
```
Open `http://localhost:4200` in your browser.

### Build the Angular Production Bundle
```powershell
cd frontend
npm run build
```

### CLI (Single-Function Autonomous Run)
```powershell
.\.venv\Scripts\python.exe main.py
```
Or pass a custom goal:
```powershell
.\.venv\Scripts\python.exe main.py "Create a weekly newsletter on MCP and coding agents for developers."
```

### Python API
```python
from agent import run_newsletter_agent

result = run_newsletter_agent(
    "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
)
print(result["state"]["delivery"])
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Groq status, active model, and read-only config for Settings |
| `GET` | `/api/editions` | Lists saved editions from `output/` (newest first) |
| `GET` | `/api/editions/{edition_id}` | Returns HTML, Markdown, and delivery log for a saved edition |
| `POST` | `/api/run` | Runs the agent synchronously |
| `POST` | `/api/run/stream` | Streams live node-by-node pipeline events via SSE |
| `POST` | `/api/resume` | Resumes a paused HITL run synchronously |
| `POST` | `/api/resume/stream` | Resumes a paused HITL run with live SSE events |

## Project Structure

```text
Newsletter_Agent/
├── agent/
│   ├── __init__.py                    # Exports run, resume, and stream helpers
│   ├── state.py                       # TypedDict state & Pydantic schemas
│   ├── tools.py                       # Search, fetch, summarize, render, simulated send
│   ├── graph.py                       # LangGraph StateGraph (critique loop + HITL)
│   └── runner.py                      # Single-function API, SSE generators & resume
├── templates/
│   └── newsletter.html                # Responsive inline-CSS email template (Jinja2)
├── frontend/
│   ├── public/
│   │   └── pressroom-hero.svg         # Editorial hero banner illustration
│   ├── src/
│   │   ├── app/
│   │   │   ├── app.ts                 # Workspace, Editions, Settings & live pipeline state
│   │   │   ├── app.html               # UI template (brief, animated workflow, preview)
│   │   │   ├── app.css                # Editorial newsroom theme & animations
│   │   │   ├── models.ts              # Shared TypeScript interfaces
│   │   │   └── newsletter-agent.service.ts  # REST + SSE fetch streaming client
│   │   ├── index.html                 # Google Fonts (Playfair Display, Inter, JetBrains Mono)
│   │   └── styles.css                 # Global CSS tokens & archival paper canvas
│   └── angular.json
├── output/                            # Generated newsletter_*.html, .md & sent_log_*.json
├── api.py                             # FastAPI REST + SSE backend (port 8000)
├── main.py                            # CLI entry point
├── config.py                          # Environment variables & RSS feed defaults
├── requirements.txt
└── .env
```
