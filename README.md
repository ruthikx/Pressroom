# The Pressroom — Autonomous Newsletter Agent

A **topic-agnostic** autonomous AI newsletter agent built with **LangGraph**, **Groq API**, **FastAPI (SSE streaming)**, and **Angular**. Given any plain-English goal—agriculture, sports, cybersecurity, finance, technology, AI, or anything else—it dynamically extracts the topic, audience, timeframe, and search queries, researches 5–7 relevant recent articles, summarizes and drafts an issue, validates quality via self-critique (triggering **re-research** when sources are off-topic, stale, or insufficient), supports **Autonomous / Human review** modes, and simulates dispatch by saving HTML, Markdown, and a JSON receipt.

> **Note:** The assignment brief mentions "Grok" (xAI). Per preference, this project uses **Groq** (`langchain-groq`, fast inference via `api.groq.com`). The model is configurable via `GROQ_MODEL` in `.env` (default: `openai/gpt-oss-120b`). AI agent news is kept strictly as the **default example**, not a restriction.

## Workflow Architecture

```mermaid
flowchart LR
    A["Plan<br/>(topic, audience,<br/>timeframe, queries)"] --> B["Research<br/>(Google News RSS,<br/>DDG, HN* )"]
    B --> C["Summarize<br/>(& verify relevance)"]
    C -->|"< 5 relevant stories"| B
    C -->|"5–7 verified"| D["Write<br/>(HTML + MD)"]
    D --> E["Critique<br/>(relevance, freshness,<br/>grounding, audience)"]
    E -->|"Off-topic / stale /<br/>insufficient"| B
    E -->|"Copy / tone edits"| D
    E -->|"Passed (Autonomous)"| G["Dispatch<br/>(Save & Log)"]
    E -->|"Passed (Human review)"| F["Editor Approval<br/>(HITL Gate)"]
    F -->|"Revise + notes"| D
    F -->|"Approve"| G
```

*\*Hacker News Algolia API is queried only for tech-adjacent domains (AI, software, cybersecurity, science, etc.).*

## Features

- **Fully topic-agnostic planning & writing**: `plan_node` dynamically extracts `topic`, `domain`, `target_audience`, `tone`, `timeframe`, `days_window`, `topic_keywords`, `exclude_keywords`, and `search_queries` from the user's goal. No hardcoded AI-specific prompts, keywords, or RSS feeds are injected into non-AI topics.
- **No silent fallback to AI news**: If research finds fewer than 5 relevant articles, the agent triggers **re-research** with refined topic-specific queries (bounded by `MAX_RESEARCH_ATTEMPTS`). If exhausted with zero relevant articles, the run stops cleanly with `insufficient_articles` instead of substituting unrelated stories.
- **Dynamic research & relevance filtering (`agent/tools.py`)**:
  - `search_news` — Combines **Google News RSS** (dynamic per-query with `when:<days>d` freshness filter), **DuckDuckGo News** (dynamic `timelimit`), and **Hacker News Algolia API** (tech/AI/security domains only). Scores articles using word-boundary matching against `topic_keywords`, query terms, `exclude_keywords`, and recency; drops zero-relevance candidates.
  - `fetch_article_content` — Extracts body text when snippets are brief.
  - `summarize_article` — Produces grounded 2–3 sentence summaries, audience-specific "Why it matters" takeaways, and an `is_relevant` check via Groq.
  - `render_newsletter_html` / `render_newsletter_markdown` — Generates topic-agnostic responsive inline-CSS email HTML (Jinja2) and Markdown.
  - `simulate_send_email` — Saves `newsletter_*.html`, `newsletter_*.md`, and `sent_log_*.json` to `output/`.
- **Resilient structured outputs**: `invoke_structured(...)` uses JSON mode with explicit schema instructions and Pydantic validation fallback to avoid intermittent tool-call name typos on Groq's `gpt-oss` models.
- **Upgraded self-critique & re-research loop**:
  - Scores **`topic_relevance_score`**, **`freshness_score`**, **`factual_grounding_score`**, **`audience_fit_score`**, and overall **`score` (1–10)**.
  - Deterministic guardrails force `needs_reresearch=True` if fewer than 5 relevant articles exist or `topic_relevance_score < 6`.
  - Routes `review → research` for source problems (excluding flagged off-topic URLs and preserving valid stories) and `review → write` for copy/tone/structure improvements.
- **Editorial Angular UI (*The Pressroom*)**:
  - **Workspace**: Two-column newsroom layout with **Editorial brief** composer (preset topic chips, **Autonomous / Human review** switch, **Self-critique passes** `0–3`), live-animated **Agent workflow** tracker (showing accurate `queries`, `sources`, `stories`, `critique`, and `Re-researching…` / `Revising…` states), and **Preview / Markdown / Critique** tabs (with 4-metric critique breakdown, **Copy**, **Download**, and raw email HTML `iframe` toggle).
  - **Editions**: Archive listing real saved issues from `output/` — click any edition to reopen it in the Workspace preview.
  - **Settings**: Read-only view of the active Groq model, temperature, review threshold, simulated sender/subscribers, and dynamic search providers.
- **Accurate real-time SSE streaming**: FastAPI streams LangGraph `stream_mode="updates"` events using an accumulated in-memory state dict (avoiding stale pre-commit `get_state()` snapshots during streaming so badges never falsely show `0 queries` or `0 sources`).
- **Single-function autonomous API & HITL**: `run_newsletter_agent(goal)` runs end-to-end; `Human review` pauses via `MemorySaver` + `interrupt_before=["human_review"]` with inline **Approve & dispatch**, **Revise**, and **Cancel** controls.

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
   MAX_RESEARCH_ATTEMPTS=2
   MIN_REVIEW_SCORE=7
   NEWSLETTER_MIN_ARTICLES=5
   NEWSLETTER_MAX_ARTICLES=7
   SIMULATED_SUBSCRIBER_COUNT=1250
   NEWSLETTER_SENDER=The Pressroom <digest@example.com>
   ```
   > **Tip:** On Groq's free tier, `openai/gpt-oss-120b` has a 100 requests/day limit. You can also switch `GROQ_MODEL` to `qwen/qwen3.8-27b` or `openai/gpt-oss-20b`.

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
# Default example (AI agent news)
.\.venv\Scripts\python.exe main.py

# Any custom topic
.\.venv\Scripts\python.exe main.py "Create a weekly newsletter on latest agriculture and farming news for growers."
.\.venv\Scripts\python.exe main.py "Create a weekly newsletter covering the latest international sports news for fans."
.\.venv\Scripts\python.exe main.py "Create a weekly newsletter on cybersecurity breaches and defense news for CISOs."
```

### Python API
```python
from agent import run_newsletter_agent

result = run_newsletter_agent(
    "Create a weekly newsletter on latest cybersecurity breaches and defense news for CISOs."
)
print(result["state"]["delivery"])
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Groq status, active model, search providers, and read-only Settings config |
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
│   ├── state.py                       # TypedDict state & Pydantic schemas (plan, critique, etc.)
│   ├── tools.py                       # search_news, fetch, summarize, invoke_structured, render, send
│   ├── graph.py                       # LangGraph StateGraph (re-research + rewrite + HITL)
│   └── runner.py                      # Single-function API, SSE streaming & resume helpers
├── templates/
│   └── newsletter.html                # Topic-agnostic inline-CSS email template (Jinja2)
├── frontend/
│   ├── public/
│   │   └── pressroom-hero.svg         # Editorial hero banner illustration
│   ├── src/
│   │   ├── app/
│   │   │   ├── app.ts                 # Workspace, Editions, Settings & live pipeline state
│   │   │   ├── app.html               # UI template (brief, animated workflow, preview, critique)
│   │   │   ├── app.css                # Editorial newsroom theme & animations
│   │   │   ├── models.ts              # Shared TypeScript interfaces
│   │   │   └── newsletter-agent.service.ts  # REST + SSE fetch streaming client
│   │   ├── index.html                 # Google Fonts (Playfair Display, Inter, JetBrains Mono)
│   │   └── styles.css                 # Global CSS tokens & archival paper canvas
│   └── angular.json
├── output/                            # Generated newsletter_*.html, .md & sent_log_*.json
├── api.py                             # FastAPI REST + SSE backend (port 8000)
├── main.py                            # CLI entry point
├── config.py                          # Environment config, domains & dynamic search providers
├── requirements.txt
└── .env
```
