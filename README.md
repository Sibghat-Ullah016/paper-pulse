# Paper Pulse

Automated daily AI research digest pipeline that fetches new papers from Hugging Face Daily Papers and arXiv, deduplicates and ranks them for AI Engineering relevance, summarizes the top 4 with Gemini, and delivers a mobile-friendly digest to Telegram.

Built as a lightweight, zero-bloat daily tool (~4 papers/day) to cut through arXiv and Hugging Face noise without maintaining heavy infrastructure.

## Architecture

```mermaid
flowchart LR
    HF["Hugging Face Daily Papers API"] --> Fetch["Fetchers (Retry + Backoff)"]
    AX["arXiv Atom API (cs.AI / cs.LG / cs.CL)"] --> Fetch
    Fetch --> Dedup["Canonical ID Dedup (arxiv:&lt;base_id&gt;)"]
    DB[("SQLite (data/pulse.db) / JSON state")] -. "seen_items" .-> Dedup
    Dedup --> Rank["Concept-Grouped Regex Ranker + 30d Recency"]
    Rank --> Sum["Gemini Summarizer (XML-Fenced + Fallback Model)"]
    Sum --> Notify["Telegram Notifier (HTTPS + Token Redaction)"]
    Notify -. "Optional" .-> Relay["Cloudflare Worker Relay (X-Relay-Secret)"]
    Relay -.-> TG["Telegram Bot API"]
    Notify --> TG
    Notify -- "On delivery success" --> DB
```

## Key Engineering Design Decisions

- **SQLite over Postgres/Docker**: At ~4 papers/day (~1,500 rows/year), an anchored stdlib SQLite database (`data/pulse.db`) gives atomic `INSERT OR IGNORE` idempotency with zero background services, zero hosting cost, and explicit connection closure on Windows (`contextlib.closing`).
- **Deliver-before-mark-seen**: `src/main.py` calls `mark_as_seen()` only after `send_telegram_message()` returns `True`, returning exit code `1` on failed delivery or total fetch failure so Windows Task Scheduler can detect failures instead of silently dropping a digest.
- **Canonical cross-source deduplication**: Both Hugging Face and arXiv papers with arXiv IDs normalize to `arxiv:<base_id>` (stripping `vN` version suffixes), while `get_seen_ids()` stays backward-compatible with legacy `hf:<arxiv_id>` rows.
- **Concept-grouped regex ranking**: Precompiled word-boundary regexes prevent substring false positives (e.g., `Bellman` matching `llm`, or `reagent`/`magenta` matching `agent`), prevent double-counting synonyms (`LLM` + `Large Language Model`), filter papers older than 30 days by default, and return new immutable scored copies without mutating inputs.
- **Indirect prompt-injection fencing**: Untrusted paper titles, abstracts, and URLs are enclosed in `<paper index="...">...</paper>` XML tags in `contents`, separated from formatting and security rules in `system_instruction`.
- **Secret-safe transport & logging**: `TELEGRAM_API_BASE` is strictly validated for `https://`, `X-Relay-Secret` is sent only to custom relay endpoints (never to `api.telegram.org`), and `TELEGRAM_BOT_TOKEN` is redacted from every error and retry log.
- **Optional Cloudflare Worker relay**: Allows local execution on networks where `api.telegram.org` is blocked without embedding relay logic into core delivery code. See [docs/cloudflare-relay.md](docs/cloudflare-relay.md).

## Prerequisites

- Python **3.10+**
- A Gemini API key (`GEMINI_API_KEY`)
- A Telegram bot token (`TELEGRAM_BOT_TOKEN`) and target chat ID (`TELEGRAM_CHAT_ID`)

## Setup

```powershell
git clone https://github.com/Sibghat-Ullah016/paper-pulse.git
cd paper-pulse
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Fill in `.env` with your credentials.

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes* | — | Gemini API key. If omitted, Paper Pulse sends a link-only fallback digest. |
| `GEMINI_MODEL` | No | `gemini-helium` | Primary Gemini model name. |
| `GEMINI_FALLBACK_MODEL` | No | *(empty)* | Optional secondary Gemini model tried if the primary model fails after retries. |
| `TELEGRAM_BOT_TOKEN` | Yes | — | Telegram bot token from `@BotFather`. |
| `TELEGRAM_CHAT_ID` | Yes | — | Destination Telegram chat or channel ID. |
| `TELEGRAM_API_BASE` | No | `https://api.telegram.org` | Optional `https://` Cloudflare Worker relay base URL. |
| `TELEGRAM_RELAY_SECRET` | No | *(empty)* | Shared secret sent in `X-Relay-Secret` when `TELEGRAM_API_BASE` is a custom relay. |
| `PAPER_PULSE_STATE_FILE` | No | *(empty)* | Optional JSON state file path fallback when `--state-file` is not passed on the CLI. |

## Running Locally

```powershell
python -m src.main
```

Logs rotate automatically to `logs/paper_pulse.log` (UTF-8) and mirror to stdout. Process exit codes:
- `0`: Delivered successfully, dry run completed, or no new qualifying papers today.
- `1`: Both paper sources failed to fetch, state file was corrupt, or Telegram delivery failed.

### CLI Options

Running `python -m src.main` with no flags preserves default local behavior (SQLite in `data/pulse.db`, topic `all`, top 4 papers, `min_score=2.0`, `max_age_days=30`):

| Flag | Default | Description |
|---|---|---|
| `--dry-run` | `false` | Fetch, rank, and summarize, print the digest to stdout, and skip Telegram delivery and state updates. |
| `--topic` | `all` | Preset controlling arXiv categories and ranking concepts: `all`, `agents`, `rag`, `inference`, `reasoning`, `multimodal`. |
| `--top-k` | `4` | Maximum number of papers in the digest (`>= 1`). |
| `--min-score` | `2.0` | Minimum relevance score required (`>= 0`). |
| `--max-age-days` | `30` | Maximum paper age in days (`>= 1`). |
| `--state-file` | *(SQLite)* | Path to a JSON state file (overrides SQLite; also reads `PAPER_PULSE_STATE_FILE`). |

Examples:

```powershell
# Preview today's digest locally without messaging Telegram or updating SQLite
python -m src.main --dry-run

# Focus on multimodal / VLM papers (includes arXiv cs.CV) with a 14-day window
python -m src.main --topic multimodal --top-k 3 --max-age-days 14 --dry-run

# Run with the lightweight JSON state store instead of SQLite
python -m src.main --state-file .state/seen_ids.json
```

## Cloud Scheduling (GitHub Actions)

`.github/workflows/daily-digest.yml` runs the pipeline daily at `04:17 UTC` (`09:17 PKT`) and supports manual runs via `workflow_dispatch`.

- **Repository Secrets**:
  - **Required**: `GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
  - **Optional**: `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`.
  - **Cloudflare Relay Secrets (`TELEGRAM_API_BASE`, `TELEGRAM_RELAY_SECRET`)**: Usually **omitted** on GitHub-hosted Ubuntu runners, which can call `https://api.telegram.org` directly without regional ISP blocks. Keep them only for restricted local networks.
- **State Persistence (`state` orphan branch)**: Instead of committing binary SQLite files to `main` or relying on evictable caches, the workflow checks out a dedicated orphan `state` branch into `.state/`, passes `--state-file .state/seen_ids.json`, and commits/pushes updated canonical IDs back to `state` only when delivery succeeds and the file changed. The first non-dry-run execution creates the `state` branch automatically.
- **Manual Testing**: Open **Actions → Daily Digest → Run workflow**, set `dry_run: true` and pick a `topic` (e.g., `all`) to verify fetch/ranking/summarization safely before enabling live pushes.
- **Operational Caveat**: GitHub Actions `schedule` triggers typically experience 5–45 minutes of start jitter and are automatically paused by GitHub after 60 days without repository activity.

## Running Tests

The test suite is 100% offline (all HTTP, Gemini, and Telegram calls are mocked; no API keys or real network access required):

```powershell
python -m pytest -v
```

## Sample Telegram Digest Output

```text
1. Adaptive KV-Cache Compression for Long-Context Agents (huggingface, 2026-12-20)
- Core Idea: Introduces a lightweight policy that evicts low-attention tokens during multi-turn tool calls while preserving task accuracy.
- Why It Matters: Cuts serving memory and latency for long-running agent loops without retraining the base model.
- Key Term: KV-Cache — Stored intermediate attention tensors from previous tokens so an LLM avoids recomputing the full prompt on every generated token.
- Link: https://huggingface.co/papers/2612.12345

2. Verifier-Guided Test-Time Scaling for Code Reasoning (arxiv, 2026-12-19)
- Core Idea: Pairs a small reasoning model with a step-level execution verifier to prune bad trajectories early during decoding.
- Why It Matters: Shows how AI engineers can trade modest inference compute for higher reliability on complex code-generation tasks.
- Key Term: Test-Time Compute — Spending extra computation during inference (such as sampling and verifying multiple candidate answers) instead of only scaling training size.
- Link: https://arxiv.org/abs/2612.23456v1
```

## License

MIT — see [LICENSE](LICENSE).
