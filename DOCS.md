# Chronicle Memory System — Full Documentation

Complete technical & user guide for **Chronicle**, covering local PC installation, optional VPS deployment, the SillyTavern/TauriTavern extension, Chronicle Studio (`/ui/`), Archivist Agent, REST API, and troubleshooting.

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Local PC Quickstart (Default)](#2-local-pc-quickstart-default)
3. [Optional Remote / VPS Deployment](#3-optional-remote--vps-deployment)
4. [Extension Settings Reference](#4-extension-settings-reference)
5. [Per-Chat Opt-In & Card / Lorebook Seeding](#5-per-chat-opt-in--card--lorebook-seeding)
6. [Chronicle Studio Guide](#6-chronicle-studio-guide)
7. [Slash Commands & OOC Directives](#7-slash-commands--ooc-directives)
8. [Environment Variables (`.env`)](#8-environment-variables-env)
9. [REST API Summary](#9-rest-api-summary)
10. [Development & Testing](#10-development--testing)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Overview & Architecture

Chronicle uses an **event-sourced operation log (`ops`)** instead of overwriting unstructured summaries in place:

1. **Manifest Sync (`/v1/sync`):** The extension computes deterministic hashes of chat messages, detects swipes/edits/tail deletes (rolling back invalidated ops cleanly), harvests in-chat `[clock / location / weather]` headers and fenced image prompts, and queues settled message chunks.
2. **Structured Extraction:** Either the browser **Extractor Relay** (recommended for local GPUs) or the optional server worker sends each settled chunk + compact Cheat Sheet to your chosen OpenAI-compatible Extractor LLM and submits structured JSON ops (`/v1/jobs/{job_id}/result`).
3. **Validation & Deterministic Projection:** Ops are verified against verbatim message quotes to curb hallucination, hard-locked or contradictory changes are routed to the **Review Queue**, and valid ops are deterministically projected into:
   - `entities` & `entity_aliases` (`names_fts`)
   - `entity_state` (`visual.*`, `attire.*`, `persona.*`, `status.*` with `none` / `soft` / `hard` lock levels)
   - `episodes` (`episodes_fts` + optional vector embeddings)
   - `facts` & `knowledge` (`knows` / `suspects` / `believes_false` / `unaware`)
   - `relations` (directional metrics such as `trust`, `affection`, `respect`)
   - `threads` (dated/open/resolved story hooks)
   - `consolidations` (non-destructive Arc & Saga summaries)
   - `token_usage` (measured & estimated token accounting for Chronicle calls only)
4. **Epistemic Retrieval (`/v1/retrieve`):** Before roleplay generation, Chronicle fuses FTS5 lexical search, optional semantic cosine similarity, alias/cast resolution, relation edges, open threads, and `UNAWARE` secrecy guardrails into a token-budgeted `[CHRONICLE MEMORY]` block injected at `IN_CHAT` depth, alongside a `trim_before_ord` watermark for Gapless Trim.

---

## 2. Local PC Quickstart (Default)

Chronicle runs completely locally with zero cloud requirements.

### Prerequisites

- **Python 3.12+** (and optionally [`uv`](https://docs.astral.sh/uv/))
- **SillyTavern** or **TauriTavern**
- An **OpenAI-compatible Extractor LLM** (LM Studio, Ollama, llama.cpp, or a cloud endpoint)
- *(Optional)* A local embeddings endpoint (for example `llama-server --embedding` or Ollama) for vector recall; FTS5 + graph retrieval still works out of the box if no embedding server is running.

### Backend Startup

```bash
git clone https://github.com/nameisalice/Chronicle.git
cd Chronicle
cp .env.example .env

# Option A: uv
uv sync
uv run uvicorn chronicle.api.main:app --host 127.0.0.1 --port 8787

# Option B: standard Python venv
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux / macOS
pip install -e .
uvicorn chronicle.api.main:app --host 127.0.0.1 --port 8787
```

Verify the server:

- Health endpoint: `http://127.0.0.1:8787/health` → `{"status":"ok"}`
- Chronicle Studio: `http://127.0.0.1:8787/ui/`
- Built-in Web Documentation: `http://127.0.0.1:8787/ui/docs.html`

### Extension Installation

1. Copy the `extension/` directory into your SillyTavern user extensions folder as `chronicle-memory`:
   - SillyTavern: `data/default-user/extensions/chronicle-memory/` (or `public/scripts/extensions/third-party/chronicle-memory/`)
   - TauriTavern: `<tauri-data>/default-user/extensions/chronicle-memory/`
2. Reload SillyTavern and open **Extensions → Chronicle Memory**.
3. Confirm **Chronicle Server URL** is `http://127.0.0.1:8787` (the default).
4. Set **Extractor URL** (for example `http://127.0.0.1:1234` for LM Studio) and **Extractor Model**, and leave **Bearer Token** blank unless `CHRONICLE_API_TOKEN` is set in `.env`.
5. Make sure CORS is enabled on LM Studio / local inference servers if calling from a browser/WebView.

> **Compatibility Tip:** Disable other automatic memory/lore extensions (`SillyTavern-MemoryBooks`, `sillytavern-character-memory`, `ST-NPC-Book`, etc.) to prevent duplicate prompt injection.

---

## 3. Optional Remote / VPS Deployment

If you want your memory database hosted on an always-on Linux VPS while keeping your roleplay client on desktop/mobile:

1. See [`deploy/DEPLOY.md`](deploy/DEPLOY.md) for the `systemd` unit (`deploy/chronicle.service`), `.env` template (`deploy/.env.example`), and reverse proxy / Cloudflare Tunnel snippet (`deploy/cloudflared-ingress.yml`).
2. Always set a strong random `CHRONICLE_API_TOKEN` when exposing Chronicle beyond `127.0.0.1`, and run `--workers 1` for SQLite WAL single-writer safety.
3. In the extension drawer, set **Chronicle Server URL** to `https://your-chronicle.example.com` and paste the matching **Bearer Token**.
4. You can still keep **Extractor Relay** enabled to run extraction on your local PC GPU while persisting results to your remote VPS, or enable `CHRONICLE_VPS_EXTRACTOR_ENABLED=true` on the VPS for autonomous stale-job fallback.

---

## 4. Extension Settings Reference

Every toggle and input field inside **Extensions → Chronicle Memory** has a `?` tooltip icon matching the reference below:

| Setting | Default | Description |
|---|---|---|
| **Enable** | `true` | Master extension switch. Individual chats still stay inactive until enrolled via **+ Enable for This Chat**. |
| **Gapless Trim** | `true` | Marks messages older than `trim_before_ord` as ignored during prompt assembly so extracted history saves context while unextracted messages stay live. |
| **Extractor Relay** | `true` | Browser session claims pending extraction jobs and calls **Extractor URL** directly (preempting when local ComfyUI queue is busy). |
| **Linter** | `true` | Audits recent AI replies (`/v1/lint`) for calendar weekday drift, visual lock mismatches, and unaware-NPC secret leaks. |
| **Slim Output** | `false` | Adds a brief prompt note asking the roleplay model not to echo Chronicle's memory block back into prose. |
| **Rewrite Image Tags** | `false` | Rewrites `<pic prompt="...">` / `<image>` tags using Chronicle's locked visual descriptions before image generation. |
| **Chronicle Server URL** | `http://127.0.0.1:8787` | Base URL of your Chronicle backend (local machine or HTTPS VPS). |
| **Bearer Token** | *(empty)* | Matches `CHRONICLE_API_TOKEN` on the backend. Leave empty for unsecured localhost runs. |
| **Extractor URL** | `http://127.0.0.1:1234` | OpenAI-compatible base URL (`/v1` appended automatically) for extraction (LM Studio, Ollama, OpenRouter, etc.). |
| **Extractor Model** | `google/gemma-3n-e4b` | Model identifier sent to **Extractor URL**. |
| **Extractor API Key** | *(empty)* | Optional bearer key for remote extractors; leave blank for local LM Studio / Ollama. |
| **ComfyUI URL** | `http://127.0.0.1:8188` | Visible when **Extractor URL** is local; lets Extractor Relay pause while ComfyUI renders images. |
| **Token Budget** | `1000` | Maximum tokens allocated to the injected `[CHRONICLE MEMORY]` block per turn (`400`–`1800`). |
| **Min Live Msgs** | `16` | Minimum recent messages always preserved verbatim regardless of trimming (`4`–`80`). |
| **Trim Stride** | `10` | Step batch size (in messages) for advancing trim watermarks to preserve upstream KV prompt caching. |
| **Settled Lag (turns)** | `1` | Holds back the latest N messages before queueing extraction so you can edit or swipe replies first. |
| **Chunk Size (msgs)** | `8` | Number of settled messages grouped per extraction job (`2`–`24`). |
| **Retrieve Timeout (ms)** | `5000` | Max wait for `/v1/retrieve` before falling back to the cached memory block (`1000`–`30000`). |
| **Extractor Prompt Preset** | Built-in Default | Override the server's extraction system prompt, or click **Load Default** / **Restore Default**. |

---

## 5. Per-Chat Opt-In & Card / Lorebook Seeding

### Per-Chat Activation Workflow

Chronicle intentionally avoids auto-enrolling chats so utility cards (Character Card Builders, system prompt testers, temporary sandboxes) never pollute your database:

1. Import or open your character card in SillyTavern / TauriTavern.
2. Send at least **1 real message** (greeting alone does not establish a persistent chat file).
3. Click **+ Enable for This Chat** inside the Chronicle popup (accessible from the built-in wand menu `#extensionsMenu`, the optional Chat Top Bar brain icon if installed, or the **Extensions → Chronicle Memory** drawer) — or run `/mem enable`.

### Instant Card & Lorebook Seeding (`Scan Card`)

Instead of chatting for many turns to populate initial NPCs, starting locations, relationships, and character appearances:

- Click **Scan Card** in the extension drawer (or use the Card Seed tool inside Chronicle Studio's Archivist Agent modal to upload a character card JSON or PNG).
- Chronicle invokes `/v1/chats/{chat_id}/seed/card/prepare` to parse character definitions, scenario text, greeting context, and linked World Info / Lorebook entries into a structured proposal preview.
- Review or toggle items, then commit (`/v1/chats/{chat_id}/seed/card/commit`) to populate the graph immediately.

---

## 6. Chronicle Studio Guide

Open Chronicle Studio at `http://127.0.0.1:8787/ui/` (or click **Graph Studio ↗** in the extension). Click the **`?`** button in the top-left corner of the graph canvas at any time to open `/ui/docs.html`.

- **Graph:** Interactive force-directed network of `NPC`, `User`, `Location`, `Faction`, `Item`, `Episode`, `Fact`, and `Thread` nodes. Filter by presets (`Social`, `World`, `Secrets`, `All`), edge layers, or search text; inspect/edit node aliases, field locks (`none` / `soft` / `hard`), or merge duplicate entities.
- **Timeline:** Chronological episode stream plus hierarchical **Arc** and **Saga** consolidations (`/consolidations/run`) that compress long campaigns non-destructively while leaving raw episodes intact.
- **Knowledge Matrix:** Grid view of secret/restricted facts showing which NPCs `know`, `suspect`, `believe_false`, or are `unaware` of each fact.
- **Review & Trackers:** Approve or reject pending ops flagged by hard locks or contradiction guards, adjust the World Clock or `loc.<entity>` trackers manually, and retry or skip failed/dead-letter extraction jobs.
- **Time Travel:** Scrub to any message ordinal (`ord`) for a read-only historical graph snapshot and diff summary (`entities_added`, `relations_changed`, etc.).
- **World Simulation:** Define autonomous off-scene NPC agendas with cadence & daily tick limits; apply or dismiss generated off-scene episodes.
- **Shared Worlds:** Promote reusable NPCs/locations into a shared world template and attach it across chats with per-chat overlays.
- **Archivist Agent:** Conversational audit assistant that uses read-only graph/raw-message tools and emits reviewable **Action Plans** (merge duplicates, fix spellings, set calendar/clock from RP headers, edit fields) without mutating your DB until you click **Apply Selected**. Supports client-direct or server-routed LLM calls.
- **Token Usage Pill:** Displays Chronicle-only token consumption (`measured` vs `estimated` fallback, per-source & per-model breakdown, and one-click historical backfill). Roleplay chat tokens are intentionally excluded.

---

## 7. Slash Commands & OOC Directives

### `/mem` Slash Commands

```text
/mem enable                  Enroll active chat into Chronicle
/mem disable                 Disable Chronicle for active chat (keeps server data)
/mem status                  Inspect sync, jobs, entities, and token usage
/mem inspect                 Display last retrieved [CHRONICLE MEMORY] block
/mem sync                    Run full manifest sync and harvesters
/mem extract                 Run extraction relay cycle immediately
/mem visual <name>           Compile locked positive/negative visual prompt for entity
/mem time YYYY-MM-DD HH:MM   Set manual in-game World Clock
```

### In-Chat OOC Directives

- `[OOC: GENERATE IMAGE <Name>]` — Retrieval enters `visual` mode (returns locked appearance tags without story noise); image-generation prompts and pure-image replies are auto-skipped from narrative extraction.
- `[OOC: RECAP ...]` — Biases retrieval toward episodic recaps and consolidated Arc/Saga nodes.
- `[OOC: <character trait or visual rule>]` — User OOC trait adjustments are automatically extracted with a `soft` lock so casual narrative turns cannot accidentally override author intent.

---

## 8. Environment Variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `CHRONICLE_DB_PATH` | `data/chronicle.db` | SQLite database path (WAL + FTS5). |
| `CHRONICLE_API_TOKEN` | *(empty)* | Optional Bearer secret required on `/v1/*` routes when set. |
| `CHRONICLE_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` only if needed behind firewall/proxy). |
| `CHRONICLE_PORT` | `8787` | Listening port. |
| `CHRONICLE_EMBED_URL` | `http://127.0.0.1:8118/v1/embeddings` | OpenAI-compatible embeddings endpoint. |
| `CHRONICLE_EMBED_API_KEY` | *(empty)* | Optional API key for embeddings endpoint. |
| `CHRONICLE_EMBED_MODEL` | `embeddinggemma-2` | Embeddings model ID. |
| `CHRONICLE_EMBED_DIM` | `768` | Embedding vector dimension. |
| `CHRONICLE_EMBED_TIMEOUT_SEC` | `5.0` | Timeout in seconds for embedding calls. |
| `CHRONICLE_CORS_ORIGINS` | Tauri & localhost origins | Comma-separated allowed CORS origins. |
| `CHRONICLE_SETTLED_LAG` | `1` | Default settled lag turns. |
| `CHRONICLE_CHUNK_SIZE` | `8` | Default chunk size per extraction job. |
| `CHRONICLE_DEFAULT_BUDGET` | `1000` | Default retrieval token budget (`400`–`2000`). |
| `CHRONICLE_MIN_LIVE_WINDOW` | `16` | Default minimum live message window. |
| `CHRONICLE_EXTRACTOR_DEFAULT_MODEL` | `google/gemma-3n-e4b` | Default model hint shown to clients. |
| `CHRONICLE_RERANKER_MODE` | `off` | Candidate reranker: `off`, `hybrid_lexical`, or `remote_http`. |
| `CHRONICLE_RERANKER_URL` | *(empty)* | Remote HTTP reranker URL when `remote_http` is selected. |
| `CHRONICLE_RERANKER_API_KEY` | *(empty)* | Optional key for remote reranker. |
| `CHRONICLE_RERANKER_MODEL` | *(empty)* | Optional model name for remote reranker. |
| `CHRONICLE_RERANKER_TIMEOUT_SEC` | `1.5` | Timeout for remote reranker calls. |
| `CHRONICLE_VPS_EXTRACTOR_ENABLED` | `false` | Enables background stale-job fallback worker inside backend. |
| `CHRONICLE_EXTRACTOR_URL` | *(empty)* | Extractor endpoint for CLI / VPS fallback worker. |
| `CHRONICLE_EXTRACTOR_MODEL` | *(empty)* | Extractor model for CLI / VPS fallback worker. |
| `CHRONICLE_EXTRACTOR_API_KEY` | *(empty)* | API key for CLI / VPS fallback worker. |
| `CHRONICLE_VPS_EXTRACTOR_POLL_SEC` | `30.0` | Poll interval for background worker. |
| `CHRONICLE_VPS_EXTRACTOR_STALE_AGE_SEC` | `120` | Minimum job age before VPS worker claims an uncollected job. |
| `CHRONICLE_AGENT_ALLOW_PRIVATE_URLS` | `true` | Allow localhost/private-LAN URLs for Archivist Agent (`false` recommended on untrusted multi-tenant hosts; cloud metadata IPs are always blocked). |
| `CHRONICLE_AGENT_URL` | *(empty)* | Optional server-side default URL for Archivist Agent. |
| `CHRONICLE_AGENT_MODEL` | *(empty)* | Optional server-side default model for Archivist Agent. |
| `CHRONICLE_AGENT_API_KEY` | *(empty)* | Optional server-side API key for Archivist Agent. |
| `CHRONICLE_AGENT_TIMEOUT_SEC` | `90.0` | Request timeout for Archivist Agent LLM calls. |

---

## 9. REST API Summary

All `/v1/*` routes accept `Authorization: Bearer <CHRONICLE_API_TOKEN>` when configured; `/health`, `/`, `/ui/`, and `/ui/docs.html` are static/health routes.

- **Sync & Retrieval:** `POST /v1/sync`, `POST /v1/retrieve`, `POST /v1/prefetch`, `POST /v1/lint`
- **Extraction Jobs:** `POST /v1/jobs/claim`, `POST /v1/jobs/{job_id}/release`, `POST /v1/jobs/{job_id}/result`, `POST /v1/jobs/{job_id}/retry`, `POST /v1/jobs/{job_id}/skip`, `POST /v1/chats/{chat_id}/jobs/retry-failed`, `POST /v1/jobs/process-fallback`, `GET /v1/extractor/prompt-default`
- **Token Usage:** `GET /v1/chats/{chat_id}/usage`, `POST /v1/chats/{chat_id}/usage`, `POST /v1/chats/{chat_id}/usage/backfill`
- **Card Seeding & Import:** `POST /v1/chats/{chat_id}/seed/card/prepare`, `POST /v1/chats/{chat_id}/seed/card/commit`, `POST /v1/chats/{chat_id}/import/stmb`
- **Graph & Entities:** `GET /v1/chats`, `DELETE /v1/chats/{chat_id}`, `GET /v1/studio/revision`, `GET /v1/chats/{chat_id}/status`, `GET /v1/chats/{chat_id}/graph`, `GET /v1/chats/{chat_id}/ops`, `GET|POST /v1/chats/{chat_id}/entities`, `PATCH|DELETE /v1/chats/{chat_id}/entities/{entity_id}`, `POST /v1/chats/{chat_id}/entities/merge`
- **Memory Data & Review:** `GET|POST /v1/chats/{chat_id}/episodes`, `PATCH|DELETE /v1/chats/{chat_id}/episodes/{episode_id}`, `GET|POST /v1/chats/{chat_id}/facts`, `PATCH|DELETE /v1/chats/{chat_id}/facts/{fact_id}`, `PUT /v1/chats/{chat_id}/knowledge`, `GET|PUT|DELETE /v1/chats/{chat_id}/relations`, `GET|POST /v1/chats/{chat_id}/threads`, `PATCH|DELETE /v1/chats/{chat_id}/threads/{thread_id}`, `GET /v1/chats/{chat_id}/trackers`, `PUT|DELETE /v1/chats/{chat_id}/trackers/{key}`, `GET|PUT /v1/chats/{chat_id}/calendar`, `GET /v1/chats/{chat_id}/review`, `POST /v1/chats/{chat_id}/review/{op_id}/approve|reject`
- **Visuals, Power & Agent:** `GET /v1/chats/{chat_id}/visual/compile`, `POST /v1/chats/{chat_id}/visual/rewrite`, `GET|POST /v1/chats/{chat_id}/consolidations[/run]`, `PATCH|DELETE /v1/chats/{chat_id}/consolidations/{id}`, `GET /v1/chats/{chat_id}/timetravel/bounds|snapshot|diff`, `GET /v1/chats/{chat_id}/worldsim`, `POST /v1/chats/{chat_id}/worldsim/agendas`, `PATCH|DELETE /v1/chats/{chat_id}/worldsim/agendas/{id}`, `POST /v1/chats/{chat_id}/worldsim/tick`, `POST /v1/chats/{chat_id}/worldsim/log/{sim_id}/apply|dismiss`, `GET|POST /v1/worlds`, `GET|DELETE /v1/worlds/{id}`, `POST /v1/chats/{chat_id}/world/attach|promote`, `GET /v1/agent/meta`, `POST /v1/chats/{chat_id}/agent/chat|tool|apply`

---

## 10. Development & Testing

```bash
# Run full automated test suite
pytest -v

# Syntax-check frontend & extension scripts
node --check extension/index.js
node --check backend/chronicle/ui/api.js
node --check backend/chronicle/ui/app.js
node --check backend/chronicle/ui/agent.js
node --check backend/chronicle/ui/graph.js
```

---

## 11. Troubleshooting

- **Chat shows "Not Enrolled" in Studio / Extension:** Send at least 1 chat message in SillyTavern first, then click **+ Enable for This Chat**.
- **Failed CORS check from TauriTavern / SillyTavern:** Add the exact origin URL you use in the browser to `CHRONICLE_CORS_ORIGINS` in `.env` and restart Chronicle.
- **Jobs remain `pending`:** Verify **Extractor Relay** is enabled, your Extractor URL server (e.g. LM Studio) is listening with CORS enabled, and `Settled Lag` turns have elapsed. Check the **Jobs** tab in the extension popup or click **Inspect**.
- **Duplicate entities or misspelled NPC names:** Open **Chronicle Studio** and either merge entities from the inspector or ask the **Archivist Agent** (`Audit Duplicates`) to prepare a reviewable merge plan.
- **Database upgrades:** Migrations run automatically on startup in SQLite WAL mode with zero manual SQL steps required.
