# Chronicle Memory System

**Event-sourced knowledge graph long-term memory for SillyTavern & TauriTavern.**

Chronicle replaces brittle flat chat summaries with an auditable SQLite WAL + FTS5 + vector knowledge graph, epistemic secret isolation (anti-omniscience), hard visual locks, and an interactive web studio — running **100% locally on your own PC** or on an optional self-hosted VPS.

> **Full Reference Guide:** See **[DOCS.md](DOCS.md)** for complete installation, extension settings, API reference, Studio workflow, and troubleshooting — or click the **`?`** button in Chronicle Studio (`/ui/docs.html`).

---

## Key Features

- **Event-Sourced Truth Log (`ops`):** Every change (entity, visual trait, episode, secret fact, relation, quest thread) links back to message-level evidence and supports deterministic projection, editing, and Time Travel snapshots.
- **Anti-Omniscience Knowledge Matrix:** Tracks who `knows`, `suspects`, `believes_false`, or is `unaware` of restricted/secret facts so off-scene NPCs never hallucinate secrets they have not learned.
- **Gapless Prompt Trimming:** Keeps unextracted recent turns live while hiding already-extracted older turns (`minLiveWindow` + batched `trimStride` for stable KV prompt caching).
- **Explicit Per-Chat Opt-In + Card Seeding:** Utility cards (like Character Card Generators) never pollute your memory database. Opt in per chat with one click, or seed NPCs, lorebook facts, and visual tags upfront via **Scan Card**.
- **Chronicle Studio (`/ui/`):** Built-in dark editorial web UI with Force Graph, Timeline & Arc/Saga Consolidations, Knowledge Matrix, Review Queue, Time Travel diff scrubber, World Sim agendas, Token Usage tracker, and an interactive Archivist Agent.
- **Local-First or Self-Hosted VPS:** Runs directly on `http://127.0.0.1:8787` with LM Studio / Ollama / OpenRouter, or behind an HTTPS tunnel for remote sync.

---

## Architecture Overview

```text
SillyTavern / TauriTavern (extension/chronicle-memory)
   │  per-chat opt-in · /v1/sync · /v1/retrieve · /v1/lint · Extractor Relay
   ▼
Chronicle FastAPI Backend (http://127.0.0.1:8787)
   ├── SQLite WAL + FTS5 + Optional Vector Embeddings
   ├── Deterministic Ops Validator, Review Queue & Reprojector
   └── Chronicle Studio (/ui/) & Built-in Docs (/ui/docs.html)
```

---

## 5-Minute Local Quickstart

### 1. Start the Backend (Python 3.12+)

```bash
git clone https://github.com/nameisalice/Chronicle.git
cd Chronicle
cp .env.example .env

# Option A: uv (recommended)
uv sync
uv run uvicorn chronicle.api.main:app --host 127.0.0.1 --port 8787

# Option B: standard venv
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e .
uvicorn chronicle.api.main:app --host 127.0.0.1 --port 8787
```

Verify the backend and open Studio:

- Health check: `http://127.0.0.1:8787/health`
- Chronicle Studio: `http://127.0.0.1:8787/ui/`
- Built-in Web Docs: `http://127.0.0.1:8787/ui/docs.html`

### 2. Install the SillyTavern / TauriTavern Extension

1. Copy the [`extension/`](extension/) folder to your SillyTavern extensions directory as `chronicle-memory`:
   - Standard SillyTavern: `public/scripts/extensions/third-party/chronicle-memory/` or `data/<user>/extensions/chronicle-memory/`
   - TauriTavern: `<tauri-data>/<user>/extensions/chronicle-memory/`
2. Reload SillyTavern and open **Extensions → Chronicle Memory**.
3. The default **Chronicle Server URL** is `http://127.0.0.1:8787` (ready for local runs).
4. Point **Extractor URL** at your local LM Studio (`http://127.0.0.1:1234`), Ollama, or OpenAI-compatible API endpoint, enter your **Extractor Model**, and enable CORS if using a local inference server.
5. Open a character chat, send at least **1 real message**, and click **+ Enable for This Chat**.

---

## Documentation & License

- **[Complete Documentation (DOCS.md)](DOCS.md)** — Detailed architecture, every extension setting (`?` tooltip reference), card/lorebook seeding, Studio guide, slash commands, `.env` variables, REST endpoints, and optional VPS deployment.
- **[Extension Notes](extension/README.md)** — SillyTavern client details and compatibility checklist.
- **[VPS Deployment Guide](deploy/DEPLOY.md)** — Systemd + HTTPS reverse proxy template for remote servers.
- **License:** [MIT](LICENSE)
