# Chronicle VPS Deployment Guide

## 1. Deploy Backend on a Linux Host
1. Sync or clone the repository (`backend/`, `cli/`, `pyproject.toml`, `deploy/`) into `/opt/chronicle`.
2. Create a virtual environment and install dependencies:
   ```bash
   cd /opt/chronicle
   python3 -m venv .venv
   .venv/bin/pip install -e .
   cp deploy/.env.example .env
   # Edit .env and set CHRONICLE_API_TOKEN=$(openssl rand -hex 32)
   # Update CHRONICLE_CORS_ORIGINS with your public domain (e.g. https://chronicle.example.com)
   ```
3. Install the systemd service:
   ```bash
   sudo cp deploy/chronicle.service /etc/systemd/system/chronicle.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now chronicle
   curl http://127.0.0.1:8787/health
   ```
4. Configure HTTPS reverse proxy or Cloudflare Tunnel:
   - Point `chronicle.example.com` to `http://127.0.0.1:8787` (see `deploy/cloudflared-ingress.yml`), or use Caddy/Nginx with TLS.

## 2. Security Note on Embeddings Endpoints
If running an embeddings server (such as `llama-server` on `127.0.0.1:8118`), bind it to `127.0.0.1` or protect it with an API key so unauthenticated external traffic cannot hit it directly.

## 3. Connect SillyTavern / TauriTavern
Copy `extension/` to your SillyTavern user extensions directory as `chronicle-memory`:
- SillyTavern: `data/<user>/extensions/chronicle-memory/`
- TauriTavern: `<tauri-data>/<user>/extensions/chronicle-memory/`

In **Extensions → Chronicle Memory**, set:
- **Chronicle Server URL**: `https://chronicle.example.com` (or `http://127.0.0.1:8787` when running locally)
- **Bearer Token**: matching `CHRONICLE_API_TOKEN` from `.env`
- **Extractor URL**: local LM Studio (`http://127.0.0.1:1234`, with CORS enabled) or any OpenAI-compatible API endpoint
