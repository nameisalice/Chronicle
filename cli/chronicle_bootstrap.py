"""Chronicle Bootstrap CLI: read-only migration of STMB lorebooks, ST .jsonl chats, and LM Studio batch extraction."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import typer
from dotenv import load_dotenv

from chronicle.core.calendar import CalendarConfig
from chronicle.core.extractor_prompt import EXTRACTOR_JSON_SCHEMA, parse_extractor_json
from chronicle.core.importers import import_stmb_lorebook, load_lorebook_file
from chronicle.core.manifest import ManifestItem, SyncRequest, ensure_chat, reconcile_manifest
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.db.database import Database

load_dotenv(override=False)

app = typer.Typer(help="Chronicle Phase 1 CLI: seed STMB, harvest chat logs, probe APIs, and run extraction.")


def derive_message_uid(chat_file_name: str, index: int, send_date: str) -> str:
    """Deterministic UID shared between CLI and ST extension for historical messages."""
    raw = f"{chat_file_name}|{index}|{send_date}".encode("utf-8")
    return "m_" + hashlib.sha1(raw).hexdigest()[:16]


def hash_message_text(text: str) -> str:
    """Normalized SHA-1 content hash matching the JS client."""
    norm = (text or "").replace("\r\n", "\n").strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def load_st_chat_jsonl(chat_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a SillyTavern .jsonl chat file in read-only mode."""
    lines = chat_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise typer.BadParameter(f"Empty chat file: {chat_path}")
    header = json.loads(lines[0])
    messages = [json.loads(line) for line in lines[1:] if line.strip()]
    return header, messages


def _auth_headers(token: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _chat_completions_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    return f"{u}/chat/completions" if u.endswith("/v1") else f"{u}/v1/chat/completions"


def _is_local_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def call_extractor_completion(
    base_url: str,
    api_key: str,
    lm_request: dict[str, Any],
    *,
    is_local_lmstudio: bool | None = None,
    json_mode: str = "auto",
    timeout: float = 180.0,
) -> tuple[str, str, dict[str, Any]]:
    """Call OpenAI-compatible /chat/completions with automatic response_format fallback."""
    local = _is_local_url(base_url) if is_local_lmstudio is None else is_local_lmstudio
    endpoint = _chat_completions_url(base_url)
    headers = _auth_headers(api_key)

    modes = ["json_schema", "json_object", "plain"] if json_mode == "auto" else [json_mode]
    last_err = ""

    for idx, mode in enumerate(modes):
        payload = dict(lm_request)
        if not local:
            payload.pop("ttl", None)
        if mode == "json_schema":
            if "response_format" not in payload:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "chronicle_delta_ops",
                        "strict": True,
                        "schema": EXTRACTOR_JSON_SCHEMA,
                    },
                }
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        else:
            payload.pop("response_format", None)

        resp = httpx.post(endpoint, headers=headers, json=payload, timeout=timeout)
        if resp.status_code in (400, 404, 422) and idx < len(modes) - 1:
            last_err = f"{mode}: HTTP {resp.status_code} {resp.text[:200]}"
            continue
        resp.raise_for_status()
        data = resp.json()
        content = str(data["choices"][0]["message"]["content"])
        return content, mode, dict(data.get("usage") or {})

    raise RuntimeError(f"Extractor request failed across modes ({last_err})")


def _build_chat_manifest(chat_path: Path) -> tuple[str, str, list[ManifestItem], int]:
    """Read ST .jsonl chat read-only and convert into ManifestItems including hidden messages."""
    header, msgs = load_st_chat_jsonl(chat_path)
    narrator = str(header.get("character_name") or "").strip()
    if not narrator or narrator.lower() == "unused":
        for m in msgs:
            if not m.get("is_user") and m.get("name"):
                narrator = str(m["name"]).strip()
                break
    user_name = str(header.get("user_name") or "{{user}}")
    chat_file_name = chat_path.name

    items: list[ManifestItem] = []
    hidden_count = 0
    for idx, m in enumerate(msgs):
        is_sys = bool(m.get("is_system", False))
        if is_sys:
            hidden_count += 1
        role = "user" if m.get("is_user") else "char"
        send_date = str(m.get("send_date") or "")
        extra = m.get("extra") or {}
        uid = str(extra.get("chronicle_uid") or derive_message_uid(chat_file_name, idx, send_date))
        mes = str(m.get("mes") or "")
        items.append(
            ManifestItem(
                uid=uid,
                ord=float(idx + 1),
                role=role,
                is_system=is_sys,
                content_hash=hash_message_text(mes),
                content=mes,
                send_date=send_date,
            )
        )
    return narrator, user_name, items, hidden_count


@app.command("seed-stmb")
def seed_stmb(
    lorebook_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to STMB/World Info JSON (read-only)."),
    chat_id: str = typer.Option(..., "--chat-id", help="Target Chronicle chat_id."),
    narrator_name: str = typer.Option("", "--narrator", help="Card narrator name to exclude from NPC resolution."),
    db_path: Path | None = typer.Option(None, "--db", help="Write directly to local SQLite DB instead of HTTP API."),
    api_url: str = typer.Option("http://127.0.0.1:8787", "--api-url", help="Chronicle API base URL."),
    api_token: str = typer.Option("", "--token", envvar="CHRONICLE_API_TOKEN", help="Bearer token."),
    current_abs_min: int | None = typer.Option(None, "--abs-min", help="Optional clock abs_min to anchor P-Day dates."),
) -> None:
    """Import STMB NPC Registery & Living World State into Chronicle (read-only on source JSON)."""
    lorebook = load_lorebook_file(lorebook_path)

    if db_path is not None:
        db = Database(db_path)
        db.init_db()
        ensure_chat(db, chat_id, narrator_name=narrator_name)
        res = import_stmb_lorebook(db, chat_id, lorebook, current_abs_min=current_abs_min)
        db.close()
    else:
        url = api_url.rstrip("/") + f"/v1/chats/{chat_id}/import/stmb"
        resp = httpx.post(
            url,
            headers=_auth_headers(api_token),
            json={"lorebook": lorebook, "current_abs_min": current_abs_min},
            timeout=30.0,
        )
        resp.raise_for_status()
        res = resp.json()

    typer.echo(json.dumps(res, ensure_ascii=False, indent=2))


@app.command("harvest-chat")
def harvest_chat(
    chat_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to ST .jsonl chat file (read-only)."),
    chat_id: str = typer.Option(..., "--chat-id", help="Target Chronicle chat_id."),
    settled_lag: int = typer.Option(1, "--settled-lag", help="Trailing user turns kept live/unextracted."),
    chunk_size: int = typer.Option(8, "--chunk-size", help="Messages per extraction chunk."),
    enqueue: bool = typer.Option(True, "--enqueue/--no-enqueue", help="Enqueue settled chunks for LM Studio extraction."),
    db_path: Path | None = typer.Option(None, "--db", help="Write directly to local SQLite DB instead of HTTP API."),
    api_url: str = typer.Option("http://127.0.0.1:8787", "--api-url", help="Chronicle API base URL."),
    api_token: str = typer.Option("", "--token", envvar="CHRONICLE_API_TOKEN", help="Bearer token."),
) -> None:
    """Harvest headers, locations, and GFX sections from a ST .jsonl chat (including is_system=true messages)."""
    narrator, user_name, items, hidden_count = _build_chat_manifest(chat_path)
    chat_file_name = chat_path.name

    sync_req = SyncRequest(
        chat_id=chat_id,
        st_chat_file=chat_file_name,
        narrator_name=narrator,
        user_name=user_name,
        mode="full",
        messages=items,
        settled_lag=settled_lag,
        chunk_size=chunk_size,
        enqueue_extraction=enqueue,
        run_harvester=True,
    )

    if db_path is not None:
        db = Database(db_path)
        db.init_db()
        res = reconcile_manifest(db, sync_req)
        db.close()
    else:
        url = api_url.rstrip("/") + "/v1/sync"
        resp = httpx.post(
            url,
            headers=_auth_headers(api_token),
            json=sync_req.model_dump(),
            timeout=120.0,
        )
        resp.raise_for_status()
        res = resp.json()

    summary = {
        "chat_file": chat_file_name,
        "total_messages": len(items),
        "hidden_is_system": hidden_count,
        "narrator_excluded": narrator,
        "sync_result": {
            "newly_settled": res.get("newly_settled"),
            "harvested_ops": res.get("harvested_ops"),
            "jobs_queued": res.get("jobs_queued"),
            "drift_warnings_count": len(res.get("drift_warnings", [])),
            "first_3_drifts": res.get("drift_warnings", [])[:3],
        },
    }
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


def _is_comfy_idle(comfy_url: str) -> bool:
    """Return True if ComfyUI is offline or has an empty queue."""
    if not comfy_url.strip():
        return True
    try:
        r = httpx.get(comfy_url.rstrip("/") + "/queue", timeout=2.0)
        if r.status_code != 200:
            return True
        q = r.json()
        return not q.get("queue_running") and not q.get("queue_pending")
    except Exception:
        return True


@app.command("extract-batch")
def extract_batch(
    chat_id: str | None = typer.Option(None, "--chat-id", help="Optional chat_id filter."),
    api_url: str = typer.Option("http://127.0.0.1:8787", "--api-url", help="Chronicle API base URL."),
    api_token: str = typer.Option("", "--token", envvar="CHRONICLE_API_TOKEN", help="Chronicle Bearer token."),
    extractor_url: str = typer.Option("http://127.0.0.1:1234", "--extractor-url", "--lmstudio-url", envvar="CHRONICLE_EXTRACTOR_URL", help="LM Studio or OpenAI-compatible extractor URL."),
    extractor_key: str = typer.Option("", "--extractor-key", envvar="CHRONICLE_EXTRACTOR_API_KEY", help="Optional API key for remote extractor."),
    comfy_url: str = typer.Option("http://127.0.0.1:8188", "--comfy-url", help="ComfyUI base URL for local GPU queue guard."),
    model: str = typer.Option("google/gemma-3n-e4b", "--model", envvar="CHRONICLE_EXTRACTOR_MODEL", help="Extractor model identifier."),
    json_mode: str = typer.Option("auto", "--json-mode", help="auto | json_schema | json_object | plain"),
    limit: int = typer.Option(10, "--limit", min=1, help="Max chunks to extract in this batch."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Inspect claimed job without calling extractor (releases job back)."),
) -> None:
    """Resumable pull-relay CLI: claim pending chunk jobs and extract via LM Studio or remote OpenAI API."""
    headers = _auth_headers(api_token)
    base = api_url.rstrip("/")
    is_local = _is_local_url(extractor_url)
    processed = 0

    for _ in range(limit):
        if is_local and not _is_comfy_idle(comfy_url):
            typer.echo("ComfyUI queue is busy — stopping batch cleanly to yield VRAM.")
            break

        claim_resp = httpx.post(
            f"{base}/v1/jobs/claim",
            headers=headers,
            json={"chat_id": chat_id, "model_override": model},
            timeout=15.0,
        )
        claim_resp.raise_for_status()
        job = claim_resp.json().get("job")
        if not job:
            typer.echo("No pending jobs left.")
            break

        job_id = job["job_id"]
        if dry_run:
            typer.echo(f"[dry-run] Would run job {job_id} ({len(job.get('chunk_uids', []))} msgs) on model={model}")
            httpx.post(f"{base}/v1/jobs/{job_id}/release", headers=headers, timeout=10.0)
            processed += 1
            continue

        try:
            raw_content, used_mode, _ = call_extractor_completion(
                extractor_url,
                extractor_key,
                job["lm_request"],
                is_local_lmstudio=is_local,
                json_mode=json_mode,
                timeout=180.0,
            )
            res_post = httpx.post(
                f"{base}/v1/jobs/{job_id}/result",
                headers=headers,
                json={"raw_content": raw_content, "extractor_model": f"{model} ({used_mode})"},
                timeout=30.0,
            )
            res_post.raise_for_status()
            typer.echo(f"Job {job_id} [{used_mode}] done: {res_post.json()}")
            processed += 1
        except KeyboardInterrupt:
            httpx.post(f"{base}/v1/jobs/{job_id}/release", headers=headers, timeout=10.0)
            typer.echo(f"\nInterrupted; released job {job_id} back to pending.")
            raise typer.Exit(code=130)
        except Exception as exc:
            httpx.post(
                f"{base}/v1/jobs/{job_id}/result",
                headers=headers,
                json={"error": str(exc)},
                timeout=15.0,
            )
            typer.echo(f"Job {job_id} failed: {exc}", err=True)

    typer.echo(f"Batch complete. Processed={processed}")


@app.command("probe-api")
def probe_api(
    url: str = typer.Option("", "--url", envvar="CHRONICLE_EXTRACTOR_URL", help="OpenAI-compatible base URL (or set CHRONICLE_EXTRACTOR_URL)."),
    model: str = typer.Option("", "--model", envvar="CHRONICLE_EXTRACTOR_MODEL", help="Model ID to test (or set CHRONICLE_EXTRACTOR_MODEL)."),
    api_key: str = typer.Option("", "--api-key", envvar="CHRONICLE_EXTRACTOR_API_KEY", help="Bearer API key (or set CHRONICLE_EXTRACTOR_API_KEY)."),
) -> None:
    """Probe whether an API provider/model supports json_schema, json_object, or plain JSON prompting."""
    if not url.strip():
        raise typer.BadParameter("Provide --url or set CHRONICLE_EXTRACTOR_URL in .env")
    if not model.strip():
        raise typer.BadParameter("Provide --model or set CHRONICLE_EXTRACTOR_MODEL in .env")
    if not api_key.strip() and not _is_local_url(url):
        typer.echo("Warning: no --api-key / CHRONICLE_EXTRACTOR_API_KEY set.", err=True)

    endpoint = _chat_completions_url(url)
    headers = _auth_headers(api_key)
    tiny_messages = [
        {
            "role": "system",
            "content": 'Return ONLY valid JSON: {"ops": [{"op": "time.advance", "minutes": 10, "evidence": {"uid": "t1", "quote": "..."}}]}.',
        },
        {"role": "user", "content": '[uid=t1] Sepuluh menit kemudian, Martha datang membawa teh.'},
    ]

    results = []
    for mode in ("json_schema", "json_object", "plain"):
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 250,
            "messages": tiny_messages,
        }
        if mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "chronicle_delta_ops",
                    "strict": True,
                    "schema": EXTRACTOR_JSON_SCHEMA,
                },
            }
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        entry: dict[str, Any] = {"mode": mode, "http_status": None, "latency_ms": 0, "valid_ops": False}
        try:
            r = httpx.post(endpoint, headers=headers, json=payload, timeout=45.0)
            entry["http_status"] = r.status_code
            entry["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                data = r.json()
                raw = str(data["choices"][0]["message"]["content"])
                parsed = parse_extractor_json(raw)
                validated = [OpEnvelope.model_validate(x) for x in parsed]
                entry["valid_ops"] = len(validated) > 0
                entry["ops_count"] = len(validated)
                entry["usage"] = data.get("usage")
            else:
                entry["error"] = r.text[:250]
        except Exception as exc:
            entry["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            entry["error"] = str(exc)[:250]
        results.append(entry)

    typer.echo(json.dumps({"url": endpoint, "model": model, "results": results}, ensure_ascii=False, indent=2))


@app.command("test-extract")
def test_extract(
    chat_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to ST .jsonl chat file (read-only)."),
    url: str = typer.Option("", "--url", envvar="CHRONICLE_EXTRACTOR_URL", help="OpenAI-compatible base URL (or set CHRONICLE_EXTRACTOR_URL)."),
    model: str = typer.Option("", "--model", envvar="CHRONICLE_EXTRACTOR_MODEL", help="Extractor model ID (or set CHRONICLE_EXTRACTOR_MODEL)."),
    api_key: str = typer.Option("", "--api-key", envvar="CHRONICLE_EXTRACTOR_API_KEY", help="Bearer API key (or set CHRONICLE_EXTRACTOR_API_KEY)."),
    lorebook: Path | None = typer.Option(None, "--lorebook", exists=True, readable=True, help="Optional STMB World Info JSON for entity cheat sheet."),
    chunks: int = typer.Option(2, "--chunks", min=1, max=10, help="Number of chunks to test-extract."),
    from_end: bool = typer.Option(True, "--from-end/--from-start", help="Test latest chunks or earliest chunks."),
    json_mode: str = typer.Option("auto", "--json-mode", help="auto | json_schema | json_object | plain"),
    timeout: float = typer.Option(90.0, "--timeout", min=5.0, help="HTTP request timeout in seconds per chunk."),
) -> None:
    """Dry-run extraction + Chronicle validator on N real chunks into an in-memory DB (no side effects)."""
    if not url.strip():
        raise typer.BadParameter("Provide --url or set CHRONICLE_EXTRACTOR_URL in .env")
    if not model.strip():
        raise typer.BadParameter("Provide --model or set CHRONICLE_EXTRACTOR_MODEL in .env")
    db = Database(":memory:")
    db.init_db()
    chat_id = "test_extract"

    narrator, user_name, items, _ = _build_chat_manifest(chat_path)
    ensure_chat(db, chat_id, st_chat_file=chat_path.name, narrator_name=narrator, user_name=user_name)
    if lorebook is not None:
        import_stmb_lorebook(db, chat_id, load_lorebook_file(lorebook))

    reconcile_manifest(
        db,
        SyncRequest(
            chat_id=chat_id,
            st_chat_file=chat_path.name,
            narrator_name=narrator,
            user_name=user_name,
            mode="full",
            messages=items,
            settled_lag=1,
            chunk_size=8,
            enqueue_extraction=True,
            run_harvester=True,
        ),
    )

    order_sql = "DESC" if from_end else "ASC"
    job_rows = db.read().execute(
        f"SELECT job_id, payload FROM jobs WHERE chat_id=? AND status='pending' ORDER BY job_id {order_sql} LIMIT ?",
        (chat_id, chunks),
    ).fetchall()
    if not job_rows:
        typer.echo("No chunks found to extract.")
        db.close()
        return

    cal_row = db.read().execute("SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    cal = CalendarConfig.model_validate(json.loads(cal_row["calendar_config"]))

    reports = []
    for jr in job_rows:
        payload = json.loads(jr["payload"])
        lm_req = dict(payload["lm_request"])
        lm_req["model"] = model
        t0 = time.perf_counter()
        raw_content, used_mode, usage = call_extractor_completion(
            url,
            api_key,
            lm_req,
            json_mode=json_mode,
            timeout=timeout,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        parsed = parse_extractor_json(raw_content)
        envelopes: list[OpEnvelope] = []
        schema_dropped: list[dict[str, Any]] = []
        for item in parsed:
            try:
                envelopes.append(OpEnvelope.model_validate(item))
            except Exception as exc:
                schema_dropped.append({"item": item, "error": str(exc)[:160]})
        texts_by_uid = payload["texts_by_uid"]
        chunk_uids = payload["chunk_uids"]
        last_uid = chunk_uids[-1] if chunk_uids else ""

        val_res = validate_and_insert_ops(
            db,
            chat_id,
            envelopes,
            source_uid=last_uid,
            source_hash=payload["chunk_hashes"].get(last_uid, ""),
            ord_val=float(payload["max_ord"]),
            source_kind="extract",
            extractor_model=f"{model} ({used_mode})",
            source_texts_by_uid=texts_by_uid,
            fallback_text="\n".join(texts_by_uid.values()),
            cal_config=cal,
        )
        reproject_targets(db, chat_id, val_res["affected_targets"])

        reports.append(
            {
                "job_id": int(jr["job_id"]),
                "chunk_msgs": len(chunk_uids),
                "used_json_mode": used_mode,
                "latency_ms": elapsed_ms,
                "usage": usage,
                "raw_ops_count": len(parsed),
                "schema_valid_count": len(envelopes),
                "schema_dropped_count": len(schema_dropped),
                "applied": val_res["applied"],
                "pending_review": val_res["pending_review"],
                "rejected": val_res["rejected"],
                "sanitized": val_res["sanitized"],
                "ops_preview": [
                    {"op": o.op, "entity": o.entity, "path": o.path, "summary": o.summary_en or o.statement_en or o.text_en, "quote": o.evidence.quote}
                    for o in envelopes[:8]
                ],
            }
        )

    db.close()
    typer.echo(json.dumps({"model": model, "url": url, "chunks_tested": reports}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
