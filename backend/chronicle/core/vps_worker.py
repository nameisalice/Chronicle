"""Optional provider-agnostic VPS fallback extractor worker for stale pending jobs."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import httpx

from chronicle.config import Settings
from chronicle.core.calendar import CalendarConfig, default_generic_calendar
from chronicle.core.embeddings import EmbeddingClient, index_pending_embeddings
from chronicle.core.extractor_prompt import parse_extractor_json
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.core.usage import record_token_usage
from chronicle.db.database import Database, utc_now_iso


def _completions_endpoint(base_url: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    return f"{clean}/chat/completions" if clean.endswith("/v1") else f"{clean}/v1/chat/completions"


def _is_local_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


async def call_openai_extractor(
    base_url: str,
    api_key: str,
    model_override: str,
    lm_request: dict[str, Any],
    *,
    timeout_sec: float = 120.0,
) -> tuple[str, str, dict[str, Any] | None]:
    """Call an OpenAI-compatible extractor endpoint with automatic fallback, returning content, mode, and usage."""
    endpoint = _completions_endpoint(base_url)
    local = _is_local_host(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    modes = ["json_schema", "json_object", "plain"]
    last_status = 0
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        for idx, mode in enumerate(modes):
            body = dict(lm_request)
            if model_override.strip():
                body["model"] = model_override.strip()
            if not local:
                body.pop("ttl", None)
            if mode == "json_object":
                body["response_format"] = {"type": "json_object"}
            elif mode == "plain":
                body.pop("response_format", None)

            resp = await client.post(endpoint, headers=headers, json=body)
            if resp.status_code in (400, 404, 422) and idx < len(modes) - 1:
                last_status = resp.status_code
                continue
            resp.raise_for_status()
            data = resp.json()
            content = str(data["choices"][0]["message"]["content"])
            usage_raw = data.get("usage") if isinstance(data.get("usage"), dict) else None
            return content, mode, usage_raw

    raise RuntimeError(f"VPS extractor failed across JSON modes (last HTTP {last_status})")


async def process_one_stale_job(
    db: Database,
    settings: Settings,
    embed_client: EmbeddingClient | None = None,
    *,
    min_age_sec: int | None = None,
    chat_id: str | None = None,
    extractor_fn: Callable[[dict[str, Any]], Awaitable[tuple[Any, ...]]] | None = None,
) -> dict[str, Any]:
    """Claim and execute the oldest pending job exceeding min_age_sec using configured fallback extractor."""
    if extractor_fn is None and not settings.extractor_url.strip():
        return {"processed": False, "reason": "extractor_url_unconfigured"}

    age_sec = settings.vps_extractor_stale_age_sec if min_age_sec is None else max(0, int(min_age_sec))
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=age_sec)).isoformat(timespec="seconds")
    now = utc_now_iso()

    with db.transaction() as conn:
        if chat_id:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE chat_id=? AND status='pending' AND created_at <= ?
                ORDER BY job_id ASC LIMIT 1
                """,
                (chat_id, cutoff),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status='pending' AND created_at <= ?
                ORDER BY job_id ASC LIMIT 1
                """,
                (cutoff,),
            ).fetchone()
        if not row:
            return {"processed": False, "reason": "no_stale_pending_jobs"}

        job_id = int(row["job_id"])
        conn.execute(
            "UPDATE jobs SET status='claimed', claimed_at=?, attempts=attempts+1 WHERE job_id=?",
            (now, job_id),
        )

    target_chat = str(row["chat_id"])
    payload = json.loads(row["payload"])
    lm_req = dict(payload.get("lm_request", {}))
    chunk_uids: list[str] = payload.get("chunk_uids", [])
    chunk_hashes: dict[str, str] = payload.get("chunk_hashes", {})
    texts_by_uid: dict[str, str] = payload.get("texts_by_uid", {})
    max_ord = float(payload.get("max_ord", 0.0))

    ext_usage: dict[str, Any] | None = None
    try:
        if extractor_fn is not None:
            fn_res = await extractor_fn(lm_req)
            if isinstance(fn_res, tuple) and len(fn_res) >= 3:
                raw_content, used_mode, ext_usage = str(fn_res[0]), str(fn_res[1]), fn_res[2]
            else:
                raw_content, used_mode = str(fn_res[0]), str(fn_res[1])
        else:
            raw_content, used_mode, ext_usage = await call_openai_extractor(
                settings.extractor_url,
                settings.extractor_api_key,
                settings.extractor_model,
                lm_req,
            )
        raw_ops = parse_extractor_json(raw_content)
        envelopes: list[OpEnvelope] = []
        dropped_schema = 0
        for item in raw_ops:
            try:
                envelopes.append(OpEnvelope.model_validate(item))
            except Exception:
                dropped_schema += 1
    except Exception as exc:
        status_next = "failed" if int(row["attempts"]) + 1 >= 3 else "pending"
        with db.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, error=?, claimed_at='' WHERE job_id=?",
                (status_next, f"vps_fallback: {exc}"[:500], job_id),
            )
        return {"processed": False, "job_id": job_id, "status": status_next, "error": str(exc)}

    cal_row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (target_chat,)
    ).fetchone()
    cal = (
        CalendarConfig.model_validate(json.loads(cal_row["calendar_config"]))
        if cal_row and cal_row["calendar_config"] and cal_row["calendar_config"] != "{}"
        else default_generic_calendar()
    )

    last_uid = chunk_uids[-1] if chunk_uids else ""
    last_hash = chunk_hashes.get(last_uid, "")
    fallback_text = "\n".join(texts_by_uid.values())
    model_lbl = f"{settings.extractor_model or lm_req.get('model', 'fallback')} ({used_mode}, vps)"

    val_res = validate_and_insert_ops(
        db,
        target_chat,
        envelopes,
        source_uid=last_uid,
        source_hash=last_hash,
        ord_val=max_ord,
        source_kind="extract",
        extractor_model=model_lbl,
        source_texts_by_uid=texts_by_uid,
        fallback_text=fallback_text,
        cal_config=cal,
    )
    if val_res["affected_targets"]:
        reproject_targets(db, target_chat, val_res["affected_targets"])

    with db.transaction() as conn:
        for uid in chunk_uids:
            expected_hash = chunk_hashes.get(uid, "")
            conn.execute(
                """
                UPDATE messages SET status='extracted'
                WHERE chat_id=? AND uid=? AND content_hash=? AND status='settled'
                """,
                (target_chat, uid, expected_hash),
            )
        conn.execute("UPDATE jobs SET status='done', error='' WHERE job_id=?", (job_id,))

    usage_rec = None
    try:
        usage_rec = record_token_usage(
            db,
            target_chat,
            source="vps_worker",
            model=model_lbl,
            usage=ext_usage,
            fallback_messages=lm_req.get("messages"),
            fallback_completion_text=raw_content,
            ref_id=f"job:{job_id}",
        )
    except Exception:
        usage_rec = None

    embedded = 0
    if embed_client is not None:
        try:
            embedded = await index_pending_embeddings(db, target_chat, embed_client)
        except Exception:
            embedded = 0

    return {
        "processed": True,
        "job_id": job_id,
        "chat_id": target_chat,
        "applied": val_res["applied"],
        "pending_review": val_res["pending_review"],
        "rejected": val_res["rejected"],
        "dropped_schema": dropped_schema,
        "embedded": embedded,
        "token_usage": usage_rec,
    }


async def vps_extractor_loop(app: Any) -> None:
    """Background polling loop processing stale pending extraction jobs when enabled."""
    while True:
        settings: Settings = app.state.settings
        try:
            await process_one_stale_job(
                app.state.db,
                settings,
                embed_client=app.state.embed_client,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(max(5.0, float(settings.vps_extractor_poll_sec)))
