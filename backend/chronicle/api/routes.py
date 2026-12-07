"""FastAPI routers for Chronicle Memory System (Phase 1)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from chronicle.core.alias import AliasResolver
from chronicle.core.calendar import CalendarConfig, default_generic_calendar
from chronicle.core.card_seed import build_card_seed_request, commit_card_seed_result
from chronicle.core.embeddings import EmbeddingClient, index_pending_embeddings
from chronicle.core.extractor_prompt import EXTRACTOR_SYSTEM_PROMPT, parse_extractor_json
from chronicle.core.importers import import_stmb_lorebook
from chronicle.core.linter import lint_reply
from chronicle.core.manifest import SyncRequest, ensure_chat, reconcile_manifest
from chronicle.core.ops import (
    OpEnvelope,
    approve_review_op,
    list_review_ops,
    reject_review_op,
    slugify_entity_id,
    validate_and_insert_ops,
)
from chronicle.core.projector import reproject_targets
from chronicle.core.reranker import RerankerConfig
from chronicle.core.studio import commit_manual_ops, next_manual_ord
from chronicle.core.usage import (
    backfill_historical_job_usage,
    get_chat_token_usage,
    record_token_usage,
)
from chronicle.core.retrieval import (
    PrefetchRequest,
    RetrieveRequest,
    prefetch_memory,
    retrieve_memory,
)
from chronicle.core.visual import (
    DEFAULT_QUALITY_PREFIX,
    compile_visual_prompt,
    rewrite_image_tag_prompt,
)
from chronicle.db.database import Database, utc_now_iso

router = APIRouter(prefix="/v1", tags=["chronicle"])


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_embed(request: Request) -> EmbeddingClient | None:
    return request.app.state.embed_client


class ClaimJobRequest(BaseModel):
    chat_id: str | None = None
    model_override: str | None = None


class JobResultRequest(BaseModel):
    raw_content: str = ""
    ops: list[dict[str, Any]] | None = None
    extractor_model: str = ""
    error: str = ""
    usage: dict[str, Any] | None = None


class ManualOpsRequest(BaseModel):
    ops: list[OpEnvelope]


class CreateEntityRequest(BaseModel):
    entity_id: str = ""
    kind: str = "npc"
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    fields: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PatchEntityRequest(BaseModel):
    canonical_name: str | None = None
    kind: str | None = None
    active: bool | None = None
    aliases_add: list[str] = Field(default_factory=list)
    aliases_remove: list[str] = Field(default_factory=list)
    fields: dict[str, dict[str, Any]] = Field(default_factory=dict)
    fields_delete: list[dict[str, str]] = Field(default_factory=list)


class StmbImportRequest(BaseModel):
    lorebook: dict[str, Any]
    current_abs_min: int | None = None


class CardSeedPrepareRequest(BaseModel):
    card: dict[str, Any]
    model: str = ""


class CardSeedCommitRequest(BaseModel):
    raw_content: str
    extractor_model: str = ""
    usage: dict[str, Any] | None = None
    prompt_messages: list[dict[str, Any]] | None = None


class RecordUsageRequest(BaseModel):
    source: Literal["extract_chunk", "card_seed", "agent_chat", "vps_worker"] = "agent_chat"
    model: str = ""
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=1, ge=1, le=50)
    fallback_prompt_text: str = ""
    fallback_completion_text: str = ""
    ref_id: str = ""


class LintRequest(BaseModel):
    chat_id: str
    reply_text: str


class VisualRewriteRequest(BaseModel):
    raw_prompt: str


@router.post("/sync")
def sync_manifest(req: SyncRequest, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Reconcile chat manifest, run GFX harvester, rollback/reactivate ops, and queue chunks."""
    return reconcile_manifest(db, req)


@router.post("/retrieve")
async def retrieve(
    req: RetrieveRequest,
    request: Request,
    db: Database = Depends(get_db),
    embed_client: EmbeddingClient | None = Depends(get_embed),
) -> dict[str, Any]:
    """Retrieve selective memory block (<= budget tokens) and gapless trim cutoff."""
    cfg = request.app.state.settings
    rr_cfg = RerankerConfig(
        mode=cfg.reranker_mode,
        url=cfg.reranker_url,
        api_key=cfg.reranker_api_key,
        model=cfg.reranker_model,
        timeout_sec=cfg.reranker_timeout_sec,
    )
    return await retrieve_memory(db, req, embed_client=embed_client, reranker_config=rr_cfg)


@router.post("/jobs/claim")
def claim_job(req: ClaimJobRequest, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Claim one pending extraction job for the local LM Studio relay."""
    stale_cutoff = (datetime.now(timezone.utc) - timedelta(minutes=3)).isoformat(timespec="seconds")
    now = utc_now_iso()

    with db.transaction() as conn:
        # Recycle abandoned claimed jobs
        conn.execute(
            "UPDATE jobs SET status='pending', claimed_at='' WHERE status='claimed' AND claimed_at < ?",
            (stale_cutoff,),
        )
        if req.chat_id:
            row = conn.execute(
                "SELECT * FROM jobs WHERE chat_id=? AND status='pending' ORDER BY job_id ASC LIMIT 1",
                (req.chat_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status='pending' ORDER BY job_id ASC LIMIT 1"
            ).fetchone()

        if not row:
            return {"job": None}

        conn.execute(
            "UPDATE jobs SET status='claimed', claimed_at=?, attempts=attempts+1 WHERE job_id=?",
            (now, row["job_id"]),
        )

    payload = json.loads(row["payload"])
    lm_req = dict(payload.get("lm_request", {}))
    if req.model_override:
        lm_req["model"] = req.model_override

    return {
        "job": {
            "job_id": int(row["job_id"]),
            "chat_id": row["chat_id"],
            "kind": row["kind"],
            "chunk_uids": payload.get("chunk_uids", []),
            "lm_request": lm_req,
        }
    }


@router.post("/jobs/{job_id}/release")
def release_job(job_id: int, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Return a claimed job to pending (e.g., preempted by ComfyUI generation)."""
    with db.transaction() as conn:
        res = conn.execute(
            "UPDATE jobs SET status='pending', claimed_at='' WHERE job_id=? AND status='claimed'",
            (job_id,),
        )
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Claimed job not found")
    return {"released": True, "job_id": job_id}


@router.post("/jobs/{job_id}/result")
async def submit_job_result(
    job_id: int,
    req: JobResultRequest,
    db: Database = Depends(get_db),
    embed_client: EmbeddingClient | None = Depends(get_embed),
) -> dict[str, Any]:
    """Validate extracted delta ops, commit to SQLite, mark chunk extracted, and embed."""
    row = db.read().execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Job not found")

    chat_id = str(row["chat_id"])
    payload = json.loads(row["payload"])
    chunk_uids: list[str] = payload.get("chunk_uids", [])
    chunk_hashes: dict[str, str] = payload.get("chunk_hashes", {})
    texts_by_uid: dict[str, str] = payload.get("texts_by_uid", {})
    max_ord = float(payload.get("max_ord", 0.0))

    if chunk_uids:
        ph = ",".join("?" for _ in chunk_uids)
        active_cnt = db.read().execute(
            f"SELECT COUNT(*) FROM messages WHERE chat_id=? AND status != 'orphaned' AND uid IN ({ph})",
            (chat_id, *chunk_uids),
        ).fetchone()[0]
        if active_cnt == 0:
            with db.transaction() as conn:
                conn.execute(
                    "UPDATE jobs SET status='done', error='orphaned_source' WHERE job_id=?",
                    (job_id,),
                )
            return {
                "ok": True,
                "job_id": job_id,
                "applied": 0,
                "pending_review": 0,
                "rejected": 0,
                "sanitized": 0,
                "dropped_schema": 0,
                "embedded": 0,
                "skipped_orphaned": True,
            }

    if req.error:
        status_next = "failed" if int(row["attempts"]) >= 3 else "pending"
        with db.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, error=?, claimed_at='' WHERE job_id=?",
                (status_next, req.error[:500], job_id),
            )
        return {"ok": False, "status": status_next, "error": req.error}

    lm_req = payload.get("lm_request") if isinstance(payload.get("lm_request"), dict) else {}
    lm_msgs = lm_req.get("messages") if isinstance(lm_req.get("messages"), list) else []
    ext_model = req.extractor_model or str(lm_req.get("model") or "")

    dropped_schema = 0
    try:
        raw_ops = req.ops if req.ops is not None else parse_extractor_json(req.raw_content)
        envelopes = []
        for item in raw_ops:
            try:
                envelopes.append(OpEnvelope.model_validate(item))
            except Exception:
                dropped_schema += 1
    except Exception as exc:
        if req.raw_content.strip() or req.usage:
            try:
                record_token_usage(
                    db,
                    chat_id,
                    source="extract_chunk",
                    model=ext_model,
                    usage=req.usage,
                    fallback_messages=lm_msgs,
                    fallback_completion_text=req.raw_content,
                    ref_id=f"job:{job_id}:err:{int(row['attempts'] or 0)}",
                )
            except Exception:
                pass
        status_next = "failed" if int(row["attempts"]) >= 3 else "pending"
        with db.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, error=?, claimed_at='' WHERE job_id=?",
                (status_next, f"parse_error: {exc}"[:500], job_id),
            )
        raise HTTPException(status_code=422, detail=f"Invalid extractor JSON: {exc}")

    cal_row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    cal = (
        CalendarConfig.model_validate(json.loads(cal_row["calendar_config"]))
        if cal_row and cal_row["calendar_config"]
        else default_generic_calendar()
    )

    fallback_text = "\n".join(texts_by_uid.values())
    last_uid = chunk_uids[-1] if chunk_uids else ""
    last_hash = chunk_hashes.get(last_uid, "")

    val_res = validate_and_insert_ops(
        db,
        chat_id,
        envelopes,
        source_uid=last_uid,
        source_hash=last_hash,
        ord_val=max_ord,
        source_kind="extract",
        extractor_model=ext_model,
        source_texts_by_uid=texts_by_uid,
        fallback_text=fallback_text,
        cal_config=cal,
    )

    if val_res["affected_targets"]:
        reproject_targets(db, chat_id, val_res["affected_targets"])

    # Mark chunk messages as extracted (only if hash still matches current chat!)
    with db.transaction() as conn:
        for uid in chunk_uids:
            expected_hash = chunk_hashes.get(uid, "")
            conn.execute(
                """
                UPDATE messages SET status='extracted'
                WHERE chat_id=? AND uid=? AND content_hash=? AND status='settled'
                """,
                (chat_id, uid, expected_hash),
            )
        conn.execute("UPDATE jobs SET status='done', error='' WHERE job_id=?", (job_id,))

    recorded_usage = None
    try:
        comp_fallback = req.raw_content or json.dumps(raw_ops, ensure_ascii=False)
        recorded_usage = record_token_usage(
            db,
            chat_id,
            source="extract_chunk",
            model=ext_model,
            usage=req.usage,
            fallback_messages=lm_msgs,
            fallback_completion_text=comp_fallback,
            ref_id=f"job:{job_id}",
        )
    except Exception:
        recorded_usage = None

    embedded_count = 0
    if embed_client is not None:
        try:
            embedded_count = await index_pending_embeddings(db, chat_id, embed_client)
        except Exception:
            embedded_count = 0

    return {
        "ok": True,
        "job_id": job_id,
        "chat_id": chat_id,
        "applied": val_res["applied"],
        "pending_review": val_res["pending_review"],
        "rejected": val_res["rejected"],
        "sanitized": val_res["sanitized"],
        "dropped_schema": dropped_schema,
        "embedded": embedded_count,
        "token_usage": recorded_usage,
    }


@router.get("/chats/{chat_id}/status")
def chat_status(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Return operational telemetry for a chat (message statuses, queue, locks, clock)."""
    chat_row = db.read().execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise HTTPException(status_code=404, detail="Chat not found")

    cal = (
        CalendarConfig.model_validate(json.loads(chat_row["calendar_config"]))
        if chat_row["calendar_config"]
        else default_generic_calendar()
    )

    msg_counts = {
        r["status"]: r["cnt"]
        for r in db.read()
        .execute(
            "SELECT status, COUNT(*) AS cnt FROM messages WHERE chat_id=? GROUP BY status",
            (chat_id,),
        )
        .fetchall()
    }
    job_counts = {
        r["status"]: r["cnt"]
        for r in db.read()
        .execute(
            "SELECT status, COUNT(*) AS cnt FROM jobs WHERE chat_id=? GROUP BY status",
            (chat_id,),
        )
        .fetchall()
    }
    ent_cnt = db.read().execute(
        "SELECT COUNT(*) AS c FROM entities WHERE chat_id=? AND active=1", (chat_id,)
    ).fetchone()["c"]
    ep_cnt = db.read().execute(
        "SELECT COUNT(*) AS c FROM episodes WHERE chat_id=? AND status='active'", (chat_id,)
    ).fetchone()["c"]
    rev_cnt = db.read().execute(
        "SELECT COUNT(*) AS c FROM ops WHERE chat_id=? AND status='pending_review'", (chat_id,)
    ).fetchone()["c"]

    active_job_rows = (
        db.read()
        .execute(
            """
            SELECT job_id, kind, status, attempts, error, payload, created_at
            FROM jobs
            WHERE chat_id=? AND status IN ('failed', 'claimed', 'pending')
            ORDER BY CASE status WHEN 'failed' THEN 0 WHEN 'claimed' THEN 1 ELSE 2 END, job_id ASC
            LIMIT 25
            """,
            (chat_id,),
        )
        .fetchall()
    )
    active_jobs: list[dict[str, Any]] = []
    for jr in active_job_rows:
        try:
            p = json.loads(jr["payload"] or "{}")
        except Exception:
            p = {}
        c_uids = [str(u) for u in (p.get("chunk_uids") or []) if u]
        max_ord = float(p.get("max_ord") or 0.0)
        ord_from: float | None = None
        ord_to: float | None = max_ord if max_ord > 0 else None
        if c_uids:
            ph = ",".join("?" for _ in c_uids)
            bounds = (
                db.read()
                .execute(
                    f"SELECT MIN(ord) AS mn, MAX(ord) AS mx FROM messages WHERE chat_id=? AND uid IN ({ph})",
                    (chat_id, *c_uids),
                )
                .fetchone()
            )
            if bounds and bounds["mn"] is not None:
                ord_from = float(bounds["mn"])
                ord_to = float(bounds["mx"])
        active_jobs.append(
            {
                "job_id": int(jr["job_id"]),
                "kind": str(jr["kind"] or "extract_chunk"),
                "status": str(jr["status"]),
                "attempts": int(jr["attempts"] or 0),
                "error": str(jr["error"] or ""),
                "chunk_size": len(c_uids),
                "ord_from": ord_from,
                "ord_to": ord_to,
                "max_ord": max_ord,
                "created_at": str(jr["created_at"] or ""),
            }
        )

    clock_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,)
    ).fetchone()
    clock_info = None
    if clock_row:
        clock_info = cal.from_abs_minutes(int(json.loads(clock_row["value"])["abs_min"]))

    return {
        "chat_id": chat_id,
        "narrator_name": chat_row["narrator_name"],
        "calendar_name": cal.name,
        "clock": clock_info,
        "messages": msg_counts,
        "jobs": job_counts,
        "failed_jobs_count": int(job_counts.get("failed", 0)),
        "pending_jobs_count": int(job_counts.get("pending", 0)) + int(job_counts.get("claimed", 0)),
        "active_jobs": active_jobs,
        "entities": int(ent_cnt),
        "episodes": int(ep_cnt),
        "pending_review": int(rev_cnt),
        "token_usage": get_chat_token_usage(db, chat_id, include_recent=False),
    }


@router.get("/chats/{chat_id}/usage")
def get_chat_usage_endpoint(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Return Chronicle-only LLM token consumption summary & breakdown for a chat."""
    chat_row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise HTTPException(status_code=404, detail="Chat not found")
    return get_chat_token_usage(db, chat_id, include_recent=True)


@router.post("/chats/{chat_id}/usage")
def record_chat_usage_endpoint(
    chat_id: str, req: RecordUsageRequest, db: Database = Depends(get_db)
) -> dict[str, Any]:
    """Record Chronicle LLM token consumption from Browser Direct calls (e.g. Studio Agent)."""
    chat_row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise HTTPException(status_code=404, detail="Chat not found")
    rec = record_token_usage(
        db,
        chat_id,
        source=req.source,
        model=req.model,
        usage={
            "prompt_tokens": req.prompt_tokens,
            "completion_tokens": req.completion_tokens,
            "total_tokens": req.total_tokens,
            "llm_calls": req.llm_calls,
        },
        fallback_prompt_text=req.fallback_prompt_text,
        fallback_completion_text=req.fallback_completion_text,
        default_llm_calls=req.llm_calls,
        ref_id=req.ref_id,
    )
    return {
        "ok": True,
        "recorded": rec,
        "usage": get_chat_token_usage(db, chat_id, include_recent=False),
    }


@router.post("/chats/{chat_id}/usage/backfill")
def backfill_chat_usage_endpoint(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Estimate token usage for any historical completed extraction jobs lacking usage rows."""
    chat_row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise HTTPException(status_code=404, detail="Chat not found")
    n = backfill_historical_job_usage(db, chat_id)
    return {
        "ok": True,
        "backfilled_jobs": n,
        "usage": get_chat_token_usage(db, chat_id, include_recent=True),
    }


@router.get("/chats/{chat_id}/calendar")
def get_calendar(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    cal = ensure_chat(db, chat_id)
    return cal.model_dump()


@router.put("/chats/{chat_id}/calendar")
def update_calendar(
    chat_id: str, config: CalendarConfig, db: Database = Depends(get_db)
) -> dict[str, Any]:
    ensure_chat(db, chat_id)
    config.auto_anchored = True
    with db.transaction() as conn:
        conn.execute(
            "UPDATE chats SET calendar_config=?, updated_at=? WHERE chat_id=?",
            (config.model_dump_json(), utc_now_iso(), chat_id),
        )
        conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))
    return {"ok": True, "calendar": config.model_dump()}


@router.get("/chats/{chat_id}/entities")
def list_entities(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    rows = db.read().execute(
        "SELECT entity_id, kind, canonical_name, version, active FROM entities WHERE chat_id=? ORDER BY canonical_name",
        (chat_id,),
    ).fetchall()
    out = []
    for r in rows:
        eid = r["entity_id"]
        st_rows = db.read().execute(
            "SELECT path, value, lock, layer FROM entity_state WHERE chat_id=? AND entity_id=?",
            (chat_id, eid),
        ).fetchall()
        al_rows = db.read().execute(
            "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
            (chat_id, eid),
        ).fetchall()
        out.append(
            {
                "entity_id": eid,
                "kind": r["kind"],
                "canonical_name": r["canonical_name"],
                "version": r["version"],
                "active": bool(r["active"]),
                "aliases": [a["alias_display"] for a in al_rows],
                "fields": [
                    {
                        "path": s["path"],
                        "value": json.loads(s["value"]),
                        "lock": s["lock"],
                        "layer": s["layer"],
                    }
                    for s in st_rows
                ],
            }
        )
    return {"entities": out}


@router.post("/chats/{chat_id}/entities")
def create_entity(
    chat_id: str, req: CreateEntityRequest, db: Database = Depends(get_db)
) -> dict[str, Any]:
    ensure_chat(db, chat_id)
    eid = req.entity_id or slugify_entity_id(req.canonical_name, req.kind)
    ops = [
        OpEnvelope(
            op="entity.create",
            entity=eid,
            kind=req.kind,
            canonical_name=req.canonical_name,
            aliases=req.aliases,
        )
    ]
    for path, meta in req.fields.items():
        ops.append(
            OpEnvelope(
                op="entity.field.set",
                entity=eid,
                path=path,
                value=meta.get("value"),
                lock=meta.get("lock", "none"),
                layer=meta.get("layer", "base"),
                expires_on=meta.get("expires_on", ""),
            )
        )
    res = commit_manual_ops(db, chat_id, ops, ord_val=next_manual_ord(db, chat_id))
    return {"entity_id": eid, **res}


@router.patch("/chats/{chat_id}/entities/{entity_id}")
def patch_entity(
    chat_id: str,
    entity_id: str,
    req: PatchEntityRequest,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    ensure_chat(db, chat_id)
    ops: list[OpEnvelope] = []

    if req.canonical_name is not None or req.kind is not None:
        ent_row = db.read().execute(
            "SELECT kind, canonical_name FROM entities WHERE chat_id=? AND entity_id=?",
            (chat_id, entity_id),
        ).fetchone()
        cur_aliases = [
            str(r["alias_display"])
            for r in db.read().execute(
                "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
                (chat_id, entity_id),
            ).fetchall()
        ]
        new_name = (
            req.canonical_name.strip()
            if req.canonical_name is not None and req.canonical_name.strip()
            else (str(ent_row["canonical_name"]) if ent_row else entity_id)
        )
        new_kind = (
            req.kind.strip()
            if req.kind is not None and req.kind.strip()
            else (str(ent_row["kind"]) if ent_row else "npc")
        )
        ops.append(
            OpEnvelope(
                op="entity.create",
                entity=entity_id,
                kind=new_kind,
                canonical_name=new_name,
                aliases=cur_aliases,
            )
        )

    for al in req.aliases_remove:
        if al.strip():
            ops.append(OpEnvelope(op="entity.alias.remove", entity=entity_id, alias=al.strip()))
    for al in req.aliases_add:
        if al.strip():
            ops.append(OpEnvelope(op="entity.alias.add", entity=entity_id, alias=al.strip()))
    for fd in req.fields_delete:
        p = str(fd.get("path", "")).strip()
        if p:
            ops.append(
                OpEnvelope(
                    op="entity.field.delete",
                    entity=entity_id,
                    path=p,
                    layer=str(fd.get("layer", "base")),
                )
            )
    for path, meta in req.fields.items():
        ops.append(
            OpEnvelope(
                op="entity.field.set",
                entity=entity_id,
                path=path,
                value=meta.get("value"),
                lock=meta.get("lock", "none"),
                layer=meta.get("layer", "base"),
                expires_on=meta.get("expires_on", ""),
            )
        )

    res: dict[str, Any] = {"applied": 0, "affected_targets": []}
    if ops:
        res = commit_manual_ops(db, chat_id, ops, ord_val=next_manual_ord(db, chat_id))

    if req.active is not None:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE entities SET active=? WHERE chat_id=? AND entity_id=?",
                (1 if req.active else 0, chat_id, entity_id),
            )
            conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))
    return {"entity_id": entity_id, **res}


@router.post("/chats/{chat_id}/ops/manual")
def apply_manual_ops(
    chat_id: str, req: ManualOpsRequest, db: Database = Depends(get_db)
) -> dict[str, Any]:
    """Commit deterministic user slash-command ops (/mem time, /mem set, /mem lock)."""
    cal = ensure_chat(db, chat_id)
    max_ord_row = db.read().execute(
        "SELECT COALESCE(MAX(ord), 0.0) AS m FROM messages WHERE chat_id=?", (chat_id,)
    ).fetchone()
    ord_val = float(max_ord_row["m"]) + 0.001 if max_ord_row else 1.0

    res = validate_and_insert_ops(
        db,
        chat_id,
        req.ops,
        source_uid="manual_cmd",
        source_hash=utc_now_iso(),
        ord_val=ord_val,
        source_kind="manual",
        cal_config=cal,
    )
    reproject_targets(db, chat_id, res["affected_targets"])
    return res


@router.post("/chats/{chat_id}/import/stmb")
def import_stmb_endpoint(
    chat_id: str, req: StmbImportRequest, db: Database = Depends(get_db)
) -> dict[str, Any]:
    """Import STMB World Info JSON into structured entities, hard locks, and P-Day trackers."""
    ensure_chat(db, chat_id)
    abs_min = req.current_abs_min
    if abs_min is None:
        clock_row = db.read().execute(
            "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,)
        ).fetchone()
        if clock_row:
            abs_min = int(json.loads(clock_row["value"])["abs_min"])
    return import_stmb_lorebook(db, chat_id, req.lorebook, current_abs_min=abs_min)


@router.post("/chats/{chat_id}/seed/card/prepare")
def seed_card_prepare_endpoint(
    chat_id: str,
    req: CardSeedPrepareRequest,
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    """Build a structured LLM request from an active character card, group list, or lorebook."""
    row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Chat not found")
    return build_card_seed_request(
        db,
        chat_id,
        req.card,
        model=req.model.strip() or "google/gemma-3n-e4b",
    )


@router.post("/chats/{chat_id}/seed/card/commit")
async def seed_card_commit_endpoint(
    chat_id: str,
    req: CardSeedCommitRequest,
    db: Database = Depends(get_db),
    embed_client: EmbeddingClient | None = Depends(get_embed),
) -> dict[str, Any]:
    """Parse LLM card-seed output and commit structural scaffold ops cleanly at ord=0.5."""
    row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Chat not found")
    try:
        res = await commit_card_seed_result(
            db,
            chat_id,
            req.raw_content,
            extractor_model=req.extractor_model,
            embed_client=embed_client,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid card seed JSON: {exc}")
    recorded_usage = None
    try:
        recorded_usage = record_token_usage(
            db,
            chat_id,
            source="card_seed",
            model=req.extractor_model,
            usage=req.usage,
            fallback_messages=req.prompt_messages,
            fallback_completion_text=req.raw_content,
        )
    except Exception:
        recorded_usage = None
    return {**res, "token_usage": recorded_usage}


@router.get("/chats/{chat_id}/visual/compile")
def compile_visual_endpoint(
    chat_id: str,
    entities: str = Query(..., description="Comma-separated entity_ids"),
    quality_prefix: str = Query(default=DEFAULT_QUALITY_PREFIX),
    scene_tags: str = Query(default=""),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    """Deterministically compile hybrid Qwen-0.6B image prompt from locked visual.* + attire.* + derived stages."""
    entity_ids = [e.strip() for e in entities.split(",") if e.strip()]
    if not entity_ids:
        raise HTTPException(status_code=400, detail="At least one entity_id is required")
    return compile_visual_prompt(
        db,
        chat_id,
        entity_ids,
        quality_prefix=quality_prefix,
        scene_tags=scene_tags,
    )


@router.post("/prefetch")
async def prefetch_endpoint(
    req: PrefetchRequest,
    db: Database = Depends(get_db),
    embed_client: EmbeddingClient | None = Depends(get_embed),
) -> dict[str, Any]:
    """Speculatively prefetch vector candidates and scene entities after AI reply finishes."""
    return await prefetch_memory(db, req, embed_client=embed_client)


@router.post("/lint")
async def lint_endpoint(
    req: LintRequest,
    db: Database = Depends(get_db),
    embed_client: EmbeddingClient | None = Depends(get_embed),
) -> dict[str, Any]:
    """Check an AI reply for calendar weekday drift, visual lock violations, and knowledge leaks."""
    return await lint_reply(db, req.chat_id, req.reply_text, embed_client=embed_client)


@router.get("/chats/{chat_id}/review")
def list_review_endpoint(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    """List pending_review ops awaiting user approval/rejection."""
    return {"items": list_review_ops(db, chat_id)}


@router.post("/chats/{chat_id}/review/{op_id}/approve")
def approve_review_endpoint(
    chat_id: str, op_id: int, db: Database = Depends(get_db)
) -> dict[str, Any]:
    """Approve a pending_review op and reproject its affected target."""
    try:
        res = approve_review_op(db, chat_id, op_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    reproject_targets(db, chat_id, [res["target"]])
    return res


@router.post("/chats/{chat_id}/review/{op_id}/reject")
def reject_review_endpoint(
    chat_id: str, op_id: int, db: Database = Depends(get_db)
) -> dict[str, Any]:
    """Reject a pending_review op."""
    try:
        return reject_review_op(db, chat_id, op_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chats/{chat_id}/visual/rewrite")
def rewrite_visual_endpoint(
    chat_id: str, req: VisualRewriteRequest, db: Database = Depends(get_db)
) -> dict[str, Any]:
    """Rewrite a <pic>/<image> prompt using locked visual.* + attire.* + P-Day rules."""
    chat_row = db.read().execute(
        "SELECT narrator_name FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    narrator = chat_row["narrator_name"] if chat_row else ""
    rows = db.read().execute(
        """
        SELECT e.entity_id, e.canonical_name, COALESCE(a.alias_display, e.canonical_name) AS alias_display
        FROM entities e
        LEFT JOIN entity_aliases a ON e.chat_id = a.chat_id AND e.entity_id = a.entity_id
        WHERE e.chat_id=? AND e.active=1
        """,
        (chat_id,),
    ).fetchall()
    resolver = AliasResolver(
        [(r["entity_id"], r["canonical_name"], r["alias_display"]) for r in rows],
        excluded_names=[narrator] if narrator else [],
    )
    return rewrite_image_tag_prompt(db, chat_id, req.raw_prompt, resolver)


@router.get("/extractor/prompt-default")
def get_default_extractor_prompt() -> dict[str, str]:
    """Return the built-in server extractor system prompt so clients can inspect or restore it."""
    return {"system_prompt": EXTRACTOR_SYSTEM_PROMPT}


@router.post("/chats/{chat_id}/jobs/retry-failed")
def retry_failed_jobs(chat_id: str, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Reset all failed extraction jobs for a chat back to pending with attempts=0."""
    with db.transaction() as conn:
        res = conn.execute(
            "UPDATE jobs SET status='pending', attempts=0, error='', claimed_at='' WHERE chat_id=? AND status='failed'",
            (chat_id,),
        )
    return {"ok": True, "chat_id": chat_id, "retried": int(res.rowcount)}


@router.post("/chats/{chat_id}/jobs/{job_id}/retry")
def retry_single_job(chat_id: str, job_id: int, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Reset one failed or claimed extraction job back to pending with attempts=0."""
    with db.transaction() as conn:
        res = conn.execute(
            """
            UPDATE jobs SET status='pending', attempts=0, error='', claimed_at=''
            WHERE chat_id=? AND job_id=? AND status IN ('failed', 'claimed')
            """,
            (chat_id, job_id),
        )
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Retryable job not found")
    return {"ok": True, "chat_id": chat_id, "job_id": job_id, "status": "pending"}


@router.post("/chats/{chat_id}/jobs/{job_id}/skip")
def skip_stuck_job(chat_id: str, job_id: int, db: Database = Depends(get_db)) -> dict[str, Any]:
    """Explicitly skip an unparseable extraction job and advance its settled chunk to extracted so Gapless Trim unblocks."""
    row = (
        db.read()
        .execute("SELECT job_id, payload FROM jobs WHERE chat_id=? AND job_id=?", (chat_id, job_id))
        .fetchone()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Job not found")

    try:
        payload = json.loads(row["payload"] or "{}")
    except Exception:
        payload = {}
    chunk_uids = [str(u) for u in (payload.get("chunk_uids") or []) if u]
    chunk_hashes = payload.get("chunk_hashes") or {}

    marked = 0
    with db.transaction() as conn:
        conn.execute(
            "UPDATE jobs SET status='done', error='skipped_by_user', claimed_at='' WHERE chat_id=? AND job_id=?",
            (chat_id, job_id),
        )
        for uid in chunk_uids:
            expected_hash = str(chunk_hashes.get(uid) or "")
            if expected_hash:
                cur = conn.execute(
                    """
                    UPDATE messages SET status='extracted'
                    WHERE chat_id=? AND uid=? AND content_hash=? AND status='settled'
                    """,
                    (chat_id, uid, expected_hash),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE messages SET status='extracted'
                    WHERE chat_id=? AND uid=? AND status='settled'
                    """,
                    (chat_id, uid),
                )
            marked += int(cur.rowcount)
        conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))

    return {"ok": True, "chat_id": chat_id, "job_id": job_id, "marked_extracted": marked}
