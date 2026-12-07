"""Chronicle Studio REST APIs: graph payload, chat listing, entity merge, and full CRUD."""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import AliasChoices, BaseModel, Field

from chronicle.core.embeddings import EmbeddingClient, index_pending_embeddings
from chronicle.core.manifest import ensure_chat
from chronicle.core.ops import OpEnvelope
from chronicle.core.studio import (
    build_chat_graph,
    build_trackers_snapshot,
    commit_manual_ops,
    delete_chat,
    get_studio_revision,
    list_chats,
    merge_entities,
    next_manual_ord,
)
from chronicle.db.database import Database

router = APIRouter(prefix="/v1", tags=["studio"])


def _get_db(request: Request) -> Database:
    return request.app.state.db


def _get_embed(request: Request) -> EmbeddingClient | None:
    return request.app.state.embed_client


async def _try_embed(
    db: Database, chat_id: str, embed_client: EmbeddingClient | None
) -> int:
    if embed_client is None:
        return 0
    try:
        return await index_pending_embeddings(db, chat_id, embed_client)
    except Exception:
        return 0


class MergeEntitiesRequest(BaseModel):
    source_entity_id: str
    target_entity_id: str


class EpisodeCreateRequest(BaseModel):
    episode_id: str = ""
    summary_en: str
    keywords: list[str] | str = Field(
        default_factory=list,
        validation_alias=AliasChoices("keywords", "keywords_id"),
    )
    quotes: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    witnesses: list[str] = Field(default_factory=list)
    location_id: str = ""
    ig_time: str = ""
    visibility: Literal["public", "private"] = "public"
    importance: int = Field(default=3, ge=1, le=5)
    ord_from: float | None = None
    ord_to: float | None = None


class EpisodePatchRequest(BaseModel):
    summary_en: str | None = None
    keywords: list[str] | str | None = Field(
        default=None,
        validation_alias=AliasChoices("keywords", "keywords_id"),
    )
    quotes: list[str] | None = None
    entities: list[str] | None = None
    witnesses: list[str] | None = None
    location_id: str | None = None
    ig_time: str | None = None
    visibility: Literal["public", "private"] | None = None
    importance: int | None = Field(default=None, ge=1, le=5)
    ord_from: float | None = None
    ord_to: float | None = None


class FactCreateRequest(BaseModel):
    fact_id: str = ""
    statement_en: str
    truth: Literal["true", "false", "unknown"] = "true"
    secrecy: Literal["public", "restricted", "secret"] = "public"
    subjects: list[str] = Field(default_factory=list)
    knowers: list[str] = Field(default_factory=list)
    unaware: list[str] = Field(default_factory=list)


class FactPatchRequest(BaseModel):
    statement_en: str | None = None
    truth: Literal["true", "false", "unknown"] | None = None
    secrecy: Literal["public", "restricted", "secret"] | None = None
    subjects: list[str] | None = None
    knowers: list[str] | None = None
    unaware: list[str] | None = None


class UpsertKnowledgeRequest(BaseModel):
    entity_id: str
    fact_id: str
    stance: Literal["knows", "suspects", "believes_false", "unaware"]
    via: str = "manual"


class UpsertRelationRequest(BaseModel):
    a: str
    b: str
    metric: str = "trust"
    value: float = Field(ge=-100.0, le=100.0)
    reason: str = ""


class ThreadCreateRequest(BaseModel):
    thread_id: str = ""
    text_en: str
    entities: list[str] = Field(default_factory=list)
    due_ig_time: str = ""
    status: Literal["open", "resolved", "dropped"] = "open"


class ThreadPatchRequest(BaseModel):
    text_en: str | None = None
    entities: list[str] | None = None
    due_ig_time: str | None = None
    status: Literal["open", "resolved", "dropped"] | None = None


class UpsertTrackerRequest(BaseModel):
    value: Any = None
    ig_time: str = ""
    abs_min: int | None = None


@router.get("/chats")
def get_chats(db: Database = Depends(_get_db)) -> dict[str, Any]:
    """List all chats with entity/episode/fact/review counts and clock."""
    return {"chats": list_chats(db)}


@router.get("/studio/revision")
def get_studio_revision_endpoint(
    chat_id: str = Query(default="", description="Optional active chat_id"),
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Return lightweight revision hashes for smart live polling in Chronicle Studio."""
    return get_studio_revision(db, chat_id)


@router.delete("/chats/{chat_id}")
def delete_chat_endpoint(
    chat_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Permanently delete a chat and all its memory/graph records."""
    try:
        return delete_chat(db, chat_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/chats/{chat_id}/graph")
def get_chat_graph(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    """Return full Obsidian-style knowledge graph nodes, edges, and chat telemetry."""
    try:
        return build_chat_graph(db, chat_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/chats/{chat_id}/ops")
def list_ops_history(
    chat_id: str,
    target: str = Query(default="", description="Exact target or trailing * prefix"),
    entity_id: str = Query(default="", description="Filter ops touching this entity_id"),
    limit: int = Query(default=60, ge=1, le=300),
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Inspect event-sourced op provenance and manual edit audit trail."""
    clauses = ["chat_id=?"]
    params: list[Any] = [chat_id]
    if target.strip():
        t = target.strip()
        if t.endswith("*"):
            clauses.append("target LIKE ?")
            params.append(t[:-1] + "%")
        else:
            clauses.append("target=?")
            params.append(t)
    elif entity_id.strip():
        eid = entity_id.strip()
        clauses.append("(target=? OR target=? OR target LIKE ? OR target LIKE ? OR target LIKE ?)")
        params.extend(
            [
                f"entity:{eid}",
                f"alias:{eid}",
                f"field:{eid}:%",
                f"know:{eid}:%",
                f"rel:{eid}:%",
            ]
        )

    where_sql = " AND ".join(clauses)
    rows = db.read().execute(
        f"""
        SELECT op_id, ord, source_uid, source_kind, op_type, target,
               payload, evidence_quote, status, review_reason, extractor_model, created_at
        FROM ops WHERE {where_sql}
        ORDER BY op_id DESC LIMIT ?
        """,
        (*params, limit),
    ).fetchall()
    return {
        "ops": [
            {
                "op_id": int(r["op_id"]),
                "ord": float(r["ord"]),
                "source_uid": r["source_uid"],
                "source_kind": r["source_kind"],
                "op_type": r["op_type"],
                "target": r["target"],
                "payload": json.loads(r["payload"]),
                "evidence_quote": r["evidence_quote"],
                "status": r["status"],
                "review_reason": r["review_reason"],
                "extractor_model": r["extractor_model"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    }


@router.delete("/chats/{chat_id}/entities/{entity_id}")
def delete_entity(
    chat_id: str, entity_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Soft-delete an entity via event-sourced manual entity.delete op."""
    exists = db.read().execute(
        "SELECT 1 FROM entities WHERE chat_id=? AND entity_id=?", (chat_id, entity_id)
    ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail=f"Entity '{entity_id}' not found")
    res = commit_manual_ops(
        db,
        chat_id,
        [OpEnvelope(op="entity.delete", entity=entity_id, reason="deleted via studio")],
    )
    return {"deleted": True, "entity_id": entity_id, **res}


@router.post("/chats/{chat_id}/entities/merge")
def merge_entities_endpoint(
    chat_id: str, req: MergeEntitiesRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Merge duplicate entity (source) into canonical target entity."""
    try:
        return merge_entities(db, chat_id, req.source_entity_id, req.target_entity_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/chats/{chat_id}/episodes")
def list_episodes(
    chat_id: str,
    q: str = Query(default=""),
    order: Literal["asc", "desc"] = Query(default="desc"),
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """List active episodes in chronological order with optional text filtering."""
    dir_sql = "ASC" if order == "asc" else "DESC"
    rows = db.read().execute(
        f"SELECT * FROM episodes WHERE chat_id=? AND status='active' ORDER BY ord_from {dir_sql}, episode_id {dir_sql}",
        (chat_id,),
    ).fetchall()
    q_low = q.strip().lower()
    items: list[dict[str, Any]] = []
    for r in rows:
        item = {
            "episode_id": str(r["episode_id"]),
            "ord_from": float(r["ord_from"]),
            "ord_to": float(r["ord_to"]),
            "source_uids": json.loads(r["source_uids"] or "[]"),
            "ig_time": str(r["ig_time"] or ""),
            "location_id": str(r["location_id"] or ""),
            "summary_en": str(r["summary_en"]),
            "keywords": str(r["keywords"] or ""),
            "quotes": json.loads(r["quotes"] or "[]"),
            "entities": json.loads(r["entities"] or "[]"),
            "witnesses": json.loads(r["witnesses"] or "[]"),
            "visibility": str(r["visibility"]),
            "importance": int(r["importance"]),
            "source_op": r["source_op"],
        }
        if q_low:
            hay = " ".join(
                [
                    item["summary_en"],
                    item["keywords"],
                    item["ig_time"],
                    item["location_id"],
                    " ".join(item["entities"]),
                    " ".join(item["quotes"]),
                ]
            ).lower()
            if q_low not in hay:
                continue
        items.append(item)
    return {"episodes": items}


@router.post("/chats/{chat_id}/episodes")
async def create_episode(
    chat_id: str,
    req: EpisodeCreateRequest,
    db: Database = Depends(_get_db),
    embed_client: EmbeddingClient | None = Depends(_get_embed),
) -> dict[str, Any]:
    """Create a manual episode node and update FTS/vector index."""
    ep_id = req.episode_id.strip() or f"ep_manual_{uuid.uuid4().hex[:10]}"
    manual_ord = next_manual_ord(db, chat_id)
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="episode.add",
                episode_id=ep_id,
                ord_from=req.ord_from if req.ord_from is not None else manual_ord,
                ord_to=req.ord_to if req.ord_to is not None else manual_ord,
                source_uids=[],
                ig_time=req.ig_time,
                location=req.location_id,
                summary_en=req.summary_en,
                keywords=req.keywords,
                quotes=req.quotes,
                entities=req.entities,
                witnesses=req.witnesses,
                visibility=req.visibility,
                importance=req.importance,
            )
        ],
        ord_val=manual_ord,
    )
    embedded = await _try_embed(db, chat_id, embed_client)
    return {"episode_id": ep_id, "embedded": embedded, **res}


@router.patch("/chats/{chat_id}/episodes/{episode_id}")
async def patch_episode(
    chat_id: str,
    episode_id: str,
    req: EpisodePatchRequest,
    db: Database = Depends(_get_db),
    embed_client: EmbeddingClient | None = Depends(_get_embed),
) -> dict[str, Any]:
    """Edit an existing episode (spelling, summary, date, witnesses, entities) via manual override."""
    row = db.read().execute(
        "SELECT * FROM episodes WHERE chat_id=? AND episode_id=? AND status='active'",
        (chat_id, episode_id),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Episode '{episode_id}' not found")

    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="episode.add",
                episode_id=episode_id,
                ord_from=req.ord_from if req.ord_from is not None else float(row["ord_from"]),
                ord_to=req.ord_to if req.ord_to is not None else float(row["ord_to"]),
                source_uids=json.loads(row["source_uids"] or "[]"),
                ig_time=req.ig_time if req.ig_time is not None else str(row["ig_time"] or ""),
                location=req.location_id if req.location_id is not None else str(row["location_id"] or ""),
                summary_en=req.summary_en if req.summary_en is not None else str(row["summary_en"]),
                keywords=req.keywords if req.keywords is not None else str(row["keywords"] or ""),
                quotes=req.quotes if req.quotes is not None else json.loads(row["quotes"] or "[]"),
                entities=req.entities if req.entities is not None else json.loads(row["entities"] or "[]"),
                witnesses=req.witnesses if req.witnesses is not None else json.loads(row["witnesses"] or "[]"),
                visibility=req.visibility if req.visibility is not None else str(row["visibility"]),
                importance=req.importance if req.importance is not None else int(row["importance"]),
            )
        ],
    )
    # Remove any outdated vector before attempting re-embed so stale vectors never persist offline
    with db.transaction() as conn:
        conn.execute(
            "DELETE FROM embeddings WHERE chat_id=? AND item_type='episode' AND ref_id=?",
            (chat_id, episode_id),
        )
    embedded = await _try_embed(db, chat_id, embed_client)
    return {"episode_id": episode_id, "embedded": embedded, **res}


@router.delete("/chats/{chat_id}/episodes/{episode_id}")
def delete_episode(
    chat_id: str, episode_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Delete an episode via event-sourced episode.delete op (cleans FTS & embeddings)."""
    exists = db.read().execute(
        "SELECT 1 FROM episodes WHERE chat_id=? AND episode_id=? AND status='active'",
        (chat_id, episode_id),
    ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail=f"Episode '{episode_id}' not found")
    res = commit_manual_ops(
        db,
        chat_id,
        [OpEnvelope(op="episode.delete", episode_id=episode_id, reason="deleted via studio")],
    )
    return {"deleted": True, "episode_id": episode_id, **res}


@router.get("/chats/{chat_id}/facts")
def list_facts(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    """List active facts/secrets with per-entity knowledge stances."""
    know_rows = db.read().execute(
        "SELECT entity_id, fact_id, stance, via, ord FROM knowledge WHERE chat_id=?",
        (chat_id,),
    ).fetchall()
    stances_map: dict[str, dict[str, Any]] = {}
    for k in know_rows:
        stances_map.setdefault(str(k["fact_id"]), {})[str(k["entity_id"])] = {
            "stance": str(k["stance"]),
            "via": str(k["via"]),
            "ord": float(k["ord"]),
        }
    rows = db.read().execute(
        "SELECT * FROM facts WHERE chat_id=? AND status='active' ORDER BY rowid DESC",
        (chat_id,),
    ).fetchall()
    return {
        "facts": [
            {
                "fact_id": str(r["fact_id"]),
                "statement_en": str(r["statement_en"]),
                "truth": str(r["truth"]),
                "secrecy": str(r["secrecy"]),
                "subjects": json.loads(r["subjects"] or "[]"),
                "knowers": json.loads(r["knowers"] or "[]"),
                "unaware": json.loads(r["unaware"] or "[]"),
                "stances": stances_map.get(str(r["fact_id"]), {}),
            }
            for r in rows
        ]
    }


@router.post("/chats/{chat_id}/facts")
async def create_fact(
    chat_id: str,
    req: FactCreateRequest,
    db: Database = Depends(_get_db),
    embed_client: EmbeddingClient | None = Depends(_get_embed),
) -> dict[str, Any]:
    """Create a manual fact/secret and update vector index."""
    fid = req.fact_id.strip() or f"fact_manual_{uuid.uuid4().hex[:10]}"
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="fact.add",
                fact_id=fid,
                statement_en=req.statement_en,
                truth=req.truth,
                secrecy=req.secrecy,
                subjects=req.subjects,
                knowers=req.knowers,
                unaware=req.unaware,
            )
        ],
    )
    embedded = await _try_embed(db, chat_id, embed_client)
    return {"fact_id": fid, "embedded": embedded, **res}


@router.patch("/chats/{chat_id}/facts/{fact_id}")
async def patch_fact(
    chat_id: str,
    fact_id: str,
    req: FactPatchRequest,
    db: Database = Depends(_get_db),
    embed_client: EmbeddingClient | None = Depends(_get_embed),
) -> dict[str, Any]:
    """Edit an existing fact/secret statement, truth, secrecy, subjects, or seeds."""
    row = db.read().execute(
        "SELECT * FROM facts WHERE chat_id=? AND fact_id=? AND status='active'",
        (chat_id, fact_id),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found")

    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="fact.add",
                fact_id=fact_id,
                statement_en=req.statement_en if req.statement_en is not None else str(row["statement_en"]),
                truth=req.truth if req.truth is not None else str(row["truth"]),
                secrecy=req.secrecy if req.secrecy is not None else str(row["secrecy"]),
                subjects=req.subjects if req.subjects is not None else json.loads(row["subjects"] or "[]"),
                knowers=req.knowers if req.knowers is not None else json.loads(row["knowers"] or "[]"),
                unaware=req.unaware if req.unaware is not None else json.loads(row["unaware"] or "[]"),
            )
        ],
    )
    with db.transaction() as conn:
        conn.execute(
            "DELETE FROM embeddings WHERE chat_id=? AND item_type='fact' AND ref_id=?",
            (chat_id, fact_id),
        )
    embedded = await _try_embed(db, chat_id, embed_client)
    return {"fact_id": fact_id, "embedded": embedded, **res}


@router.delete("/chats/{chat_id}/facts/{fact_id}")
def delete_fact(
    chat_id: str, fact_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Delete a fact via event-sourced fact.delete op."""
    exists = db.read().execute(
        "SELECT 1 FROM facts WHERE chat_id=? AND fact_id=? AND status='active'",
        (chat_id, fact_id),
    ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found")
    res = commit_manual_ops(
        db,
        chat_id,
        [OpEnvelope(op="fact.delete", fact_id=fact_id, reason="deleted via studio")],
    )
    return {"deleted": True, "fact_id": fact_id, **res}


@router.put("/chats/{chat_id}/knowledge")
def upsert_knowledge(
    chat_id: str, req: UpsertKnowledgeRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Set an entity's knowledge stance (knows, suspects, believes_false, unaware) on a fact."""
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="knowledge.set",
                entity=req.entity_id,
                fact=req.fact_id,
                stance=req.stance,
                via=req.via,
            )
        ],
    )
    return {"entity_id": req.entity_id, "fact_id": req.fact_id, "stance": req.stance, **res}


@router.get("/chats/{chat_id}/relations")
def list_relations(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    """List all directed entity relations."""
    rows = db.read().execute(
        "SELECT a, b, metric, value, last_reason, updated_ord FROM relations WHERE chat_id=? ORDER BY updated_ord DESC",
        (chat_id,),
    ).fetchall()
    return {
        "relations": [
            {
                "a": str(r["a"]),
                "b": str(r["b"]),
                "metric": str(r["metric"]),
                "value": float(r["value"]),
                "reason": str(r["last_reason"] or ""),
                "updated_ord": float(r["updated_ord"]),
            }
            for r in rows
        ]
    }


@router.put("/chats/{chat_id}/relations")
def upsert_relation(
    chat_id: str, req: UpsertRelationRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Directly set a directed relation score and reason via manual relation.set op."""
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="relation.set",
                a=req.a,
                b=req.b,
                metric=req.metric.strip() or "trust",
                value=req.value,
                reason=req.reason,
                deleted=False,
            )
        ],
    )
    return {"a": req.a, "b": req.b, "metric": req.metric, "value": req.value, **res}


@router.delete("/chats/{chat_id}/relations")
def delete_relation(
    chat_id: str,
    a: str = Query(...),
    b: str = Query(...),
    metric: str = Query(...),
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Delete a directed relation via manual relation.set(deleted=True)."""
    exists = db.read().execute(
        "SELECT 1 FROM relations WHERE chat_id=? AND a=? AND b=? AND metric=?",
        (chat_id, a, b, metric),
    ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail="Relation not found")
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="relation.set",
                a=a,
                b=b,
                metric=metric,
                deleted=True,
                reason="deleted via studio",
            )
        ],
    )
    return {"deleted": True, "a": a, "b": b, "metric": metric, **res}


@router.get("/chats/{chat_id}/threads")
def list_threads(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    """List all plot threads / quests."""
    rows = db.read().execute(
        "SELECT * FROM threads WHERE chat_id=? ORDER BY status ASC, due_abs_min ASC, rowid DESC",
        (chat_id,),
    ).fetchall()
    return {
        "threads": [
            {
                "thread_id": str(r["thread_id"]),
                "text_en": str(r["text_en"]),
                "entities": json.loads(r["entities"] or "[]"),
                "due_ig_time": str(r["due_ig_time"] or ""),
                "due_abs_min": r["due_abs_min"],
                "status": str(r["status"]),
            }
            for r in rows
        ]
    }


@router.post("/chats/{chat_id}/threads")
def create_thread(
    chat_id: str, req: ThreadCreateRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Create a manual plot thread / quest."""
    tid = req.thread_id.strip() or f"thr_manual_{uuid.uuid4().hex[:10]}"
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="thread.upsert",
                thread_id=tid,
                text_en=req.text_en,
                entities=req.entities,
                due_ig_time=req.due_ig_time,
                status=req.status,
            )
        ],
    )
    return {"thread_id": tid, **res}


@router.patch("/chats/{chat_id}/threads/{thread_id}")
def patch_thread(
    chat_id: str,
    thread_id: str,
    req: ThreadPatchRequest,
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Edit an existing plot thread / quest."""
    row = db.read().execute(
        "SELECT * FROM threads WHERE chat_id=? AND thread_id=?", (chat_id, thread_id)
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")
    res = commit_manual_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="thread.upsert",
                thread_id=thread_id,
                text_en=req.text_en if req.text_en is not None else str(row["text_en"]),
                entities=req.entities if req.entities is not None else json.loads(row["entities"] or "[]"),
                due_ig_time=req.due_ig_time if req.due_ig_time is not None else str(row["due_ig_time"] or ""),
                status=req.status if req.status is not None else str(row["status"]),
            )
        ],
    )
    return {"thread_id": thread_id, **res}


@router.delete("/chats/{chat_id}/threads/{thread_id}")
def delete_thread(
    chat_id: str, thread_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Delete a plot thread via manual thread.delete op."""
    exists = db.read().execute(
        "SELECT 1 FROM threads WHERE chat_id=? AND thread_id=?", (chat_id, thread_id)
    ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")
    res = commit_manual_ops(
        db,
        chat_id,
        [OpEnvelope(op="thread.delete", thread_id=thread_id)],
    )
    return {"deleted": True, "thread_id": thread_id, **res}


@router.get("/chats/{chat_id}/trackers")
def get_trackers(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    """Return formatted clock, scene, derived P-Day/cycle metrics, and raw trackers."""
    try:
        return build_trackers_snapshot(db, chat_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.put("/chats/{chat_id}/trackers/{key}")
def upsert_tracker(
    chat_id: str,
    key: str,
    req: UpsertTrackerRequest,
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Set world clock, scene state, or arbitrary tracker (e.g., preg.*, cycle.*, loc.*)."""
    k = key.strip()
    if not k:
        raise HTTPException(status_code=400, detail="Tracker key cannot be empty")
    ensure_chat(db, chat_id)

    if k == "clock":
        ig_t = req.ig_time.strip()
        abs_m = req.abs_min
        if not ig_t and isinstance(req.value, str):
            ig_t = req.value.strip()
        elif isinstance(req.value, dict):
            ig_t = ig_t or str(req.value.get("ig_time", "") or "")
            if abs_m is None and req.value.get("abs_min") is not None:
                abs_m = int(req.value["abs_min"])
        res = commit_manual_ops(
            db,
            chat_id,
            [OpEnvelope(op="time.set", ig_time=ig_t, abs_min=abs_m)],
        )
        if res["rejected"] > 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid ig_time format. Use 'YYYY-MM-DD HH:MM' or 'Month D, YYYY HH:MM'.",
            )
    elif k == "scene":
        val = req.value if isinstance(req.value, dict) else {}
        res = commit_manual_ops(
            db,
            chat_id,
            [
                OpEnvelope(
                    op="scene.set",
                    location_id=str(val.get("location_id", "")),
                    location_name=str(val.get("location_name", "")),
                    present_entities=[str(e) for e in val.get("present_entities", [])],
                    weather=str(val.get("weather", "")),
                )
            ],
        )
    else:
        res = commit_manual_ops(
            db,
            chat_id,
            [OpEnvelope(op="tracker.set", key=k, value=req.value)],
        )
    snap = build_trackers_snapshot(db, chat_id)
    return {"key": k, **res, **snap}


@router.delete("/chats/{chat_id}/trackers/{key}")
def delete_tracker(
    chat_id: str, key: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    """Delete a tracker via manual tracker.delete op."""
    exists = db.read().execute(
        "SELECT 1 FROM trackers WHERE chat_id=? AND key=?", (chat_id, key)
    ).fetchone()
    if not exists:
        raise HTTPException(status_code=404, detail=f"Tracker '{key}' not found")
    res = commit_manual_ops(db, chat_id, [OpEnvelope(op="tracker.delete", key=key)])
    return {"deleted": True, "key": key, **res}
