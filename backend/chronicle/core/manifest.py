"""Manifest reconciliation: settled-window, provenance rollback/reactivation, GFX harvest, and chunk job queueing."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from chronicle.core.alias import AliasResolver
from chronicle.core.branching import fork_chat_from_parent
from chronicle.core.calendar import (
    CalendarConfig,
    adopt_unknown_month,
    auto_anchor_calendar,
    default_generic_calendar,
)
from chronicle.core.extractor_prompt import build_extraction_job_payload
from chronicle.core.harvester import (
    extract_image_prompt_blocks,
    harvest_message,
    is_ooc_utility_reply,
    is_utility_ooc_only,
    parse_character_visual_from_prompt,
    strip_gfx,
    strip_utility_ooc_and_images,
)
from chronicle.core.knowledge import extract_restricted_knowledge_ops
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.db.database import Database, utc_now_iso


class ManifestItem(BaseModel):
    """Single message metadata sent by client during /sync."""

    uid: str
    ord: float
    role: Literal["user", "char", "system"]
    is_system: bool = False
    content_hash: str
    content: str = ""
    send_date: str = ""


class SyncRequest(BaseModel):
    """Payload for POST /v1/sync supporting fast-tail and full-manifest modes."""

    chat_id: str
    st_chat_file: str = ""
    character_key: str = ""
    narrator_name: str = ""
    user_name: str = "{{user}}"
    mode: Literal["full", "tail"] = "full"
    total_count: int | None = None
    rolling_hash: str = ""
    messages: list[ManifestItem] = Field(default_factory=list)
    settled_lag: int = 1
    chunk_size: int = 8
    enqueue_extraction: bool = True
    run_harvester: bool = True


def compute_rolling_hash(uid_hash_pairs: list[tuple[str, str]]) -> str:
    """Compute a deterministic rolling hash over ordered (uid, content_hash) pairs."""
    h = hashlib.sha1()
    for uid, ch in uid_hash_pairs:
        h.update(f"{uid}:{ch}\n".encode("utf-8"))
    return h.hexdigest()


def ensure_chat(
    db: Database,
    chat_id: str,
    *,
    st_chat_file: str = "",
    character_key: str = "",
    narrator_name: str = "",
    user_name: str = "{{user}}",
) -> CalendarConfig:
    """Create chat row if missing, returning its CalendarConfig."""
    row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    now = utc_now_iso()
    if row:
        with db.transaction() as conn:
            conn.execute(
                """
                UPDATE chats SET
                    st_chat_file = CASE WHEN ? != '' THEN ? ELSE st_chat_file END,
                    character_key = CASE WHEN ? != '' THEN ? ELSE character_key END,
                    narrator_name = CASE WHEN ? != '' THEN ? ELSE narrator_name END,
                    user_name = CASE WHEN ? != '' THEN ? ELSE user_name END,
                    updated_at = ?
                WHERE chat_id=?
                """,
                (
                    st_chat_file,
                    st_chat_file,
                    character_key,
                    character_key,
                    narrator_name,
                    narrator_name,
                    user_name,
                    user_name,
                    now,
                    chat_id,
                ),
            )
        raw_cal = json.loads(row["calendar_config"] or "{}")
        return CalendarConfig.model_validate(raw_cal) if raw_cal else default_generic_calendar()

    cal = default_generic_calendar()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO chats (
                chat_id, st_chat_file, character_key, narrator_name, user_name,
                calendar_config, visual_rules, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, '[]', ?, ?)
            """,
            (
                chat_id,
                st_chat_file,
                character_key,
                narrator_name,
                user_name,
                cal.model_dump_json(),
                now,
                now,
            ),
        )
    return cal


def ensure_player_entity(db: Database, chat_id: str) -> str | None:
    """Auto-create a generic 'player' (kind='user') entity once per chat unless already present or deleted."""
    conn = db.read()
    existing = conn.execute(
        "SELECT entity_id FROM entities WHERE chat_id=? AND kind='user' AND active=1 LIMIT 1",
        (chat_id,),
    ).fetchone()
    if existing:
        return str(existing["entity_id"])

    prior = conn.execute(
        "SELECT 1 FROM ops WHERE chat_id=? AND target='entity:player' AND status='applied' LIMIT 1",
        (chat_id,),
    ).fetchone()
    if prior:
        return None

    res = validate_and_insert_ops(
        db,
        chat_id,
        [
            OpEnvelope(
                op="entity.create",
                entity="player",
                kind="user",
                canonical_name="Player",
                aliases=["player", "user"],
            )
        ],
        source_uid="system_init",
        source_hash="system_init",
        ord_val=0.0,
        source_kind="import",
    )
    if res["affected_targets"]:
        reproject_targets(db, chat_id, res["affected_targets"])
    return "player"


def _load_alias_resolver(db: Database, chat_id: str) -> AliasResolver:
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
    entries = [(r["entity_id"], r["canonical_name"], r["alias_display"]) for r in rows]
    return AliasResolver(entries, excluded_names=[narrator] if narrator else [])


def _preceding_msg_is_utility_ooc(conn, chat_id: str, ord_val: float) -> bool:
    row = conn.execute(
        "SELECT role, content FROM messages WHERE chat_id=? AND status != 'orphaned' AND ord < ? ORDER BY ord DESC LIMIT 1",
        (chat_id, ord_val),
    ).fetchone()
    return bool(row and row["role"] == "user" and is_utility_ooc_only(str(row["content"] or "")))


def reconcile_manifest(db: Database, req: SyncRequest) -> dict[str, Any]:
    """Reconcile client chat manifest against SQLite state, handling deletes, edits, swipes, harvest, and jobs."""
    cal = ensure_chat(
        db,
        req.chat_id,
        st_chat_file=req.st_chat_file,
        character_key=req.character_key,
        narrator_name=req.narrator_name,
        user_name=req.user_name,
    )

    # Check fast-tail mode consistency
    existing_active = db.read().execute(
        """
        SELECT uid, ord, content_hash, status FROM messages
        WHERE chat_id=? AND status != 'orphaned'
        ORDER BY ord ASC
        """,
        (req.chat_id,),
    ).fetchall()
    existing_map = {r["uid"]: dict(r) for r in existing_active}

    if req.mode == "tail":
        # Merge incoming tail over DB head and verify count + rolling hash if supplied
        incoming_map = {m.uid: m for m in req.messages}
        if not existing_active and req.messages:
            return {"need_full_manifest": True, "reason": "empty_server_state"}

        if req.total_count is not None and req.rolling_hash:
            merged = dict(existing_map)
            for m in req.messages:
                merged[m.uid] = {"uid": m.uid, "ord": m.ord, "content_hash": m.content_hash}
            ordered = sorted(merged.values(), key=lambda x: float(x["ord"]))
            if len(ordered) != req.total_count:
                return {"need_full_manifest": True, "reason": "count_mismatch"}
            calc_hash = compute_rolling_hash([(x["uid"], x["content_hash"]) for x in ordered])
            if calc_hash != req.rolling_hash:
                return {"need_full_manifest": True, "reason": "rolling_hash_mismatch"}

    # Branch detection & automatic Copy-on-Write (CoW) fork when new chat shares parent prefix UIDs
    incoming_uids = [m.uid for m in req.messages]
    branch_detected = False
    branch_forked = False
    fork_info: dict[str, Any] = {}
    foreign_chat_id = ""
    if incoming_uids:
        placeholders = ",".join("?" for _ in incoming_uids[:50])
        foreign = db.read().execute(
            f"SELECT chat_id FROM messages WHERE uid IN ({placeholders}) AND chat_id != ? LIMIT 1",
            (*incoming_uids[:50], req.chat_id),
        ).fetchone()
        if foreign:
            branch_detected = True
            foreign_chat_id = str(foreign["chat_id"])
            if not existing_active:
                parent_msgs = {
                    r["uid"]: (float(r["ord"]), str(r["content_hash"]))
                    for r in db.read()
                    .execute(
                        "SELECT uid, ord, content_hash FROM messages WHERE chat_id=? AND status != 'orphaned'",
                        (foreign_chat_id,),
                    )
                    .fetchall()
                }
                fork_ord = 0.0
                for m in sorted(req.messages, key=lambda x: x.ord):
                    pm = parent_msgs.get(m.uid)
                    if pm and pm[1] == m.content_hash:
                        fork_ord = max(fork_ord, pm[0])
                    elif fork_ord > 0:
                        break
                if fork_ord > 0:
                    fork_info = fork_chat_from_parent(
                        db,
                        foreign_chat_id,
                        req.chat_id,
                        fork_ord,
                        st_chat_file=req.st_chat_file,
                        character_key=req.character_key,
                    )
                    branch_forked = True
                    existing_active = db.read().execute(
                        """
                        SELECT uid, ord, content_hash, status FROM messages
                        WHERE chat_id=? AND status != 'orphaned'
                        ORDER BY ord ASC
                        """,
                        (req.chat_id,),
                    ).fetchall()
                    existing_map = {r["uid"]: dict(r) for r in existing_active}
                    cal = ensure_chat(db, req.chat_id)

    ensure_player_entity(db, req.chat_id)

    # Determine settled cutoff: messages strictly before the last `settled_lag` user messages
    ordered_incoming = sorted(req.messages, key=lambda m: m.ord)
    user_ords = [m.ord for m in ordered_incoming if m.role == "user"]
    if req.settled_lag <= 0 or not user_ords:
        settled_cutoff_ord = float("inf") if req.settled_lag == 0 else -1.0
    elif len(user_ords) >= req.settled_lag:
        settled_cutoff_ord = user_ords[-req.settled_lag]
    else:
        settled_cutoff_ord = -1.0

    affected_targets: set[str] = set()
    invalidated_ops = 0
    reactivated_ops = 0
    orphaned_count = 0
    newly_settled: list[ManifestItem] = []

    with db.transaction() as conn:
        cut_surviving_uids: set[str] = set()
        if req.mode == "full":
            incoming_set = set(incoming_uids)
            deleted_uids: set[str] = set()
            for old_uid, old_row in existing_map.items():
                if old_uid not in incoming_set:
                    deleted_uids.add(old_uid)
                    conn.execute(
                        "UPDATE messages SET status='orphaned' WHERE chat_id=? AND uid=?",
                        (req.chat_id, old_uid),
                    )
                    orphaned_count += 1
                    # Invalidate applied + pending_review ops sourced from deleted message
                    op_rows = conn.execute(
                        """
                        SELECT op_id, target, status FROM ops
                        WHERE chat_id=? AND source_uid=? AND status IN ('applied', 'pending_review')
                        """,
                        (req.chat_id, old_uid),
                    ).fetchall()
                    if op_rows:
                        conn.execute(
                            """
                            UPDATE ops SET status='invalidated', review_reason='source_deleted'
                            WHERE chat_id=? AND source_uid=? AND status IN ('applied', 'pending_review')
                            """,
                            (req.chat_id, old_uid),
                        )
                        for r in op_rows:
                            if r["status"] == "applied":
                                invalidated_ops += 1
                                affected_targets.add(r["target"])

            if deleted_uids:
                max_remaining_ord = max((m.ord for m in ordered_incoming), default=0.0)
                # Invalidate boundary-chunk ops whose ord lies above the surviving timeline tip
                tail_ops = conn.execute(
                    """
                    SELECT op_id, target, status FROM ops
                    WHERE chat_id=? AND source_kind IN ('extract', 'harvest')
                      AND ord > ? AND status IN ('applied', 'pending_review')
                    """,
                    (req.chat_id, max_remaining_ord),
                ).fetchall()
                if tail_ops:
                    conn.execute(
                        """
                        UPDATE ops SET status='invalidated', review_reason='source_deleted'
                        WHERE chat_id=? AND source_kind IN ('extract', 'harvest')
                          AND ord > ? AND status IN ('applied', 'pending_review')
                        """,
                        (req.chat_id, max_remaining_ord),
                    )
                    for r in tail_ops:
                        if r["status"] == "applied":
                            invalidated_ops += 1
                            affected_targets.add(r["target"])

                # Delete stale pending jobs and mark surviving cut-chunk UIDs for clean re-extraction
                job_rows = conn.execute(
                    "SELECT job_id, status, payload FROM jobs WHERE chat_id=? AND status IN ('pending', 'done')",
                    (req.chat_id,),
                ).fetchall()
                for jr in job_rows:
                    try:
                        c_uids = set(json.loads(jr["payload"]).get("chunk_uids", []))
                    except Exception:
                        c_uids = set()
                    if c_uids & deleted_uids:
                        if jr["status"] == "pending":
                            conn.execute("DELETE FROM jobs WHERE job_id=?", (jr["job_id"],))
                        cut_surviving_uids.update(c_uids & incoming_set)

        for m in ordered_incoming:
            prev = conn.execute(
                "SELECT content_hash, status FROM messages WHERE chat_id=? AND uid=?",
                (req.chat_id, m.uid),
            ).fetchone()

            is_settled = m.ord < settled_cutoff_ord
            if prev is None:
                init_status = "settled" if is_settled else "live"
                conn.execute(
                    """
                    INSERT INTO messages (chat_id, uid, ord, role, is_system, content_hash, content, status, send_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        req.chat_id,
                        m.uid,
                        m.ord,
                        m.role,
                        1 if m.is_system else 0,
                        m.content_hash,
                        m.content,
                        init_status,
                        m.send_date,
                    ),
                )
                if init_status == "settled":
                    newly_settled.append(m)
            else:
                prev_hash = str(prev["content_hash"])
                prev_status = str(prev["status"])
                if prev_hash != m.content_hash:
                    # Edited or swiped! Invalidate ops with old hash
                    op_rows = conn.execute(
                        """
                        SELECT op_id, target FROM ops
                        WHERE chat_id=? AND source_uid=? AND source_hash != ? AND status='applied'
                        """,
                        (req.chat_id, m.uid, m.content_hash),
                    ).fetchall()
                    if op_rows:
                        conn.execute(
                            """
                            UPDATE ops SET status='invalidated', review_reason='source_modified'
                            WHERE chat_id=? AND source_uid=? AND source_hash != ? AND status='applied'
                            """,
                            (req.chat_id, m.uid, m.content_hash),
                        )
                        invalidated_ops += len(op_rows)
                        affected_targets.update(r["target"] for r in op_rows)

                    # Reactivate previously invalidated ops if swipe-back / undo restored old hash!
                    restore_rows = conn.execute(
                        """
                        SELECT op_id, target FROM ops
                        WHERE chat_id=? AND source_uid=? AND source_hash=? AND status='invalidated'
                        """,
                        (req.chat_id, m.uid, m.content_hash),
                    ).fetchall()
                    if restore_rows:
                        conn.execute(
                            """
                            UPDATE ops SET status='applied', review_reason=''
                            WHERE chat_id=? AND source_uid=? AND source_hash=? AND status='invalidated'
                            """,
                            (req.chat_id, m.uid, m.content_hash),
                        )
                        reactivated_ops += len(restore_rows)
                        affected_targets.update(r["target"] for r in restore_rows)
                        new_status = "extracted"
                    else:
                        new_status = "settled" if is_settled else "live"
                        if new_status == "settled":
                            newly_settled.append(m)

                    conn.execute(
                        """
                        UPDATE messages SET ord=?, content_hash=?,
                            content=CASE WHEN ?!='' THEN ? ELSE content END,
                            status=?, is_system=?
                        WHERE chat_id=? AND uid=?
                        """,
                        (
                            m.ord,
                            m.content_hash,
                            m.content,
                            m.content,
                            new_status,
                            1 if m.is_system else 0,
                            req.chat_id,
                            m.uid,
                        ),
                    )
                else:
                    # Same hash: reactivate if message returned from orphaned state
                    if prev_status == "orphaned":
                        restore_rows = conn.execute(
                            """
                            SELECT op_id, target FROM ops
                            WHERE chat_id=? AND source_uid=? AND source_hash=? AND status='invalidated'
                            """,
                            (req.chat_id, m.uid, m.content_hash),
                        ).fetchall()
                        if restore_rows:
                            conn.execute(
                                """
                                UPDATE ops SET status='applied', review_reason=''
                                WHERE chat_id=? AND source_uid=? AND source_hash=? AND status='invalidated'
                                """,
                                (req.chat_id, m.uid, m.content_hash),
                            )
                            reactivated_ops += len(restore_rows)
                            affected_targets.update(r["target"] for r in restore_rows)
                            next_status = "extracted"
                        else:
                            next_status = "settled" if is_settled else "live"
                            if next_status == "settled":
                                newly_settled.append(m)
                        conn.execute(
                            "UPDATE messages SET ord=?, status=? WHERE chat_id=? AND uid=?",
                            (m.ord, next_status, req.chat_id, m.uid),
                        )
                    elif prev_status == "live" and is_settled:
                        conn.execute(
                            "UPDATE messages SET ord=?, status='settled' WHERE chat_id=? AND uid=?",
                            (m.ord, req.chat_id, m.uid),
                        )
                        newly_settled.append(m)

        if cut_surviving_uids:
            for surv_uid in cut_surviving_uids:
                surv_row = conn.execute(
                    "SELECT ord, status FROM messages WHERE chat_id=? AND uid=? AND status='extracted'",
                    (req.chat_id, surv_uid),
                ).fetchone()
                if surv_row:
                    next_st = "settled" if float(surv_row["ord"]) < settled_cutoff_ord else "live"
                    conn.execute(
                        "UPDATE messages SET status=? WHERE chat_id=? AND uid=?",
                        (next_st, req.chat_id, surv_uid),
                    )

    # Apply GFX Harvester & Opsi-B Visual Prompt Harvester on newly settled char messages (zero LLM cost)
    harvested_ops_count = 0
    drift_warnings: list[dict[str, Any]] = []
    if req.run_harvester and newly_settled:
        resolver = _load_alias_resolver(db, req.chat_id)
        rconn = db.read()
        char_entity_ids = {
            str(r["entity_id"])
            for r in rconn.execute(
                "SELECT entity_id FROM entities WHERE chat_id=? AND active=1 AND kind IN ('npc', 'user')",
                (req.chat_id,),
            ).fetchall()
        }
        for m in newly_settled:
            if m.role != "char" or not m.content:
                continue
            for p_block in extract_image_prompt_blocks(m.content):
                parsed_vis = parse_character_visual_from_prompt(
                    p_block, resolver, char_entity_ids=char_entity_ids
                )
                if not parsed_vis:
                    continue
                target_eid = parsed_vis["entity_id"]
                existing_paths = {
                    str(r["path"])
                    for r in rconn.execute(
                        "SELECT path FROM entity_state WHERE chat_id=? AND entity_id=?",
                        (req.chat_id, target_eid),
                    ).fetchall()
                }
                vis_ops: list[OpEnvelope] = []
                if "visual.summary" not in existing_paths:
                    vis_ops.append(
                        OpEnvelope(
                            op="entity.field.set",
                            entity=target_eid,
                            path="visual.summary",
                            value=parsed_vis["visual_summary"],
                            lock="soft",
                            layer="base",
                            evidence={"uid": m.uid, "quote": parsed_vis["quote"]},
                        )
                    )
                if parsed_vis["gender"] and "visual.gender" not in existing_paths:
                    vis_ops.append(
                        OpEnvelope(
                            op="entity.field.set",
                            entity=target_eid,
                            path="visual.gender",
                            value=parsed_vis["gender"],
                            lock="soft",
                            layer="base",
                            evidence={"uid": m.uid, "quote": parsed_vis["quote"]},
                        )
                    )
                if parsed_vis["attire_default"] and "attire.default" not in existing_paths:
                    vis_ops.append(
                        OpEnvelope(
                            op="entity.field.set",
                            entity=target_eid,
                            path="attire.default",
                            value=parsed_vis["attire_default"],
                            lock="none",
                            layer="base",
                            evidence={"uid": m.uid, "quote": parsed_vis["quote"]},
                        )
                    )
                if vis_ops:
                    vis_res = validate_and_insert_ops(
                        db,
                        req.chat_id,
                        vis_ops,
                        source_uid=m.uid,
                        source_hash=m.content_hash,
                        ord_val=m.ord,
                        source_kind="harvest",
                        extractor_model="visual-prompt-harvester",
                        cal_config=cal,
                    )
                    harvested_ops_count += vis_res["applied"]
                    affected_targets.update(vis_res["affected_targets"])

            if _preceding_msg_is_utility_ooc(rconn, req.chat_id, m.ord) and is_ooc_utility_reply(m.content, cal):
                continue
            h_res = harvest_message(m.content, cal)
            batch_ops: list[OpEnvelope] = []
            if h_res.header:
                if (
                    not cal.auto_anchored
                    and h_res.header.year is not None
                    and h_res.header.day is not None
                    and (h_res.header.month is not None or h_res.header.raw_month_name)
                ):
                    cal, h_res.header = auto_anchor_calendar(cal, h_res.header)
                    with db.transaction() as conn:
                        conn.execute(
                            "UPDATE chats SET calendar_config=?, updated_at=? WHERE chat_id=?",
                            (cal.model_dump_json(), utc_now_iso(), req.chat_id),
                        )
                elif cal.auto_anchored and h_res.header.month is None and h_res.header.raw_month_name:
                    cal, h_res.header, adopted = adopt_unknown_month(cal, h_res.header)
                    if adopted:
                        with db.transaction() as conn:
                            conn.execute(
                                "UPDATE chats SET calendar_config=?, updated_at=? WHERE chat_id=?",
                                (cal.model_dump_json(), utc_now_iso(), req.chat_id),
                            )
                if h_res.header.weekday_drift:
                    drift_warnings.append(
                        {
                            "uid": m.uid,
                            "ord": m.ord,
                            "reported": h_res.header.reported_weekday,
                            "expected": h_res.header.expected_weekday,
                        }
                    )
                if h_res.header.abs_min is not None:
                    batch_ops.append(
                        OpEnvelope(
                            op="time.set",
                            abs_min=h_res.header.abs_min,
                            evidence={"uid": m.uid, "quote": h_res.header.raw_header[:160]},
                        )
                    )
                present_ids: list[str] = []
                for npc_name, loc in h_res.npc_locations.items():
                    match = resolver.resolve_name(npc_name)
                    if match:
                        present_ids.append(match.entity_id)
                        batch_ops.append(
                            OpEnvelope(
                                op="tracker.set",
                                key=f"loc.{match.entity_id}",
                                value=loc,
                                evidence={"uid": m.uid, "quote": f"{npc_name}: {loc}"},
                            )
                        )
                if h_res.header.location or present_ids:
                    batch_ops.append(
                        OpEnvelope(
                            op="scene.set",
                            location_name=h_res.header.location,
                            present_entities=list(dict.fromkeys(present_ids)),
                            weather=h_res.header.weather,
                            evidence={"uid": m.uid, "quote": h_res.header.raw_header[:160]},
                        )
                    )
            for idx, r_note in enumerate(h_res.restricted_notes[:8]):
                fid = f"harv_r_{m.uid}_{idx}"
                k_dicts = extract_restricted_knowledge_ops(r_note, resolver, fid)
                unaware_ids = [kd["entity"] for kd in k_dicts]
                batch_ops.append(
                    OpEnvelope(
                        op="fact.add",
                        fact_id=fid,
                        statement_en=r_note,
                        truth="true",
                        secrecy="restricted",
                        unaware=unaware_ids,
                        evidence={"uid": m.uid, "quote": r_note[:160]},
                    )
                )
                for kd in k_dicts:
                    batch_ops.append(
                        OpEnvelope(
                            op="knowledge.set",
                            entity=kd["entity"],
                            fact=fid,
                            stance="unaware",
                            via="harvest",
                            evidence={"uid": m.uid, "quote": r_note[:160]},
                        )
                    )
            if batch_ops:
                val_res = validate_and_insert_ops(
                    db,
                    req.chat_id,
                    batch_ops,
                    source_uid=m.uid,
                    source_hash=m.content_hash,
                    ord_val=m.ord,
                    source_kind="harvest",
                    extractor_model="gfx-harvester",
                    cal_config=cal,
                )
                harvested_ops_count += val_res["applied"]
                affected_targets.update(val_res["affected_targets"])

    if affected_targets:
        reproject_targets(db, req.chat_id, affected_targets)

    # Queue extraction chunks for settled messages
    jobs_queued = 0
    if req.enqueue_extraction:
        jobs_queued = enqueue_settled_chunks(db, req.chat_id, chunk_size=req.chunk_size, cal=cal)

    return {
        "need_full_manifest": False,
        "chat_id": req.chat_id,
        "branch_detected": branch_detected,
        "branch_forked": branch_forked,
        "foreign_chat_id": foreign_chat_id,
        "fork_info": fork_info,
        "orphaned": orphaned_count,
        "invalidated_ops": invalidated_ops,
        "reactivated_ops": reactivated_ops,
        "newly_settled": len(newly_settled),
        "harvested_ops": harvested_ops_count,
        "drift_warnings": drift_warnings,
        "jobs_queued": jobs_queued,
    }


def enqueue_settled_chunks(
    db: Database,
    chat_id: str,
    *,
    chunk_size: int = 8,
    cal: CalendarConfig | None = None,
    force_flush: bool = False,
) -> int:
    """Group unextracted settled messages into scene-coherent chunks and enqueue jobs."""
    cal_cfg = cal or default_generic_calendar()
    rows = db.read().execute(
        """
        SELECT uid, ord, role, content_hash, content
        FROM messages
        WHERE chat_id=? AND status='settled'
        ORDER BY ord ASC
        """,
        (chat_id,),
    ).fetchall()
    if not rows:
        return 0

    rconn = db.read()
    eligible_rows: list[dict[str, Any]] = []
    skipped_msgs: list[tuple[str, str]] = []
    for r in rows:
        msg = dict(r)
        raw_content = str(msg["content"] or "")
        role = str(msg["role"] or "")
        if role == "user" and is_utility_ooc_only(raw_content):
            skipped_msgs.append((msg["uid"], msg["content_hash"]))
            continue
        if (
            role == "char"
            and _preceding_msg_is_utility_ooc(rconn, chat_id, float(msg["ord"]))
            and is_ooc_utility_reply(raw_content, cal_cfg)
        ):
            skipped_msgs.append((msg["uid"], msg["content_hash"]))
            continue
        base_txt = strip_gfx(raw_content) if role == "char" else raw_content
        clean_txt = strip_utility_ooc_and_images(base_txt)
        if not clean_txt.strip():
            skipped_msgs.append((msg["uid"], msg["content_hash"]))
            continue
        msg["_clean_text"] = clean_txt
        eligible_rows.append(msg)

    if skipped_msgs:
        with db.transaction() as conn:
            for s_uid, s_hash in skipped_msgs:
                conn.execute(
                    """
                    UPDATE messages SET status='extracted'
                    WHERE chat_id=? AND uid=? AND content_hash=? AND status='settled'
                    """,
                    (chat_id, s_uid, s_hash),
                )

    if not eligible_rows:
        return 0

    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev_day: int | None = None
    prev_loc: str = ""

    for msg in eligible_rows:
        hdr = harvest_message(msg["content"], cal_cfg).header if msg["role"] == "char" else None
        cur_day = (hdr.abs_min // 1440) if (hdr and hdr.abs_min is not None) else prev_day
        cur_loc = (hdr.location if hdr and hdr.location else prev_loc).lower()

        boundary = False
        if cur and len(cur) >= 2:
            if prev_day is not None and cur_day is not None and cur_day != prev_day:
                boundary = True
            elif prev_loc and cur_loc and cur_loc != prev_loc:
                boundary = True
        if boundary or len(cur) >= chunk_size:
            chunks.append(cur)
            cur = []
        cur.append(msg)
        prev_day = cur_day
        prev_loc = cur_loc

    # Keep the last incomplete chunk waiting unless forced or it reached chunk_size
    if cur and (force_flush or len(cur) >= chunk_size):
        chunks.append(cur)

    if not chunks:
        return 0

    queued = 0
    now = utc_now_iso()
    for ch in chunks:
        key_src = "|".join(f"{m['uid']}:{m['content_hash']}" for m in ch)
        job_key = hashlib.sha1(f"{chat_id}:{key_src}".encode("utf-8")).hexdigest()

        stripped_msgs = []
        for m in ch:
            stripped_msgs.append(
                {
                    "uid": m["uid"],
                    "ord": m["ord"],
                    "role": m["role"],
                    "content_hash": m["content_hash"],
                    "text": m["_clean_text"],
                }
            )

        payload = build_extraction_job_payload(db, chat_id, stripped_msgs, cal_cfg)
        with db.transaction() as conn:
            cur_res = conn.execute(
                """
                INSERT OR IGNORE INTO jobs (chat_id, job_key, kind, payload, status, created_at)
                VALUES (?, ?, 'extract_chunk', ?, 'pending', ?)
                """,
                (chat_id, job_key, json.dumps(payload, ensure_ascii=False), now),
            )
            if cur_res.rowcount > 0:
                queued += 1
    return queued
