"""Shared Worlds Cross-Chat Registry + Non-Destructive Per-Chat Overlay."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from chronicle.core.calendar import CalendarConfig, default_generic_calendar
from chronicle.core.manifest import ensure_chat
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.db.database import Database, utc_now_iso


def _slugify_world(name: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    suffix = uuid.uuid4().hex[:6]
    return f"w_{clean[:24]}_{suffix}" if clean else f"w_{suffix}"


def list_worlds(db: Database) -> list[dict[str, Any]]:
    """List all shared worlds with entity, fact, and linked chat counts."""
    conn = db.read()
    rows = conn.execute("SELECT * FROM worlds ORDER BY updated_at DESC").fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        wid = str(r["world_id"])
        out.append(
            {
                "world_id": wid,
                "name": str(r["name"]),
                "description": str(r["description"] or ""),
                "entity_count": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM world_entities WHERE world_id=?", (wid,)
                    ).fetchone()[0]
                ),
                "fact_count": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM world_facts WHERE world_id=?", (wid,)
                    ).fetchone()[0]
                ),
                "chat_count": int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chats WHERE world_id=?", (wid,)
                    ).fetchone()[0]
                ),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
            }
        )
    return out


def create_world(
    db: Database,
    name: str,
    *,
    description: str = "",
    calendar_config: CalendarConfig | None = None,
) -> dict[str, Any]:
    """Create a new Shared World registry."""
    wid = _slugify_world(name)
    cal = calendar_config or default_generic_calendar()
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO worlds (world_id, name, description, calendar_config, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (wid, name.strip(), description.strip(), cal.model_dump_json(), now, now),
        )
    return get_world(db, wid)


def get_world(db: Database, world_id: str) -> dict[str, Any]:
    """Return full details, canonical entities, shared facts, and linked chats for a world."""
    conn = db.read()
    w = conn.execute("SELECT * FROM worlds WHERE world_id=?", (world_id,)).fetchone()
    if not w:
        raise KeyError(f"World '{world_id}' not found")

    ents = [
        {
            "entity_id": str(r["entity_id"]),
            "kind": str(r["kind"]),
            "canonical_name": str(r["canonical_name"]),
            "aliases": json.loads(r["aliases"] or "[]"),
            "fields": json.loads(r["fields"] or "[]"),
            "updated_at": str(r["updated_at"]),
        }
        for r in conn.execute(
            "SELECT * FROM world_entities WHERE world_id=? ORDER BY canonical_name ASC",
            (world_id,),
        ).fetchall()
    ]
    facts = [
        {
            "fact_id": str(r["fact_id"]),
            "statement_en": str(r["statement_en"]),
            "truth": str(r["truth"]),
            "secrecy": str(r["secrecy"]),
            "subjects": json.loads(r["subjects"] or "[]"),
            "updated_at": str(r["updated_at"]),
        }
        for r in conn.execute(
            "SELECT * FROM world_facts WHERE world_id=? ORDER BY updated_at DESC",
            (world_id,),
        ).fetchall()
    ]
    chats = [
        {
            "chat_id": str(r["chat_id"]),
            "st_chat_file": str(r["st_chat_file"]),
            "narrator_name": str(r["narrator_name"]),
        }
        for r in conn.execute(
            "SELECT chat_id, st_chat_file, narrator_name FROM chats WHERE world_id=?",
            (world_id,),
        ).fetchall()
    ]
    return {
        "world_id": str(w["world_id"]),
        "name": str(w["name"]),
        "description": str(w["description"] or ""),
        "calendar": json.loads(w["calendar_config"] or "{}"),
        "entities": ents,
        "facts": facts,
        "linked_chats": chats,
    }


def delete_world(db: Database, world_id: str) -> dict[str, Any]:
    """Delete a Shared World and unlink any chats cleanly."""
    with db.transaction() as conn:
        conn.execute("UPDATE chats SET world_id='' WHERE world_id=?", (world_id,))
        res = conn.execute("DELETE FROM worlds WHERE world_id=?", (world_id,))
        if res.rowcount == 0:
            raise KeyError(f"World '{world_id}' not found")
    return {"deleted": True, "world_id": world_id}


def promote_chat_to_world(
    db: Database,
    chat_id: str,
    world_id: str,
    *,
    entity_ids: list[str] | None = None,
    include_public_facts: bool = True,
    copy_calendar: bool = True,
) -> dict[str, Any]:
    """Promote canonical entities, locked fields, public facts, and calendar from a chat into a Shared World."""
    conn = db.read()
    c_row = conn.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not c_row:
        raise KeyError(f"Chat '{chat_id}' not found")
    w_row = conn.execute("SELECT * FROM worlds WHERE world_id=?", (world_id,)).fetchone()
    if not w_row:
        raise KeyError(f"World '{world_id}' not found")

    ent_filter = set(entity_ids) if entity_ids is not None else None
    ent_rows = conn.execute(
        "SELECT * FROM entities WHERE chat_id=? AND active=1", (chat_id,)
    ).fetchall()

    now = utc_now_iso()
    promoted_ents = 0
    promoted_facts = 0

    with db.transaction() as wconn:
        for er in ent_rows:
            eid = str(er["entity_id"])
            if ent_filter is None and str(er["kind"]) == "user":
                continue
            if ent_filter is not None and eid not in ent_filter:
                continue
            al_rows = wconn.execute(
                "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
                (chat_id, eid),
            ).fetchall()
            st_rows = wconn.execute(
                """
                SELECT path, value, lock, layer, expires_on
                FROM entity_state WHERE chat_id=? AND entity_id=? AND layer IN ('base', 'persistent')
                """,
                (chat_id, eid),
            ).fetchall()
            aliases = list(dict.fromkeys(str(a["alias_display"]) for a in al_rows))
            fields = [
                {
                    "path": str(s["path"]),
                    "value": json.loads(s["value"]),
                    "lock": str(s["lock"]),
                    "layer": str(s["layer"]),
                    "expires_on": str(s["expires_on"] or ""),
                }
                for s in st_rows
            ]
            wconn.execute(
                """
                INSERT INTO world_entities (world_id, entity_id, kind, canonical_name, aliases, fields, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (world_id, entity_id) DO UPDATE SET
                    kind=excluded.kind,
                    canonical_name=excluded.canonical_name,
                    aliases=excluded.aliases,
                    fields=excluded.fields,
                    updated_at=excluded.updated_at
                """,
                (
                    world_id,
                    eid,
                    str(er["kind"]),
                    str(er["canonical_name"]),
                    json.dumps(aliases, ensure_ascii=False),
                    json.dumps(fields, ensure_ascii=False),
                    now,
                ),
            )
            promoted_ents += 1

        if include_public_facts:
            f_rows = wconn.execute(
                "SELECT * FROM facts WHERE chat_id=? AND status='active' AND secrecy != 'secret'",
                (chat_id,),
            ).fetchall()
            for fr in f_rows:
                wconn.execute(
                    """
                    INSERT INTO world_facts (world_id, fact_id, statement_en, truth, secrecy, subjects, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (world_id, fact_id) DO UPDATE SET
                        statement_en=excluded.statement_en,
                        truth=excluded.truth,
                        secrecy=excluded.secrecy,
                        subjects=excluded.subjects,
                        updated_at=excluded.updated_at
                    """,
                    (
                        world_id,
                        str(fr["fact_id"]),
                        str(fr["statement_en"]),
                        str(fr["truth"]),
                        str(fr["secrecy"]),
                        str(fr["subjects"] or "[]"),
                        now,
                    ),
                )
                promoted_facts += 1

        if copy_calendar and c_row["calendar_config"] and c_row["calendar_config"] != "{}":
            wconn.execute(
                "UPDATE worlds SET calendar_config=?, updated_at=? WHERE world_id=?",
                (str(c_row["calendar_config"]), now, world_id),
            )
        wconn.execute(
            "UPDATE chats SET world_id=?, updated_at=? WHERE chat_id=?",
            (world_id, now, chat_id),
        )

    return {
        "ok": True,
        "world_id": world_id,
        "chat_id": chat_id,
        "entities_promoted": promoted_ents,
        "facts_promoted": promoted_facts,
    }


def attach_chat_to_world(
    db: Database,
    chat_id: str,
    world_id: str,
    *,
    sync_overlay: bool = True,
) -> dict[str, Any]:
    """Attach a chat to a Shared World and non-destructively overlay missing entities/facts/calendar."""
    world = get_world(db, world_id)
    chat_cal = ensure_chat(db, chat_id)

    now = utc_now_iso()
    calendar_copied = False
    with db.transaction() as conn:
        conn.execute(
            "UPDATE chats SET world_id=?, updated_at=? WHERE chat_id=?",
            (world_id, now, chat_id),
        )
        w_cal_raw = world.get("calendar")
        if sync_overlay and w_cal_raw and not chat_cal.auto_anchored:
            w_cal = CalendarConfig.model_validate(w_cal_raw)
            conn.execute(
                "UPDATE chats SET calendar_config=?, updated_at=? WHERE chat_id=?",
                (w_cal.model_dump_json(), now, chat_id),
            )
            chat_cal = w_cal
            calendar_copied = True

    if not sync_overlay:
        return {
            "ok": True,
            "world_id": world_id,
            "chat_id": chat_id,
            "entities_added": 0,
            "fields_added": 0,
            "facts_added": 0,
            "calendar_copied": calendar_copied,
        }

    conn = db.read()
    existing_ents = {
        str(r["entity_id"])
        for r in conn.execute("SELECT entity_id FROM entities WHERE chat_id=?", (chat_id,)).fetchall()
    }
    existing_aliases = {
        (str(r["entity_id"]), str(r["alias_display"]).strip().lower())
        for r in conn.execute("SELECT entity_id, alias_display FROM entity_aliases WHERE chat_id=?", (chat_id,)).fetchall()
    }
    existing_fields = {
        (str(r["entity_id"]), str(r["path"]), str(r["layer"]))
        for r in conn.execute("SELECT entity_id, path, layer FROM entity_state WHERE chat_id=?", (chat_id,)).fetchall()
    }
    existing_facts = {
        str(r["fact_id"])
        for r in conn.execute("SELECT fact_id FROM facts WHERE chat_id=?", (chat_id,)).fetchall()
    }

    ops: list[OpEnvelope] = []
    entities_added = 0
    fields_added = 0
    facts_added = 0

    for ent in world["entities"]:
        eid = ent["entity_id"]
        if eid not in existing_ents:
            ops.append(
                OpEnvelope(
                    op="entity.create",
                    entity=eid,
                    kind=ent["kind"],
                    canonical_name=ent["canonical_name"],
                    aliases=ent["aliases"],
                )
            )
            entities_added += 1
        else:
            for al in ent["aliases"]:
                if al.strip() and (eid, al.strip().lower()) not in existing_aliases:
                    ops.append(OpEnvelope(op="entity.alias.add", entity=eid, alias=al.strip()))

        for fld in ent["fields"]:
            fk = (eid, str(fld["path"]), str(fld.get("layer", "base")))
            if fk not in existing_fields:
                ops.append(
                    OpEnvelope(
                        op="entity.field.set",
                        entity=eid,
                        path=fk[1],
                        value=fld.get("value"),
                        lock=fld.get("lock", "none"),
                        layer=fk[2],
                        expires_on=str(fld.get("expires_on", "")),
                    )
                )
                fields_added += 1

    for f in world["facts"]:
        fid = f["fact_id"]
        if fid not in existing_facts:
            ops.append(
                OpEnvelope(
                    op="fact.add",
                    fact_id=fid,
                    statement_en=f["statement_en"],
                    truth=f["truth"],
                    secrecy=f["secrecy"],
                    subjects=f["subjects"],
                )
            )
            facts_added += 1

    if ops:
        res = validate_and_insert_ops(
            db,
            chat_id,
            ops,
            source_uid=f"world:{world_id}",
            source_hash=now,
            ord_val=1.0,
            source_kind="import",
            cal_config=chat_cal,
        )
        if res["affected_targets"]:
            reproject_targets(db, chat_id, res["affected_targets"])

    return {
        "ok": True,
        "world_id": world_id,
        "chat_id": chat_id,
        "entities_added": entities_added,
        "fields_added": fields_added,
        "facts_added": facts_added,
        "calendar_copied": calendar_copied,
    }
