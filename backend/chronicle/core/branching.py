"""Copy-on-Write (CoW) chat branching from parent chat at exact fork_ord."""

from __future__ import annotations

from typing import Any

from chronicle.core.projector import reproject_all
from chronicle.db.database import Database, utc_now_iso


def fork_chat_from_parent(
    db: Database,
    parent_chat_id: str,
    new_chat_id: str,
    fork_ord: float,
    *,
    st_chat_file: str = "",
    character_key: str = "",
) -> dict[str, Any]:
    """Copy-on-Write fork: clone parent chat messages, ops, and embeddings up to fork_ord."""
    parent = db.read().execute(
        "SELECT * FROM chats WHERE chat_id=?", (parent_chat_id,)
    ).fetchone()
    if not parent:
        raise ValueError(f"Parent chat '{parent_chat_id}' not found")

    now = utc_now_iso()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO chats (
                chat_id, st_chat_file, character_key, narrator_name, user_name,
                calendar_config, visual_rules, parent_chat_id, fork_ord, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (chat_id) DO UPDATE SET
                parent_chat_id=excluded.parent_chat_id,
                fork_ord=excluded.fork_ord,
                calendar_config=excluded.calendar_config,
                visual_rules=excluded.visual_rules,
                narrator_name=excluded.narrator_name,
                user_name=excluded.user_name,
                updated_at=excluded.updated_at
            """,
            (
                new_chat_id,
                st_chat_file or parent["st_chat_file"],
                character_key or parent["character_key"],
                parent["narrator_name"],
                parent["user_name"],
                parent["calendar_config"],
                parent["visual_rules"],
                parent_chat_id,
                fork_ord,
                now,
                now,
            ),
        )

        # Copy non-orphaned messages up to fork_ord (retains 'extracted' status)
        msg_cur = conn.execute(
            """
            INSERT OR IGNORE INTO messages (
                chat_id, uid, ord, role, is_system, content_hash, content, status, send_date
            )
            SELECT ?, uid, ord, role, is_system, content_hash, content, status, send_date
            FROM messages
            WHERE chat_id=? AND ord <= ? AND status != 'orphaned'
            """,
            (new_chat_id, parent_chat_id, fork_ord),
        )
        copied_messages = msg_cur.rowcount

        # Copy ops up to fork_ord (including ord=0.0 import/seed ops)
        op_cur = conn.execute(
            """
            INSERT INTO ops (
                chat_id, ord, source_uid, source_hash, source_kind,
                op_type, target, payload, evidence_quote,
                status, review_reason, extractor_model, created_at
            )
            SELECT ?, ord, source_uid, source_hash, source_kind,
                   op_type, target, payload, evidence_quote,
                   status, review_reason, extractor_model, created_at
            FROM ops
            WHERE chat_id=? AND ord <= ? AND status IN ('applied', 'pending_review')
            ORDER BY ord ASC, op_id ASC
            """,
            (new_chat_id, parent_chat_id, fork_ord),
        )
        copied_ops = op_cur.rowcount

    # Materialize isolated projection for the forked chat
    reproject_all(db, new_chat_id)

    # Copy matching embeddings for active episodes/facts in the new chat (zero re-embedding API cost)
    copied_embeddings = 0
    with db.transaction() as conn:
        active_eps = {
            r["episode_id"]
            for r in conn.execute(
                "SELECT episode_id FROM episodes WHERE chat_id=? AND status='active'",
                (new_chat_id,),
            ).fetchall()
        }
        active_facts = {
            r["fact_id"]
            for r in conn.execute(
                "SELECT fact_id FROM facts WHERE chat_id=? AND status='active'",
                (new_chat_id,),
            ).fetchall()
        }
        emb_rows = conn.execute(
            "SELECT item_type, ref_id, dim, vector, text_hash FROM embeddings WHERE chat_id=?",
            (parent_chat_id,),
        ).fetchall()
        for er in emb_rows:
            itype = str(er["item_type"])
            ref_id = str(er["ref_id"])
            if (itype == "episode" and ref_id in active_eps) or (itype == "fact" and ref_id in active_facts):
                prefix = "ep" if itype == "episode" else "fact"
                new_item_id = f"{prefix}:{new_chat_id}:{ref_id}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO embeddings (
                        item_id, chat_id, item_type, ref_id, dim, vector, text_hash, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_item_id,
                        new_chat_id,
                        itype,
                        ref_id,
                        er["dim"],
                        er["vector"],
                        er["text_hash"],
                        now,
                    ),
                )
                copied_embeddings += 1

    return {
        "forked": True,
        "parent_chat_id": parent_chat_id,
        "new_chat_id": new_chat_id,
        "fork_ord": fork_ord,
        "copied_messages": copied_messages,
        "copied_ops": copied_ops,
        "copied_embeddings": copied_embeddings,
    }
