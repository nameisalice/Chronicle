"""Keyed incremental re-projection from applied ops to materialized SQLite tables."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Iterable

from chronicle.core.alias import normalize_name
from chronicle.core.calendar import (
    CalendarConfig,
    default_generic_calendar,
    parse_due_abs_min,
)
from chronicle.db.database import Database

_NON_WORD_RE = re.compile(r"[^a-z0-9\s]+")


def _stem_english_token(tok: str) -> str:
    """Apply lightweight zero-dependency English suffix normalization for search indexing."""
    if len(tok) <= 4 or tok.isdigit():
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 6:
        base = tok[:-3]
        if len(base) >= 4 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 5:
        base = tok[:-2]
        if len(base) >= 4 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("es") and len(tok) > 5 and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and len(tok) > 4:
        return tok[:-1]
    return tok


def normalize_search_text(text: str) -> str:
    """Fold Unicode accents and normalize tokens for FTS5 indexing and lexical ranking."""
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    folded = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    low = _NON_WORD_RE.sub(" ", folded.lower()).strip()
    if not low:
        return ""
    tokens = low.split()
    stems = [_stem_english_token(t) for t in tokens]
    if stems == tokens:
        return low
    # Store both raw lowercase and stemmed forms for exact + morphological match
    return " ".join(dict.fromkeys([*tokens, *stems]))


def _bump_entity_version(conn, chat_id: str, entity_id: str) -> None:
    conn.execute(
        "UPDATE entities SET version = version + 1 WHERE chat_id=? AND entity_id=?",
        (chat_id, entity_id),
    )


def _target_sort_key(t: str) -> tuple[int, str]:
    if t == "tracker:clock":
        return (0, t)
    if t.startswith("entity:"):
        return (1, t)
    if t.startswith("alias:"):
        return (2, t)
    if t.startswith("field:"):
        return (3, t)
    if t.startswith("fact:"):
        return (4, t)
    if t.startswith("episode:"):
        return (5, t)
    if t.startswith("know:"):
        return (6, t)
    if t.startswith("thread:"):
        return (7, t)
    return (8, t)


def reproject_targets(db: Database, chat_id: str, targets: Iterable[str]) -> None:
    """Recompute materialized state ONLY for the affected target keys."""
    unique_targets = sorted(set(targets), key=_target_sort_key)
    if not unique_targets:
        return

    with db.transaction() as conn:
        for target in unique_targets:
            if target.startswith("entity:"):
                _reproject_entity(conn, chat_id, target.split(":", 1)[1])
            elif target.startswith("alias:"):
                _reproject_aliases(conn, chat_id, target.split(":", 1)[1])
            elif target.startswith("field:"):
                _, entity_id, path = target.split(":", 2)
                _reproject_field(conn, chat_id, entity_id, path)
            elif target.startswith("rel:"):
                _, a, b, metric = target.split(":", 3)
                _reproject_relation(conn, chat_id, a, b, metric)
            elif target == "tracker:clock":
                _reproject_clock(conn, chat_id)
            elif target == "tracker:scene":
                _reproject_scene(conn, chat_id)
            elif target.startswith("tracker:"):
                _reproject_tracker_key(conn, chat_id, target.split(":", 1)[1])
            elif target.startswith("episode:"):
                _reproject_episode(conn, chat_id, target.split(":", 1)[1])
            elif target.startswith("fact:"):
                _reproject_fact(conn, chat_id, target.split(":", 1)[1])
            elif target.startswith("know:"):
                _, entity_id, fact_id = target.split(":", 2)
                _reproject_knowledge(conn, chat_id, entity_id, fact_id)
            elif target.startswith("thread:"):
                _reproject_thread(conn, chat_id, target.split(":", 1)[1])

        conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))


def reproject_all(db: Database, chat_id: str) -> None:
    """Full deterministic fold of every target seen in ops for chat_id."""
    rows = db.read().execute(
        "SELECT DISTINCT target FROM ops WHERE chat_id=?", (chat_id,)
    ).fetchall()
    targets = [r["target"] for r in rows]
    reproject_targets(db, chat_id, targets)


def _is_entity_deleted(conn, chat_id: str, entity_id: str) -> bool:
    """Return True if the latest applied entity op for entity_id is a deletion."""
    row = conn.execute(
        """
        SELECT op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"entity:{entity_id}"),
    ).fetchone()
    if not row:
        return False
    return row["op_type"] == "entity.delete" or bool(json.loads(row["payload"]).get("deleted"))


def _reproject_entity(conn, chat_id: str, entity_id: str) -> None:
    row = conn.execute(
        """
        SELECT op_id, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"entity:{entity_id}"),
    ).fetchone()
    if not row or row["op_type"] == "entity.delete" or json.loads(row["payload"]).get("deleted"):
        conn.execute("DELETE FROM entities WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
        conn.execute("DELETE FROM entity_aliases WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
        conn.execute("DELETE FROM names_fts WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
        conn.execute("DELETE FROM entity_state WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
        conn.execute("DELETE FROM relations WHERE chat_id=? AND (a=? OR b=?)", (chat_id, entity_id, entity_id))
        conn.execute("DELETE FROM knowledge WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
        conn.execute("DELETE FROM embeddings WHERE chat_id=? AND item_type='entity' AND ref_id=?", (chat_id, entity_id))
        return

    p = json.loads(row["payload"])
    conn.execute(
        """
        INSERT INTO entities (chat_id, entity_id, kind, canonical_name, version, active)
        VALUES (?, ?, ?, ?, 1, 1)
        ON CONFLICT (chat_id, entity_id) DO UPDATE SET
            kind=excluded.kind,
            canonical_name=excluded.canonical_name,
            version=entities.version + 1,
            active=1
        """,
        (chat_id, entity_id, p.get("kind", "npc"), p.get("canonical_name", entity_id)),
    )
    _reproject_aliases(conn, chat_id, entity_id)


def _reproject_aliases(conn, chat_id: str, entity_id: str) -> None:
    conn.execute("DELETE FROM entity_aliases WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
    conn.execute("DELETE FROM names_fts WHERE chat_id=? AND entity_id=?", (chat_id, entity_id))
    if _is_entity_deleted(conn, chat_id, entity_id):
        return

    rows = conn.execute(
        """
        SELECT op_id, op_type, payload FROM ops
        WHERE chat_id=? AND status='applied' AND target IN (?, ?)
        ORDER BY ord ASC, op_id ASC
        """,
        (chat_id, f"entity:{entity_id}", f"alias:{entity_id}"),
    ).fetchall()

    seen: dict[str, tuple[str, int]] = {}
    for r in rows:
        p = json.loads(r["payload"])
        if r["op_type"] == "entity.delete" or p.get("deleted"):
            seen.clear()
            continue
        if r["op_type"] == "entity.alias.remove":
            rem_key = normalize_name(
                str(p.get("alias", "")).strip(), strip_honorific=False, strip_possessive=False
            )
            if rem_key:
                seen.pop(rem_key, None)
            continue
        if r["op_type"] == "entity.create":
            candidates = p.get("aliases", [])
            if p.get("canonical_name"):
                candidates = [p["canonical_name"], *candidates]
        else:
            candidates = [p.get("alias", "")]
        for disp in candidates:
            disp = str(disp).strip()
            key = normalize_name(disp, strip_honorific=False, strip_possessive=False)
            if key and disp:
                seen[key] = (disp, int(r["op_id"]))

    for key, (disp, op_id) in seen.items():
        conn.execute(
            """
            INSERT OR REPLACE INTO entity_aliases (chat_id, alias_key, alias_display, entity_id, source_op)
            VALUES (?, ?, ?, ?, ?)
            """,
            (chat_id, key, disp, entity_id, op_id),
        )
        conn.execute(
            "INSERT INTO names_fts (entity_id, chat_id, alias) VALUES (?, ?, ?)",
            (entity_id, chat_id, disp),
        )
    _bump_entity_version(conn, chat_id, entity_id)


def _reproject_field(conn, chat_id: str, entity_id: str, path: str) -> None:
    conn.execute(
        "DELETE FROM entity_state WHERE chat_id=? AND entity_id=? AND path=?",
        (chat_id, entity_id, path),
    )
    if _is_entity_deleted(conn, chat_id, entity_id):
        return
    rows = conn.execute(
        """
        SELECT op_id, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord ASC, op_id ASC
        """,
        (chat_id, f"field:{entity_id}:{path}"),
    ).fetchall()

    by_layer: dict[str, tuple[int, dict]] = {}
    for r in rows:
        p = json.loads(r["payload"])
        if r["op_type"] == "entity.field.delete":
            del_layer = p.get("layer", "base")
            if del_layer == "*":
                by_layer.clear()
            else:
                by_layer.pop(del_layer, None)
            continue
        layer = p.get("layer", "base")
        by_layer[layer] = (int(r["op_id"]), p)

    for layer, (op_id, p) in by_layer.items():
        conn.execute(
            """
            INSERT INTO entity_state (chat_id, entity_id, path, value, lock, layer, expires_on, source_op)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                entity_id,
                path,
                json.dumps(p.get("value"), ensure_ascii=False),
                p.get("lock", "none"),
                layer,
                p.get("expires_on", ""),
                op_id,
            ),
        )
    _bump_entity_version(conn, chat_id, entity_id)


def _reproject_relation(conn, chat_id: str, a: str, b: str, metric: str) -> None:
    if _is_entity_deleted(conn, chat_id, a) or _is_entity_deleted(conn, chat_id, b):
        conn.execute(
            "DELETE FROM relations WHERE chat_id=? AND a=? AND b=? AND metric=?",
            (chat_id, a, b, metric),
        )
        return
    rows = conn.execute(
        """
        SELECT ord, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord ASC, op_id ASC
        """,
        (chat_id, f"rel:{a}:{b}:{metric}"),
    ).fetchall()
    if not rows:
        conn.execute(
            "DELETE FROM relations WHERE chat_id=? AND a=? AND b=? AND metric=?",
            (chat_id, a, b, metric),
        )
        return
    total = 0.0
    last_reason = ""
    last_ord = 0.0
    deleted = False
    for r in rows:
        p = json.loads(r["payload"])
        if r["op_type"] == "relation.set":
            if p.get("deleted"):
                deleted = True
            else:
                deleted = False
                total = float(p.get("value", 0.0))
        else:
            deleted = False
            total += float(p.get("delta", 0.0))
        if p.get("reason"):
            last_reason = str(p["reason"])
        last_ord = float(r["ord"])
    if deleted:
        conn.execute(
            "DELETE FROM relations WHERE chat_id=? AND a=? AND b=? AND metric=?",
            (chat_id, a, b, metric),
        )
        return
    total = max(-100.0, min(100.0, total))
    conn.execute(
        """
        INSERT INTO relations (chat_id, a, b, metric, value, last_reason, updated_ord)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (chat_id, a, b, metric) DO UPDATE SET
            value=excluded.value, last_reason=excluded.last_reason, updated_ord=excluded.updated_ord
        """,
        (chat_id, a, b, metric, total, last_reason, last_ord),
    )


def _reproject_clock(conn, chat_id: str) -> None:
    rows = conn.execute(
        """
        SELECT op_id, op_type, source_kind, payload FROM ops
        WHERE chat_id=? AND target='tracker:clock' AND status='applied'
        ORDER BY ord ASC, op_id ASC
        """,
        (chat_id,),
    ).fetchall()
    if not rows:
        conn.execute("DELETE FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,))
        return

    cur_abs: int | None = None
    last_op_id = 0
    for r in rows:
        p = json.loads(r["payload"])
        last_op_id = int(r["op_id"])
        if r["op_type"] == "time.set":
            proposed = p.get("abs_min")
            if proposed is None:
                continue
            proposed = int(proposed)
            # Clock Authority: clock never moves backwards except on manual override
            if cur_abs is None or proposed >= cur_abs or r["source_kind"] == "manual":
                cur_abs = proposed
        elif r["op_type"] == "time.advance":
            mins = int(p.get("minutes", 0))
            if cur_abs is not None and mins > 0:
                cur_abs += mins

    if cur_abs is not None:
        conn.execute(
            """
            INSERT INTO trackers (chat_id, key, value, source_op)
            VALUES (?, 'clock', ?, ?)
            ON CONFLICT (chat_id, key) DO UPDATE SET value=excluded.value, source_op=excluded.source_op
            """,
            (chat_id, json.dumps({"abs_min": cur_abs}), last_op_id),
        )


def _reproject_scene(conn, chat_id: str) -> None:
    prev_row = conn.execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='scene'", (chat_id,)
    ).fetchone()
    prev_loc = json.loads(prev_row["value"]).get("location_name", "") if prev_row else ""

    row = conn.execute(
        """
        SELECT op_id, payload FROM ops
        WHERE chat_id=? AND target='tracker:scene' AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id,),
    ).fetchone()
    if not row:
        conn.execute("DELETE FROM trackers WHERE chat_id=? AND key='scene'", (chat_id,))
        return

    p = json.loads(row["payload"])
    new_loc = p.get("location_name", "") or p.get("location_id", "")
    conn.execute(
        """
        INSERT INTO trackers (chat_id, key, value, source_op)
        VALUES (?, 'scene', ?, ?)
        ON CONFLICT (chat_id, key) DO UPDATE SET value=excluded.value, source_op=excluded.source_op
        """,
        (chat_id, json.dumps(p, ensure_ascii=False), int(row["op_id"])),
    )
    # Expire scene_change transient appearance layers when location shifts
    if prev_loc and new_loc and prev_loc.lower() != new_loc.lower():
        conn.execute(
            "DELETE FROM entity_state WHERE chat_id=? AND layer='transient' AND expires_on='scene_change'",
            (chat_id,),
        )


def _reproject_tracker_key(conn, chat_id: str, key: str) -> None:
    row = conn.execute(
        """
        SELECT op_id, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"tracker:{key}"),
    ).fetchone()
    if not row or row["op_type"] == "tracker.delete" or json.loads(row["payload"]).get("deleted"):
        conn.execute("DELETE FROM trackers WHERE chat_id=? AND key=?", (chat_id, key))
        return
    p = json.loads(row["payload"])
    conn.execute(
        """
        INSERT INTO trackers (chat_id, key, value, source_op)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (chat_id, key) DO UPDATE SET value=excluded.value, source_op=excluded.source_op
        """,
        (chat_id, key, json.dumps(p.get("value"), ensure_ascii=False), int(row["op_id"])),
    )


def _reproject_episode(conn, chat_id: str, episode_id: str) -> None:
    conn.execute("DELETE FROM episodes WHERE episode_id=? AND chat_id=?", (episode_id, chat_id))
    conn.execute("DELETE FROM episodes_fts WHERE episode_id=? AND chat_id=?", (episode_id, chat_id))

    row = conn.execute(
        """
        SELECT op_id, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"episode:{episode_id}"),
    ).fetchone()
    if not row or row["op_type"] == "episode.delete" or json.loads(row["payload"]).get("deleted"):
        conn.execute(
            "DELETE FROM embeddings WHERE chat_id=? AND item_type='episode' AND ref_id=?",
            (chat_id, episode_id),
        )
        return
    p = json.loads(row["payload"])
    kw_val = p.get("keywords") if p.get("keywords") is not None else p.get("keywords_id", "")
    conn.execute(
        """
        INSERT INTO episodes (
            episode_id, chat_id, ord_from, ord_to, source_uids, ig_time,
            location_id, summary_en, keywords, quotes, entities,
            witnesses, visibility, importance, status, source_op
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
        """,
        (
            episode_id,
            chat_id,
            float(p.get("ord_from", 0.0)),
            float(p.get("ord_to", 0.0)),
            json.dumps(p.get("source_uids", [])),
            p.get("ig_time", ""),
            p.get("location_id", ""),
            p.get("summary_en", ""),
            kw_val,
            json.dumps(p.get("quotes", []), ensure_ascii=False),
            json.dumps(p.get("entities", [])),
            json.dumps(p.get("witnesses", [])),
            p.get("visibility", "public"),
            int(p.get("importance", 3)),
            int(row["op_id"]),
        ),
    )
    raw_fts = " ".join(
        [
            p.get("summary_en", ""),
            kw_val,
            " ".join(p.get("quotes", [])),
            " ".join(p.get("entities", [])),
        ]
    )
    conn.execute(
        "INSERT INTO episodes_fts (episode_id, chat_id, fts_text) VALUES (?, ?, ?)",
        (episode_id, chat_id, normalize_search_text(raw_fts)),
    )

    # Automatic witness knowledge propagation for public episodes in the same source chunk
    if p.get("visibility", "public") == "public":
        wits = p.get("witnesses", [])
        if wits:
            src_row = conn.execute(
                "SELECT source_uid, ord FROM ops WHERE op_id=?", (row["op_id"],)
            ).fetchone()
            if src_row:
                same_facts = conn.execute(
                    """
                    SELECT f.fact_id, f.secrecy, f.unaware
                    FROM facts f
                    JOIN ops o ON o.op_id = f.source_op
                    WHERE f.chat_id=? AND f.status='active' AND f.secrecy != 'secret'
                      AND o.source_uid=? AND ABS(o.ord - ?) < 0.001
                    """,
                    (chat_id, src_row["source_uid"], float(src_row["ord"])),
                ).fetchall()
                for fr in same_facts:
                    unaware_set = set(json.loads(fr["unaware"] or "[]"))
                    for w in wits:
                        if w not in unaware_set:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO knowledge (chat_id, entity_id, fact_id, stance, via, source_op, ord)
                                VALUES (?, ?, ?, 'knows', 'witnessed', ?, ?)
                                """,
                                (chat_id, w, fr["fact_id"], int(row["op_id"]), float(src_row["ord"])),
                            )


def _reproject_fact(conn, chat_id: str, fact_id: str) -> None:
    row = conn.execute(
        """
        SELECT op_id, ord, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"fact:{fact_id}"),
    ).fetchone()
    if not row or row["op_type"] == "fact.delete" or json.loads(row["payload"]).get("deleted"):
        conn.execute("DELETE FROM facts WHERE fact_id=? AND chat_id=?", (fact_id, chat_id))
        conn.execute("DELETE FROM knowledge WHERE fact_id=? AND chat_id=?", (fact_id, chat_id))
        conn.execute(
            "DELETE FROM embeddings WHERE chat_id=? AND item_type='fact' AND ref_id=?",
            (chat_id, fact_id),
        )
        return
    p = json.loads(row["payload"])
    knowers = p.get("knowers", [])
    unaware = p.get("unaware", [])
    conn.execute(
        """
        INSERT INTO facts (
            fact_id, chat_id, statement_en, truth, secrecy,
            subjects, knowers, unaware, status, source_op
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
        ON CONFLICT (chat_id, fact_id) DO UPDATE SET
            statement_en=excluded.statement_en,
            truth=excluded.truth,
            secrecy=excluded.secrecy,
            subjects=excluded.subjects,
            knowers=excluded.knowers,
            unaware=excluded.unaware,
            source_op=excluded.source_op
        """,
        (
            fact_id,
            chat_id,
            p.get("statement_en", ""),
            p.get("truth", "true"),
            p.get("secrecy", "public"),
            json.dumps(p.get("subjects", [])),
            json.dumps(knowers),
            json.dumps(unaware),
            int(row["op_id"]),
        ),
    )
    for eid in knowers:
        if _is_entity_deleted(conn, chat_id, eid):
            continue
        conn.execute(
            """
            INSERT INTO knowledge (chat_id, entity_id, fact_id, stance, via, source_op, ord)
            VALUES (?, ?, ?, 'knows', 'seed', ?, ?)
            ON CONFLICT (chat_id, entity_id, fact_id) DO UPDATE SET
                stance=CASE WHEN knowledge.ord <= excluded.ord THEN excluded.stance ELSE knowledge.stance END,
                via=CASE WHEN knowledge.ord <= excluded.ord THEN excluded.via ELSE knowledge.via END,
                source_op=CASE WHEN knowledge.ord <= excluded.ord THEN excluded.source_op ELSE knowledge.source_op END,
                ord=MAX(knowledge.ord, excluded.ord)
            """,
            (chat_id, eid, fact_id, int(row["op_id"]), float(row["ord"])),
        )
    for eid in unaware:
        if _is_entity_deleted(conn, chat_id, eid):
            continue
        conn.execute(
            """
            INSERT INTO knowledge (chat_id, entity_id, fact_id, stance, via, source_op, ord)
            VALUES (?, ?, ?, 'unaware', 'seed', ?, ?)
            ON CONFLICT (chat_id, entity_id, fact_id) DO UPDATE SET
                stance=CASE WHEN knowledge.ord <= excluded.ord THEN excluded.stance ELSE knowledge.stance END,
                via=CASE WHEN knowledge.ord <= excluded.ord THEN excluded.via ELSE knowledge.via END,
                source_op=CASE WHEN knowledge.ord <= excluded.ord THEN excluded.source_op ELSE knowledge.source_op END,
                ord=MAX(knowledge.ord, excluded.ord)
            """,
            (chat_id, eid, fact_id, int(row["op_id"]), float(row["ord"])),
        )


def _is_fact_deleted(conn, chat_id: str, fact_id: str) -> bool:
    """Return True if the latest applied fact op for fact_id is a deletion."""
    row = conn.execute(
        """
        SELECT op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"fact:{fact_id}"),
    ).fetchone()
    if not row:
        return False
    return row["op_type"] == "fact.delete" or bool(json.loads(row["payload"]).get("deleted"))


def _reproject_knowledge(conn, chat_id: str, entity_id: str, fact_id: str) -> None:
    if _is_entity_deleted(conn, chat_id, entity_id) or _is_fact_deleted(conn, chat_id, fact_id):
        conn.execute(
            "DELETE FROM knowledge WHERE chat_id=? AND entity_id=? AND fact_id=?",
            (chat_id, entity_id, fact_id),
        )
        return
    row = conn.execute(
        """
        SELECT op_id, ord, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"know:{entity_id}:{fact_id}"),
    ).fetchone()
    if not row:
        conn.execute(
            "DELETE FROM knowledge WHERE chat_id=? AND entity_id=? AND fact_id=?",
            (chat_id, entity_id, fact_id),
        )
        return
    p = json.loads(row["payload"])
    conn.execute(
        """
        INSERT INTO knowledge (chat_id, entity_id, fact_id, stance, via, source_op, ord)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (chat_id, entity_id, fact_id) DO UPDATE SET
            stance=excluded.stance,
            via=excluded.via,
            source_op=excluded.source_op,
            ord=excluded.ord
        """,
        (
            chat_id,
            entity_id,
            fact_id,
            p.get("stance", "knows"),
            p.get("via", "inferred"),
            int(row["op_id"]),
            float(row["ord"]),
        ),
    )


def _reproject_thread(conn, chat_id: str, thread_id: str) -> None:
    row = conn.execute(
        """
        SELECT op_id, op_type, payload FROM ops
        WHERE chat_id=? AND target=? AND status='applied'
        ORDER BY ord DESC, op_id DESC LIMIT 1
        """,
        (chat_id, f"thread:{thread_id}"),
    ).fetchone()
    if not row or row["op_type"] == "thread.delete" or json.loads(row["payload"]).get("deleted"):
        conn.execute("DELETE FROM threads WHERE thread_id=? AND chat_id=?", (thread_id, chat_id))
        return
    p = json.loads(row["payload"])
    due_ig = str(p.get("due_ig_time", "") or "")
    due_abs: int | None = None
    if due_ig:
        chat_row = conn.execute(
            "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
        ).fetchone()
        cal = (
            CalendarConfig.model_validate(json.loads(chat_row["calendar_config"]))
            if chat_row and chat_row["calendar_config"]
            else default_generic_calendar()
        )
        clock_row = conn.execute(
            "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,)
        ).fetchone()
        clock_abs = int(json.loads(clock_row["value"])["abs_min"]) if clock_row else None
        due_abs = parse_due_abs_min(due_ig, cal, clock_abs)

    conn.execute(
        """
        INSERT INTO threads (thread_id, chat_id, text_en, entities, due_ig_time, due_abs_min, status, source_op)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (chat_id, thread_id) DO UPDATE SET
            text_en=excluded.text_en,
            entities=excluded.entities,
            due_ig_time=excluded.due_ig_time,
            due_abs_min=excluded.due_abs_min,
            status=excluded.status,
            source_op=excluded.source_op
        """,
        (
            thread_id,
            chat_id,
            p.get("text_en", ""),
            json.dumps(p.get("entities", [])),
            due_ig,
            due_abs,
            p.get("status", "open"),
            int(row["op_id"]),
        ),
    )
