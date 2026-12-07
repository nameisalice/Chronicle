"""Anti-Omniscience Knowledge Matrix, misbelief tracking, and anti-priming limit rendering."""

from __future__ import annotations

import json
import re
from typing import Any

from chronicle.core.alias import AliasResolver
from chronicle.db.database import Database

_SENTIENT_KINDS = frozenset({"npc", "character", "person"})

_UNAWARE_PATTERNS = re.compile(
    r"\b(tidak\s+mengetahui|tak\s+mengetahui|belum\s+mengetahui|"
    r"tidak\s+tahu|tak\s+tahu|belum\s+tahu|tak\s+sadar|belum\s+sadar|"
    r"unaware|does\s+not\s+know|doesn'?t\s+know|hidden\s+from)\b",
    re.IGNORECASE,
)


def extract_restricted_knowledge_ops(
    note_text: str,
    resolver: AliasResolver,
    fact_id: str,
) -> list[dict[str, Any]]:
    """Parse '[R]' restricted GM notes into knowledge.set ops (stance='unaware')."""
    if not _UNAWARE_PATTERNS.search(note_text):
        return []
    m = _UNAWARE_PATTERNS.search(note_text)
    prefix = note_text[: m.start()].strip() if m else note_text
    # Prefer entities mentioned right before the unawareness verb ("Elsbeth tidak mengetahui ...")
    scan = resolver.scan_text(prefix if prefix else note_text)
    if not scan.entity_ids and prefix:
        scan = resolver.scan_text(note_text)

    ops: list[dict[str, Any]] = []
    for eid in scan.entity_ids[:4]:
        ops.append(
            {
                "op": "knowledge.set",
                "entity": eid,
                "fact": fact_id,
                "stance": "unaware",
                "via": "harvest",
            }
        )
    return ops


def get_entity_knowledge(db: Database, chat_id: str, entity_id: str) -> list[dict[str, Any]]:
    """Return all active facts with this entity's recorded stance."""
    rows = db.read().execute(
        """
        SELECT k.fact_id, k.stance, k.via, f.statement_en, f.truth, f.secrecy
        FROM knowledge k
        JOIN facts f ON f.chat_id = k.chat_id AND f.fact_id = k.fact_id
        WHERE k.chat_id=? AND k.entity_id=? AND f.status='active'
        ORDER BY k.ord DESC
        """,
        (chat_id, entity_id),
    ).fetchall()
    return [dict(r) for r in rows]


def render_knowledge_limits(
    db: Database,
    chat_id: str,
    active_entity_ids: list[str],
    candidate_fact_ids: set[str],
    ent_names: dict[str, str],
) -> list[str]:
    """Render knowledge constraints for active NPCs while strictly obeying anti-priming rules.

    Anti-priming rule: NEVER mention a secret/unaware item unless it is topic-relevant
    (present in `candidate_fact_ids`) AND at least one active NPC is unaware/misinformed.
    """
    if not active_entity_ids:
        return []

    kind_rows = db.read().execute(
        "SELECT entity_id, kind FROM entities WHERE chat_id=?",
        (chat_id,),
    ).fetchall()
    ent_kinds = {
        str(r["entity_id"]): str(r["kind"] or "npc").strip().lower() for r in kind_rows
    }
    sentient_ids = [
        eid
        for eid in active_entity_ids
        if ent_kinds.get(eid, "npc") in _SENTIENT_KINDS
    ]
    if not sentient_ids:
        return []

    fact_rows = db.read().execute(
        """
        SELECT fact_id, statement_en, truth, secrecy, subjects, knowers, unaware
        FROM facts
        WHERE chat_id=? AND status='active'
        """,
        (chat_id,),
    ).fetchall()
    if not fact_rows:
        return []

    k_rows = db.read().execute(
        "SELECT entity_id, fact_id, stance FROM knowledge WHERE chat_id=?",
        (chat_id,),
    ).fetchall()
    stance_map: dict[tuple[str, str], str] = {
        (str(r["entity_id"]), str(r["fact_id"])): str(r["stance"]) for r in k_rows
    }

    misbelief_lines: list[str] = []
    boundary_lines: list[str] = []
    suspect_lines: list[str] = []

    for fr in fact_rows:
        fid = str(fr["fact_id"])
        stmt = str(fr["statement_en"]).strip()
        secrecy = str(fr["secrecy"])
        truth = str(fr["truth"])
        knowers_col = set(json.loads(fr["knowers"] or "[]"))
        unaware_col = set(json.loads(fr["unaware"] or "[]"))
        is_relevant = fid in candidate_fact_ids

        # Collect active NPC stances on this fact
        unaware_names: list[str] = []
        misbelief_names: list[str] = []
        suspect_names: list[str] = []
        knower_names: list[str] = []

        for eid in sentient_ids:
            name = ent_names.get(eid, eid)
            stance = stance_map.get((eid, fid))
            if stance is None:
                if eid in unaware_col:
                    stance = "unaware"
                elif eid in knowers_col:
                    stance = "knows"
                elif secrecy == "secret":
                    stance = "unaware"

            if stance == "unaware":
                unaware_names.append(name)
            elif stance == "believes_false":
                misbelief_names.append(name)
            elif stance == "suspects":
                suspect_names.append(name)
            elif stance == "knows":
                knower_names.append(name)

        # Misbeliefs are rendered whenever an NPC holding the false belief is active and topic-relevant
        if misbelief_names and (is_relevant or truth == "false"):
            misbelief_lines.append(
                f"{', '.join(misbelief_names)} believes (false): {stmt}"
            )

        # Anti-priming guard: UNAWARE and SUSPECTS only render when topic-relevant
        if not is_relevant:
            continue

        if secrecy in ("secret", "restricted") and unaware_names:
            if knower_names:
                boundary_lines.append(
                    f"Knowledge boundary [{stmt}] — Knows: {', '.join(knower_names)}; "
                    f"UNAWARE (must not reference or hint): {', '.join(unaware_names)}"
                )
            else:
                boundary_lines.append(
                    f"UNAWARE (must not reference or hint) [{', '.join(unaware_names)}]: {stmt}"
                )

        if suspect_names:
            suspect_lines.append(f"{', '.join(suspect_names)} suspects: {stmt}")

    # Prioritize misbeliefs -> boundaries -> suspects, then deduplicate preserving order
    return list(dict.fromkeys([*misbelief_lines, *boundary_lines, *suspect_lines]))
