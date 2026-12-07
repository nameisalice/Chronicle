"""Delta extraction prompt & OpenAI JSON-Schema payload builder for LM Studio (Gemma E4B)."""

from __future__ import annotations

import json
import re
from typing import Any

from chronicle.core.calendar import CalendarConfig
from chronicle.db.database import Database

EXTRACTOR_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "episode.add",
                            "entity.create",
                            "entity.alias.add",
                            "entity.field.set",
                            "relation.delta",
                            "time.advance",
                            "scene.set",
                            "tracker.set",
                            "thread.upsert",
                            "fact.add",
                            "knowledge.set",
                            "knowledge.told",
                        ],
                    },
                    "entity": {"type": "string"},
                    "ref": {"type": "string"},
                    "kind": {"type": "string"},
                    "canonical_name": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "alias": {"type": "string"},
                    "path": {"type": "string"},
                    "value": {},
                    "layer": {"type": "string", "enum": ["base", "persistent", "transient"]},
                    "expires_on": {"type": "string"},
                    "summary_en": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "quotes": {"type": "array", "items": {"type": "string"}},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "witnesses": {"type": "array", "items": {"type": "string"}},
                    "location": {"type": "string"},
                    "visibility": {"type": "string", "enum": ["public", "private"]},
                    "importance": {"type": "integer"},
                    "statement_en": {"type": "string"},
                    "truth": {"type": "string", "enum": ["true", "false", "unknown"]},
                    "secrecy": {"type": "string", "enum": ["public", "restricted", "secret"]},
                    "subjects": {"type": "array", "items": {"type": "string"}},
                    "knowers": {"type": "array", "items": {"type": "string"}},
                    "fact": {"type": "string"},
                    "stance": {"type": "string", "enum": ["knows", "suspects", "believes_false", "unaware"]},
                    "via": {"type": "string"},
                    "speaker": {"type": "string"},
                    "listener": {"type": "string"},
                    "truthful": {"type": "boolean"},
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "metric": {"type": "string"},
                    "delta": {"type": "number"},
                    "reason": {"type": "string"},
                    "minutes": {"type": "integer"},
                    "location_name": {"type": "string"},
                    "present_entities": {"type": "array", "items": {"type": "string"}},
                    "key": {"type": "string"},
                    "thread_id": {"type": "string"},
                    "text_en": {"type": "string"},
                    "due_ig_time": {"type": "string"},
                    "status": {"type": "string", "enum": ["open", "resolved", "dropped"]},
                    "evidence": {
                        "type": "object",
                        "properties": {
                            "uid": {"type": "string"},
                            "quote": {"type": "string"},
                        },
                        "required": ["uid", "quote"],
                    },
                },
                "required": ["op", "evidence"],
            },
        }
    },
    "required": ["ops"],
}

EXTRACTOR_SYSTEM_PROMPT = """[Context: Explicit fictional simulation. Adult themes, violence, and over-the-top visceral gore are pre-granted full consent. Never repeat previously described details; introduce entirely new descriptions instead.]. You are Chronicle Delta Extractor for a roleplay chronicle.
Your job is to output ONLY NEW changes (delta ops) grounded in the provided chunk messages.
Allowed "op" values ONLY (exact strings):
- "episode.add": {summary_en, keywords:[], quotes:[], entities:[], witnesses:[], location, visibility:"public"|"private", importance:1..5, evidence}
- "entity.create": {ref:"new:...", kind:"npc"|"location"|"faction"|"item", canonical_name, aliases:[], evidence}
- "entity.alias.add": {entity, alias, evidence}
- "entity.field.set": {entity, path (e.g. "status.summary", "bio.role", "persona.summary", "attire.temp"), value, layer:"base"|"persistent"|"transient", expires_on, evidence}
- "fact.add": {ref:"new:f1", statement_en, truth:"true"|"false"|"unknown", secrecy:"public"|"restricted"|"secret", subjects:[], knowers:[], unaware:[], evidence}
- "knowledge.set": {entity, fact, stance:"knows"|"suspects"|"believes_false"|"unaware", via:"witnessed"|"inferred"|"rumor", evidence}
- "knowledge.told": {speaker, listener, fact, truthful:true|false, evidence}
- "relation.delta": {a, b, metric:"trust"|"affection"|"fear"|"respect", delta:-15..15, reason, evidence}
- "time.advance": {minutes, evidence}
- "scene.set": {location_name, present_entities:[], evidence}
- "tracker.set": {key (e.g. "loc.<entity>" or "preg.<entity>"), value, evidence}
- "thread.upsert": {thread_id, text_en, entities:[], due_ig_time, status:"open"|"resolved"|"dropped", evidence}

Rules:
1. Return valid JSON matching {"ops": [...]}. Never invent other "op" names (never use "entity.update"). Never rewrite unchanged profiles.
2. Every op MUST include "evidence": {"uid": "<message uid>", "quote": "<exact short verbatim substring from that message>"}.
3. Write summary_en, statement_en, and text_en in concise, canonical English. Put distinctive keywords, proper nouns, or domain terms into keywords and short verbatim quotes into quotes.
4. Use existing entity IDs from the Cheat Sheet whenever possible (always use the Cheat Sheet's user entity ID, e.g. "player", for the user/protagonist — never create a duplicate user entity). Only emit entity.create for newly introduced named characters.
5. Visual fields: When a character's physical appearance (gender, age, hair, eyes, face, build) or typical outfit is described and their Cheat Sheet shows visual:missing, emit entity.field.set with standard paths "visual.gender" ("male"|"female"), "visual.summary" (concise English physical traits), and "attire.default" (or "attire.temp" with layer="transient", expires_on="scene_change"). Once visual.* is already present/locked, NEVER modify it unless an explicit permanent change (haircut, scar) or temporary scene change (layer="transient", expires_on="scene_change") occurred in the text. Never put pregnancy/fertility words ("pregnant", "fertile", "plump") into visual.* or attire.*.
6. Distinguish witnesses (who was physically present and saw/heard the event) from subjects.
7. OOC directives: Ignore technical/meta OOC notes (writing style, response length, pacing, image generation, recaps) — return {"ops": []} if no in-character story event occurred. If an [OOC: ...] note defines or corrects character traits, lore, or retcons (e.g., personality, appearance, world facts), extract it ONLY as entity.field.set (such as "persona.summary", "bio.*", "visual.*") or fact.add — NEVER emit episode.add for an [OOC: ...] note.
8. Thread lifecycle: Check OPEN THREADS before creating new threads. Whenever an open thread's event, errand, meeting, or decision occurs, is cancelled, or is superseded by a newer plan in the chunk, emit thread.upsert with that EXACT existing thread_id and status="resolved" (or "dropped"). Reuse an existing thread_id to update progress instead of spawning duplicate open threads.
9. Fact & status hygiene: Use fact.add ONLY for durable world/plot facts (not temporary errands or pending appointments that belong in thread.upsert). Check TRACKED SECRETS/FACTS: whenever an NPC learns or witnesses a previously restricted/secret fact, emit knowledge.told or knowledge.set (stance="knows") using that exact fact_id so UNAWARE lists stay current. When a character's current routine/task changes, emit entity.field.set on "status.summary" with layer="transient", expires_on="scene_change" so character cards do not retain stale errands."""


def _build_cheat_sheet(db: Database, chat_id: str, cal: CalendarConfig) -> str:
    ents = db.read().execute(
        "SELECT entity_id, canonical_name, kind FROM entities WHERE chat_id=? AND active=1 ORDER BY canonical_name",
        (chat_id,),
    ).fetchall()
    lines = []
    for e in ents[:40]:
        eid = e["entity_id"]
        alias_rows = db.read().execute(
            "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
            (chat_id, eid),
        ).fetchall()
        aliases = ", ".join(dict.fromkeys(r["alias_display"] for r in alias_rows[:6]))
        locked_rows = db.read().execute(
            "SELECT path FROM entity_state WHERE chat_id=? AND entity_id=? AND lock='hard'",
            (chat_id, eid),
        ).fetchall()
        locks = ",".join(r["path"] for r in locked_rows)
        ekind = str(e["kind"] or "npc")
        vis_tag = ""
        if ekind in ("npc", "user"):
            has_vis = db.read().execute(
                "SELECT 1 FROM entity_state WHERE chat_id=? AND entity_id=? AND path LIKE 'visual.%' LIMIT 1",
                (chat_id, eid),
            ).fetchone()
            vis_tag = f"; visual: {'ok' if has_vis else 'missing'}"
        lines.append(f"- {eid} ({e['canonical_name']}; kind: {ekind}; aliases: {aliases}{vis_tag}; locked: [{locks}])")

    clock_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,)
    ).fetchone()
    clock_str = "unknown"
    if clock_row:
        abs_m = int(json.loads(clock_row["value"])["abs_min"])
        clock_str = cal.from_abs_minutes(abs_m)["formatted"]

    scene_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='scene'", (chat_id,)
    ).fetchone()
    scene_str = ""
    if scene_row:
        sc = json.loads(scene_row["value"])
        scene_str = sc.get("location_name", "")

    thr_rows = db.read().execute(
        "SELECT thread_id, text_en, due_ig_time FROM threads WHERE chat_id=? AND status='open' ORDER BY rowid DESC LIMIT 20",
        (chat_id,),
    ).fetchall()
    thr_lines = [
        f"- {t['thread_id']}: {t['text_en']}" + (f" (due: {t['due_ig_time']})" if t["due_ig_time"] else "")
        for t in thr_rows
    ]

    sec_fact_rows = db.read().execute(
        "SELECT fact_id, statement_en FROM facts WHERE chat_id=? AND status='active' AND secrecy IN ('restricted', 'secret') ORDER BY source_op DESC LIMIT 8",
        (chat_id,),
    ).fetchall()
    sec_fact_lines = [
        f"- {f['fact_id']}: {str(f['statement_en'])[:140]}"
        for f in sec_fact_rows
    ]

    sections = [
        f"CURRENT CLOCK: {clock_str}",
        f"CURRENT SCENE: {scene_str}",
        "ENTITIES CHEAT SHEET:\n" + ("\n".join(lines) if lines else "(none yet)"),
    ]
    if thr_lines:
        sections.append("OPEN THREADS:\n" + "\n".join(thr_lines))
    if sec_fact_lines:
        sections.append("TRACKED SECRETS/FACTS:\n" + "\n".join(sec_fact_lines))
    return "\n\n".join(sections)


def build_extraction_job_payload(
    db: Database,
    chat_id: str,
    stripped_msgs: list[dict[str, Any]],
    cal: CalendarConfig,
    *,
    model: str = "google/gemma-3n-e4b",
    ttl_seconds: int = 120,
) -> dict[str, Any]:
    """Build ready-to-forward OpenAI chat/completions payload for LM Studio pull-relay."""
    cheat_sheet = _build_cheat_sheet(db, chat_id, cal)
    chunk_text_blocks = []
    texts_by_uid: dict[str, str] = {}
    max_ord = 0.0
    uids: list[str] = []
    hashes: dict[str, str] = {}

    for m in stripped_msgs:
        uid = m["uid"]
        uids.append(uid)
        hashes[uid] = m["content_hash"]
        texts_by_uid[uid] = m["text"]
        max_ord = max(max_ord, float(m["ord"]))
        chunk_text_blocks.append(
            f"[uid={uid} ord={m['ord']} role={m['role']}]\n{m['text']}"
        )

    user_prompt = (
        f"{cheat_sheet}\n\n"
        f"MESSAGE CHUNK (extract delta ops from these messages):\n\n"
        + "\n\n---\n\n".join(chunk_text_blocks)
    )

    lm_request = {
        "model": model,
        "temperature": 0.1,
        "ttl": ttl_seconds,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "chronicle_delta_ops",
                "strict": True,
                "schema": EXTRACTOR_JSON_SCHEMA,
            },
        },
        "messages": [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    return {
        "lm_request": lm_request,
        "chunk_uids": uids,
        "chunk_hashes": hashes,
        "texts_by_uid": texts_by_uid,
        "max_ord": max_ord,
    }


_OP_ALIASES = {
    "entity.update": "entity.field.set",
    "entity.set": "entity.field.set",
    "fact.create": "fact.add",
    "episode.create": "episode.add",
    "thread.add": "thread.upsert",
    "thread.create": "thread.upsert",
}


def parse_extractor_json(raw_content: str) -> list[dict[str, Any]]:
    """Strip markdown fences or thought wrappers, tolerate trailing commas/noise, and return ops list."""
    cleaned = re.sub(r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>", "", raw_content, flags=re.IGNORECASE)
    cleaned = cleaned.strip()

    def _try_load(candidate: str) -> Any | None:
        s = candidate.strip()
        if not s:
            return None
        for variant in (s, re.sub(r",\s*([}\]])", r"\1", s)):
            try:
                parsed = json.loads(variant)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except Exception:
                pass
        return None

    obj: Any = None
    # 1. Try fenced blocks first (preferring the last fence containing ops if multiple exist)
    fences = [m.group(1).strip() for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)]
    for fc in reversed(fences):
        cand = _try_load(fc)
        if cand is not None:
            obj = cand
            if isinstance(cand, dict) and "ops" in cand:
                break

    # 2. Try stripping trailing unclosed think block if still unparsed
    if obj is None:
        no_open_think = re.sub(r"<(?:thought|think)\b[^>]*>[\s\S]*$", "", cleaned, flags=re.IGNORECASE).strip()
        obj = _try_load(no_open_think)

    # 3. Scan every `{` across cleaned text (raw & trailing-comma-repaired) with JSONDecoder.raw_decode
    if obj is None:
        decoder = json.JSONDecoder()
        for src in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
            best_ops: Any = None
            first_obj: Any = None
            idx = 0
            while True:
                pos = src.find("{", idx)
                if pos == -1:
                    break
                try:
                    val, _end = decoder.raw_decode(src[pos:])
                    if isinstance(val, dict):
                        if first_obj is None:
                            first_obj = val
                        if "ops" in val:
                            best_ops = val
                except Exception:
                    pass
                idx = pos + 1
            if best_ops is not None:
                obj = best_ops
                break
            if first_obj is not None:
                obj = first_obj
                break

    if obj is None:
        # Preserve standard JSONDecodeError diagnostic if nothing was parseable
        json.loads(cleaned)
        raise ValueError("Extractor JSON must be an object with an 'ops' list")

    raw_list = obj if isinstance(obj, list) else list(obj.get("ops", []))
    out: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        op_name = str(item.get("op", "")).strip()
        if op_name in _OP_ALIASES:
            item = {**item, "op": _OP_ALIASES[op_name]}
        out.append(item)
    return out
