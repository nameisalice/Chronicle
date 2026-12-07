"""Deterministic Character Card (CCV2/CCV3) & Lorebook digest builder and scaffold seeder."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from chronicle.core.alias import normalize_name
from chronicle.core.calendar import CalendarConfig, default_generic_calendar
from chronicle.core.embeddings import EmbeddingClient, index_pending_embeddings
from chronicle.core.extractor_prompt import _OP_ALIASES, _build_cheat_sheet, parse_extractor_json
from chronicle.core.ops import (
    _USER_REF_ALIASES,
    OpEnvelope,
    _current_field_lock,
    slugify_entity_id,
    validate_and_insert_ops,
)
from chronicle.core.projector import reproject_targets
from chronicle.core.sanitizer import is_visual_namespace
from chronicle.db.database import Database

CARD_SEED_ALLOWED_OPS = frozenset(
    {
        "entity.create",
        "entity.alias.add",
        "entity.field.set",
        "relation.set",
        "relation.delta",
        "tracker.set",
        "fact.add",
        "knowledge.set",
        "thread.upsert",
    }
)

CARD_SEED_JSON_SCHEMA: dict[str, Any] = {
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
                        "enum": sorted(CARD_SEED_ALLOWED_OPS),
                    },
                    "entity": {"type": "string"},
                    "ref": {"type": "string"},
                    "kind": {"type": "string"},
                    "canonical_name": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "alias": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "path": {"type": "string"},
                    "value": {},
                    "lock": {"type": "string", "enum": ["none", "soft", "hard"]},
                    "layer": {"type": "string", "enum": ["base", "persistent", "transient"]},
                    "expires_on": {"type": "string"},
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "metric": {"type": "string"},
                    "value_num": {"type": "number"},
                    "delta": {"type": "number"},
                    "reason": {"type": "string"},
                    "key": {"type": "string"},
                    "statement_en": {"type": "string"},
                    "truth": {"type": "string", "enum": ["true", "false", "unknown"]},
                    "secrecy": {"type": "string", "enum": ["public", "restricted", "secret"]},
                    "subjects": {"type": "array", "items": {"type": "string"}},
                    "knowers": {"type": "array", "items": {"type": "string"}},
                    "unaware": {"type": "array", "items": {"type": "string"}},
                    "fact": {"type": "string"},
                    "stance": {
                        "type": "string",
                        "enum": ["knows", "suspects", "believes_false", "unaware"],
                    },
                    "via": {"type": "string"},
                    "thread_id": {"type": "string"},
                    "text_en": {"type": "string"},
                    "due_ig_time": {"type": "string"},
                    "status": {"type": "string", "enum": ["open", "resolved", "dropped"]},
                },
                "required": ["op"],
            },
        }
    },
    "required": ["ops"],
}

CARD_SEED_SYSTEM_PROMPT = """You are Chronicle Card Seeder. Given a Character Card (CCV2/CCV3), Group member list, or World Info / Lorebook digest, extract ONLY a clean structural scaffold of the starting world so Chronicle knows the cast, places, visuals, and starting relationships before roleplay begins.

Allowed "op" values ONLY:
- "entity.create": {ref:"new:...", kind:"npc"|"location"|"faction"|"item", canonical_name, aliases:[]}
- "entity.alias.add": {entity, alias}
- "entity.field.set": {entity, path ("bio.role"|"visual.gender"|"visual.summary"|"attire.default"|"persona.summary"|"status.summary"), value, lock:"soft"|"none"}
- "relation.set": {a, b, metric:"trust"|"affection"|"fear"|"respect", value:-100..100, reason}
- "relation.delta": {a, b, metric:"trust"|"affection"|"fear"|"respect", delta:-15..15, reason}
- "tracker.set": {key:"loc.<entity>", value}
- "fact.add": {ref:"new:f1", statement_en, truth:"true"|"false"|"unknown", secrecy:"secret"|"restricted", subjects:[], knowers:[], unaware:[]}
- "knowledge.set": {entity, fact, stance:"knows"|"suspects"|"believes_false"|"unaware", via:"import"}
- "thread.upsert": {thread_id, text_en, entities:[], status:"open"}

Rules:
1. Return valid JSON matching {"ops": [...]}.
2. Keep descriptions concise and structural: 1 short sentence for bio.role, concise tags/phrases for visual.summary & attire.default (omit pregnancy/fertility terms from visual/attire), brief persona.summary. Do NOT copy long lore paragraphs or prose blocks into facts or fields.
3. NEVER emit "episode.add", "time.set", or "time.advance". Cards represent starting setup, not played timeline history.
4. Reuse existing entity IDs from the Cheat Sheet whenever an entity already exists. Always use the Cheat Sheet's user entity ID (e.g. "player") for {{user}} / protagonist — never create a duplicate user entity.
5. Only emit "fact.add" when the card defines a concrete secret or strict knowledge boundary (who knows vs who is unaware). Leave ordinary public flavor lore in the card prompt.
6. Only emit "thread.upsert" if the scenario starts with an explicit immediate objective or hook.
7. Avoid isolated floating NPCs: whenever a character's workplace, home, faction hub, or starting place is stated in the card/lorebook, emit a "tracker.set" with key "loc.<entity_id_or_ref>" and value "<location_entity_id_or_ref>". Whenever an NPC has any stated or implied employment, family, leadership, friendship, or rivalry link (including staff working under player or another manager), emit at least one initial "relation.set" (trust/respect/affection/fear) connecting them to player or the relevant NPC."""


def _unwrap_card_dict(raw: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return normalized inner character dict + detected spec label."""
    if not isinstance(raw, dict):
        return {}, "unknown"
    data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    spec = str(raw.get("spec") or ("chara_card_v2" if data else "card"))
    merged: dict[str, Any] = {}
    for key in (
        "name",
        "description",
        "personality",
        "scenario",
        "first_mes",
        "creator_notes",
        "system_prompt",
        "post_history_instructions",
        "character_book",
    ):
        val = data.get(key)
        if not val:
            val = raw.get(key)
        if val:
            merged[key] = val
    return merged, spec


def _normalize_lorebook_entries(book: Any) -> list[dict[str, str]]:
    """Extract enabled lorebook entries across CCV2/CCV3 and standalone World Info schemas."""
    if not book:
        return []
    raw_entries: Any = book.get("entries") if isinstance(book, dict) else book
    if isinstance(raw_entries, dict):
        items = list(raw_entries.values())
    elif isinstance(raw_entries, list):
        items = raw_entries
    else:
        return []

    out: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("enabled") is False or item.get("disable") is True:
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        title = str(item.get("name") or item.get("comment") or "").strip()
        keys_raw = item.get("keys") if item.get("keys") is not None else item.get("key")
        if isinstance(keys_raw, list):
            keys_str = ", ".join(str(k).strip() for k in keys_raw if str(k).strip())
        elif isinstance(keys_raw, str):
            keys_str = keys_raw.strip()
        else:
            keys_str = ""
        out.append({"title": title, "keys": keys_str, "content": content})
    return out


def extract_card_digest(card_data: dict[str, Any], *, max_chars: int = 14000) -> dict[str, Any]:
    """Build a bounded, readable text digest from CCV2/CCV3 cards, groups, or World Info JSON."""
    if not isinstance(card_data, dict):
        return {"name": "Card", "spec": "unknown", "lorebook_entries_count": 0, "digest_text": ""}

    sections: list[str] = []
    lore_count = 0

    # Case 1: Group chat members payload
    if isinstance(card_data.get("members"), list) and card_data["members"]:
        grp_name = str(card_data.get("name") or "Group Chat").strip()
        spec = "group_chat"
        sections.append(f"=== GROUP CHAT: {grp_name} ===")
        for idx, member in enumerate(card_data["members"], start=1):
            if not isinstance(member, dict):
                continue
            inner, _ = _unwrap_card_dict(member)
            mname = str(inner.get("name") or f"Member {idx}").strip()
            parts = [f"--- MEMBER {idx}: {mname} ---"]
            for fld, cap in (("description", 1800), ("personality", 800), ("scenario", 800)):
                txt = str(inner.get(fld) or "").strip()
                if txt:
                    parts.append(f"[{fld.upper()}]\n{txt[:cap]}")
            entries = _normalize_lorebook_entries(inner.get("character_book"))
            lore_count += len(entries)
            for e in entries[:15]:
                hdr = e["title"] or e["keys"] or "Entry"
                parts.append(f"[LORE: {hdr} | keys={e['keys']}]\n{e['content'][:700]}")
            sections.append("\n\n".join(parts))
        digest = "\n\n".join(sections)[:max_chars].strip()
        return {
            "name": grp_name,
            "spec": spec,
            "lorebook_entries_count": lore_count,
            "digest_text": digest,
        }

    # Case 2: Standalone World Info / Lorebook JSON
    if "entries" in card_data and not any(
        k in card_data for k in ("description", "first_mes", "personality", "data")
    ):
        lb_name = str(card_data.get("name") or "Standalone Lorebook").strip()
        entries = _normalize_lorebook_entries(card_data)
        lore_count = len(entries)
        sections.append(f"=== LOREBOOK: {lb_name} ({lore_count} enabled entries) ===")
        for e in entries:
            hdr = e["title"] or e["keys"] or "Entry"
            sections.append(f"[LORE: {hdr} | keys={e['keys']}]\n{e['content'][:1200]}")
        digest = "\n\n".join(sections)[:max_chars].strip()
        return {
            "name": lb_name,
            "spec": "lorebook",
            "lorebook_entries_count": lore_count,
            "digest_text": digest,
        }

    # Case 3: Standard CCV1 / CCV2 / CCV3 / SillyTavern character object
    inner, spec = _unwrap_card_dict(card_data)
    char_name = str(inner.get("name") or "Unnamed Character").strip()
    sections.append(f"=== CHARACTER CARD ({spec}): {char_name} ===")

    for fld, label, cap in (
        ("description", "DESCRIPTION", 4200),
        ("personality", "PERSONALITY", 1800),
        ("scenario", "SCENARIO", 1800),
        ("first_mes", "FIRST MESSAGE (GREETING EXCERPT)", 1800),
        ("creator_notes", "CREATOR NOTES", 900),
    ):
        val = str(inner.get(fld) or "").strip()
        if val:
            if len(val) > cap:
                val = val[: cap - 1].rstrip() + "…"
            sections.append(f"[{label}]\n{val}")

    entries = _normalize_lorebook_entries(inner.get("character_book"))
    lore_count = len(entries)
    if entries:
        sections.append(f"=== EMBEDDED LOREBOOK ({lore_count} enabled entries) ===")
        for e in entries:
            hdr = e["title"] or e["keys"] or "Entry"
            block = f"[LORE: {hdr}" + (f" | keys={e['keys']}" if e["keys"] else "") + f"]\n{e['content'][:1000]}"
            sections.append(block)

    # Assemble within max_chars budget cleanly on section boundaries
    out_parts: list[str] = []
    used = 0
    for sec in sections:
        add_len = len(sec) + (2 if out_parts else 0)
        if used + add_len <= max_chars:
            out_parts.append(sec)
            used += add_len
        elif not out_parts:
            out_parts.append(sec[:max_chars])
            break
        else:
            rem = max_chars - used - 2
            if rem > 160:
                out_parts.append(sec[: rem - 1].rstrip() + "…")
            break

    return {
        "name": char_name,
        "spec": spec,
        "lorebook_entries_count": lore_count,
        "digest_text": "\n\n".join(out_parts),
    }


def build_card_seed_request(
    db: Database,
    chat_id: str,
    card_data: dict[str, Any],
    *,
    model: str = "google/gemma-3n-e4b",
    ttl_seconds: int = 120,
) -> dict[str, Any]:
    """Build an OpenAI-compatible structured extraction request for seeding a character card."""
    chat_row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    cal = (
        CalendarConfig.model_validate(json.loads(chat_row["calendar_config"]))
        if chat_row and chat_row["calendar_config"]
        else default_generic_calendar()
    )

    cheat_sheet = _build_cheat_sheet(db, chat_id, cal)
    digest = extract_card_digest(card_data)
    user_prompt = (
        f"{cheat_sheet}\n\n"
        "CARD / LOREBOOK INPUT (seed starting entities, visuals, locations, factions, initial relations, and explicit secrets ONLY):\n\n"
        f"{digest['digest_text']}"
    )

    lm_request = {
        "model": model or "google/gemma-3n-e4b",
        "temperature": 0.1,
        "ttl": ttl_seconds,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "chronicle_card_seed_ops",
                "strict": True,
                "schema": CARD_SEED_JSON_SCHEMA,
            },
        },
        "messages": [
            {"role": "system", "content": CARD_SEED_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    return {
        "lm_request": lm_request,
        "card_name": digest["name"],
        "spec": digest["spec"],
        "lorebook_entries_count": digest["lorebook_entries_count"],
        "digest_chars": len(digest["digest_text"]),
    }


async def commit_card_seed_result(
    db: Database,
    chat_id: str,
    raw_content: str,
    *,
    extractor_model: str = "",
    embed_client: EmbeddingClient | None = None,
) -> dict[str, Any]:
    """Parse LLM card-seed JSON, preserve existing locks/entities, and commit as import ops at ord=0.5."""
    raw_ops = parse_extractor_json(raw_content)

    chat_row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    cal = (
        CalendarConfig.model_validate(json.loads(chat_row["calendar_config"]))
        if chat_row and chat_row["calendar_config"]
        else default_generic_calendar()
    )

    user_row = db.read().execute(
        """
        SELECT entity_id FROM entities
        WHERE chat_id=? AND kind='user' AND active=1
        ORDER BY CASE WHEN entity_id='player' THEN 0 ELSE 1 END, entity_id ASC
        LIMIT 1
        """,
        (chat_id,),
    ).fetchone()
    canonical_user_eid = str(user_row["entity_id"]) if user_row else ""

    existing_ents = {
        str(r["entity_id"]): (str(r["kind"] or "npc"), str(r["canonical_name"]))
        for r in db.read()
        .execute(
            "SELECT entity_id, kind, canonical_name FROM entities WHERE chat_id=? AND active=1",
            (chat_id,),
        )
        .fetchall()
    }
    existing_aliases: set[tuple[str, str]] = {
        (str(r["entity_id"]), normalize_name(str(r["alias_display"])))
        for r in db.read()
        .execute(
            "SELECT entity_id, alias_display FROM entity_aliases WHERE chat_id=?",
            (chat_id,),
        )
        .fetchall()
    }

    seed_ref_map: dict[str, str] = {}
    envelopes: list[OpEnvelope] = []
    dropped_schema = 0
    skipped_hard_locked = 0

    def _remap(val: str) -> str:
        s = (val or "").strip()
        if not s:
            return s
        s = seed_ref_map.get(s, s)
        if canonical_user_eid and s.lower() in _USER_REF_ALIASES:
            return canonical_user_eid
        return s

    for item in raw_ops:
        if not isinstance(item, dict):
            dropped_schema += 1
            continue
        cleaned = dict(item)
        op_name = str(cleaned.get("op") or "").strip()
        if op_name in _OP_ALIASES:
            op_name = _OP_ALIASES[op_name]
            cleaned["op"] = op_name

        if op_name not in CARD_SEED_ALLOWED_OPS:
            dropped_schema += 1
            continue

        # Normalize optional numeric field alias for relation.set
        if op_name == "relation.set" and cleaned.get("value") is None and cleaned.get("value_num") is not None:
            cleaned["value"] = cleaned.pop("value_num")

        try:
            env = OpEnvelope.model_validate(cleaned)
        except Exception:
            dropped_schema += 1
            continue

        if env.op == "entity.create":
            canon = (env.canonical_name or "").strip()
            norm_canon = normalize_name(canon, strip_honorific=False, strip_possessive=False)
            raw_eid = (env.entity or "").strip()
            is_user_dup = bool(
                canonical_user_eid
                and (
                    raw_eid.lower() in _USER_REF_ALIASES
                    or norm_canon in ("player", "user")
                    or env.kind == "user"
                )
            )
            if is_user_dup:
                if env.ref:
                    seed_ref_map[env.ref] = canonical_user_eid
                continue

            eid = raw_eid or slugify_entity_id(canon, env.kind)
            if eid in existing_ents:
                # Preserve existing kind/canonical_name and only add genuinely new aliases
                if env.ref:
                    seed_ref_map[env.ref] = eid
                for al in env.aliases:
                    al_str = str(al).strip()
                    al_norm = normalize_name(al_str)
                    if al_str and al_norm and (eid, al_norm) not in existing_aliases:
                        existing_aliases.add((eid, al_norm))
                        envelopes.append(OpEnvelope(op="entity.alias.add", entity=eid, alias=al_str))
                continue

            env.entity = eid
            if env.ref:
                seed_ref_map[env.ref] = eid
            existing_ents[eid] = (env.kind, canon or eid)
            envelopes.append(env)
            continue

        if env.op == "entity.alias.add":
            env.entity = _remap(env.entity)
            envelopes.append(env)
            continue

        if env.op == "entity.field.set":
            env.entity = _remap(env.entity)
            path = (env.path or "").strip()
            eff_eid = env.entity
            cur_lock = _current_field_lock(db, chat_id, eff_eid, path, env.layer)
            if cur_lock == "hard":
                skipped_hard_locked += 1
                continue
            if (is_visual_namespace(path) or path == "attire.default") and env.lock in ("", "none"):
                env.lock = "soft"
            envelopes.append(env)
            continue

        if env.op in ("relation.set", "relation.delta"):
            env.a = _remap(env.a)
            env.b = _remap(env.b)
            envelopes.append(env)
            continue

        if env.op == "tracker.set":
            key = (env.key or "").strip()
            for prefix in ("loc.", "preg.", "cycle."):
                if key.startswith(prefix):
                    env.key = f"{prefix}{_remap(key[len(prefix):])}"
                    if prefix == "loc." and isinstance(env.value, str):
                        env.value = _remap(env.value)
                    break
            envelopes.append(env)
            continue

        if env.op == "fact.add":
            env.subjects = [_remap(x) for x in env.subjects]
            env.knowers = [_remap(x) for x in env.knowers]
            env.unaware = [_remap(x) for x in env.unaware]
            envelopes.append(env)
            continue

        if env.op == "knowledge.set":
            env.entity = _remap(env.entity)
            envelopes.append(env)
            continue

        if env.op == "thread.upsert":
            env.entities = [_remap(x) for x in env.entities]
            envelopes.append(env)
            continue

    src_hash = hashlib.sha1(raw_content.encode("utf-8")).hexdigest()[:16]
    val_res = validate_and_insert_ops(
        db,
        chat_id,
        envelopes,
        source_uid="card_seed",
        source_hash=src_hash,
        ord_val=0.5,
        source_kind="import",
        extractor_model=extractor_model,
        cal_config=cal,
    )

    if val_res["affected_targets"]:
        reproject_targets(db, chat_id, val_res["affected_targets"])

    embedded_count = 0
    if embed_client is not None:
        try:
            embedded_count = await index_pending_embeddings(db, chat_id, embed_client)
        except Exception:
            embedded_count = 0

    entities_seeded = sum(1 for e in envelopes if e.op == "entity.create")
    relations_seeded = sum(1 for e in envelopes if e.op in ("relation.set", "relation.delta"))
    fields_seeded = sum(1 for e in envelopes if e.op == "entity.field.set")
    facts_seeded = sum(1 for e in envelopes if e.op == "fact.add")

    return {
        "ok": True,
        "chat_id": chat_id,
        "applied": val_res["applied"],
        "entities_seeded": entities_seeded,
        "relations_seeded": relations_seeded,
        "fields_seeded": fields_seeded,
        "facts_seeded": facts_seeded,
        "dropped_schema": dropped_schema,
        "skipped_hard_locked": skipped_hard_locked,
        "embedded": embedded_count,
    }
