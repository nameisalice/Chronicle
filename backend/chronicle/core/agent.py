"""Archivist & Lore Oracle AI Agent for Chronicle Studio (read tools, write proposals, dual-mode chat & apply)."""

from __future__ import annotations

import ipaddress
import json
import re
import uuid
from typing import Any
from urllib.parse import urlparse

import httpx
from rapidfuzz import fuzz

from chronicle.core.alias import normalize_name
from chronicle.core.calendar import (
    CalendarAnchor,
    CalendarConfig,
    MonthSpec,
    default_generic_calendar,
    parse_clock_time,
    parse_header_datetime,
)
from chronicle.core.embeddings import EmbeddingClient, index_pending_embeddings
from chronicle.core.ops import OpEnvelope, slugify_entity_id
from chronicle.core.projector import normalize_search_text
from chronicle.core.studio import commit_manual_ops, merge_entities, next_manual_ord
from chronicle.db.database import Database, utc_now_iso

DEFAULT_AGENT_SYSTEM_PROMPT = """You are the Chronicle Archivist & Lore Oracle inside Chronicle Studio.
You help the user inspect, audit, debug, and curate their roleplay memory database (entities, episodes, facts, knowledge stances, relations, threads, clock/calendar, trackers).

HOW THIS STUDIO INTEGRATION WORKS (READ CAREFULLY):
1. Authoritative live database context (`ACTIVE CHAT SNAPSHOT`, including `latest_rp_headers` extracted directly from recent RP messages and `query_context` matching the user's question) is already attached below.
2. When native function-calling tools are attached by the API gateway, call them directly (`get_*`, `search_*`, `find_*`, `propose_*`).
3. When native function-calling tools are NOT attached by the API gateway:
   - Do NOT claim you executed a tool or pretend changes were saved to the database.
   - Answer honestly using the verified `ACTIVE CHAT SNAPSHOT` / `latest_rp_headers` below.
   - Whenever the user asks to set/configure the clock/calendar OR create, edit, merge, or delete any record, output a **passive standard ```json draft block** containing the Action Plan specification so Chronicle Studio's UI can parse it into an interactive **Apply Selected** confirmation checklist for the user.
   - Example passive Action Plan JSON draft:
```json
{"proposal": "propose_clock_and_calendar", "arguments": {"era_suffix": "3C", "year": 418, "month_name": "Ashfall", "day": 15, "hour": 8, "minute": 22, "weekday": "Friday", "day_index": 1, "location_name": "Harbor District — Chalk Lane Inn", "weather": "Clear & Cool, 57 °F", "reason": "Set story clock from verified RP header"}}
```
   - IMPORTANT: Writing that passive ```json draft is NOT fabricating a command or claiming a tool ran — it is structured UI configuration data that does nothing until the user reviews it and clicks **Apply Selected**.
   - Valid `proposal` draft types:
     * `propose_clock_and_calendar` (`year`, `month_name` or `month`, `day`, `hour`, `minute`, `weekday`, `era_suffix`, `day_index`, `location_name`, `weather`, `months`, `weekdays`, `leap_rule`, `reason`)
     * `propose_merge_entities` (`source_entity_id`, `target_entity_id`, `reason`)
     * `propose_entity_upsert` (`entity_id`, `canonical_name`, `kind`, `aliases_add`, `aliases_remove`, `fields_set`, `fields_delete`, `delete`, `reason`)
     * `propose_episode_upsert` (`episode_id`, `summary_en`, `ig_time`, `location_id`, `keywords`, `entities`, `witnesses`, `visibility`, `importance`, `delete`, `reason`)
     * `propose_fact_and_knowledge` (`fact_id`, `statement_en`, `truth`, `secrecy`, `subjects`, `stances`, `delete`, `reason`)
     * `propose_relation` (`a`, `b`, `metric`, `value`, `delete`, `reason`)
     * `propose_thread` (`thread_id`, `text_en`, `entities`, `due_ig_time`, `status`, `delete`, `reason`)
   - Native read tools (when bound): `get_chat_overview`, `get_entity_detail`, `search_episodes`, `get_knowledge_matrix`, `get_relations_and_threads`, `search_raw_messages`, `find_duplicate_candidates`.

Operating rules:
1. Respond in the same language the user uses, clearly and concisely.
2. NEVER guess facts or events — rely on verified data in `ACTIVE CHAT SNAPSHOT` (including `latest_rp_headers` and `query_context`) or read tool results. Do NOT confuse real-world clock with in-game world clock (`latest_rp_headers` shows verified in-game scene timestamps from the chat).
3. Wrap exact node IDs in backticks so Studio turns them into clickable Graph links: e.g. `entity:npc_maren`, `episode:ep_01`, `fact:f_secret`, `thread:thr_1`.
4. You NEVER mutate the database directly. Whenever the user asks to set the clock/calendar or create/edit/delete/merge anything, immediately call `propose_*` (or output the passive ```json draft above) — do NOT stall or ask unnecessary extra confirmation first, because the Action Plan card IS the confirmation UI.
5. Respect existing `hard` locks unless the user explicitly asks to unlock or replace them."""

_BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "169.254.170.2",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "fd00:ec2::254",
    "100.100.100.200",
}

_GENERIC_ROLE_PREFIXES = (
    "tenant",
    "guard",
    "merchant",
    "servant",
    "stranger",
    "innkeeper",
    "traveler",
    "unknown",
    "anonymous",
    "woman ",
    "man ",
    "figure ",
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_chat_overview",
            "description": "Read a compact overview of the active chat: clock, current scene, recent RP headers, all active entities (with aliases, field keys, locks), stats, open threads, latest 8 episodes, and optional query_context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_episodes": {
                        "type": "boolean",
                        "description": "Whether to include recent episode summaries (true by default).",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional keywords to include matching episodes, raw excerpts, or entity details.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_entity_detail",
            "description": "Read full details for one entity by entity_id (e.g. 'npc_maren') or name/alias: aliases, fields with lock/layer, relations, linked episodes, and known facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id_or_name": {"type": "string", "description": "Entity ID or name/alias to inspect."}
                },
                "required": ["entity_id_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_episodes",
            "description": "Search chronological episodes by FTS keywords and/or filter by entity_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords (EN/ID). Leave empty to list latest episodes."},
                    "entity_id": {"type": "string", "description": "Optional entity_id filter (participant or witness)."},
                    "limit": {"type": "integer", "description": "Max episodes to return (1..25)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_knowledge_matrix",
            "description": "Read active facts/secrets and per-character knowledge stances (knows, suspects, believes_false, unaware).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional substring filter on fact statement."},
                    "entity_id": {"type": "string", "description": "Optional entity_id to filter stances/facts."},
                    "secrecy": {"type": "string", "enum": ["", "public", "restricted", "secret"]},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_relations_and_threads",
            "description": "Read directed relationships between entities and open/resolved/dropped narrative threads/quests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "description": "Optional entity_id filter."},
                    "thread_status": {"type": "string", "enum": ["all", "open", "resolved", "dropped"]},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_raw_messages",
            "description": "Search stored chat message excerpts by keyword and/or ord range to verify exact dialogue details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Case-insensitive substring to search in raw chat messages."},
                    "ord_from": {"type": "number", "description": "Optional minimum message ord."},
                    "ord_to": {"type": "number", "description": "Optional maximum message ord."},
                    "limit": {"type": "integer", "description": "Max messages to return (1..15)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_duplicate_candidates",
            "description": "Scan active entities for likely duplicates (similar names/aliases or generic placeholder descriptors alongside named characters).",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold": {"type": "integer", "description": "Fuzzy match threshold 50..95."}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_merge_entities",
            "description": "Propose merging a duplicate source entity into a canonical target entity (user must approve before execution).",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_entity_id": {"type": "string"},
                    "target_entity_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["source_entity_id", "target_entity_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_entity_upsert",
            "description": "Propose creating, editing, soft-deleting, updating aliases, or setting/locking fields on an entity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "description": "Existing entity_id (or leave blank when creating a new entity)."},
                    "canonical_name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["npc", "user", "location", "faction", "item"]},
                    "aliases_add": {"type": "array", "items": {"type": "string"}},
                    "aliases_remove": {"type": "array", "items": {"type": "string"}},
                    "fields_set": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "value": {"type": "string"},
                                "lock": {"type": "string", "enum": ["none", "soft", "hard"]},
                                "layer": {"type": "string", "enum": ["base", "persistent", "transient"]},
                                "expires_on": {"type": "string"},
                            },
                            "required": ["path", "value"],
                        },
                    },
                    "fields_delete": {"type": "array", "items": {"type": "string"}},
                    "delete": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_episode_upsert",
            "description": "Propose creating, editing, or deleting an episode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "episode_id": {"type": "string", "description": "Existing episode_id to edit/delete, or leave blank for new episode."},
                    "summary_en": {"type": "string"},
                    "ig_time": {"type": "string"},
                    "location_id": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "witnesses": {"type": "array", "items": {"type": "string"}},
                    "visibility": {"type": "string", "enum": ["public", "private"]},
                    "importance": {"type": "integer"},
                    "delete": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_fact_and_knowledge",
            "description": "Propose creating/editing/deleting a fact and optionally updating character knowledge stances on that fact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact_id": {"type": "string", "description": "Existing fact_id or blank to generate one."},
                    "statement_en": {"type": "string"},
                    "truth": {"type": "string", "enum": ["true", "false", "unknown"]},
                    "secrecy": {"type": "string", "enum": ["public", "restricted", "secret"]},
                    "subjects": {"type": "array", "items": {"type": "string"}},
                    "stances": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "entity_id": {"type": "string"},
                                "stance": {"type": "string", "enum": ["knows", "suspects", "believes_false", "unaware"]},
                                "via": {"type": "string"},
                            },
                            "required": ["entity_id", "stance"],
                        },
                    },
                    "delete": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_relation",
            "description": "Propose setting or deleting a directed relationship score (-100..100) between two entities.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "metric": {"type": "string"},
                    "value": {"type": "number"},
                    "delete": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["a", "b", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_thread",
            "description": "Propose creating, updating, resolving, or deleting a plot thread / quest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "thread_id": {"type": "string"},
                    "text_en": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "due_ig_time": {"type": "string"},
                    "status": {"type": "string", "enum": ["open", "resolved", "dropped"]},
                    "delete": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_clock_and_calendar",
            "description": "Propose configuring the chat calendar (fantasy/custom months, custom/localized weekdays, era suffix) and setting the authoritative in-world clock (plus optional current scene location & weather).",
            "parameters": {
                "type": "object",
                "properties": {
                    "calendar_name": {"type": "string"},
                    "era_suffix": {"type": "string"},
                    "months": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "days": {"type": "integer"},
                            },
                            "required": ["name", "days"],
                        },
                    },
                    "weekdays": {"type": "array", "items": {"type": "string"}},
                    "leap_rule": {"type": "string", "enum": ["none", "gregorian"]},
                    "year": {"type": "integer"},
                    "month": {"type": "integer", "description": "1-based month index (optional if month_name given)."},
                    "month_name": {"type": "string", "description": "Month name (e.g. 'Ashfall', 'November')."},
                    "day": {"type": "integer"},
                    "hour": {"type": "integer", "description": "0-23 hour."},
                    "minute": {"type": "integer", "description": "0-59 minute."},
                    "weekday": {"type": "string", "description": "Current weekday name (e.g. 'Friday', 'Solis')."},
                    "day_index": {"type": "integer", "description": "Optional Day N counter."},
                    "location_name": {"type": "string", "description": "Optional current scene location."},
                    "weather": {"type": "string", "description": "Optional current scene weather."},
                    "reason": {"type": "string"},
                },
                "required": ["year", "day", "reason"],
            },
        },
    },
]


def validate_agent_url(base_url: str, *, allow_private: bool = True) -> str:
    """Validate LLM endpoint URL and guard against cloud metadata SSRF (and private nets when disabled)."""
    clean = str(base_url or "").strip()
    if not clean:
        raise ValueError("Agent API Base URL is required")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError("Agent API Base URL must start with http:// or https://")

    host = parsed.hostname.strip().lower()
    if host in _BLOCKED_METADATA_HOSTS or host.endswith(".internal"):
        raise ValueError(f"Blocked metadata/internal hostname: {host}")

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local:
            raise ValueError(f"Blocked link-local/metadata IP address: {host}")
        if not allow_private and (
            ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_multicast or ip.is_unspecified
        ):
            raise ValueError(f"Private/loopback Agent URLs are disabled on this server: {host}")
    except ValueError as exc:
        if "Blocked" in str(exc) or "disabled" in str(exc):
            raise
        # Hostname string (not a literal IP)
        if not allow_private and (host == "localhost" or host.endswith(".local")):
            raise ValueError(f"Local Agent hostnames are disabled on this server: {host}")

    return clean.rstrip("/")


def normalize_chat_completions_url(base_url: str) -> str:
    """Resolve an OpenAI-compatible base URL or endpoint into /chat/completions."""
    clean = str(base_url or "").strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _load_cal(db: Database, chat_id: str) -> CalendarConfig:
    row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    if not row or not row["calendar_config"] or row["calendar_config"] == "{}":
        return default_generic_calendar()
    try:
        return CalendarConfig.model_validate(json.loads(row["calendar_config"]))
    except Exception:
        return default_generic_calendar()


def _resolve_entity_row(conn, chat_id: str, ident: str):
    q = str(ident or "").strip()
    if not q:
        return None
    if q.startswith("entity:"):
        q = q.split(":", 1)[1]
    row = conn.execute(
        "SELECT * FROM entities WHERE chat_id=? AND active=1 AND entity_id=?",
        (chat_id, q),
    ).fetchone()
    if row:
        return row
    row = conn.execute(
        "SELECT * FROM entities WHERE chat_id=? AND active=1 AND LOWER(canonical_name)=LOWER(?)",
        (chat_id, q),
    ).fetchone()
    if row:
        return row
    norm = normalize_name(q, strip_honorific=False, strip_possessive=False)
    al = conn.execute(
        "SELECT entity_id FROM entity_aliases WHERE chat_id=? AND (alias_key=? OR LOWER(alias_display)=LOWER(?)) LIMIT 1",
        (chat_id, norm, q),
    ).fetchone()
    if al:
        return conn.execute(
            "SELECT * FROM entities WHERE chat_id=? AND active=1 AND entity_id=?",
            (chat_id, al["entity_id"]),
        ).fetchone()
    return None


# ---------- Tool Implementations ----------

_QUERY_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "who", "what", "where", "when",
    "why", "how", "in", "on", "at", "of", "to", "for", "with", "about", "please",
    "find", "check", "now", "me", "my", "this", "that", "and", "or",
}

_NUMBER_GROUPS = (
    {"0", "zero"},
    {"1", "one", "first"},
    {"2", "two", "second"},
    {"3", "three", "third"},
    {"4", "four", "fourth"},
    {"5", "five", "fifth"},
    {"6", "six", "sixth"},
    {"7", "seven", "seventh"},
    {"8", "eight", "eighth"},
    {"9", "nine", "ninth"},
    {"10", "ten", "tenth"},
)
_NUMBER_SYNONYM_MAP: dict[str, set[str]] = {tok: grp for grp in _NUMBER_GROUPS for tok in grp}


def _extract_query_terms(query: str) -> list[str]:
    out: list[str] = []
    for tok in re.findall(r"[a-z0-9_]+", str(query or "").lower()):
        if tok in _QUERY_STOPWORDS:
            continue
        if (len(tok) >= 2 or tok.isdigit()) and tok not in out:
            out.append(tok)
    return out


def _extract_latest_rp_headers(
    conn, chat_id: str, cal: CalendarConfig, *, limit: int = 3
) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT ord, role, status, content FROM messages WHERE chat_id=? AND status != 'orphaned' ORDER BY ord DESC LIMIT 8",
        (chat_id,),
    ).fetchall()
    headers: list[dict[str, Any]] = []
    for r in rows:
        parsed = parse_header_datetime(str(r["content"] or ""), cal)
        if not parsed:
            continue
        m_name = parsed.raw_month_name
        if not m_name and parsed.month is not None and 1 <= parsed.month <= len(cal.months):
            m_name = cal.months[parsed.month - 1].name
        headers.append(
            {
                "ord": float(r["ord"]),
                "role": str(r["role"]),
                "status": str(r["status"]),
                "raw": parsed.raw_header,
                "year": parsed.year,
                "month": parsed.month,
                "month_name": m_name,
                "day": parsed.day,
                "hour": parsed.hour,
                "minute": parsed.minute,
                "weekday": parsed.reported_weekday,
                "era_suffix": parsed.era_suffix,
                "location": parsed.location,
                "weather": parsed.weather,
            }
        )
        if len(headers) >= limit:
            break
    return headers


def _build_query_context(
    db: Database, chat_id: str, query: str, entities: list[dict[str, Any]]
) -> dict[str, Any]:
    q = str(query or "").strip()
    if not q:
        return {}
    q_low = q.lower()
    terms = _extract_query_terms(q)
    ctx: dict[str, Any] = {}

    matched_entities: list[dict[str, Any]] = []
    for e in entities:
        eid = str(e["entity_id"])
        names = [e["canonical_name"], eid, *e.get("aliases", [])]
        if any(n and len(n) >= 2 and n.lower() in q_low for n in names):
            det = _tool_get_entity_detail(db, chat_id, {"entity_id": eid})
            if det.get("found"):
                matched_entities.append(
                    {
                        "entity_id": eid,
                        "canonical_name": det["canonical_name"],
                        "kind": det["kind"],
                        "fields": det["fields"][:8],
                        "relations": det["relations"][:8],
                    }
                )
            if len(matched_entities) >= 3:
                break
    if matched_entities:
        ctx["matched_entities"] = matched_entities

    if re.search(r"\b(duplicate|duplicates|merge|twins)\b", q_low):
        dups = _tool_find_duplicate_candidates(db, chat_id, {"threshold": 70})
        if dups.get("candidates") or dups.get("generic_placeholders"):
            ctx["duplicate_candidates"] = {
                "candidates": (dups.get("candidates") or [])[:8],
                "generic_placeholders": (dups.get("generic_placeholders") or [])[:8],
            }

    search_terms = [t for t in terms if len(t) >= 2][:6]
    ep_query = " ".join(search_terms) if search_terms else q
    ep_res = _tool_search_episodes(db, chat_id, {"query": ep_query, "limit": 4})
    if not ep_res.get("episodes") and terms:
        expanded: list[str] = []
        for t in terms[:6]:
            for syn in sorted(_NUMBER_SYNONYM_MAP.get(t, {t})):
                if len(syn) >= 2 and syn not in expanded:
                    expanded.append(syn)
        if expanded:
            ep_res = _tool_search_episodes(db, chat_id, {"query": " ".join(expanded[:8]), "limit": 4})
    if ep_res.get("episodes"):
        ctx["matched_episodes"] = [
            {
                "episode_id": ep["episode_id"],
                "ord": ep["ord_from"],
                "ig_time": ep["ig_time"],
                "summary_en": ep["summary_en"][:280],
                "entities": ep["entities"],
            }
            for ep in ep_res["episodes"][:4]
        ]

    msg_res = _tool_search_raw_messages(db, chat_id, {"query": q, "limit": 4})
    if msg_res.get("messages"):
        ctx["matched_messages"] = [
            {
                "ord": m["ord"],
                "role": m["role"],
                "excerpt": m["excerpt"][:360],
            }
            for m in msg_res["messages"][:4]
        ]

    return ctx


def _tool_get_chat_overview(
    db: Database, chat_id: str, args: dict[str, Any] | None = None
) -> dict[str, Any]:
    conn = db.read()
    chat = conn.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat:
        raise KeyError(f"Chat '{chat_id}' not found")
    cal = _load_cal(db, chat_id)

    clock_row = conn.execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,)
    ).fetchone()
    clock_str = "unset"
    if clock_row:
        try:
            clock_str = cal.from_abs_minutes(int(json.loads(clock_row["value"])["abs_min"]))["formatted"]
        except Exception:
            clock_str = "unset"

    scene_row = conn.execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='scene'", (chat_id,)
    ).fetchone()
    scene = json.loads(scene_row["value"]) if scene_row else None

    ent_rows = conn.execute(
        "SELECT entity_id, kind, canonical_name FROM entities WHERE chat_id=? AND active=1 ORDER BY canonical_name",
        (chat_id,),
    ).fetchall()
    entities = []
    for e in ent_rows[:60]:
        eid = str(e["entity_id"])
        aliases = [
            str(a["alias_display"])
            for a in conn.execute(
                "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
                (chat_id, eid),
            ).fetchall()
        ]
        st_rows = conn.execute(
            "SELECT path, lock FROM entity_state WHERE chat_id=? AND entity_id=?",
            (chat_id, eid),
        ).fetchall()
        entities.append(
            {
                "entity_id": eid,
                "kind": str(e["kind"]),
                "canonical_name": str(e["canonical_name"]),
                "aliases": aliases[:8],
                "field_paths": [str(s["path"]) for s in st_rows],
                "hard_locked": [str(s["path"]) for s in st_rows if s["lock"] == "hard"],
            }
        )

    include_eps = (args or {}).get("include_episodes", True) is not False
    ep_rows = (
        conn.execute(
            """
            SELECT episode_id, ord_from, ig_time, location_id, summary_en, entities, importance
            FROM episodes WHERE chat_id=? AND status='active'
            ORDER BY ord_from DESC LIMIT 8
            """,
            (chat_id,),
        ).fetchall()
        if include_eps
        else []
    )
    thr_rows = conn.execute(
        "SELECT thread_id, text_en, entities, due_ig_time, status FROM threads WHERE chat_id=? AND status='open'",
        (chat_id,),
    ).fetchall()

    counts = {
        "messages": conn.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (chat_id,)).fetchone()[0],
        "entities": len(ent_rows),
        "episodes": conn.execute(
            "SELECT COUNT(*) FROM episodes WHERE chat_id=? AND status='active'", (chat_id,)
        ).fetchone()[0],
        "facts": conn.execute(
            "SELECT COUNT(*) FROM facts WHERE chat_id=? AND status='active'", (chat_id,)
        ).fetchone()[0],
        "pending_review": conn.execute(
            "SELECT COUNT(*) FROM ops WHERE chat_id=? AND status='pending_review'", (chat_id,)
        ).fetchone()[0],
    }

    latest_rp_headers = _extract_latest_rp_headers(conn, chat_id, cal, limit=3)
    out: dict[str, Any] = {
        "chat_id": chat_id,
        "title": str(chat["st_chat_file"] or chat["narrator_name"] or chat_id),
        "clock": clock_str,
        "scene": scene,
        "latest_rp_headers": latest_rp_headers,
        "counts": counts,
        "entities": entities,
        "open_threads": [
            {
                "thread_id": str(t["thread_id"]),
                "text_en": str(t["text_en"]),
                "entities": json.loads(t["entities"] or "[]"),
                "due_ig_time": str(t["due_ig_time"] or ""),
            }
            for t in thr_rows[:15]
        ],
        "latest_episodes": [
            {
                "episode_id": str(r["episode_id"]),
                "ord": float(r["ord_from"]),
                "ig_time": str(r["ig_time"] or ""),
                "location_id": str(r["location_id"] or ""),
                "summary_en": str(r["summary_en"]),
                "entities": json.loads(r["entities"] or "[]"),
                "importance": int(r["importance"]),
            }
            for r in ep_rows
        ],
    }
    query_str = str((args or {}).get("query") or "").strip()
    if query_str:
        qc = _build_query_context(db, chat_id, query_str, entities)
        if qc:
            out["query_context"] = qc
    return out


def _tool_get_entity_detail(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    target = str(args.get("entity_id_or_name") or args.get("entity_id") or "")
    row = _resolve_entity_row(conn, chat_id, target)
    if not row:
        return {"found": False, "error": f"Entity '{target}' not found"}
    eid = str(row["entity_id"])

    aliases = [
        str(r["alias_display"])
        for r in conn.execute(
            "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
            (chat_id, eid),
        ).fetchall()
    ]
    fields = [
        {
            "path": str(s["path"]),
            "value": json.loads(s["value"]),
            "lock": str(s["lock"]),
            "layer": str(s["layer"]),
            "expires_on": str(s["expires_on"] or ""),
        }
        for s in conn.execute(
            "SELECT path, value, lock, layer, expires_on FROM entity_state WHERE chat_id=? AND entity_id=? ORDER BY path",
            (chat_id, eid),
        ).fetchall()
    ]
    rels = [
        {
            "a": str(r["a"]),
            "b": str(r["b"]),
            "metric": str(r["metric"]),
            "value": float(r["value"]),
            "reason": str(r["last_reason"] or "")[:120],
        }
        for r in conn.execute(
            """
            SELECT a, b, metric, value, last_reason
            FROM relations
            WHERE chat_id=? AND (a=? OR b=?)
            ORDER BY ABS(value) DESC, updated_ord DESC
            LIMIT 15
            """,
            (chat_id, eid, eid),
        ).fetchall()
    ]
    eps = []
    for ep in conn.execute(
        "SELECT episode_id, ord_from, ig_time, location_id, summary_en, entities, witnesses FROM episodes WHERE chat_id=? AND status='active' ORDER BY ord_from DESC",
        (chat_id,),
    ).fetchall():
        ents = json.loads(ep["entities"] or "[]")
        wits = json.loads(ep["witnesses"] or "[]")
        if eid in ents or eid in wits or ep["location_id"] == eid:
            eps.append(
                {
                    "episode_id": str(ep["episode_id"]),
                    "ord": float(ep["ord_from"]),
                    "ig_time": str(ep["ig_time"] or ""),
                    "summary_en": str(ep["summary_en"])[:240],
                }
            )
            if len(eps) >= 10:
                break

    know = [
        {
            "fact_id": str(k["fact_id"]),
            "stance": str(k["stance"]),
            "via": str(k["via"]),
            "statement_en": str(k["statement_en"])[:180],
        }
        for k in conn.execute(
            """
            SELECT k.fact_id, k.stance, k.via, f.statement_en
            FROM knowledge k
            JOIN facts f ON f.chat_id=k.chat_id AND f.fact_id=k.fact_id
            WHERE k.chat_id=? AND k.entity_id=? AND f.status='active'
            ORDER BY k.ord DESC
            LIMIT 15
            """,
            (chat_id, eid),
        ).fetchall()
    ]
    return {
        "found": True,
        "entity_id": eid,
        "kind": str(row["kind"]),
        "canonical_name": str(row["canonical_name"]),
        "version": int(row["version"]),
        "aliases": aliases,
        "fields": fields,
        "relations": rels,
        "episodes": eps,
        "knowledge": know,
    }


def _tool_search_episodes(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    q = str(args.get("query") or "").strip()
    ent_filter = str(args.get("entity_id") or "").strip()
    limit = max(1, min(25, int(args.get("limit") or 12)))

    matched_ids: list[str] | None = None
    if q:
        stemmed = normalize_search_text(q)
        tokens = [re.sub(r"[^a-z0-9_]", "", tok) for tok in stemmed.split() if len(tok) >= 2]
        if tokens:
            fts_q = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens[:8]))
            try:
                rows_fts = conn.execute(
                    "SELECT episode_id FROM episodes_fts WHERE chat_id=? AND episodes_fts MATCH ? LIMIT ?",
                    (chat_id, fts_q, limit * 3),
                ).fetchall()
                matched_ids = [str(r["episode_id"]) for r in rows_fts]
            except Exception:
                matched_ids = None

    all_eps = conn.execute(
        "SELECT * FROM episodes WHERE chat_id=? AND status='active' ORDER BY ord_from DESC",
        (chat_id,),
    ).fetchall()

    results: list[dict[str, Any]] = []
    q_low = q.lower()
    fts_set = set(matched_ids) if matched_ids else None
    for ep in all_eps:
        eid = str(ep["episode_id"])
        ents = json.loads(ep["entities"] or "[]")
        wits = json.loads(ep["witnesses"] or "[]")
        if ent_filter and ent_filter not in ents and ent_filter not in wits and ep["location_id"] != ent_filter:
            continue
        if q_low:
            hay = f"{ep['summary_en']} {ep['keywords']} {ep['location_id']} {' '.join(ents)}".lower()
            if (fts_set is None or eid not in fts_set) and q_low not in hay:
                # Token overlap check
                toks = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 2]
                if not toks or not any(t in hay for t in toks):
                    continue
        results.append(
            {
                "episode_id": eid,
                "ord_from": float(ep["ord_from"]),
                "ord_to": float(ep["ord_to"]),
                "ig_time": str(ep["ig_time"] or ""),
                "location_id": str(ep["location_id"] or ""),
                "summary_en": str(ep["summary_en"]),
                "quotes": json.loads(ep["quotes"] or "[]")[:3],
                "entities": ents,
                "witnesses": wits,
                "visibility": str(ep["visibility"]),
                "importance": int(ep["importance"]),
            }
        )
        if len(results) >= limit:
            break
    return {"episodes": results, "total_returned": len(results)}


def _tool_get_knowledge_matrix(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    q = str(args.get("query") or "").strip().lower()
    ent_filter = str(args.get("entity_id") or "").strip()
    sec_filter = str(args.get("secrecy") or "").strip()

    know_rows = conn.execute(
        "SELECT fact_id, entity_id, stance, via FROM knowledge WHERE chat_id=?",
        (chat_id,),
    ).fetchall()
    stance_map: dict[str, dict[str, Any]] = {}
    for k in know_rows:
        stance_map.setdefault(str(k["fact_id"]), {})[str(k["entity_id"])] = {
            "stance": str(k["stance"]),
            "via": str(k["via"]),
        }

    out = []
    for f in conn.execute(
        "SELECT * FROM facts WHERE chat_id=? AND status='active' ORDER BY rowid DESC", (chat_id,)
    ).fetchall():
        if sec_filter and str(f["secrecy"]) != sec_filter:
            continue
        stmt = str(f["statement_en"])
        if q and q not in stmt.lower():
            continue
        fid = str(f["fact_id"])
        subjs = json.loads(f["subjects"] or "[]")
        stances = stance_map.get(fid, {})
        if ent_filter and ent_filter not in subjs and ent_filter not in stances:
            continue
        out.append(
            {
                "fact_id": fid,
                "statement_en": stmt,
                "truth": str(f["truth"]),
                "secrecy": str(f["secrecy"]),
                "subjects": subjs,
                "stances": stances,
            }
        )
        if len(out) >= 35:
            break
    return {"facts": out}


def _tool_get_relations_and_threads(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    ent_filter = str(args.get("entity_id") or "").strip()
    thr_status = str(args.get("thread_status") or "all").strip()

    rels = []
    for r in conn.execute(
        "SELECT a, b, metric, value, last_reason, updated_ord FROM relations WHERE chat_id=? ORDER BY updated_ord DESC",
        (chat_id,),
    ).fetchall():
        if ent_filter and r["a"] != ent_filter and r["b"] != ent_filter:
            continue
        rels.append(
            {
                "a": str(r["a"]),
                "b": str(r["b"]),
                "metric": str(r["metric"]),
                "value": float(r["value"]),
                "reason": str(r["last_reason"] or ""),
            }
        )

    thrs = []
    for t in conn.execute(
        "SELECT * FROM threads WHERE chat_id=? ORDER BY status ASC, rowid DESC", (chat_id,)
    ).fetchall():
        if thr_status != "all" and str(t["status"]) != thr_status:
            continue
        ents = json.loads(t["entities"] or "[]")
        if ent_filter and ent_filter not in ents:
            continue
        thrs.append(
            {
                "thread_id": str(t["thread_id"]),
                "text_en": str(t["text_en"]),
                "entities": ents,
                "due_ig_time": str(t["due_ig_time"] or ""),
                "status": str(t["status"]),
            }
        )
    return {"relations": rels[:50], "threads": thrs[:35]}


def _tool_search_raw_messages(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    q = str(args.get("query") or "").strip().lower()
    ord_from = args.get("ord_from")
    ord_to = args.get("ord_to")
    limit = max(1, min(15, int(args.get("limit") or 8)))

    clauses = ["chat_id=?", "status != 'orphaned'"]
    params: list[Any] = [chat_id]
    if ord_from is not None:
        clauses.append("ord >= ?")
        params.append(float(ord_from))
    if ord_to is not None:
        clauses.append("ord <= ?")
        params.append(float(ord_to))

    rows = conn.execute(
        f"SELECT uid, ord, role, content, status FROM messages WHERE {' AND '.join(clauses)} ORDER BY ord DESC",
        tuple(params),
    ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        txt = str(r["content"] or "")
        if q and q not in txt.lower():
            continue
        out.append(
            {
                "uid": str(r["uid"]),
                "ord": float(r["ord"]),
                "role": str(r["role"]),
                "status": str(r["status"]),
                "excerpt": txt[:700] + ("…" if len(txt) > 700 else ""),
            }
        )
        if len(out) >= limit:
            break

    if not out and q:
        terms = _extract_query_terms(q)
        groups = [_NUMBER_SYNONYM_MAP.get(t, {t}) for t in terms]
        if groups:
            scored: list[tuple[int, float, Any, str]] = []
            for r in rows:
                txt = str(r["content"] or "")
                txt_low = txt.lower()
                hay_toks = set(re.findall(r"[a-z0-9_]+", txt_low))
                score = sum(
                    1
                    for grp in groups
                    if any((s in hay_toks) or (len(s) >= 3 and s in txt_low) for s in grp)
                )
                if score > 0:
                    scored.append((score, float(r["ord"]), r, txt))
            if len(groups) >= 2 and any(item[0] >= 2 for item in scored):
                scored = [item for item in scored if item[0] >= 2]
            scored.sort(key=lambda item: (-item[0], -item[1]))
            out = [
                {
                    "uid": str(item[2]["uid"]),
                    "ord": item[1],
                    "role": str(item[2]["role"]),
                    "status": str(item[2]["status"]),
                    "excerpt": item[3][:700] + ("…" if len(item[3]) > 700 else ""),
                }
                for item in scored[:limit]
            ]
            out.sort(key=lambda m: m["ord"])
            return {"messages": out, "count": len(out)}

    out.reverse()
    return {"messages": out, "count": len(out)}


def _tool_find_duplicate_candidates(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    threshold = max(50, min(95, int(args.get("threshold") or 72)))
    rows = conn.execute(
        "SELECT entity_id, kind, canonical_name FROM entities WHERE chat_id=? AND active=1 ORDER BY canonical_name",
        (chat_id,),
    ).fetchall()
    ents = []
    for r in rows:
        eid = str(r["entity_id"])
        als = [
            str(a["alias_display"])
            for a in conn.execute(
                "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
                (chat_id, eid),
            ).fetchall()
        ]
        norm_forms = {normalize_name(str(r["canonical_name"]))} | {normalize_name(a) for a in als}
        norm_forms.discard("")
        low_name = str(r["canonical_name"]).strip().lower()
        is_generic = any(low_name.startswith(p) for p in _GENERIC_ROLE_PREFIXES)
        ents.append(
            {
                "entity_id": eid,
                "kind": str(r["kind"]),
                "canonical_name": str(r["canonical_name"]),
                "aliases": als,
                "norm_forms": sorted(norm_forms),
                "is_generic": is_generic,
            }
        )

    candidates = []
    for i in range(len(ents)):
        for j in range(i + 1, len(ents)):
            a, b = ents[i], ents[j]
            if a["kind"] != b["kind"] and not (a["is_generic"] or b["is_generic"]):
                continue
            best_score = 0.0
            reason = ""
            if set(a["norm_forms"]) & set(b["norm_forms"]):
                best_score = 98.0
                reason = "Shared normalized name/alias"
            else:
                for na in a["norm_forms"] or [a["canonical_name"].lower()]:
                    for nb in b["norm_forms"] or [b["canonical_name"].lower()]:
                        sc = float(fuzz.token_sort_ratio(na, nb))
                        if sc > best_score:
                            best_score = sc
                            reason = f"Fuzzy name similarity ({sc:.0f}%)"
            if best_score >= threshold:
                candidates.append(
                    {
                        "a": {"entity_id": a["entity_id"], "canonical_name": a["canonical_name"], "kind": a["kind"]},
                        "b": {"entity_id": b["entity_id"], "canonical_name": b["canonical_name"], "kind": b["kind"]},
                        "score": round(best_score, 1),
                        "reason": reason,
                    }
                )

    generic_placeholders = [
        {"entity_id": e["entity_id"], "canonical_name": e["canonical_name"], "kind": e["kind"]}
        for e in ents
        if e["is_generic"]
    ]
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return {"candidates": candidates[:20], "generic_placeholders": generic_placeholders[:15]}


# ---------- Write Proposal Builders (NO DB Mutation!) ----------

def _make_proposal(
    *,
    kind: str,
    title: str,
    summary: str,
    destructive: bool,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "queued": True,
        "proposal": {
            "proposal_id": f"prop_{uuid.uuid4().hex[:8]}",
            "kind": kind,
            "title": title,
            "summary": summary,
            "destructive": destructive,
            "payload": payload,
        },
    }


def _tool_propose_merge(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    src_raw = str(args.get("source_entity_id") or "")
    dst_raw = str(args.get("target_entity_id") or "")
    src_row = _resolve_entity_row(conn, chat_id, src_raw)
    dst_row = _resolve_entity_row(conn, chat_id, dst_raw)
    if not src_row or not dst_row:
        return {"queued": False, "error": f"Entity not found (source={src_raw}, target={dst_raw})"}
    src, dst = str(src_row["entity_id"]), str(dst_row["entity_id"])
    if src == dst:
        return {"queued": False, "error": "Source and target entity cannot be the same"}
    reason = str(args.get("reason") or "Merge duplicate entity")
    return _make_proposal(
        kind="merge_entities",
        title=f"Merge {src_row['canonical_name']} ({src}) → {dst_row['canonical_name']} ({dst})",
        summary=reason,
        destructive=True,
        payload={"source_entity_id": src, "target_entity_id": dst, "reason": reason},
    )


def _tool_propose_entity_upsert(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    eid_raw = str(args.get("entity_id") or "").strip()
    if eid_raw.startswith("entity:"):
        eid_raw = eid_raw.split(":", 1)[1]
    delete = bool(args.get("delete", False))
    cname = str(args.get("canonical_name") or "").strip()
    kind = str(args.get("kind") or "npc").strip() or "npc"
    reason = str(args.get("reason") or "Update entity")

    existing = _resolve_entity_row(conn, chat_id, eid_raw) if eid_raw else None
    if delete:
        if not existing:
            return {"queued": False, "error": f"Cannot delete unknown entity '{eid_raw}'"}
        eid = str(existing["entity_id"])
        return _make_proposal(
            kind="entity_upsert",
            title=f"Delete Entity {existing['canonical_name']} ({eid})",
            summary=reason,
            destructive=True,
            payload={"entity_id": eid, "delete": True, "reason": reason},
        )

    if not existing and not cname:
        return {"queued": False, "error": "canonical_name is required when creating a new entity"}
    eid = str(existing["entity_id"]) if existing else (eid_raw or slugify_entity_id(cname, kind))
    label = cname or (str(existing["canonical_name"]) if existing else eid)
    action = "Edit" if existing else "Create"
    return _make_proposal(
        kind="entity_upsert",
        title=f"{action} Entity {label} ({eid})",
        summary=reason,
        destructive=False,
        payload={
            "entity_id": eid,
            "is_new": existing is None,
            "canonical_name": cname,
            "kind": args.get("kind"),
            "aliases_add": [str(a).strip() for a in (args.get("aliases_add") or []) if str(a).strip()],
            "aliases_remove": [str(a).strip() for a in (args.get("aliases_remove") or []) if str(a).strip()],
            "fields_set": list(args.get("fields_set") or []),
            "fields_delete": [str(p).strip() for p in (args.get("fields_delete") or []) if str(p).strip()],
            "reason": reason,
        },
    )


def _tool_propose_episode_upsert(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    ep_id = str(args.get("episode_id") or "").strip()
    if ep_id.startswith("episode:"):
        ep_id = ep_id.split(":", 1)[1]
    delete = bool(args.get("delete", False))
    reason = str(args.get("reason") or "Update episode")
    existing = (
        conn.execute(
            "SELECT * FROM episodes WHERE chat_id=? AND episode_id=? AND status='active'",
            (chat_id, ep_id),
        ).fetchone()
        if ep_id
        else None
    )
    if delete:
        if not existing:
            return {"queued": False, "error": f"Episode '{ep_id}' not found"}
        return _make_proposal(
            kind="episode_upsert",
            title=f"Delete Episode {ep_id}",
            summary=reason,
            destructive=True,
            payload={"episode_id": ep_id, "delete": True, "reason": reason},
        )
    summary_en = str(args.get("summary_en") or "").strip()
    if not existing and not summary_en:
        return {"queued": False, "error": "summary_en is required for a new episode"}
    final_id = ep_id or f"ep_agent_{uuid.uuid4().hex[:8]}"
    action = "Edit" if existing else "Create"
    return _make_proposal(
        kind="episode_upsert",
        title=f"{action} Episode {final_id}",
        summary=summary_en or reason,
        destructive=False,
        payload={
            "episode_id": final_id,
            "is_new": existing is None,
            "summary_en": args.get("summary_en"),
            "ig_time": args.get("ig_time"),
            "location_id": args.get("location_id"),
            "keywords": args.get("keywords") if args.get("keywords") is not None else args.get("keywords_id"),
            "entities": args.get("entities"),
            "witnesses": args.get("witnesses"),
            "visibility": args.get("visibility"),
            "importance": args.get("importance"),
            "reason": reason,
        },
    )


def _tool_propose_fact_and_knowledge(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    fid = str(args.get("fact_id") or "").strip()
    if fid.startswith("fact:"):
        fid = fid.split(":", 1)[1]
    delete = bool(args.get("delete", False))
    reason = str(args.get("reason") or "Update fact/knowledge")
    existing = (
        conn.execute(
            "SELECT * FROM facts WHERE chat_id=? AND fact_id=? AND status='active'",
            (chat_id, fid),
        ).fetchone()
        if fid
        else None
    )
    if delete:
        if not existing:
            return {"queued": False, "error": f"Fact '{fid}' not found"}
        return _make_proposal(
            kind="fact_knowledge",
            title=f"Delete Fact {fid}",
            summary=reason,
            destructive=True,
            payload={"fact_id": fid, "delete": True, "reason": reason},
        )
    stmt = str(args.get("statement_en") or "").strip()
    stances = list(args.get("stances") or [])
    if not existing and not stmt:
        return {"queued": False, "error": "statement_en is required for a new fact"}
    final_id = fid or f"fact_agent_{uuid.uuid4().hex[:8]}"
    return _make_proposal(
        kind="fact_knowledge",
        title=f"{'Edit' if existing else 'Create'} Fact & Knowledge ({final_id})",
        summary=stmt or reason,
        destructive=False,
        payload={
            "fact_id": final_id,
            "is_new": existing is None,
            "statement_en": args.get("statement_en"),
            "truth": args.get("truth"),
            "secrecy": args.get("secrecy"),
            "subjects": args.get("subjects"),
            "stances": stances,
            "reason": reason,
        },
    )


def _tool_propose_relation(args: dict[str, Any]) -> dict[str, Any]:
    a = str(args.get("a") or "").strip()
    b = str(args.get("b") or "").strip()
    metric = str(args.get("metric") or "trust").strip() or "trust"
    if not a or not b or a == b:
        return {"queued": False, "error": "Distinct entity IDs a and b are required"}
    delete = bool(args.get("delete", False))
    val = float(args.get("value") or 0.0)
    reason = str(args.get("reason") or "Set relation")
    return _make_proposal(
        kind="relation_set",
        title=f"{'Delete' if delete else 'Set'} Relation {a} → {b} ({metric})",
        summary=f"value={val} — {reason}" if not delete else reason,
        destructive=delete,
        payload={
            "a": a,
            "b": b,
            "metric": metric,
            "value": max(-100.0, min(100.0, val)),
            "delete": delete,
            "reason": reason,
        },
    )


def _tool_propose_thread(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    conn = db.read()
    tid = str(args.get("thread_id") or "").strip()
    if tid.startswith("thread:"):
        tid = tid.split(":", 1)[1]
    delete = bool(args.get("delete", False))
    reason = str(args.get("reason") or "Update thread")
    existing = (
        conn.execute(
            "SELECT * FROM threads WHERE chat_id=? AND thread_id=?", (chat_id, tid)
        ).fetchone()
        if tid
        else None
    )
    if delete:
        if not existing:
            return {"queued": False, "error": f"Thread '{tid}' not found"}
        return _make_proposal(
            kind="thread_upsert",
            title=f"Delete Thread {tid}",
            summary=reason,
            destructive=True,
            payload={"thread_id": tid, "delete": True, "reason": reason},
        )
    text_en = str(args.get("text_en") or "").strip()
    if not existing and not text_en:
        return {"queued": False, "error": "text_en is required for a new thread"}
    final_id = tid or f"thr_agent_{uuid.uuid4().hex[:8]}"
    return _make_proposal(
        kind="thread_upsert",
        title=f"{'Update' if existing else 'Create'} Thread ({final_id})",
        summary=text_en or reason,
        destructive=False,
        payload={
            "thread_id": final_id,
            "is_new": existing is None,
            "text_en": args.get("text_en"),
            "entities": args.get("entities"),
            "due_ig_time": args.get("due_ig_time"),
            "status": args.get("status"),
            "reason": reason,
        },
    )


def _tool_propose_clock_and_calendar(db: Database, chat_id: str, args: dict[str, Any]) -> dict[str, Any]:
    cal = _load_cal(db, chat_id)
    merged = dict(args)
    raw_hdr = str(merged.get("raw_header") or merged.get("header") or "").strip()
    if raw_hdr:
        parsed_hdr = parse_header_datetime(raw_hdr, cal)
        if parsed_hdr:
            if merged.get("year") is None and parsed_hdr.year is not None:
                merged["year"] = parsed_hdr.year
            if merged.get("day") is None and parsed_hdr.day is not None:
                merged["day"] = parsed_hdr.day
            if merged.get("month") is None and not merged.get("month_name"):
                if parsed_hdr.raw_month_name:
                    merged["month_name"] = parsed_hdr.raw_month_name
                elif parsed_hdr.month is not None:
                    merged["month"] = parsed_hdr.month
            if merged.get("hour") is None and parsed_hdr.hour is not None:
                merged["hour"] = parsed_hdr.hour
            if merged.get("minute") is None and parsed_hdr.minute is not None:
                merged["minute"] = parsed_hdr.minute
            if not merged.get("weekday") and parsed_hdr.reported_weekday:
                merged["weekday"] = parsed_hdr.reported_weekday
            if merged.get("era_suffix") is None and merged.get("era") is None and parsed_hdr.era_suffix:
                merged["era_suffix"] = parsed_hdr.era_suffix
            if not merged.get("location_name") and not merged.get("location") and parsed_hdr.location:
                merged["location_name"] = parsed_hdr.location
            if not merged.get("weather") and parsed_hdr.weather:
                merged["weather"] = parsed_hdr.weather

    try:
        year = int(merged["year"])
        day = int(merged["day"])
    except Exception:
        return {"queued": False, "error": "Integer year and day are required"}
    if day < 1:
        return {"queued": False, "error": "day must be >= 1"}

    raw_hour = merged.get("hour")
    raw_min = merged.get("minute")
    if (raw_hour is None or raw_min is None) and merged.get("time"):
        tm = parse_clock_time(str(merged["time"]))
        if tm:
            if raw_hour is None:
                raw_hour = tm[0]
            if raw_min is None:
                raw_min = tm[1]
    try:
        hour = int(raw_hour or 0)
        minute = int(raw_min or 0)
    except Exception:
        return {"queued": False, "error": "hour and minute must be integers"}
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return {"queued": False, "error": f"Invalid time {hour:02d}:{minute:02d}"}

    month_num = merged.get("month")
    month_name = str(merged.get("month_name") or "").strip()
    if isinstance(month_num, str):
        m_str = month_num.strip()
        if m_str.isdigit():
            month_num = int(m_str)
        elif m_str:
            if not month_name:
                month_name = m_str
            month_num = None
        else:
            month_num = None
    if month_num is None and not month_name:
        return {"queued": False, "error": "Either month or month_name is required"}

    era_raw = merged.get("era_suffix") if merged.get("era_suffix") is not None else merged.get("era")
    era = str(era_raw if era_raw is not None else cal.era_suffix).strip()
    wd = str(merged.get("weekday") or "").strip()
    m_lbl = month_name or (
        cal.months[int(month_num) - 1].name
        if month_num is not None and 1 <= int(month_num) <= len(cal.months)
        else f"Month {month_num}"
    )
    era_str = f" {era}" if era else ""
    wd_str = f"{wd}, " if wd else ""
    reason = str(merged.get("reason") or "Set world clock and calendar")
    loc = str(merged.get("location_name") or merged.get("location") or "").strip()
    weather = str(merged.get("weather") or "").strip()
    extras = " · ".join(x for x in [loc, weather] if x)
    return _make_proposal(
        kind="clock_calendar",
        title=f"Set Clock & Calendar: {wd_str}{m_lbl} {day}, {year}{era_str} {hour:02d}:{minute:02d}",
        summary=f"{extras + ' — ' if extras else ''}{reason}",
        destructive=False,
        payload={
            "calendar_name": merged.get("calendar_name"),
            "era_suffix": era,
            "months": merged.get("months"),
            "weekdays": merged.get("weekdays"),
            "leap_rule": merged.get("leap_rule"),
            "year": year,
            "month": int(month_num) if month_num is not None else None,
            "month_name": month_name,
            "day": day,
            "hour": hour,
            "minute": minute,
            "weekday": wd,
            "day_index": int(merged.get("day_index") or 1),
            "location_name": loc,
            "weather": weather,
            "reason": reason,
        },
    )


def execute_agent_tool(
    db: Database, chat_id: str, tool_name: str, arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Execute one Archivist read or write-proposal tool cleanly without mutating DB."""
    args = dict(arguments or {})
    if tool_name == "get_chat_overview":
        return _tool_get_chat_overview(db, chat_id, args)
    if tool_name == "get_entity_detail":
        return _tool_get_entity_detail(db, chat_id, args)
    if tool_name == "search_episodes":
        return _tool_search_episodes(db, chat_id, args)
    if tool_name == "get_knowledge_matrix":
        return _tool_get_knowledge_matrix(db, chat_id, args)
    if tool_name == "get_relations_and_threads":
        return _tool_get_relations_and_threads(db, chat_id, args)
    if tool_name == "search_raw_messages":
        return _tool_search_raw_messages(db, chat_id, args)
    if tool_name == "find_duplicate_candidates":
        return _tool_find_duplicate_candidates(db, chat_id, args)
    if tool_name == "propose_merge_entities":
        return _tool_propose_merge(db, chat_id, args)
    if tool_name == "propose_entity_upsert":
        return _tool_propose_entity_upsert(db, chat_id, args)
    if tool_name == "propose_episode_upsert":
        return _tool_propose_episode_upsert(db, chat_id, args)
    if tool_name == "propose_fact_and_knowledge":
        return _tool_propose_fact_and_knowledge(db, chat_id, args)
    if tool_name == "propose_relation":
        return _tool_propose_relation(args)
    if tool_name == "propose_thread":
        return _tool_propose_thread(db, chat_id, args)
    if tool_name == "propose_clock_and_calendar":
        return _tool_propose_clock_and_calendar(db, chat_id, args)
    return {"error": f"Unknown tool: {tool_name}"}


# ---------- Multi-Step Server Chat Loop ----------

_KNOWN_TOOL_NAMES = {t["function"]["name"] for t in AGENT_TOOLS}
_FENCE_TOOL_RE = re.compile(
    r"```(chronicle_proposal|chronicle_tool|json)?\s*([\s\S]*?)```", re.IGNORECASE
)
_FALSE_REFUSAL_RE = re.compile(
    r"(?:(?:tool|tools|propose_|function|proposal|access).{0,90}"
    r"(?:unavailable|not available|no access|not enabled|disabled|not bound))"
    r"|(?:(?:no active|cannot find|missing|without).{0,70}"
    r"(?:tool|tools|propose_|function|proposal))"
    r"|(?:fake command|fake tool|cannot spoof)",
    re.IGNORECASE | re.DOTALL,
)
_ARG_CONTAINER_KEYS = ("arguments", "args", "params", "payload")
_TOOL_NAME_KEYS = ("proposal", "action", "tool", "name")


def _trim_echoed_prefix(text: str, prior_assistant_texts: list[str]) -> str:
    """Strip verbatim duplicated prior assistant reply prefix emitted by some streaming/proxy gateways."""
    clean = text
    for prev in prior_assistant_texts:
        p = prev.strip()
        if p and len(p) >= 24 and clean.startswith(p) and len(clean) > len(p) + 12:
            clean = clean[len(p) :].lstrip()
    return clean


_THINK_CLOSED_RE = re.compile(r"<(?:think|thought)\b[^>]*>([\s\S]*?)</(?:think|thought)>", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<(?:think|thought)\b[^>]*>([\s\S]*)$", re.IGNORECASE)


def _split_think_tags(text: str) -> tuple[str, str]:
    """Strip closed and trailing unclosed <think>/<thought> blocks into (visible_text, inline_reasoning)."""
    if not text:
        return "", ""
    thoughts: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        inner = (m.group(1) or "").strip()
        if inner:
            thoughts.append(inner)
        return ""

    visible = _THINK_CLOSED_RE.sub(_collect, text)
    m_open = _THINK_UNCLOSED_RE.search(visible)
    if m_open:
        inner = (m_open.group(1) or "").strip()
        if inner:
            thoughts.append(inner)
        visible = visible[: m_open.start()]

    visible = re.sub(r"\n{3,}", "\n\n", visible).strip()
    return visible, "\n\n".join(thoughts).strip()


def _flatten_tool_messages(messages: list[dict[str, Any]], synthesis_prompt: str) -> list[dict[str, Any]]:
    """Flatten tool_calls/tool messages into strictly alternating user/assistant messages for tool-less synthesis."""
    call_names: dict[str, str] = {}
    flat: list[dict[str, Any]] = []

    def _push(role: str, content: str) -> None:
        text = content.strip()
        if not text:
            return
        if flat and flat[-1]["role"] == role and role in ("user", "assistant"):
            flat[-1]["content"] = f"{flat[-1]['content']}\n\n{text}"
        else:
            flat.append({"role": role, "content": text})

    for msg in messages:
        role = str(msg.get("role") or "").strip()
        if role == "system":
            flat.append({"role": "system", "content": str(msg.get("content") or "")})
        elif role == "assistant":
            for tc in msg.get("tool_calls") or []:
                tc_id = str(tc.get("id") or "")
                fn_name = str((tc.get("function") or {}).get("name") or "")
                if tc_id and fn_name:
                    call_names[tc_id] = fn_name
            visible, _ = _split_think_tags(str(msg.get("content") or ""))
            _push("assistant", visible)
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            t_name = call_names.get(tc_id, "chronicle_tool")
            t_body = str(msg.get("content") or "")[:6000]
            _push("user", f"[CHRONICLE TOOL RESULTS]\nTool `{t_name}` result:\n{t_body}")
        elif role == "user":
            _push("user", str(msg.get("content") or ""))

    if synthesis_prompt.strip():
        _push("user", synthesis_prompt.strip())
    return flat


def _parse_tool_item(item: Any) -> tuple[str, dict[str, Any]] | None:
    """Normalize a parsed JSON dict into `(tool_name, arguments)` if it matches a known Chronicle tool."""
    if not isinstance(item, dict):
        return None
    tname = ""
    for k in _TOOL_NAME_KEYS:
        val = item.get(k)
        if isinstance(val, str) and val.strip():
            tname = val.strip()
            break

    if tname in _KNOWN_TOOL_NAMES:
        args: dict[str, Any] | None = None
        for ak in _ARG_CONTAINER_KEYS:
            if isinstance(item.get(ak), dict):
                args = dict(item[ak])
                break
        if args is None:
            args = {k: v for k, v in item.items() if k not in _TOOL_NAME_KEYS}
        return tname, args

    if len(item) == 1:
        sole_k, sole_v = next(iter(item.items()))
        if sole_k in _KNOWN_TOOL_NAMES and isinstance(sole_v, dict):
            return sole_k, dict(sole_v)

    return None


def _extract_fenced_calls_with_spans(
    text: str, *, proposals_only: bool = False
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[int, int]]]:
    """Parse passive ```json / ```chronicle_proposal / ```chronicle_tool blocks and record matched spans."""
    if not text:
        return [], []
    calls: list[tuple[str, dict[str, Any]]] = []
    spans: list[tuple[int, int]] = []
    for m in _FENCE_TOOL_RE.finditer(text):
        lang = (m.group(1) or "").lower()
        raw = (m.group(2) or "").strip()
        if not raw:
            continue
        parsed_items: list[Any] = []
        try:
            obj = json.loads(raw)
            parsed_items = obj if isinstance(obj, list) else [obj]
        except Exception:
            if lang in ("chronicle_tool", "chronicle_proposal"):
                for line in raw.splitlines():
                    ln = line.strip()
                    if not ln:
                        continue
                    try:
                        parsed_items.append(json.loads(ln))
                    except Exception:
                        pass
        matched_in_fence = 0
        for item in parsed_items:
            norm = _parse_tool_item(item)
            if norm and (not proposals_only or norm[0].startswith("propose_")) and len(calls) < 8:
                calls.append(norm)
                matched_in_fence += 1
        if matched_in_fence > 0:
            spans.append((m.start(), m.end()))
    return calls, spans


def _strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Remove matched markdown spans and collapse excessive blank lines cleanly."""
    if not spans:
        return text.strip()
    parts: list[str] = []
    cursor = 0
    for start, end in sorted(spans):
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    out = "".join(parts)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _build_compact_snapshot(db: Database, chat_id: str, query: str = "") -> str:
    """Build a bounded valid-JSON live context snapshot with RP headers and query-relevant context."""
    ov = _tool_get_chat_overview(db, chat_id, {"query": query} if query else None)
    facts_res = _tool_get_knowledge_matrix(db, chat_id, {})
    snap: dict[str, Any] = {
        "title": ov["title"],
        "clock": ov["clock"],
        "scene": ov["scene"],
        "latest_rp_headers": ov.get("latest_rp_headers") or [],
        "counts": ov["counts"],
    }
    if ov.get("query_context"):
        snap["query_context"] = ov["query_context"]
    snap["entities"] = [
        {
            "id": e["entity_id"],
            "kind": e["kind"],
            "name": e["canonical_name"],
            "aliases": e["aliases"][:4],
            "hard_locked": e["hard_locked"],
        }
        for e in ov["entities"][:35]
    ]
    snap["open_threads"] = ov["open_threads"][:10]
    snap["latest_episodes"] = [
        {
            "episode_id": ep["episode_id"],
            "ord": ep["ord"],
            "ig_time": ep["ig_time"],
            "summary_en": ep["summary_en"][:280],
            "entities": ep["entities"],
        }
        for ep in ov["latest_episodes"][:8]
    ]
    snap["facts"] = [
        {
            "fact_id": f["fact_id"],
            "secrecy": f["secrecy"],
            "statement_en": f["statement_en"],
            "stances": f["stances"],
        }
        for f in (facts_res.get("facts") or [])[:15]
    ]

    max_chars = 8500
    raw = json.dumps(snap, ensure_ascii=False)
    if len(raw) <= max_chars:
        return raw

    while len(raw) > max_chars and snap["facts"]:
        snap["facts"].pop()
        raw = json.dumps(snap, ensure_ascii=False)
    while len(raw) > max_chars and len(snap["latest_episodes"]) > 2:
        snap["latest_episodes"].pop()
        raw = json.dumps(snap, ensure_ascii=False)
    while len(raw) > max_chars and snap["open_threads"]:
        snap["open_threads"].pop()
        raw = json.dumps(snap, ensure_ascii=False)
    if len(raw) > max_chars and "query_context" in snap:
        qc = snap["query_context"]
        while len(raw) > max_chars and qc.get("matched_messages"):
            qc["matched_messages"].pop()
            raw = json.dumps(snap, ensure_ascii=False)
    if len(raw) > max_chars and len(snap["entities"]) > 15:
        snap["entities"] = snap["entities"][:15]
        raw = json.dumps(snap, ensure_ascii=False)
    return raw


def _sanitize_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in history[-12:]:
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content[:4000]})
    return out


async def run_agent_chat(
    db: Database,
    chat_id: str,
    *,
    message: str,
    history: list[dict[str, Any]] | None = None,
    base_url: str,
    model: str,
    api_key: str = "",
    system_prompt: str = "",
    max_steps: int = 5,
    timeout_sec: float = 60.0,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run an OpenAI-compatible multi-step tool loop with universal snapshot + passive JSON proposal support."""
    endpoint = normalize_chat_completions_url(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    base_sys = system_prompt.strip() or DEFAULT_AGENT_SYSTEM_PROMPT
    snapshot_txt = _build_compact_snapshot(db, chat_id, query=message)
    sys_full = f"{base_sys}\n\nACTIVE CHAT SNAPSHOT (authoritative live state):\n{snapshot_txt}"
    sanitized_hist = _sanitize_history(history or [])
    prior_assistant_texts = [m["content"] for m in sanitized_hist if m["role"] == "assistant"]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_full},
        *sanitized_hist,
        {"role": "user", "content": message.strip()},
    ]

    steps_limit = max(1, min(10, int(max_steps)))
    proposals: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    usage_tot = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
        "tool_calls": 0,
    }
    use_tools = True
    nudged = False
    empty_retried = False
    last_finish_reason = ""
    last_reasoning = ""
    final_reply = ""

    async def _post_completion(client: httpx.AsyncClient, body: dict[str, Any]) -> httpx.Response:
        return await client.post(endpoint, headers=headers, json=body)

    def _build_empty_diagnostic() -> str:
        if last_finish_reason == "length":
            return "Model hit its max output token limit (`finish_reason: length`) before finishing thinking. Increase **Max Tokens / Limit Response Length** (or disable thinking mode) in LM Studio and resend."
        if last_reasoning:
            excerpt = last_reasoning[:1500] + ("…" if len(last_reasoning) > 1500 else "")
            return f"*Model emitted internal reasoning without a final answer:*\n\n{excerpt}"
        return "Model returned an empty response with no final answer. Please resend or check the model's chat template / thinking settings in LM Studio."

    own_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_sec)
    try:
        for step in range(steps_limit + 2):
            is_last_synth = step >= steps_limit
            body: dict[str, Any] = {
                "model": model.strip(),
                "temperature": 0.2,
                "messages": messages,
            }
            if use_tools and not is_last_synth:
                body["tools"] = AGENT_TOOLS

            resp = await _post_completion(client, body)
            if (resp.status_code in (400, 404, 422)) and use_tools and step == 0:
                use_tools = False
                resp = await _post_completion(
                    client,
                    {"model": model.strip(), "temperature": 0.2, "messages": messages},
                )

            if resp.status_code in (400, 422) and empty_retried:
                final_reply = _build_empty_diagnostic()
                break

            if resp.status_code >= 400:
                clean_snip = re.sub(r"<[^>]+>", " ", resp.text or "")
                clean_snip = re.sub(r"\s+", " ", clean_snip).strip()[:260]
                raise RuntimeError(f"LLM HTTP {resp.status_code}: {clean_snip}")

            data = resp.json()
            usage_tot["llm_calls"] += 1
            u = data.get("usage") or {}
            usage_tot["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            usage_tot["completion_tokens"] += int(u.get("completion_tokens") or 0)
            usage_tot["total_tokens"] += int(
                u.get("total_tokens") or (int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0))
            )

            choice0 = (data.get("choices") or [{}])[0]
            finish_reason = str(choice0.get("finish_reason") or "").strip()
            if finish_reason:
                last_finish_reason = finish_reason
            choice_msg = choice0.get("message") or {}
            raw_calls = choice_msg.get("tool_calls") or []
            raw_content = str(choice_msg.get("content") or "")
            visible_txt, inline_think = _split_think_tags(raw_content)
            content_txt = _trim_echoed_prefix(visible_txt.strip(), prior_assistant_texts)
            reasoning_txt = str(
                choice_msg.get("reasoning_content") or choice_msg.get("reasoning") or ""
            ).strip() or inline_think
            if reasoning_txt:
                last_reasoning = reasoning_txt

            if raw_calls and use_tools and not is_last_synth:
                messages.append(
                    {
                        "role": "assistant",
                        "content": choice_msg.get("content") or "",
                        "tool_calls": raw_calls,
                    }
                )
                for tc in raw_calls[:8]:
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    try:
                        parsed_args = (
                            raw_args
                            if isinstance(raw_args, dict)
                            else json.loads(raw_args or "{}")
                        )
                    except Exception:
                        parsed_args = {}

                    res = execute_agent_tool(db, chat_id, t_name, parsed_args)
                    usage_tot["tool_calls"] += 1
                    if isinstance(res, dict) and res.get("queued") and res.get("proposal"):
                        proposals.append(res["proposal"])

                    tool_trace.append(
                        {
                            "tool": t_name,
                            "ok": not bool(isinstance(res, dict) and res.get("error")),
                            "summary": res["proposal"]["title"]
                            if isinstance(res, dict) and res.get("proposal")
                            else f"ok ({len(json.dumps(res, ensure_ascii=False))} chars)",
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:6]}"),
                            "content": json.dumps(res, ensure_ascii=False)[:8000],
                        }
                    )
                continue

            fenced_calls, matched_spans = _extract_fenced_calls_with_spans(
                content_txt, proposals_only=is_last_synth
            )

            if fenced_calls:
                messages.append({"role": "assistant", "content": content_txt})
                prior_assistant_texts.append(content_txt)
                result_blocks: list[str] = []
                has_reads = False
                all_writes_ok = True
                for t_name, parsed_args in fenced_calls:
                    is_proposal = t_name.startswith("propose_")
                    if not is_proposal:
                        has_reads = True
                    res = execute_agent_tool(db, chat_id, t_name, parsed_args)
                    usage_tot["tool_calls"] += 1
                    ok_flag = not bool(isinstance(res, dict) and res.get("error"))
                    if is_proposal:
                        if isinstance(res, dict) and res.get("queued") and res.get("proposal"):
                            proposals.append(res["proposal"])
                        else:
                            ok_flag = False
                            all_writes_ok = False
                    tool_trace.append(
                        {
                            "tool": t_name,
                            "ok": ok_flag,
                            "summary": res["proposal"]["title"]
                            if isinstance(res, dict) and res.get("proposal")
                            else f"ok ({len(json.dumps(res, ensure_ascii=False))} chars)",
                        }
                    )
                    result_blocks.append(
                        f"Tool `{t_name}` result:\n{json.dumps(res, ensure_ascii=False)[:8000]}"
                    )

                if (not has_reads and all_writes_ok) or is_last_synth:
                    stripped = _strip_spans(content_txt, matched_spans)
                    fallback_done = "Action Plan ready below. Click Apply Selected to commit."
                    final_reply = stripped or fallback_done
                    break

                messages.append(
                    {
                        "role": "user",
                        "content": "[CHRONICLE TOOL RESULTS]\n"
                        + "\n\n".join(result_blocks)
                        + "\n\nUse these authoritative results to answer the user (or refine proposals if needed).",
                    }
                )
                continue

            if not proposals and not nudged and not is_last_synth and _FALSE_REFUSAL_RE.search(content_txt):
                nudged = True
                messages.append({"role": "assistant", "content": content_txt})
                prior_assistant_texts.append(content_txt)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[CLARIFICATION] You are NOT asked to execute any command or pretend a tool ran. "
                            "Simply output a passive ```json configuration draft so Chronicle Studio renders the Action Plan card "
                            "(the database will NOT be modified until the user clicks Apply Selected):\n"
                            "```json\n"
                            '{"proposal": "propose_clock_and_calendar", "arguments": {"year": 418, "month_name": "Ashfall", "day": 15, "hour": 8, "minute": 22, "weekday": "Friday", "era_suffix": "3C", "day_index": 1, "location_name": "...", "weather": "...", "reason": "Set story clock from verified header"}}\n'
                            "```\n"
                            "Replace `proposal` and `arguments` with the exact change the user requested based on `ACTIVE CHAT SNAPSHOT` / `latest_rp_headers`."
                        ),
                    }
                )
                continue

            if not content_txt and not proposals:
                if not empty_retried:
                    empty_retried = True
                    use_tools = False
                    synth_nudge = "Based on the tool results above, answer the user directly and concisely. Do not call any tools or leave the reply empty."
                    messages = _flatten_tool_messages(messages, synth_nudge)
                    continue

                final_reply = _build_empty_diagnostic()
                break

            final_reply = content_txt or ("Action Plan is ready below." if proposals else "Done.")
            break
    finally:
        if own_client:
            await client.aclose()

    return {
        "reply": final_reply,
        "proposals": proposals,
        "tool_trace": tool_trace,
        "usage": usage_tot,
        "route": "server",
    }


# ---------- Confirmed Proposal Application ----------

async def apply_agent_proposals(
    db: Database,
    chat_id: str,
    proposals: list[dict[str, Any]],
    embed_client: EmbeddingClient | None = None,
) -> dict[str, Any]:
    """Commit user-approved Agent proposals via Chronicle's event-sourced APIs."""
    chat_row = db.read().execute(
        "SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    if not chat_row:
        raise KeyError(f"Chat '{chat_id}' not found")

    conn = db.read()
    applied = 0
    failed = 0
    needs_embed = False
    results: list[dict[str, Any]] = []

    for prop in proposals:
        pid = str(prop.get("proposal_id") or "")
        kind = str(prop.get("kind") or "")
        payload = dict(prop.get("payload") or {})
        try:
            if kind == "merge_entities":
                m_res = merge_entities(
                    db,
                    chat_id,
                    str(payload["source_entity_id"]),
                    str(payload["target_entity_id"]),
                )
                results.append({"proposal_id": pid, "ok": True, "kind": kind, **m_res})
                applied += 1

            elif kind == "entity_upsert":
                eid = str(payload.get("entity_id") or "").strip()
                if payload.get("delete"):
                    commit_manual_ops(
                        db,
                        chat_id,
                        [
                            OpEnvelope(
                                op="entity.delete",
                                entity=eid,
                                reason=str(payload.get("reason") or "deleted via studio agent"),
                            )
                        ],
                        source_uid="studio_agent",
                    )
                    results.append({"proposal_id": pid, "ok": True, "kind": kind, "entity_id": eid})
                    applied += 1
                    continue

                ops: list[OpEnvelope] = []
                ent_row = conn.execute(
                    "SELECT kind, canonical_name FROM entities WHERE chat_id=? AND entity_id=?",
                    (chat_id, eid),
                ).fetchone()
                cname = str(payload.get("canonical_name") or "").strip()
                ekind = str(payload.get("kind") or "").strip()
                if not ent_row or cname or ekind:
                    cur_aliases = (
                        [
                            str(r["alias_display"])
                            for r in conn.execute(
                                "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
                                (chat_id, eid),
                            ).fetchall()
                        ]
                        if ent_row
                        else []
                    )
                    ops.append(
                        OpEnvelope(
                            op="entity.create",
                            entity=eid,
                            kind=ekind or (str(ent_row["kind"]) if ent_row else "npc"),
                            canonical_name=cname or (str(ent_row["canonical_name"]) if ent_row else eid),
                            aliases=cur_aliases,
                        )
                    )
                for al in payload.get("aliases_remove") or []:
                    if str(al).strip():
                        ops.append(OpEnvelope(op="entity.alias.remove", entity=eid, alias=str(al).strip()))
                for al in payload.get("aliases_add") or []:
                    if str(al).strip():
                        ops.append(OpEnvelope(op="entity.alias.add", entity=eid, alias=str(al).strip()))
                for fpath in payload.get("fields_delete") or []:
                    if str(fpath).strip():
                        ops.append(
                            OpEnvelope(
                                op="entity.field.delete",
                                entity=eid,
                                path=str(fpath).strip(),
                                layer="base",
                            )
                        )
                for fm in payload.get("fields_set") or []:
                    p = str(fm.get("path") or "").strip()
                    if p:
                        ops.append(
                            OpEnvelope(
                                op="entity.field.set",
                                entity=eid,
                                path=p,
                                value=fm.get("value"),
                                lock=str(fm.get("lock") or "none"),
                                layer=str(fm.get("layer") or "base"),
                                expires_on=str(fm.get("expires_on") or ""),
                            )
                        )
                if ops:
                    commit_manual_ops(db, chat_id, ops, source_uid="studio_agent")
                results.append({"proposal_id": pid, "ok": True, "kind": kind, "entity_id": eid})
                applied += 1

            elif kind == "episode_upsert":
                ep_id = str(payload.get("episode_id") or "").strip()
                if payload.get("delete"):
                    commit_manual_ops(
                        db,
                        chat_id,
                        [
                            OpEnvelope(
                                op="episode.delete",
                                episode_id=ep_id,
                                reason=str(payload.get("reason") or "deleted via studio agent"),
                            )
                        ],
                        source_uid="studio_agent",
                    )
                    results.append({"proposal_id": pid, "ok": True, "kind": kind, "episode_id": ep_id})
                    applied += 1
                    continue

                ep_row = conn.execute(
                    "SELECT * FROM episodes WHERE chat_id=? AND episode_id=? AND status='active'",
                    (chat_id, ep_id),
                ).fetchone()
                if not ep_row and payload.get("summary_en") is None:
                    raise ValueError("summary_en is required for a new episode")
                manual_ord = next_manual_ord(db, chat_id)
                commit_manual_ops(
                    db,
                    chat_id,
                    [
                        OpEnvelope(
                            op="episode.add",
                            episode_id=ep_id,
                            ord_from=float(ep_row["ord_from"]) if ep_row else manual_ord,
                            ord_to=float(ep_row["ord_to"]) if ep_row else manual_ord,
                            source_uids=json.loads(ep_row["source_uids"] or "[]") if ep_row else [],
                            ig_time=str(payload["ig_time"])
                            if payload.get("ig_time") is not None
                            else (str(ep_row["ig_time"] or "") if ep_row else ""),
                            location=str(payload["location_id"])
                            if payload.get("location_id") is not None
                            else (str(ep_row["location_id"] or "") if ep_row else ""),
                            summary_en=str(payload["summary_en"])
                            if payload.get("summary_en") is not None
                            else str(ep_row["summary_en"]),
                            keywords=(
                                payload["keywords"]
                                if payload.get("keywords") is not None
                                else payload["keywords_id"]
                            )
                            if (payload.get("keywords") is not None or payload.get("keywords_id") is not None)
                            else (str(ep_row["keywords"] or "") if ep_row else ""),
                            quotes=json.loads(ep_row["quotes"] or "[]") if ep_row else [],
                            entities=list(payload["entities"])
                            if payload.get("entities") is not None
                            else (json.loads(ep_row["entities"] or "[]") if ep_row else []),
                            witnesses=list(payload["witnesses"])
                            if payload.get("witnesses") is not None
                            else (json.loads(ep_row["witnesses"] or "[]") if ep_row else []),
                            visibility=str(payload["visibility"])
                            if payload.get("visibility") is not None
                            else (str(ep_row["visibility"]) if ep_row else "public"),
                            importance=int(payload["importance"])
                            if payload.get("importance") is not None
                            else (int(ep_row["importance"]) if ep_row else 3),
                        )
                    ],
                    ord_val=manual_ord,
                    source_uid="studio_agent",
                )
                with db.transaction() as wconn:
                    wconn.execute(
                        "DELETE FROM embeddings WHERE chat_id=? AND item_type='episode' AND ref_id=?",
                        (chat_id, ep_id),
                    )
                needs_embed = True
                results.append({"proposal_id": pid, "ok": True, "kind": kind, "episode_id": ep_id})
                applied += 1

            elif kind == "fact_knowledge":
                fid = str(payload.get("fact_id") or "").strip()
                if payload.get("delete"):
                    commit_manual_ops(
                        db,
                        chat_id,
                        [
                            OpEnvelope(
                                op="fact.delete",
                                fact_id=fid,
                                reason=str(payload.get("reason") or "deleted via studio agent"),
                            )
                        ],
                        source_uid="studio_agent",
                    )
                    results.append({"proposal_id": pid, "ok": True, "kind": kind, "fact_id": fid})
                    applied += 1
                    continue

                f_row = conn.execute(
                    "SELECT * FROM facts WHERE chat_id=? AND fact_id=? AND status='active'",
                    (chat_id, fid),
                ).fetchone()
                if not f_row and payload.get("statement_en") is None:
                    raise ValueError("statement_en is required for a new fact")
                ops_f: list[OpEnvelope] = []
                if not f_row or any(
                    payload.get(k) is not None for k in ("statement_en", "truth", "secrecy", "subjects")
                ):
                    ops_f.append(
                        OpEnvelope(
                            op="fact.add",
                            fact_id=fid,
                            statement_en=str(payload["statement_en"])
                            if payload.get("statement_en") is not None
                            else str(f_row["statement_en"]),
                            truth=str(payload["truth"])
                            if payload.get("truth") is not None
                            else (str(f_row["truth"]) if f_row else "true"),
                            secrecy=str(payload["secrecy"])
                            if payload.get("secrecy") is not None
                            else (str(f_row["secrecy"]) if f_row else "public"),
                            subjects=list(payload["subjects"])
                            if payload.get("subjects") is not None
                            else (json.loads(f_row["subjects"] or "[]") if f_row else []),
                        )
                    )
                for st in payload.get("stances") or []:
                    ops_f.append(
                        OpEnvelope(
                            op="knowledge.set",
                            entity=str(st["entity_id"]),
                            fact=fid,
                            stance=str(st["stance"]),
                            via=str(st.get("via") or "studio_agent"),
                        )
                    )
                if ops_f:
                    commit_manual_ops(db, chat_id, ops_f, source_uid="studio_agent")
                    with db.transaction() as wconn:
                        wconn.execute(
                            "DELETE FROM embeddings WHERE chat_id=? AND item_type='fact' AND ref_id=?",
                            (chat_id, fid),
                        )
                    needs_embed = True
                results.append({"proposal_id": pid, "ok": True, "kind": kind, "fact_id": fid})
                applied += 1

            elif kind == "relation_set":
                commit_manual_ops(
                    db,
                    chat_id,
                    [
                        OpEnvelope(
                            op="relation.set",
                            a=str(payload["a"]),
                            b=str(payload["b"]),
                            metric=str(payload.get("metric") or "trust"),
                            value=float(payload.get("value") or 0.0),
                            deleted=bool(payload.get("delete", False)),
                            reason=str(payload.get("reason") or "via studio agent"),
                        )
                    ],
                    source_uid="studio_agent",
                )
                results.append({"proposal_id": pid, "ok": True, "kind": kind})
                applied += 1

            elif kind == "thread_upsert":
                tid = str(payload.get("thread_id") or "").strip()
                if payload.get("delete"):
                    commit_manual_ops(
                        db,
                        chat_id,
                        [
                            OpEnvelope(
                                op="thread.delete",
                                thread_id=tid,
                                reason=str(payload.get("reason") or "deleted via studio agent"),
                            )
                        ],
                        source_uid="studio_agent",
                    )
                    results.append({"proposal_id": pid, "ok": True, "kind": kind, "thread_id": tid})
                    applied += 1
                    continue

                t_row = conn.execute(
                    "SELECT * FROM threads WHERE chat_id=? AND thread_id=?", (chat_id, tid)
                ).fetchone()
                commit_manual_ops(
                    db,
                    chat_id,
                    [
                        OpEnvelope(
                            op="thread.upsert",
                            thread_id=tid,
                            text_en=str(payload["text_en"])
                            if payload.get("text_en") is not None
                            else str(t_row["text_en"]),
                            entities=list(payload["entities"])
                            if payload.get("entities") is not None
                            else (json.loads(t_row["entities"] or "[]") if t_row else []),
                            due_ig_time=str(payload["due_ig_time"])
                            if payload.get("due_ig_time") is not None
                            else (str(t_row["due_ig_time"] or "") if t_row else ""),
                            status=str(payload["status"])
                            if payload.get("status") is not None
                            else (str(t_row["status"]) if t_row else "open"),
                        )
                    ],
                    source_uid="studio_agent",
                )
                results.append({"proposal_id": pid, "ok": True, "kind": kind, "thread_id": tid})
                applied += 1

            elif kind == "clock_calendar":
                cur_cal = _load_cal(db, chat_id)
                year = int(payload["year"])
                day = int(payload["day"])
                hour = int(payload.get("hour") or 0)
                minute = int(payload.get("minute") or 0)
                day_index = int(payload.get("day_index") or 1)
                era = str(payload.get("era_suffix") if payload.get("era_suffix") is not None else cur_cal.era_suffix).strip()

                raw_weekdays = payload.get("weekdays")
                req_wd = str(payload.get("weekday") or "").strip()
                if isinstance(raw_weekdays, list) and raw_weekdays:
                    weekdays = [str(w).strip() for w in raw_weekdays if str(w).strip()]
                else:
                    weekdays = list(cur_cal.weekdays)

                anchor_wd = weekdays[0] if weekdays else "Monday"
                if req_wd:
                    for w in weekdays:
                        if w.lower() == req_wd.lower():
                            anchor_wd = w
                            break

                raw_months = payload.get("months")
                leap_rule = str(payload.get("leap_rule") or cur_cal.leap_rule or "gregorian")
                if isinstance(raw_months, list) and raw_months:
                    months = [
                        MonthSpec(name=str(m["name"]).strip(), days=max(1, int(m["days"])))
                        for m in raw_months
                        if isinstance(m, dict) and str(m.get("name") or "").strip()
                    ]
                    if not payload.get("leap_rule"):
                        leap_rule = "none"
                else:
                    months = list(cur_cal.months)

                month_name = str(payload.get("month_name") or "").strip()
                month_idx = payload.get("month")
                if month_name:
                    temp_cal = cur_cal.model_copy(update={"months": months})
                    found_idx = temp_cal.month_lookup().get(month_name.lower())
                    if found_idx is not None:
                        month_idx = found_idx
                    else:
                        if not cur_cal.auto_anchored and not raw_months:
                            months = [MonthSpec(name=month_name, days=max(30, day))]
                            month_idx = 1
                        else:
                            months = [*months, MonthSpec(name=month_name, days=max(30, day))]
                            month_idx = len(months)
                        leap_rule = "none"
                else:
                    month_idx = int(month_idx or 1)

                cal_name = str(payload.get("calendar_name") or "").strip()
                if not cal_name:
                    cal_name = era or (month_name if not cur_cal.auto_anchored else cur_cal.name)

                new_cal = CalendarConfig(
                    name=cal_name,
                    era_suffix=era,
                    months=months,
                    leap_rule=leap_rule,
                    weekdays=weekdays,
                    anchor=CalendarAnchor(
                        year=year,
                        month=month_idx,
                        day=day,
                        weekday=anchor_wd,
                        day_index=day_index,
                    ),
                    auto_anchored=True,
                )
                abs_min = new_cal.to_abs_minutes(year, month_idx, day, hour, minute)
                with db.transaction() as wconn:
                    wconn.execute(
                        "UPDATE chats SET calendar_config=?, updated_at=? WHERE chat_id=?",
                        (new_cal.model_dump_json(), utc_now_iso(), chat_id),
                    )
                    wconn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))

                ops_cc = [OpEnvelope(op="time.set", abs_min=abs_min)]
                loc_name = str(payload.get("location_name") or "").strip()
                weather_txt = str(payload.get("weather") or "").strip()
                if loc_name or weather_txt:
                    ops_cc.append(
                        OpEnvelope(op="scene.set", location_name=loc_name, weather=weather_txt)
                    )
                commit_manual_ops(db, chat_id, ops_cc, source_uid="studio_agent")
                formatted = new_cal.from_abs_minutes(abs_min)["formatted"]
                results.append({"proposal_id": pid, "ok": True, "kind": kind, "clock": formatted})
                applied += 1

            else:
                raise ValueError(f"Unsupported proposal kind: {kind}")

        except Exception as exc:
            failed += 1
            results.append({"proposal_id": pid, "ok": False, "kind": kind, "error": str(exc)})

    embedded = 0
    if needs_embed and embed_client is not None:
        try:
            embedded = await index_pending_embeddings(db, chat_id, embed_client)
        except Exception:
            embedded = 0

    return {"applied": applied, "failed": failed, "embedded": embedded, "results": results}
