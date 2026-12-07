"""Delta Ops schema, target resolution, evidence verification, lock policy, and visual sanitization."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field
from rapidfuzz import fuzz

from chronicle.core.alias import normalize_name
from chronicle.core.calendar import CalendarConfig, parse_header_datetime, parse_ig_datetime
from chronicle.core.harvester import quote_is_inside_ooc
from chronicle.core.sanitizer import is_visual_namespace, sanitize_visual_text
from chronicle.db.database import Database, utc_now_iso

_CHANGE_VERB_RE = re.compile(
    r"\b(cut|trimmed|trim|dye|dyed|shave|shaved|chop|chopped|burn|burned|scar|scarred|"
    r"altered|changed|bleached|colored|pierced|tattooed)\b",
    re.IGNORECASE,
)
_TIMESKIP_RE = re.compile(
    r"(timeskip|time skip|next morning|next evening|the next day|"
    r"\d+\s+(?:days?|weeks?|months?|years?)\s+later)",
    re.IGNORECASE,
)


class Evidence(BaseModel):
    """Source citation grounding an extracted op."""

    uid: str = ""
    quote: str = ""


class OpEnvelope(BaseModel):
    """Flexible structured op accepted from extractors, harvesters, importers, or manual commands."""

    op: Literal[
        "entity.create",
        "entity.delete",
        "entity.alias.add",
        "entity.alias.remove",
        "entity.field.set",
        "entity.field.delete",
        "episode.add",
        "episode.delete",
        "fact.add",
        "fact.delete",
        "knowledge.set",
        "knowledge.told",
        "relation.delta",
        "relation.set",
        "time.set",
        "time.advance",
        "scene.set",
        "tracker.set",
        "tracker.delete",
        "thread.upsert",
        "thread.delete",
    ]
    # entity.create / alias / field
    entity: str = ""
    ref: str = ""
    kind: str = "npc"
    canonical_name: str = ""
    aliases: list[str] = Field(default_factory=list)
    alias: str = ""
    path: str = ""
    value: Any = None
    lock: Literal["none", "soft", "hard"] = "none"
    layer: Literal["base", "persistent", "transient", "*"] = "base"
    expires_on: str = ""

    # episode.add / episode.delete
    episode_id: str = ""
    ord_from: float | None = None
    ord_to: float | None = None
    source_uids: list[str] | None = None
    summary_en: str = ""
    keywords: list[str] | str = Field(
        default_factory=list,
        validation_alias=AliasChoices("keywords", "keywords_id"),
    )
    quotes: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    witnesses: list[str] = Field(default_factory=list)
    location: str = ""
    visibility: Literal["public", "private"] = "public"
    importance: int = Field(default=3, ge=1, le=5)
    ig_time: str = ""
    deleted: bool = False

    # fact.add
    fact_id: str = ""
    statement_en: str = ""
    truth: Literal["true", "false", "unknown"] = "true"
    secrecy: Literal["public", "restricted", "secret"] = "public"
    subjects: list[str] = Field(default_factory=list)
    knowers: list[str] = Field(default_factory=list)
    unaware: list[str] = Field(default_factory=list)

    # knowledge.set / knowledge.told
    fact: str = ""
    stance: Literal["knows", "suspects", "believes_false", "unaware"] = "knows"
    via: str = "inferred"
    speaker: str = ""
    listener: str = ""
    truthful: bool = True

    # relation.delta
    a: str = ""
    b: str = ""
    metric: str = "trust"
    delta: float = 0.0
    reason: str = ""

    # time.set / time.advance
    abs_min: int | None = None
    minutes: int = 0

    # scene.set
    location_id: str = ""
    location_name: str = ""
    present_entities: list[str] = Field(default_factory=list)
    weather: str = ""

    # tracker.set
    key: str = ""

    # thread.upsert
    thread_id: str = ""
    text_en: str = ""
    due_ig_time: str = ""
    status: Literal["open", "resolved", "dropped"] = "open"

    evidence: Evidence = Field(default_factory=Evidence)


def slugify_entity_id(name: str, kind: str = "npc") -> str:
    """Create a deterministic slug ID such as 'npc_elena_vance'."""
    norm = normalize_name(name, strip_honorific=False, strip_possessive=False)
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    prefix = kind if kind in ("npc", "user", "location", "faction", "item") else "npc"
    return f"{prefix}_{slug or 'unknown'}"


_USER_REF_ALIASES = frozenset({"player", "user", "{{user}}", "user_player", "user_user"})


def verify_evidence(
    quote: str,
    evidence_uid: str,
    source_texts_by_uid: dict[str, str],
    fallback_text: str,
) -> bool:
    """Check that quote is grounded in the source message text (fuzzy >= 85%)."""
    q = re.sub(r"\s+", " ", quote).strip().lower()
    if len(q) < 4:
        return False
    haystack = source_texts_by_uid.get(evidence_uid, "") if evidence_uid else ""
    if not haystack:
        haystack = fallback_text
    h = re.sub(r"\s+", " ", haystack).strip().lower()
    if not h:
        return False
    if q in h:
        return True
    return fuzz.partial_ratio(q, h) >= 85.0


def _has_fact_contradiction(
    db: Database,
    chat_id: str,
    statement_en: str,
    truth: str,
    subjects: list[str],
) -> str:
    """Return conflicting fact_id if an active fact on same subjects states opposite truth."""
    if truth not in ("true", "false") or not statement_en.strip():
        return ""
    opposite = "false" if truth == "true" else "true"
    rows = db.read().execute(
        "SELECT fact_id, statement_en, subjects FROM facts WHERE chat_id=? AND status='active' AND truth=?",
        (chat_id, opposite),
    ).fetchall()
    subj_set = set(subjects)
    stmt_low = statement_en.strip().lower()
    stmt_words = set(re.findall(r"[a-z0-9]+", stmt_low))
    for r in rows:
        other_subjs = set(json.loads(r["subjects"] or "[]"))
        if subj_set and other_subjs and not (subj_set & other_subjs):
            continue
        other_low = str(r["statement_en"]).strip().lower()
        other_words = set(re.findall(r"[a-z0-9]+", other_low))
        jacc = len(stmt_words & other_words) / max(1, len(stmt_words | other_words))
        if jacc >= 0.65 or fuzz.token_set_ratio(stmt_low, other_low) >= 82.0:
            return str(r["fact_id"])
    return ""


def _current_field_lock(db: Database, chat_id: str, entity_id: str, path: str, layer: str) -> str:
    row = db.read().execute(
        "SELECT lock FROM entity_state WHERE chat_id=? AND entity_id=? AND path=? AND layer=?",
        (chat_id, entity_id, path, layer),
    ).fetchone()
    if row:
        return str(row["lock"])
    # Check base layer lock if targeting persistent/base
    row_base = db.read().execute(
        "SELECT lock FROM entity_state WHERE chat_id=? AND entity_id=? AND path=? AND layer='base'",
        (chat_id, entity_id, path),
    ).fetchone()
    return str(row_base["lock"]) if row_base else "none"


def resolve_episode_ig_time(
    conn: Any,
    chat_id: str,
    cal: CalendarConfig,
    *,
    evidence_uid: str = "",
    source_uid: str = "",
    ord_val: float = 0.0,
) -> str:
    """Resolve in-game datetime string for an episode from message headers or active clock."""
    anchor_ord = float(ord_val or 0.0)
    seen_uids: set[str] = set()
    for uid in (evidence_uid, source_uid):
        clean_uid = (uid or "").strip()
        if not clean_uid or clean_uid in seen_uids:
            continue
        seen_uids.add(clean_uid)
        row = conn.execute(
            "SELECT ord, role, content FROM messages WHERE chat_id=? AND uid=?",
            (chat_id, clean_uid),
        ).fetchone()
        if not row:
            continue
        anchor_ord = max(anchor_ord, float(row["ord"] or 0.0))
        content = str(row["content"] or "")
        if content:
            hdr = parse_header_datetime(content, cal)
            if hdr and hdr.abs_min is not None:
                return str(cal.from_abs_minutes(hdr.abs_min)["formatted"])

    if anchor_ord > 0:
        prev_rows = conn.execute(
            """
            SELECT content FROM messages
            WHERE chat_id=? AND status != 'orphaned' AND role='char' AND ord <= ?
            ORDER BY ord DESC LIMIT 8
            """,
            (chat_id, anchor_ord),
        ).fetchall()
        for pr in prev_rows:
            content = str(pr["content"] or "")
            if not content:
                continue
            hdr = parse_header_datetime(content, cal)
            if hdr and hdr.abs_min is not None:
                return str(cal.from_abs_minutes(hdr.abs_min)["formatted"])

    clock_row = conn.execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='clock'",
        (chat_id,),
    ).fetchone()
    if clock_row:
        try:
            abs_m = json.loads(clock_row["value"]).get("abs_min")
            if abs_m is not None:
                return str(cal.from_abs_minutes(int(abs_m))["formatted"])
        except Exception:
            pass
    return ""


def validate_and_insert_ops(
    db: Database,
    chat_id: str,
    ops: list[OpEnvelope],
    *,
    source_uid: str,
    source_hash: str,
    ord_val: float,
    source_kind: Literal["extract", "harvest", "manual", "import"],
    extractor_model: str = "",
    source_texts_by_uid: dict[str, str] | None = None,
    fallback_text: str = "",
    cal_config: CalendarConfig | None = None,
) -> dict[str, Any]:
    """Validate a batch of delta ops, enforce lock & sanitizer policies, and insert into ops table."""
    texts_map = source_texts_by_uid or {}
    cal = cal_config or CalendarConfig()
    now = utc_now_iso()

    # Track ref mappings (e.g., "new:npc1" -> "npc_elena")
    ref_map: dict[str, str] = {}
    summary = {
        "applied": 0,
        "pending_review": 0,
        "rejected": 0,
        "sanitized": 0,
        "affected_targets": set(),
        "op_ids": [],
    }

    def resolve_ref(val: str) -> str:
        if not val:
            return val
        return ref_map.get(val, val)

    canonical_user_eid = ""

    def resolve_entity_ref(val: str) -> str:
        resolved = resolve_ref(val)
        if canonical_user_eid and resolved and resolved.strip().lower() in _USER_REF_ALIASES:
            return canonical_user_eid
        return resolved

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO chats (chat_id, calendar_config, visual_rules, created_at, updated_at)
            VALUES (?, ?, '[]', ?, ?)
            """,
            (chat_id, cal.model_dump_json(), now, now),
        )
        user_row = conn.execute(
            """
            SELECT entity_id FROM entities
            WHERE chat_id=? AND kind='user' AND active=1
            ORDER BY CASE WHEN entity_id='player' THEN 0 ELSE 1 END, entity_id ASC
            LIMIT 1
            """,
            (chat_id,),
        ).fetchone()
        canonical_user_eid = str(user_row["entity_id"]) if user_row else ""
        for idx, raw_op in enumerate(ops):
            op = raw_op.model_copy(deep=True)
            status = "applied"
            review_reason = ""
            extra_reroute_op: tuple[str, dict[str, Any]] | None = None

            # 1. Evidence validation for LLM-extracted ops
            ev_uid = op.evidence.uid or source_uid
            if source_kind == "extract":
                if not verify_evidence(op.evidence.quote, ev_uid, texts_map, fallback_text):
                    status = "rejected"
                    review_reason = "evidence_mismatch"
            ev_src_text = texts_map.get(ev_uid, "") if ev_uid else ""
            from_ooc = (
                source_kind == "extract"
                and status == "applied"
                and quote_is_inside_ooc(op.evidence.quote, ev_src_text or fallback_text)
            )

            # 2. Resolve ref placeholders and compute canonical target key
            if op.op == "entity.create":
                eid = op.entity or slugify_entity_id(op.canonical_name, op.kind)
                if (
                    source_kind == "extract"
                    and canonical_user_eid
                    and (
                        eid.strip().lower() in _USER_REF_ALIASES
                        or normalize_name(op.canonical_name, strip_honorific=False, strip_possessive=False)
                        in ("player", "user")
                    )
                ):
                    eid = canonical_user_eid
                if op.ref:
                    ref_map[op.ref] = eid
                op.entity = eid
                ent_kind = op.kind
                ent_name = op.canonical_name
                if source_kind == "extract":
                    existing_ent = conn.execute(
                        "SELECT kind, canonical_name FROM entities WHERE chat_id=? AND entity_id=?",
                        (chat_id, eid),
                    ).fetchone()
                    if existing_ent:
                        ent_kind = str(existing_ent["kind"])
                        ent_name = str(existing_ent["canonical_name"])
                if ent_kind == "user" and not canonical_user_eid:
                    canonical_user_eid = eid
                target = f"entity:{eid}"
                payload = {
                    "entity_id": eid,
                    "kind": ent_kind,
                    "canonical_name": ent_name,
                    "aliases": list(dict.fromkeys([ent_name, *op.aliases])),
                }
            elif op.op == "entity.delete":
                op.entity = resolve_entity_ref(op.entity)
                target = f"entity:{op.entity}"
                payload = {"entity_id": op.entity, "deleted": True, "reason": op.reason}
            elif op.op == "entity.alias.add":
                op.entity = resolve_entity_ref(op.entity)
                target = f"alias:{op.entity}"
                payload = {"entity_id": op.entity, "alias": op.alias}
            elif op.op == "entity.alias.remove":
                op.entity = resolve_entity_ref(op.entity)
                target = f"alias:{op.entity}"
                payload = {"entity_id": op.entity, "alias": op.alias}
            elif op.op == "entity.field.delete":
                op.entity = resolve_entity_ref(op.entity)
                path = op.path.strip()
                target = f"field:{op.entity}:{path}"
                payload = {"entity_id": op.entity, "path": path, "layer": op.layer}
            elif op.op == "entity.field.set":
                op.entity = resolve_entity_ref(op.entity)
                path = op.path.strip()
                if op.layer == "*":
                    op.layer = "base"

                # Visual sanitizer
                if is_visual_namespace(path) and isinstance(op.value, str):
                    san = sanitize_visual_text(op.value)
                    if san.blocked_terms:
                        summary["sanitized"] += 1
                        reroute_note = "; ".join(san.rerouted_phrases)
                        if san.clean_value:
                            op.value = san.clean_value
                            if reroute_note:
                                extra_reroute_op = (
                                    f"field:{op.entity}:bio.sanitized_notes",
                                    {
                                        "entity_id": op.entity,
                                        "path": "bio.sanitized_notes",
                                        "value": reroute_note,
                                        "lock": "none",
                                        "layer": "base",
                                        "expires_on": "",
                                    },
                                )
                        else:
                            # Entire field was polluted; reroute to bio.sanitized_notes
                            path = "bio.sanitized_notes"
                            op.path = path
                            op.value = reroute_note or op.value
                            op.lock = "none"

                # Lock enforcement (only for extract/harvest; manual & import can set/update locks)
                if status == "applied" and source_kind in ("extract", "harvest"):
                    existing_lock = _current_field_lock(db, chat_id, op.entity, path, op.layer)
                    if existing_lock == "hard":
                        status = "pending_review"
                        review_reason = "hard_lock_protected"
                    elif existing_lock == "soft":
                        if source_kind == "extract" and from_ooc and path != "bio.sanitized_notes":
                            op.lock = "soft"
                            if op.layer != "transient":
                                op.layer = "base"
                        elif not _CHANGE_VERB_RE.search(op.evidence.quote or ""):
                            status = "pending_review"
                            review_reason = "soft_lock_requires_change_verb"
                        else:
                            # Validated soft change -> route to persistent layer unless transient
                            if op.layer == "base":
                                op.layer = "persistent"
                    elif source_kind == "extract" and from_ooc and path != "bio.sanitized_notes":
                        op.lock = "soft"
                        if op.layer != "transient":
                            op.layer = "base"
                    if source_kind == "harvest" and existing_lock in ("hard", "soft"):
                        status = "pending_review"
                        review_reason = "harvest_cannot_override_locked_field"

                target = f"field:{op.entity}:{path}"
                payload = {
                    "entity_id": op.entity,
                    "path": path,
                    "value": op.value,
                    "lock": op.lock,
                    "layer": op.layer,
                    "expires_on": op.expires_on,
                }
            elif op.op == "episode.add":
                if from_ooc and status == "applied":
                    status = "rejected"
                    review_reason = "ooc_not_episode"
                ep_id = op.episode_id or f"ep_{source_uid or 'm'}_{idx}"
                ents = list(dict.fromkeys(e for e in (resolve_entity_ref(x) for x in op.entities) if e))
                wits = list(dict.fromkeys(w for w in (resolve_entity_ref(x) for x in op.witnesses) if w))
                kw_str = (
                    ", ".join(op.keywords)
                    if isinstance(op.keywords, list)
                    else str(op.keywords)
                )
                ord_from = float(op.ord_from) if op.ord_from is not None else ord_val
                ord_to = float(op.ord_to) if op.ord_to is not None else ord_val
                src_uids = (
                    list(op.source_uids)
                    if op.source_uids is not None
                    else ([op.evidence.uid or source_uid] if (op.evidence.uid or source_uid) else [])
                )
                ig_time = (op.ig_time or "").strip()
                if not ig_time and source_kind in ("extract", "harvest"):
                    ig_time = resolve_episode_ig_time(
                        conn,
                        chat_id,
                        cal,
                        evidence_uid=ev_uid,
                        source_uid=source_uid,
                        ord_val=ord_to,
                    )
                target = f"episode:{ep_id}"
                payload = {
                    "episode_id": ep_id,
                    "ord_from": ord_from,
                    "ord_to": ord_to,
                    "source_uids": src_uids,
                    "ig_time": ig_time,
                    "location_id": resolve_entity_ref(op.location),
                    "summary_en": op.summary_en,
                    "keywords": kw_str,
                    "quotes": op.quotes,
                    "entities": ents,
                    "witnesses": wits,
                    "visibility": op.visibility,
                    "importance": op.importance,
                }
            elif op.op == "episode.delete":
                ep_id = op.episode_id.strip()
                target = f"episode:{ep_id}"
                payload = {"episode_id": ep_id, "deleted": True, "reason": op.reason}
            elif op.op == "fact.add":
                fid = op.fact_id or f"fact_{source_uid or 'm'}_{idx}"
                if op.ref:
                    ref_map[op.ref] = fid
                subjs = list(dict.fromkeys(s for s in (resolve_entity_ref(x) for x in op.subjects) if s))
                knowers = list(dict.fromkeys(k for k in (resolve_entity_ref(x) for x in op.knowers) if k))
                unaware = list(dict.fromkeys(u for u in (resolve_entity_ref(x) for x in op.unaware) if u))
                if status == "applied" and source_kind == "extract":
                    conflict_fid = _has_fact_contradiction(db, chat_id, op.statement_en, op.truth, subjs)
                    if conflict_fid:
                        status = "pending_review"
                        review_reason = f"fact_contradiction:{conflict_fid}"
                target = f"fact:{fid}"
                payload = {
                    "fact_id": fid,
                    "statement_en": op.statement_en,
                    "truth": op.truth,
                    "secrecy": op.secrecy,
                    "subjects": subjs,
                    "knowers": knowers,
                    "unaware": unaware,
                }
            elif op.op == "fact.delete":
                fid = (op.fact_id or op.fact).strip()
                target = f"fact:{fid}"
                payload = {"fact_id": fid, "deleted": True, "reason": op.reason}
            elif op.op == "knowledge.set":
                eid = resolve_entity_ref(op.entity)
                fid = resolve_ref(op.fact or op.fact_id)
                target = f"know:{eid}:{fid}"
                payload = {
                    "entity_id": eid,
                    "fact_id": fid,
                    "stance": op.stance,
                    "via": op.via or "inferred",
                }
            elif op.op == "knowledge.told":
                spk = resolve_entity_ref(op.speaker)
                lst = resolve_entity_ref(op.listener or op.entity)
                fid = resolve_ref(op.fact or op.fact_id)
                stance = "knows" if op.truthful else "believes_false"
                target = f"know:{lst}:{fid}"
                payload = {
                    "entity_id": lst,
                    "fact_id": fid,
                    "stance": stance,
                    "via": f"told:{spk}" if spk else "told",
                }
            elif op.op == "relation.delta":
                a_id = resolve_entity_ref(op.a)
                b_id = resolve_entity_ref(op.b)
                clamped = max(-15.0, min(15.0, float(op.delta)))
                target = f"rel:{a_id}:{b_id}:{op.metric}"
                payload = {
                    "a": a_id,
                    "b": b_id,
                    "metric": op.metric,
                    "delta": clamped,
                    "reason": op.reason,
                }
            elif op.op == "relation.set":
                a_id = resolve_entity_ref(op.a)
                b_id = resolve_entity_ref(op.b)
                target = f"rel:{a_id}:{b_id}:{op.metric}"
                if op.deleted:
                    payload = {
                        "a": a_id,
                        "b": b_id,
                        "metric": op.metric,
                        "deleted": True,
                        "reason": op.reason,
                    }
                else:
                    clamped_val = max(-100.0, min(100.0, float(op.value if op.value is not None else 0.0)))
                    payload = {
                        "a": a_id,
                        "b": b_id,
                        "metric": op.metric,
                        "value": clamped_val,
                        "deleted": False,
                        "reason": op.reason,
                    }
            elif op.op == "time.set":
                abs_m = op.abs_min
                if abs_m is None and op.ig_time:
                    abs_m = parse_ig_datetime(op.ig_time, cal)
                if abs_m is None:
                    status = "rejected"
                    review_reason = "invalid_ig_time"
                target = "tracker:clock"
                payload = {"abs_min": abs_m, "ig_time": op.ig_time}
            elif op.op == "time.advance":
                mins = int(op.minutes)
                if mins < 0:
                    status = "rejected"
                    review_reason = "negative_time_advance"
                elif mins > 7 * 1440 and source_kind == "extract":
                    if not _TIMESKIP_RE.search(op.evidence.quote or ""):
                        status = "pending_review"
                        review_reason = "large_timeskip_requires_review"
                target = "tracker:clock"
                payload = {"minutes": mins}
            elif op.op == "scene.set":
                target = "tracker:scene"
                payload = {
                    "location_id": resolve_entity_ref(op.location_id),
                    "location_name": op.location_name,
                    "present_entities": list(
                        dict.fromkeys(e for e in (resolve_entity_ref(x) for x in op.present_entities) if e)
                    ),
                    "weather": op.weather,
                }
            elif op.op == "tracker.set":
                key = op.key.strip()
                for prefix in ("loc.", "preg.", "cycle."):
                    if key.startswith(prefix):
                        suffix = key[len(prefix) :]
                        norm_suffix = resolve_entity_ref(suffix)
                        if norm_suffix:
                            key = f"{prefix}{norm_suffix}"
                        break
                val = op.value
                if key.startswith("preg.") and isinstance(val, dict) and "conception_abs_min" not in val:
                    if isinstance(val.get("conception"), str):
                        parsed = parse_ig_datetime(val["conception"], cal)
                        if parsed is not None:
                            val["conception_abs_min"] = parsed
                if key.startswith("cycle.") and isinstance(val, dict) and "start_abs_min" not in val:
                    if isinstance(val.get("start"), str):
                        parsed = parse_ig_datetime(val["start"], cal)
                        if parsed is not None:
                            val["start_abs_min"] = parsed
                target = f"tracker:{key}"
                payload = {"key": key, "value": val}
            elif op.op == "tracker.delete":
                key = op.key.strip()
                target = f"tracker:{key}"
                payload = {"key": key, "deleted": True}
            elif op.op == "thread.upsert":
                tid = op.thread_id or f"thr_{source_uid or 'm'}_{idx}"
                target = f"thread:{tid}"
                payload = {
                    "thread_id": tid,
                    "text_en": op.text_en,
                    "entities": list(
                        dict.fromkeys(e for e in (resolve_entity_ref(x) for x in op.entities) if e)
                    ),
                    "due_ig_time": op.due_ig_time,
                    "status": op.status,
                }
            elif op.op == "thread.delete":
                tid = op.thread_id.strip()
                target = f"thread:{tid}"
                payload = {"thread_id": tid, "deleted": True}
            else:
                status = "rejected"
                review_reason = "unknown_op"
                target = "unknown"
                payload = {}

            cur = conn.execute(
                """
                INSERT INTO ops (
                    chat_id, ord, source_uid, source_hash, source_kind,
                    op_type, target, payload, evidence_quote,
                    status, review_reason, extractor_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    ord_val,
                    op.evidence.uid or source_uid,
                    source_hash,
                    source_kind,
                    op.op,
                    target,
                    json.dumps(payload, ensure_ascii=False),
                    op.evidence.quote,
                    status,
                    review_reason,
                    extractor_model,
                    now,
                ),
            )
            summary["op_ids"].append(cur.lastrowid)
            summary[status] += 1
            if status == "applied":
                summary["affected_targets"].add(target)

            if extra_reroute_op is not None and status == "applied":
                r_target, r_payload = extra_reroute_op
                r_cur = conn.execute(
                    """
                    INSERT INTO ops (
                        chat_id, ord, source_uid, source_hash, source_kind,
                        op_type, target, payload, evidence_quote,
                        status, review_reason, extractor_model, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        ord_val,
                        op.evidence.uid or source_uid,
                        source_hash,
                        source_kind,
                        "entity.field.set",
                        r_target,
                        json.dumps(r_payload, ensure_ascii=False),
                        op.evidence.quote,
                        "applied",
                        "visual_rerouted_to_bio",
                        extractor_model,
                        now,
                    ),
                )
                summary["op_ids"].append(r_cur.lastrowid)
                summary["applied"] += 1
                summary["affected_targets"].add(r_target)

    summary["affected_targets"] = sorted(summary["affected_targets"])
    return summary


def list_review_ops(db: Database, chat_id: str) -> list[dict[str, Any]]:
    """Return all pending_review ops with current materialized value for comparison."""
    rows = db.read().execute(
        """
        SELECT op_id, ord, source_uid, source_kind, op_type, target, payload,
               evidence_quote, review_reason, extractor_model, created_at
        FROM ops
        WHERE chat_id=? AND status='pending_review'
        ORDER BY op_id ASC
        """,
        (chat_id,),
    ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        payload = json.loads(r["payload"])
        current_value: Any = None
        if r["op_type"] == "entity.field.set":
            cur_row = db.read().execute(
                """
                SELECT value, layer, lock FROM entity_state
                WHERE chat_id=? AND entity_id=? AND path=?
                ORDER BY CASE layer WHEN 'transient' THEN 3 WHEN 'persistent' THEN 2 ELSE 1 END DESC
                LIMIT 1
                """,
                (chat_id, payload.get("entity_id", ""), payload.get("path", "")),
            ).fetchone()
            if cur_row:
                current_value = {
                    "value": json.loads(cur_row["value"]),
                    "layer": cur_row["layer"],
                    "lock": cur_row["lock"],
                }
        elif str(r["review_reason"]).startswith("fact_contradiction:"):
            cfid = str(r["review_reason"]).split(":", 1)[1]
            frow = db.read().execute(
                "SELECT statement_en, truth FROM facts WHERE chat_id=? AND fact_id=?",
                (chat_id, cfid),
            ).fetchone()
            if frow:
                current_value = {"fact_id": cfid, "statement_en": frow["statement_en"], "truth": frow["truth"]}

        items.append(
            {
                "op_id": int(r["op_id"]),
                "ord": float(r["ord"]),
                "source_uid": r["source_uid"],
                "source_kind": r["source_kind"],
                "op_type": r["op_type"],
                "target": r["target"],
                "payload": payload,
                "current_value": current_value,
                "evidence_quote": r["evidence_quote"],
                "review_reason": r["review_reason"],
                "extractor_model": r["extractor_model"],
                "created_at": r["created_at"],
            }
        )
    return items


def approve_review_op(db: Database, chat_id: str, op_id: int) -> dict[str, Any]:
    """Approve a pending_review op, preserving base hard-lock provenance via persistent layer."""
    row = db.read().execute(
        "SELECT * FROM ops WHERE chat_id=? AND op_id=? AND status='pending_review'",
        (chat_id, op_id),
    ).fetchone()
    if not row:
        raise KeyError(f"Pending review op {op_id} not found")

    payload = json.loads(row["payload"])
    op_type = str(row["op_type"])
    target = str(row["target"])

    if op_type == "entity.field.set":
        # Promote approved override of a locked base field to persistent layer while preserving lock
        if payload.get("layer", "base") == "base":
            existing_lock = _current_field_lock(
                db, chat_id, payload.get("entity_id", ""), payload.get("path", ""), "base"
            )
            if existing_lock == "hard":
                payload["layer"] = "persistent"
                payload["lock"] = "hard"

    with db.transaction() as conn:
        conn.execute(
            "UPDATE ops SET status='applied', payload=?, review_reason='approved_by_user' WHERE chat_id=? AND op_id=?",
            (json.dumps(payload, ensure_ascii=False), chat_id, op_id),
        )
    return {"approved": True, "op_id": op_id, "target": target}


def reject_review_op(db: Database, chat_id: str, op_id: int) -> dict[str, Any]:
    """Reject a pending_review op so it never alters materialized state."""
    with db.transaction() as conn:
        res = conn.execute(
            "UPDATE ops SET status='rejected', review_reason='rejected_by_user' WHERE chat_id=? AND op_id=? AND status='pending_review'",
            (chat_id, op_id),
        )
        if res.rowcount == 0:
            raise KeyError(f"Pending review op {op_id} not found")
    return {"rejected": True, "op_id": op_id}
