"""4-channel hybrid retrieval, RRF fusion, knapsack token packer, and deterministic rendering."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from typing import Any

import tiktoken
from pydantic import BaseModel, Field

from chronicle.core.alias import AliasResolver
from chronicle.core.calendar import (
    CalendarConfig,
    compute_cycle_phase,
    compute_p_day,
    default_generic_calendar,
)
from chronicle.core.embeddings import EmbeddingClient, search_vectors
from chronicle.core.consolidation import search_consolidations
from chronicle.core.knowledge import _SENTIENT_KINDS, render_knowledge_limits
from chronicle.core.projector import normalize_search_text
from chronicle.core.reranker import RerankerConfig, _STOPWORDS as _QUERY_STOPWORDS, rerank_candidates
from chronicle.core.sanitizer import sanitize_visual_text
from chronicle.core.visual import compile_visual_prompt
from chronicle.db.database import Database, utc_now_iso

_ENC = tiktoken.get_encoding("cl100k_base")
_OOC_IMAGE_RE = re.compile(
    r"\[OOC:\s*(?:GENERATE\s+IMAGE|GEN\s+IMG|IMAGE|IMG)\s+([^\]]+?)\]",
    re.IGNORECASE,
)
_OOC_RECAP_RE = re.compile(r"\[OOC:\s*RECAP\b[^\]]*\]", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Estimate token count using tiktoken + 10% safety margin for narrative text."""
    if not text:
        return 0
    return int(len(_ENC.encode(text)) * 1.10) + 1


class PrefetchRequest(BaseModel):
    """Speculative background prefetch fired right after AI reply finishes."""

    chat_id: str
    last_ai_tail: str = ""


class RetrieveRequest(BaseModel):
    """Client prompt-time memory lookup request."""

    chat_id: str
    user_text: str = ""
    last_ai_tail: str = ""
    live_window_from_ord: float | None = None
    budget: int = Field(default=1000, ge=400, le=1800)
    min_live_window: int = Field(default=16, ge=4)
    trim_stride: int = Field(default=1, ge=1, le=50)
    prefetch_id: str = ""
    slim_output_hint: bool = False
    reranker_mode: str | None = None
    include_debug: bool = True


_PREFETCH_LOCK = threading.Lock()
_PREFETCH_STORE: dict[str, dict[str, Any]] = {}
_PREFETCH_TTL_SEC = 300.0


def _purge_expired_prefetch() -> None:
    now = time.monotonic()
    expired = [k for k, v in _PREFETCH_STORE.items() if now - v["ts"] > _PREFETCH_TTL_SEC]
    for k in expired:
        _PREFETCH_STORE.pop(k, None)


async def prefetch_memory(
    db: Database,
    req: PrefetchRequest,
    embed_client: EmbeddingClient | None = None,
) -> dict[str, Any]:
    """Pre-compute scene entities and vector KNN from last_ai_tail while user types."""
    max_op_row = db.read().execute(
        "SELECT COALESCE(MAX(op_id), 0) AS m FROM ops WHERE chat_id=?", (req.chat_id,)
    ).fetchone()
    head_op = int(max_op_row["m"]) if max_op_row else 0

    scene_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='scene'", (req.chat_id,)
    ).fetchone()
    scene_val = json.loads(scene_row["value"]) if scene_row else {}
    scene_loc = scene_val.get("location_name", "") or scene_val.get("location_id", "")
    scene_present = list(dict.fromkeys(scene_val.get("present_entities", [])))

    resolver = _load_resolver(db, req.chat_id)
    ai_scan = resolver.scan_text(req.last_ai_tail, present_ids=set(scene_present))

    ent_names = {
        r["entity_id"]: r["canonical_name"]
        for r in db.read()
        .execute("SELECT entity_id, canonical_name FROM entities WHERE chat_id=?", (req.chat_id,))
        .fetchall()
    }

    vec_ranks: dict[str, int] = {}
    vec_ep_scores: dict[str, float] = {}
    vec_fact_scores: dict[str, float] = {}
    vec_fact_ranks: dict[str, int] = {}
    if embed_client is not None:
        cast_ids = list(dict.fromkeys([*scene_present, *ai_scan.entity_ids]))
        cast_str = ", ".join(ent_names.get(e, e) for e in cast_ids)
        comp_query = f"[Scene: {scene_loc}; Cast: {cast_str}] {req.last_ai_tail[-350:]}".strip()
        try:
            q_vec = await embed_client.embed_query(comp_query)
            if q_vec is not None:
                ep_hits = search_vectors(db, req.chat_id, q_vec, item_types=("episode",), top_k=15)
                for ep_rank, h in enumerate(ep_hits, start=1):
                    rid = str(h["ref_id"])
                    if rid not in vec_ranks or ep_rank < vec_ranks[rid]:
                        vec_ranks[rid] = ep_rank
                    vec_ep_scores[rid] = max(vec_ep_scores.get(rid, 0.0), float(h["score"]))

                fact_hits = search_vectors(db, req.chat_id, q_vec, item_types=("fact",), top_k=8)
                for f_rank, h in enumerate(fact_hits, start=1):
                    rid = str(h["ref_id"])
                    if rid not in vec_fact_ranks or f_rank < vec_fact_ranks[rid]:
                        vec_fact_ranks[rid] = f_rank
                    vec_fact_scores[rid] = max(vec_fact_scores.get(rid, 0.0), float(h["score"]))
        except Exception:
            pass

    pid = f"pf_{uuid.uuid4().hex[:12]}"
    with _PREFETCH_LOCK:
        _purge_expired_prefetch()
        _PREFETCH_STORE[pid] = {
            "ts": time.monotonic(),
            "chat_id": req.chat_id,
            "head_op": head_op,
            "scene_loc": scene_loc,
            "scene_present": scene_present,
            "ai_scan_ids": ai_scan.entity_ids,
            "vec_ranks": vec_ranks,
            "vec_ep_scores": vec_ep_scores,
            "vec_fact_scores": vec_fact_scores,
            "vec_fact_ranks": vec_fact_ranks,
        }

    return {
        "prefetch_id": pid,
        "head_op": head_op,
        "scene_loc": scene_loc,
        "ai_scan_ids": ai_scan.entity_ids,
        "vec_episodes": len(vec_ranks),
        "vec_facts": len(vec_fact_scores),
    }


def _detect_intent(user_text: str) -> tuple[str, str]:
    m_img = _OOC_IMAGE_RE.search(user_text or "")
    if m_img:
        return "visual", m_img.group(1).strip()
    if _OOC_RECAP_RE.search(user_text or ""):
        return "recap", ""
    return "narrative", ""


def _load_resolver(db: Database, chat_id: str) -> AliasResolver:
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
    return AliasResolver(
        [(r["entity_id"], r["canonical_name"], r["alias_display"]) for r in rows],
        excluded_names=[narrator] if narrator else [],
    )


def _get_entity_fields(db: Database, chat_id: str, entity_id: str) -> dict[str, Any]:
    rows = db.read().execute(
        """
        SELECT path, value, layer FROM entity_state
        WHERE chat_id=? AND entity_id=?
        """,
        (chat_id, entity_id),
    ).fetchall()
    order = {"base": 1, "persistent": 2, "transient": 3}
    merged: dict[str, tuple[int, Any]] = {}
    for r in rows:
        p = str(r["path"])
        prio = order.get(str(r["layer"]), 0)
        val = json.loads(r["value"])
        if p not in merged or prio >= merged[p][0]:
            merged[p] = (prio, val)
    return {k: v[1] for k, v in merged.items()}


def _render_entity_card(
    db: Database,
    chat_id: str,
    entity_id: str,
    canon_name: str,
    tier: str,
    clock_abs: int | None,
) -> str:
    """Deterministically render a Focus, Present, or Mentioned entity card."""
    fields = _get_entity_fields(db, chat_id, entity_id)
    role = str(fields.get("bio.role", "")).strip()
    vis_raw = str(fields.get("visual.summary", "")).strip()
    vis = sanitize_visual_text(vis_raw).clean_value if vis_raw else ""
    attire = str(fields.get("attire.default", "")).strip()
    attire_temp = str(fields.get("attire.temp", "")).strip()
    persona = str(fields.get("persona.summary", "")).strip()
    bonds = str(fields.get("social.bonds", "")).strip()
    status_sum = str(fields.get("status.summary", "")).strip()

    loc_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key=?", (chat_id, f"loc.{entity_id}")
    ).fetchone()
    loc = json.loads(loc_row["value"]) if loc_row else ""

    preg_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key=?", (chat_id, f"preg.{entity_id}")
    ).fetchone()
    p_day_str = ""
    if preg_row:
        pv = json.loads(preg_row["value"])
        if isinstance(pv, dict):
            if clock_abs is not None and pv.get("conception_abs_min") is not None:
                pd = compute_p_day(clock_abs, int(pv["conception_abs_min"]))
                p_day_str = f"P-Day {pd}"
            elif pv.get("p_day") is not None:
                p_day_str = f"P-Day {pv['p_day']}"

    rel_rows = db.read().execute(
        """
        SELECT b, metric, value, last_reason FROM relations
        WHERE chat_id=? AND a=? ORDER BY ABS(value) DESC LIMIT 3
        """,
        (chat_id, entity_id),
    ).fetchall()
    rel_parts = [f"{r['metric']}->{r['b']}={r['value']:+.0f}" for r in rel_rows]

    if tier == "focus":
        header = f"{canon_name} [{entity_id}]"
        if role:
            header += f" — {role}"
        if loc:
            header += f" | Loc: {loc}"
        if p_day_str:
            header += f" | {p_day_str}"
        lines = [header]
        if vis:
            lines.append(f"  Visual: {vis[:180]}")
        if attire or attire_temp:
            wear = f"{attire} (+temp: {attire_temp})" if (attire and attire_temp) else (attire_temp or attire)
            lines.append(f"  Attire: {wear[:120]}")
        if persona:
            lines.append(f"  Persona: {persona[:160]}")
        if status_sum and not p_day_str:
            lines.append(f"  Status: {status_sum[:120]}")
        if rel_parts:
            lines.append(f"  Relations: {', '.join(rel_parts)}")
        elif bonds:
            lines.append(f"  Bonds: {bonds[:140]}")
        return "\n".join(lines)

    if tier == "off_scene":
        bits = [p for p in [role[:60] if role else "", p_day_str, f"Loc:{loc}" if loc else ""] if p]
        suffix = ": " + " · ".join(bits) if bits else ""
        return f"{canon_name} [{entity_id}] (off-scene){suffix}"

    if tier == "present":
        bits = [p for p in [role[:60] if role else "", vis[:100] if vis else "", p_day_str, f"Loc:{loc}" if loc else ""] if p]
        return f"{canon_name} [{entity_id}]: " + " · ".join(bits)

    # Mentioned (off-scene)
    bits = [p for p in [role[:45] if role else "", f"at {loc}" if loc else "off-scene", p_day_str] if p]
    return f"{canon_name} [{entity_id}] ({', '.join(bits)})"


def _compute_trim_cutoff(
    db: Database,
    chat_id: str,
    min_live_window: int,
    trim_stride: int = 1,
) -> dict[str, Any]:
    """Determine gapless trim boundary quantized by trim_stride for cache-friendly prefix stability."""
    rows = db.read().execute(
        """
        SELECT uid, ord, status FROM messages
        WHERE chat_id=? AND status != 'orphaned'
        ORDER BY ord ASC
        """,
        (chat_id,),
    ).fetchall()
    if len(rows) <= min_live_window:
        return {
            "trim_before_uid": None,
            "trim_before_ord": None,
            "trimmed_count": 0,
            "raw_extractable_count": 0,
        }

    candidate_limit = len(rows) - min_live_window
    raw_trimmed = 0
    for i in range(candidate_limit):
        if rows[i]["status"] == "extracted":
            raw_trimmed = i + 1
        else:
            # Stop at first unextracted message to guarantee GAPLESS history!
            break

    stride = max(1, trim_stride)
    staged_trimmed = (raw_trimmed // stride) * stride

    if staged_trimmed <= 0 or staged_trimmed >= len(rows):
        return {
            "trim_before_uid": None,
            "trim_before_ord": None,
            "trimmed_count": 0,
            "raw_extractable_count": raw_trimmed,
        }

    return {
        "trim_before_uid": rows[staged_trimmed]["uid"],
        "trim_before_ord": float(rows[staged_trimmed]["ord"]),
        "trimmed_count": staged_trimmed,
        "raw_extractable_count": raw_trimmed,
    }


def _jaccard_tokens(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9]+", a.lower()))
    sb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


async def retrieve_memory(
    db: Database,
    req: RetrieveRequest,
    embed_client: EmbeddingClient | None = None,
    reranker_config: RerankerConfig | None = None,
) -> dict[str, Any]:
    """Execute 4-channel retrieval, optional rerank, RRF fusion, knapsack packing, and rendering."""
    eff_rr_cfg = reranker_config or RerankerConfig()
    if req.reranker_mode is not None:
        eff_rr_cfg = RerankerConfig(
            mode=req.reranker_mode,
            url=eff_rr_cfg.url,
            api_key=eff_rr_cfg.api_key,
            model=eff_rr_cfg.model,
            timeout_sec=eff_rr_cfg.timeout_sec,
        )

    # Check deterministic cache
    max_op_row = db.read().execute(
        "SELECT COALESCE(MAX(op_id), 0) AS m FROM ops WHERE chat_id=?", (req.chat_id,)
    ).fetchone()
    head_op = int(max_op_row["m"]) if max_op_row else 0
    cache_src = json.dumps(
        {
            "v": 2,
            "c": req.chat_id,
            "op": head_op,
            "u": req.user_text,
            "a": req.last_ai_tail[-300:],
            "lw": req.live_window_from_ord,
            "b": req.budget,
            "ts": req.trim_stride,
            "slim": req.slim_output_hint,
            "rr": eff_rr_cfg.mode,
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha1(cache_src.encode("utf-8")).hexdigest()
    cached = db.read().execute(
        "SELECT response FROM retrieval_cache WHERE cache_key=?", (cache_key,)
    ).fetchone()
    if cached:
        out = json.loads(cached["response"])
        out["cache_hit"] = True
        return out

    chat_row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (req.chat_id,)
    ).fetchone()
    if chat_row and chat_row["calendar_config"]:
        cal = CalendarConfig.model_validate(json.loads(chat_row["calendar_config"]))
    else:
        cal = default_generic_calendar()

    resolver = _load_resolver(db, req.chat_id)
    intent, ooc_target = _detect_intent(req.user_text)

    # Intent route: OOC Visual mode
    if intent == "visual":
        target_res = resolver.scan_text(ooc_target)
        target_ids = target_res.entity_ids
        if not target_ids:
            m = resolver.resolve_name(ooc_target)
            if m:
                target_ids = [m.entity_id]
        compiled = compile_visual_prompt(db, req.chat_id, target_ids)
        block = (
            "[CHRONICLE VISUAL LOCK: use these exact immutable appearance & attire descriptors; ignore non-visual lore]\n"
            f"Positive: {compiled['positive']}\n"
            f"Negative: {compiled['negative']}\n"
            "[/CHRONICLE]"
        )
        trim_info = _compute_trim_cutoff(db, req.chat_id, req.min_live_window, req.trim_stride)
        resp = {
            "mode": "visual",
            "block": block,
            "tokens": estimate_tokens(block),
            "budget": req.budget,
            "cache_hit": False,
            **trim_info,
            "debug": {"ooc_target": ooc_target, "resolved": target_ids, "compiled": compiled}
            if req.include_debug
            else None,
        }
        with db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO retrieval_cache (cache_key, chat_id, response, created_at) VALUES (?, ?, ?, ?)",
                (cache_key, req.chat_id, json.dumps(resp, ensure_ascii=False), utc_now_iso()),
            )
        return resp

    # Channel 1: Scene state + Clock Authority + Entity Resolution
    clock_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (req.chat_id,)
    ).fetchone()
    clock_abs = int(json.loads(clock_row["value"])["abs_min"]) if clock_row else None
    clock_info = cal.from_abs_minutes(clock_abs) if clock_abs is not None else None

    scene_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='scene'", (req.chat_id,)
    ).fetchone()
    scene_val = json.loads(scene_row["value"]) if scene_row else {}
    scene_loc = scene_val.get("location_name", "") or scene_val.get("location_id", "")
    scene_present = list(dict.fromkeys(scene_val.get("present_entities", [])))

    user_scan = resolver.scan_text(req.user_text, present_ids=set(scene_present))
    ai_scan = resolver.scan_text(req.last_ai_tail, present_ids=set(scene_present))

    # Fetch canonical names and kinds (NPCs vs locations/items/factions/user)
    ent_rows = db.read().execute(
        "SELECT entity_id, canonical_name, kind FROM entities WHERE chat_id=?",
        (req.chat_id,),
    ).fetchall()
    ent_names = {r["entity_id"]: r["canonical_name"] for r in ent_rows}
    ent_kinds = {
        r["entity_id"]: str(r["kind"] or "npc").strip().lower() for r in ent_rows
    }
    is_npc = lambda eid: ent_kinds.get(eid, "npc") in _SENTIENT_KINDS

    query_entity_ids = list(dict.fromkeys(user_scan.entity_ids))
    focus_ids = [eid for eid in query_entity_ids if is_npc(eid)][:2]
    scene_present_npcs = [eid for eid in scene_present if is_npc(eid)]
    ai_npc_ids = [eid for eid in dict.fromkeys(ai_scan.entity_ids) if is_npc(eid)]
    present_ids = [eid for eid in scene_present_npcs if eid not in focus_ids]
    mentioned_ids = [
        eid
        for eid in dict.fromkeys([*query_entity_ids, *ai_scan.entity_ids])
        if eid not in focus_ids and eid not in present_ids
    ]

    if scene_present_npcs:
        physically_present_npcs = list(
            dict.fromkeys(
                [*(e for e in focus_ids if e in scene_present_npcs), *scene_present_npcs]
            )
        )
    elif ai_npc_ids:
        overlap = [e for e in focus_ids if e in ai_npc_ids]
        physically_present_npcs = overlap if overlap else ai_npc_ids[:1]
    else:
        physically_present_npcs = list(focus_ids)

    present_npc_set_init = set(physically_present_npcs)
    mentioned_ids = [
        eid for eid in mentioned_ids if eid not in present_npc_set_init
    ]

    # Build deterministic header & trackers
    time_txt = clock_info["formatted"] if clock_info else "Unknown time"
    cast_display = ", ".join(
        f"{ent_names.get(e, e)} (focus)" if e in focus_ids else ent_names.get(e, e)
        for e in physically_present_npcs
    )
    scene_line = f"Scene: {time_txt}"
    if scene_loc:
        scene_line += f" · {scene_loc}"
    if cast_display:
        scene_line += f" · Present: {cast_display}"

    tracker_bits: list[str] = []
    if clock_abs is not None:
        preg_rows = db.read().execute(
            "SELECT key, value FROM trackers WHERE chat_id=? AND key LIKE 'preg.%'",
            (req.chat_id,),
        ).fetchall()
        for pr in preg_rows:
            eid = pr["key"][5:]
            if eid in focus_ids or eid in present_ids or eid in mentioned_ids:
                pv = json.loads(pr["value"])
                if isinstance(pv, dict) and pv.get("conception_abs_min") is not None:
                    pd = compute_p_day(clock_abs, int(pv["conception_abs_min"]))
                    tracker_bits.append(f"{ent_names.get(eid, eid)} P-Day {pd}")
        cyc_rows = db.read().execute(
            "SELECT key, value FROM trackers WHERE chat_id=? AND key LIKE 'cycle.%'",
            (req.chat_id,),
        ).fetchall()
        for cr in cyc_rows:
            eid = cr["key"][6:]
            if eid in physically_present_npcs or eid in focus_ids:
                cv = json.loads(cr["value"])
                if isinstance(cv, dict) and cv.get("start_abs_min") is not None:
                    cyc = compute_cycle_phase(
                        clock_abs, int(cv["start_abs_min"]), int(cv.get("length_days", 28))
                    )
                    tracker_bits.append(
                        f"{ent_names.get(eid, eid)} cycle d{cyc['day']}/{cyc['length']} ({cyc['phase']})"
                    )

    user_words = re.findall(r"[a-zA-Z0-9]+", req.user_text or "")
    user_content_words = [
        w for w in user_words if len(w) >= 3 and w.lower() not in _QUERY_STOPWORDS
    ]
    user_is_substantive = len(user_content_words) >= 3 or len(user_words) >= 5

    # Channel 2: FTS5 BM25 over stemmed ID + EN text (stopword-filtered, stems prioritized)
    bm25_ranks: dict[str, int] = {}
    fts_source = (
        req.user_text
        if user_is_substantive
        else f"{req.user_text} {req.last_ai_tail[-250:]}"
    )
    raw_fts_toks = [
        t
        for t in re.findall(r"[a-z0-9]+", fts_source.lower())
        if len(t) >= 3
    ]
    raw_fts_content = list(
        dict.fromkeys(t for t in raw_fts_toks if t not in _QUERY_STOPWORDS)
    )
    if raw_fts_content:
        stem_str = normalize_search_text(" ".join(raw_fts_content))
        stem_parts = stem_str.split()
        if len(stem_parts) == 2 * len(raw_fts_content):
            stems_half = stem_parts[len(raw_fts_content) :]
            raws_half = stem_parts[: len(raw_fts_content)]
            q_tokens = list(
                dict.fromkeys(
                    t
                    for t in [*stems_half, *raws_half]
                    if len(t) >= 3 and t not in _QUERY_STOPWORDS
                )
            )[:24]
        else:
            q_tokens = list(
                dict.fromkeys(
                    t
                    for t in stem_parts
                    if len(t) >= 3 and t not in _QUERY_STOPWORDS
                )
            )[:24]
    else:
        q_tokens = [
            t
            for t in dict.fromkeys(normalize_search_text(fts_source).split())
            if len(t) >= 3
        ][:14]

    if q_tokens:
        fts_query = " OR ".join(f'"{t}"' for t in q_tokens)
        try:
            fts_rows = db.read().execute(
                """
                SELECT episode_id, bm25(episodes_fts) AS rank_score
                FROM episodes_fts
                WHERE chat_id=? AND episodes_fts MATCH ?
                ORDER BY rank_score ASC LIMIT 18
                """,
                (req.chat_id, fts_query),
            ).fetchall()
            for r_idx, fr in enumerate(fts_rows, start=1):
                bm25_ranks[fr["episode_id"]] = r_idx
        except Exception:
            pass

    # Channel 3: Vector KNN (EmbeddingGemma-2), reusing Prefetch only on short continuations
    vec_ranks: dict[str, int] = {}
    vec_ep_scores: dict[str, float] = {}
    vec_fact_scores: dict[str, float] = {}
    vec_fact_ranks: dict[str, int] = {}
    prefetch_hit = False
    pf_entry = None
    if req.prefetch_id:
        with _PREFETCH_LOCK:
            _purge_expired_prefetch()
            cand_pf = _PREFETCH_STORE.get(req.prefetch_id)
            if cand_pf and cand_pf["chat_id"] == req.chat_id and cand_pf["head_op"] == head_op:
                pf_entry = cand_pf

    if pf_entry is not None and not user_is_substantive:
        vec_ranks.update(pf_entry["vec_ranks"])
        vec_ep_scores.update(pf_entry.get("vec_ep_scores", {}))
        vec_fact_scores.update(pf_entry["vec_fact_scores"])
        vec_fact_ranks.update(pf_entry.get("vec_fact_ranks", {}))
        prefetch_hit = True

    if embed_client is not None and not prefetch_hit:
        if user_is_substantive:
            comp_query = req.user_text.strip()
        else:
            cast_str = ", ".join(ent_names.get(e, e) for e in physically_present_npcs)
            comp_query = f"[Scene: {scene_loc}; Cast: {cast_str}] {req.user_text} {req.last_ai_tail[-300:]}".strip()
        try:
            q_vec = await embed_client.embed_query(comp_query)
            if q_vec is not None:
                ep_hits = search_vectors(db, req.chat_id, q_vec, item_types=("episode",), top_k=15)
                for ep_rank, h in enumerate(ep_hits, start=1):
                    rid = str(h["ref_id"])
                    if rid not in vec_ranks or ep_rank < vec_ranks[rid]:
                        vec_ranks[rid] = ep_rank
                    vec_ep_scores[rid] = max(vec_ep_scores.get(rid, 0.0), float(h["score"]))

                fact_hits = search_vectors(db, req.chat_id, q_vec, item_types=("fact",), top_k=8)
                for f_rank, h in enumerate(fact_hits, start=1):
                    rid = str(h["ref_id"])
                    if rid not in vec_fact_ranks or f_rank < vec_fact_ranks[rid]:
                        vec_fact_ranks[rid] = f_rank
                    vec_fact_scores[rid] = max(vec_fact_scores.get(rid, 0.0), float(h["score"]))
            elif pf_entry is not None:
                vec_ranks.update(pf_entry["vec_ranks"])
                vec_ep_scores.update(pf_entry.get("vec_ep_scores", {}))
                vec_fact_scores.update(pf_entry["vec_fact_scores"])
                vec_fact_ranks.update(pf_entry.get("vec_fact_ranks", {}))
                prefetch_hit = True
        except Exception:
            if pf_entry is not None:
                vec_ranks.update(pf_entry["vec_ranks"])
                vec_ep_scores.update(pf_entry.get("vec_ep_scores", {}))
                vec_fact_scores.update(pf_entry["vec_fact_scores"])
                vec_fact_ranks.update(pf_entry.get("vec_fact_ranks", {}))
                prefetch_hit = True

    # Channel 4: Entity-Graph (explicit query entities prioritized over background cast)
    query_entity_set = set(query_entity_ids)
    present_npc_set = set(physically_present_npcs)
    bg_cast_set = set(mentioned_ids) | present_npc_set
    active_cast = query_entity_set | bg_cast_set

    ord_cutoff = req.live_window_from_ord if req.live_window_from_ord is not None else 1e12
    all_eps = db.read().execute(
        """
        SELECT episode_id, ord_from, ord_to, ig_time, location_id, summary_en,
               keywords, quotes, entities, witnesses, importance
        FROM episodes
        WHERE chat_id=? AND status='active' AND ord_from < ?
        ORDER BY ord_to DESC
        """,
        (req.chat_id, ord_cutoff),
    ).fetchall()

    graph_ranks: dict[str, int] = {}
    graph_cands: list[tuple[int, float, int, str]] = []
    if query_entity_set:
        q_cands = []
        bg_cands = []
        for ep in all_eps:
            ep_ents = set(json.loads(ep["entities"] or "[]"))
            q_ov = len(ep_ents & query_entity_set)
            if q_ov > 0:
                q_cands.append((q_ov, float(ep["ord_to"]), int(ep["importance"]), ep["episode_id"]))
            else:
                bg_ov = len(ep_ents & bg_cast_set)
                if bg_ov > 0:
                    bg_cands.append((bg_ov, float(ep["ord_to"]), int(ep["importance"]), ep["episode_id"]))
        q_cands.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        bg_cands.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        graph_cands = list(q_cands[:15])
        if len(graph_cands) < 10 and bg_cands:
            graph_cands.extend(bg_cands[: max(0, 15 - len(graph_cands))])
    elif bg_cast_set:
        for ep in all_eps:
            ep_ents = set(json.loads(ep["entities"] or "[]"))
            bg_ov = len(ep_ents & bg_cast_set)
            if bg_ov > 0:
                graph_cands.append((bg_ov, float(ep["ord_to"]), int(ep["importance"]), ep["episode_id"]))
        graph_cands.sort(key=lambda x: (-x[0], -x[1], -x[2]))

    for r_idx, (_, _, _, eid) in enumerate(graph_cands[:15], start=1):
        graph_ranks[eid] = r_idx

    # Normalized Multi-Channel Fusion + Cast/Witness/Importance/Recency Scoring + MMR
    cand_ids = set(bm25_ranks) | set(vec_ranks) | set(graph_ranks)
    ep_lookup = {ep["episode_id"]: dict(ep) for ep in all_eps}
    max_ep_ord = max((float(ep["ord_to"]) for ep in all_eps), default=1.0)
    if max_ep_ord < 1.0:
        max_ep_ord = 1.0
    scored_eps: list[dict[str, Any]] = []

    for eid in cand_ids:
        ep = ep_lookup.get(eid)
        if not ep:
            continue
        channels: list[str] = []
        fts_score = 0.0
        vec_score = 0.0
        graph_score = 0.0
        if eid in bm25_ranks:
            fts_score = 1.0 / (1.0 + 0.25 * (bm25_ranks[eid] - 1))
            channels.append(f"fts#{bm25_ranks[eid]}")
        if eid in vec_ranks:
            vec_score = 1.0 / (1.0 + 0.25 * (vec_ranks[eid] - 1))
            channels.append(f"vec#{vec_ranks[eid]}")
        if eid in graph_ranks:
            graph_score = 1.0 / (1.0 + 0.30 * (graph_ranks[eid] - 1))
            channels.append(f"graph#{graph_ranks[eid]}")

        ep_ents = set(json.loads(ep["entities"] or "[]"))
        ep_wits = set(json.loads(ep["witnesses"] or "[]"))
        q_ent_ov = len(ep_ents & query_entity_set) / len(query_entity_set) if query_entity_set else 0.0
        bg_cast_ov = len(ep_ents & bg_cast_set) / max(1, len(bg_cast_set)) if bg_cast_set else 0.0
        wit_ov = len(ep_wits & present_npc_set) / max(1, len(present_npc_set)) if present_npc_set else 0.0
        imp_norm = float(ep["importance"]) / 5.0
        recency_norm = max(0.0, min(1.0, float(ep["ord_to"]) / max_ep_ord))

        if user_is_substantive:
            score = (
                0.42 * fts_score
                + 0.42 * vec_score
                + 0.16 * graph_score
                + 0.22 * q_ent_ov
                + 0.06 * bg_cast_ov
                + 0.04 * wit_ov
                + 0.06 * imp_norm
                + 0.08 * recency_norm
            )
        else:
            score = (
                0.30 * fts_score
                + 0.35 * vec_score
                + 0.25 * graph_score
                + 0.18 * q_ent_ov
                + 0.14 * bg_cast_ov
                + 0.08 * wit_ov
                + 0.08 * imp_norm
                + 0.14 * recency_norm
            )

        scored_eps.append(
            {
                "episode_id": eid,
                "score": score,
                "channels": channels,
                "ep": ep,
            }
        )

    scored_eps.sort(key=lambda x: -x["score"])

    reranker_used = "off"
    if eff_rr_cfg.mode != "off" and len(scored_eps) > 1:
        rr_query = (
            req.user_text.strip()
            if user_is_substantive
            else f"{req.user_text} {req.last_ai_tail[-200:]}".strip()
        )
        top_rr = await rerank_candidates(
            rr_query,
            scored_eps[:12],
            config=eff_rr_cfg,
            active_cast=(query_entity_set or present_npc_set),
        )
        scored_eps = [*top_rr, *scored_eps[12:]]
        reranker_used = eff_rr_cfg.mode

    # Hierarchical consolidations (Arcs / Sagas)
    matched_consolidations = search_consolidations(
        db,
        req.chat_id,
        req.user_text if user_is_substantive else f"{req.user_text} {req.last_ai_tail[-200:]}",
        active_cast,
        ord_cutoff,
        limit=3 if intent == "recap" else 1,
        prefer_high_level=(intent == "recap"),
    )

    # Simple greedy MMR selection (relevance order preserved for packing)
    selected_eps: list[dict[str, Any]] = []
    max_recall = 6 if intent == "recap" else 4
    for cand in scored_eps:
        if len(selected_eps) >= max_recall:
            break
        txt = cand["ep"]["summary_en"]
        max_sim = max((_jaccard_tokens(txt, s["ep"]["summary_en"]) for s in selected_eps), default=0.0)
        adj_score = cand["score"] - 0.25 * max_sim
        cand["adj_score"] = adj_score
        if max_sim < 0.75:
            selected_eps.append(cand)

    bridge_ep = all_eps[0] if all_eps else None

    fact_q_src = (
        req.user_text
        if user_is_substantive
        else f"{req.user_text} {req.last_ai_tail[-250:]}"
    )
    q_words_low = {
        t
        for t in normalize_search_text(fact_q_src).split()
        if len(t) >= 3 and t not in _QUERY_STOPWORDS
    }

    # Open threads sorted by deadline urgency + relevance (demoting stale >12h overdue threads)
    thr_rows = db.read().execute(
        "SELECT rowid, thread_id, text_en, entities, due_ig_time, due_abs_min FROM threads WHERE chat_id=? AND status='open'",
        (req.chat_id,),
    ).fetchall()

    def _thread_sort_key(t: Any) -> tuple[int, int, int, str]:
        da = t["due_abs_min"]
        rowid_val = int(t["rowid"])
        tid_str = str(t["thread_id"])
        t_ents = set(json.loads(t["entities"] or "[]"))
        t_words = set(re.findall(r"[a-z0-9]{4,}", str(t["text_en"]).lower()))
        cast_hit = bool(t_ents & active_cast)
        kw_hit = len(q_words_low & t_words) >= 1

        if da is not None and clock_abs is not None:
            diff_m = int(da) - clock_abs
            if -720 <= diff_m <= 2880:
                return (0, diff_m, -rowid_val, tid_str)
            if diff_m < -720:
                return (3, 0 if (cast_hit or kw_hit) else 1, -rowid_val, tid_str)
            if cast_hit or kw_hit:
                return (1, 0 if cast_hit else 1, -rowid_val, tid_str)
            return (2, diff_m, -rowid_val, tid_str)

        if cast_hit or kw_hit:
            return (1, 0 if cast_hit else 1, -rowid_val, tid_str)
        if t["due_ig_time"]:
            return (2, 0, -rowid_val, tid_str)
        return (2, 999999, -rowid_val, tid_str)

    sorted_threads = sorted(thr_rows, key=_thread_sort_key)
    thread_lines: list[str] = []
    for t in sorted_threads[:4]:
        da = t["due_abs_min"]
        due_lbl = ""
        if da is not None and clock_abs is not None:
            diff_m = int(da) - clock_abs
            if diff_m < 0:
                due_lbl = " (OVERDUE)"
            elif diff_m < 1440:
                due_lbl = f" (due in {max(1, diff_m // 60)}h)"
            else:
                due_lbl = f" (due in {max(1, diff_m // 1440)}d)"
        elif t["due_ig_time"]:
            due_lbl = f" (due {t['due_ig_time']})"
        thread_lines.append(f"- {t['text_en']}{due_lbl}")

    # Topic-relevant facts + Anti-Omniscience Knowledge Matrix (strictly anti-priming)
    fact_rows = db.read().execute(
        "SELECT fact_id, statement_en, subjects, secrecy FROM facts WHERE chat_id=? AND status='active' ORDER BY source_op DESC",
        (req.chat_id,),
    ).fetchall()
    candidate_fact_ids: set[str] = set()
    scored_facts: list[tuple[float, str]] = []
    fact_scores_list = sorted(vec_fact_scores.values())
    if len(fact_scores_list) >= 4:
        mid = len(fact_scores_list) // 2
        fact_vec_median = (
            fact_scores_list[mid]
            if len(fact_scores_list) % 2 == 1
            else 0.5 * (fact_scores_list[mid - 1] + fact_scores_list[mid])
        )
    else:
        fact_vec_median = 0.0

    for fr in fact_rows:
        fid = str(fr["fact_id"])
        subjs = set(json.loads(fr["subjects"] or "[]"))
        stmt_words = {
            t
            for t in normalize_search_text(str(fr["statement_en"])).split()
            if len(t) >= 3 and t not in _QUERY_STOPWORDS
        }
        kw_hits = len(q_words_low & stmt_words)
        q_subj_hit = bool(subjs & query_entity_set)
        vrank = vec_fact_ranks.get(fid)
        vscore = vec_fact_scores.get(fid, 0.0)
        strong_vec_hit = (
            vrank is not None
            and vrank <= 3
            and (
                kw_hits >= 1
                or q_subj_hit
                or (
                    len(vec_fact_scores) >= 4
                    and vscore >= fact_vec_median + 0.015
                    and vscore >= 0.45
                )
            )
        )
        topic_hit = (kw_hits >= 2) or strong_vec_hit
        if topic_hit:
            candidate_fact_ids.add(fid)

        subj_match = (
            q_subj_hit
            if user_is_substantive
            else (q_subj_hit or bool(subjs & present_npc_set))
        )
        if (topic_hit or subj_match) and fr["secrecy"] != "secret":
            vec_comp = (1.5 / (1.0 + 0.3 * (vrank - 1))) if vrank is not None else 0.0
            f_score = (2.5 * kw_hits) + (2.0 if q_subj_hit else 0.0) + vec_comp
            scored_facts.append((f_score, f"- {fr['statement_en']}"))
    scored_facts.sort(key=lambda x: -x[0])
    fact_lines = [line for _, line in scored_facts[:3]]

    knowledge_lines = render_knowledge_limits(
        db,
        req.chat_id,
        physically_present_npcs,
        candidate_fact_ids,
        ent_names,
    )

    # Budget-Guaranteed Knapsack Token Packer (strictly <= req.budget)
    header_tag = "[CHRONICLE MEMORY: authoritative state & past events; never contradict.]"
    footer_tag = "[/CHRONICLE]"
    base_lines = [header_tag, scene_line]
    if tracker_bits:
        base_lines.append("Trackers: " + " · ".join(tracker_bits))

    used_tokens = estimate_tokens("\n".join(base_lines) + "\n" + footer_tag)
    section_tokens: dict[str, int] = {"header": used_tokens}
    packed_sections: list[str] = list(base_lines)

    slim_reserve = 32 if req.slim_output_hint else 0
    eff_budget = req.budget - slim_reserve
    eff_avail = max(0, eff_budget - used_tokens)
    has_recall = bool(selected_eps)
    has_threads = bool(thread_lines)
    threads_reserve = min(115, int(eff_avail * 0.13)) if has_threads else 0
    cards_cap = int(eff_avail * (0.28 if has_recall else 0.48))
    know_cap = max(95, int(eff_avail * 0.16)) if knowledge_lines else 0

    def try_add_capped(
        sec_name: str,
        text: str,
        *,
        max_section_tokens: int | None = None,
        reserve_tail: int = 0,
        limit_budget: int | None = None,
    ) -> bool:
        nonlocal used_tokens
        if not text:
            return False
        t = estimate_tokens(text)
        cap_budget = eff_budget if limit_budget is None else limit_budget
        if used_tokens + t > cap_budget - reserve_tail:
            return False
        if max_section_tokens is not None and section_tokens.get(sec_name, 0) + t > max_section_tokens:
            return False
        packed_sections.append(text)
        used_tokens += t
        section_tokens[sec_name] = section_tokens.get(sec_name, 0) + t
        return True

    # 1. Cards (capped at cards_cap; off-scene focus NPCs stay compact & never present)
    for eid in physically_present_npcs:
        cname = ent_names.get(eid, eid)
        if eid in focus_ids and len(physically_present_npcs) == 1:
            card = _render_entity_card(db, req.chat_id, eid, cname, "focus", clock_abs)
            if not try_add_capped("cards", card, max_section_tokens=cards_cap):
                compact = _render_entity_card(db, req.chat_id, eid, cname, "present", clock_abs)
                try_add_capped("cards", compact, max_section_tokens=cards_cap)
        else:
            card = _render_entity_card(db, req.chat_id, eid, cname, "present", clock_abs)
            try_add_capped("cards", card, max_section_tokens=cards_cap)

    for eid in focus_ids:
        if eid not in present_npc_set:
            cname = ent_names.get(eid, eid)
            card = _render_entity_card(db, req.chat_id, eid, cname, "off_scene", clock_abs)
            try_add_capped("cards", card, max_section_tokens=cards_cap)

    for eid in mentioned_ids[:3]:
        cname = ent_names.get(eid, eid)
        card = _render_entity_card(db, req.chat_id, eid, cname, "mentioned", clock_abs)
        try_add_capped("cards", card, max_section_tokens=cards_cap)

    # 2. Knowledge limits (capped at know_cap, max 3 lines)
    if knowledge_lines:
        for kl in knowledge_lines[:3]:
            try_add_capped("knowledge_limits", kl, max_section_tokens=know_cap)

    # 3. Story Arcs (when recap intent)
    if intent == "recap" and matched_consolidations:
        arc_header_added = False
        for c in matched_consolidations:
            tag = "Saga" if c["level"] == "saga" else "Arc"
            line = f"- [{tag}: {c['title']}] {c['summary_en']}"
            if not arc_header_added:
                if try_add_capped("arcs", "Story Arcs:\n" + line, reserve_tail=threads_reserve):
                    arc_header_added = True
            else:
                try_add_capped("arcs", line, reserve_tail=threads_reserve)

    # 4. Recall (HIGH PRIORITY — relevance-first budget fitting, chronological rendering)
    fitted_recall: list[tuple[dict[str, Any], str]] = []
    if selected_eps:
        recall_header = "Recall (chronological past — earlier plans may be superseded by later events):"

        def _format_ep_line(s: dict[str, Any]) -> str:
            ep = s["ep"]
            ep_time = str(ep["ig_time"] or "").strip()
            ep_ord = float(ep["ord_from"] or 0.0)
            ep_ord_lbl = int(round(ep_ord)) if ep_ord > 0 else 0
            if ep_time and ep_ord_lbl > 0:
                prefix = f"[{ep_time} · #{ep_ord_lbl}] "
            elif ep_time:
                prefix = f"[{ep_time}] "
            elif ep_ord_lbl > 0:
                prefix = f"[earlier · #{ep_ord_lbl}] "
            else:
                prefix = ""
            q_list = json.loads(ep["quotes"] or "[]")
            q_str = f' ("{q_list[0]}")' if q_list else ""
            ep_wits = set(json.loads(ep["witnesses"] or "[]"))
            off_scene = ""
            if present_npc_set and ep_wits and not (ep_wits & present_npc_set):
                off_scene = " (off-scene; present NPCs don't know)"
            return f"- {prefix}{ep['summary_en']}{q_str}{off_scene}"

        avail_for_recall = max(0, (eff_budget - threads_reserve) - used_tokens)
        cum_tokens = 0
        for s in selected_eps:
            line = _format_ep_line(s)
            needed = (
                estimate_tokens(recall_header + "\n" + line)
                if not fitted_recall
                else estimate_tokens(line)
            )
            if cum_tokens + needed <= avail_for_recall:
                fitted_recall.append((s, line))
                cum_tokens += needed

        if fitted_recall:
            fitted_recall.sort(
                key=lambda pair: (float(pair[0]["ep"]["ord_from"]), str(pair[0]["episode_id"]))
            )
            recall_header_added = False
            for _, line in fitted_recall:
                if not recall_header_added:
                    if try_add_capped(
                        "recall",
                        recall_header + "\n" + line,
                        reserve_tail=threads_reserve,
                    ):
                        recall_header_added = True
                else:
                    try_add_capped("recall", line, reserve_tail=threads_reserve)

    # 5. Threads (line-by-line, up to 3 lines)
    if thread_lines:
        thr_header_added = False
        for tl in thread_lines[:3]:
            if not thr_header_added:
                if try_add_capped("threads", "Threads:\n" + tl):
                    thr_header_added = True
            else:
                try_add_capped("threads", tl)

    # 6. Notes (relevant non-secret facts, line-by-line, up to 3 lines)
    if fact_lines:
        for fl in fact_lines[:3]:
            try_add_capped(
                "facts",
                f"Notes: {fl[2:]}" if section_tokens.get("facts", 0) == 0 else fl,
            )

    # 7. Consolidation summary (narrative mode)
    if intent != "recap" and matched_consolidations:
        for c in matched_consolidations[:1]:
            tag = "Saga" if c["level"] == "saga" else "Arc"
            try_add_capped("arcs", f"{tag} ({c['title']}): {c['summary_en']}")

    # 8. Bridge (only if remaining budget allows after Recall, Threads, Notes)
    fitted_recall_ids = {s["episode_id"] for s, _ in fitted_recall}
    if bridge_ep and bridge_ep["episode_id"] not in fitted_recall_ids:
        b_ord = int(round(float(bridge_ep["ord_from"]))) if bridge_ep["ord_from"] else 0
        b_time = str(bridge_ep["ig_time"] or "").strip()
        if b_time and b_ord > 0:
            b_tag = f"[{b_time} · #{b_ord}] "
        elif b_time:
            b_tag = f"[{b_time}] "
        elif b_ord > 0:
            b_tag = f"[#{b_ord}] "
        else:
            b_tag = ""
        b_sum = str(bridge_ep["summary_en"] or "").strip()
        if len(b_sum) > 280:
            b_sum = b_sum[:277].rstrip() + "..."
        try_add_capped("bridge", f"Bridge: {b_tag}{b_sum}")

    # 9. Slim output hint (always fits via slim_reserve against full req.budget)
    if req.slim_output_hint:
        try_add_capped(
            "slim_hint",
            "[State output note: Chronicle tracks locations, quests, and NPC registries externally; omit redundant world-state blocks.]",
            limit_budget=req.budget,
        )

    packed_sections.append(footer_tag)
    final_block = "\n".join(packed_sections)
    final_tokens = estimate_tokens(final_block)
    trim_info = _compute_trim_cutoff(db, req.chat_id, req.min_live_window, req.trim_stride)

    resp = {
        "mode": intent,
        "block": final_block,
        "tokens": final_tokens,
        "budget": req.budget,
        "cache_hit": False,
        "prefetch_hit": prefetch_hit,
        **trim_info,
        "debug": {
            "focus_ids": focus_ids,
            "present_ids": present_ids,
            "physically_present_npcs": physically_present_npcs,
            "query_entity_ids": query_entity_ids,
            "mentioned_ids": mentioned_ids,
            "unknown_candidates": user_scan.unknown_candidates[:6],
            "section_tokens": section_tokens,
            "reranker_used": reranker_used,
            "consolidations_used": [c["consolidation_id"] for c in matched_consolidations],
            "recall_candidates": [
                {
                    "episode_id": s["episode_id"],
                    "score": round(s.get("adj_score", s["score"]), 4),
                    "channels": s["channels"],
                }
                for s in scored_eps[:8]
            ],
        }
        if req.include_debug
        else None,
    }

    with db.transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO retrieval_cache (cache_key, chat_id, response, created_at) VALUES (?, ?, ?, ?)",
            (cache_key, req.chat_id, json.dumps(resp, ensure_ascii=False), utc_now_iso()),
        )
    return resp
