"""Chronicle Studio core logic: chat summaries, Obsidian-style graph builder, manual ops, and entity merging."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from chronicle.core.alias import normalize_name
from chronicle.core.calendar import (
    CalendarConfig,
    compute_cycle_phase,
    compute_p_day,
    default_generic_calendar,
)
from chronicle.core.manifest import ensure_chat
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.db.database import Database, utc_now_iso


def load_calendar_config(raw_json: str | None) -> CalendarConfig:
    """Parse stored calendar_config JSON safely with neutral fallback."""
    if not raw_json or raw_json.strip() in ("", "{}"):
        return default_generic_calendar()
    try:
        return CalendarConfig.model_validate(json.loads(raw_json))
    except Exception:
        return default_generic_calendar()


def next_manual_ord(db: Database, chat_id: str) -> float:
    """Return a strictly monotonic ord greater than existing messages and ops for manual edits."""
    row_m = db.read().execute(
        "SELECT COALESCE(MAX(ord), 0.0) AS m FROM messages WHERE chat_id=?", (chat_id,)
    ).fetchone()
    row_o = db.read().execute(
        "SELECT COALESCE(MAX(ord), 0.0) AS m FROM ops WHERE chat_id=?", (chat_id,)
    ).fetchone()
    max_ord = max(float(row_m["m"] or 0.0), float(row_o["m"] or 0.0))
    return round(max(1.0, max_ord + 0.01), 4)


def commit_manual_ops(
    db: Database,
    chat_id: str,
    ops: list[OpEnvelope],
    *,
    ord_val: float | None = None,
    source_uid: str = "studio_manual",
) -> dict[str, Any]:
    """Validate, insert, and incrementally reproject a batch of manual Studio ops."""
    cal = ensure_chat(db, chat_id)
    use_ord = ord_val if ord_val is not None else next_manual_ord(db, chat_id)
    res = validate_and_insert_ops(
        db,
        chat_id,
        ops,
        source_uid=source_uid,
        source_hash=utc_now_iso(),
        ord_val=use_ord,
        source_kind="manual",
        cal_config=cal,
    )
    if res["affected_targets"]:
        reproject_targets(db, chat_id, res["affected_targets"])
    return res


def _short_label(text: str, limit: int = 44) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def build_trackers_snapshot(
    db: Database, chat_id: str, cal: CalendarConfig | None = None
) -> dict[str, Any]:
    """Return formatted clock, scene, derived P-Day/cycle values, and raw trackers."""
    if cal is None:
        row = db.read().execute(
            "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
        ).fetchone()
        if not row:
            raise KeyError(f"Chat '{chat_id}' not found")
        cal = load_calendar_config(row["calendar_config"])

    rows = db.read().execute(
        "SELECT key, value, source_op FROM trackers WHERE chat_id=? ORDER BY key ASC",
        (chat_id,),
    ).fetchall()
    raw_trackers: list[dict[str, Any]] = []
    clock_abs: int | None = None
    scene_val: dict[str, Any] | None = None

    parsed_rows: list[tuple[str, Any, int | None]] = []
    for r in rows:
        key = str(r["key"])
        try:
            val = json.loads(r["value"])
        except Exception:
            val = r["value"]
        parsed_rows.append((key, val, r["source_op"]))
        if key == "clock" and isinstance(val, dict) and val.get("abs_min") is not None:
            clock_abs = int(val["abs_min"])
        elif key == "scene" and isinstance(val, dict):
            scene_val = val

    clock_info = cal.from_abs_minutes(clock_abs) if clock_abs is not None else None
    derived: list[dict[str, Any]] = []

    for key, val, src_op in parsed_rows:
        item = {"key": key, "value": val, "source_op": src_op}
        raw_trackers.append(item)
        if clock_abs is not None and isinstance(val, dict):
            if key.startswith("preg.") and val.get("conception_abs_min") is not None:
                p_day = compute_p_day(clock_abs, int(val["conception_abs_min"]))
                derived.append(
                    {
                        "key": key,
                        "kind": "pregnancy",
                        "target": key.split(".", 1)[1],
                        "p_day": p_day,
                        "label": f"P-Day {p_day}",
                    }
                )
            elif key.startswith("cycle.") and val.get("start_abs_min") is not None:
                cyc = compute_cycle_phase(
                    clock_abs,
                    int(val["start_abs_min"]),
                    int(val.get("length_days", 28)),
                )
                derived.append(
                    {
                        "key": key,
                        "kind": "cycle",
                        "target": key.split(".", 1)[1],
                        **cyc,
                        "label": f"Cycle Day {cyc['day']}/{cyc['length']} ({cyc['phase']})",
                    }
                )

    return {
        "clock": clock_info,
        "scene": scene_val,
        "derived": derived,
        "trackers": raw_trackers,
    }


def list_chats(db: Database) -> list[dict[str, Any]]:
    """List all chats registered in Chronicle with compact counts and formatted clock."""
    chat_rows = db.read().execute(
        "SELECT * FROM chats ORDER BY updated_at DESC, created_at DESC"
    ).fetchall()
    conn = db.read()

    out: list[dict[str, Any]] = []
    for c in chat_rows:
        cid = str(c["chat_id"])
        cal = load_calendar_config(c["calendar_config"])
        clock_row = conn.execute(
            "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (cid,)
        ).fetchone()
        clock_info = None
        if clock_row:
            try:
                abs_m = json.loads(clock_row["value"]).get("abs_min")
                if abs_m is not None:
                    clock_info = cal.from_abs_minutes(int(abs_m))
            except Exception:
                clock_info = None

        counts = {
            "entities": conn.execute(
                "SELECT COUNT(*) FROM entities WHERE chat_id=? AND active=1", (cid,)
            ).fetchone()[0],
            "episodes": conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE chat_id=? AND status='active'", (cid,)
            ).fetchone()[0],
            "facts": conn.execute(
                "SELECT COUNT(*) FROM facts WHERE chat_id=? AND status='active'", (cid,)
            ).fetchone()[0],
            "relations": conn.execute(
                "SELECT COUNT(*) FROM relations WHERE chat_id=?", (cid,)
            ).fetchone()[0],
            "threads_open": conn.execute(
                "SELECT COUNT(*) FROM threads WHERE chat_id=? AND status='open'", (cid,)
            ).fetchone()[0],
            "pending_review": conn.execute(
                "SELECT COUNT(*) FROM ops WHERE chat_id=? AND status='pending_review'", (cid,)
            ).fetchone()[0],
            "messages": conn.execute(
                "SELECT COUNT(*) FROM messages WHERE chat_id=?", (cid,)
            ).fetchone()[0],
        }
        out.append(
            {
                "chat_id": cid,
                "st_chat_file": c["st_chat_file"],
                "character_key": c["character_key"],
                "narrator_name": c["narrator_name"],
                "user_name": c["user_name"],
                "calendar_name": cal.name,
                "clock": clock_info,
                "parent_chat_id": c["parent_chat_id"],
                "fork_ord": c["fork_ord"],
                "world_id": str(c["world_id"]) if "world_id" in c.keys() else "",
                "created_at": c["created_at"],
                "updated_at": c["updated_at"],
                "counts": counts,
            }
        )
    return out


def build_chat_graph(db: Database, chat_id: str) -> dict[str, Any]:
    """Build Obsidian-style graph payload (nodes, typed edges, metadata, stats) for a chat."""
    conn = db.read()
    chat_row = conn.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise KeyError(f"Chat '{chat_id}' not found")

    cal = load_calendar_config(chat_row["calendar_config"])
    trackers_snap = build_trackers_snapshot(db, chat_id, cal=cal)

    ent_rows = conn.execute(
        "SELECT entity_id, kind, canonical_name, version, active FROM entities WHERE chat_id=? ORDER BY canonical_name",
        (chat_id,),
    ).fetchall()
    alias_rows = conn.execute(
        "SELECT entity_id, alias_display FROM entity_aliases WHERE chat_id=?", (chat_id,)
    ).fetchall()
    state_rows = conn.execute(
        "SELECT entity_id, path, value, lock, layer, expires_on FROM entity_state WHERE chat_id=? ORDER BY path, layer",
        (chat_id,),
    ).fetchall()

    aliases_by_ent: dict[str, list[str]] = defaultdict(list)
    for r in alias_rows:
        aliases_by_ent[str(r["entity_id"])].append(str(r["alias_display"]))

    fields_by_ent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hard_lock_ents: set[str] = set()
    for r in state_rows:
        eid = str(r["entity_id"])
        lock = str(r["lock"])
        if lock == "hard":
            hard_lock_ents.add(eid)
        try:
            val = json.loads(r["value"])
        except Exception:
            val = r["value"]
        fields_by_ent[eid].append(
            {
                "path": str(r["path"]),
                "value": val,
                "lock": lock,
                "layer": str(r["layer"]),
                "expires_on": str(r["expires_on"] or ""),
            }
        )

    nodes: list[dict[str, Any]] = []
    node_ids: set[str] = set()
    entity_ids: set[str] = set()
    loc_lookup: dict[str, str] = {}
    ent_lookup: dict[str, str] = {}
    user_eid = ""
    pending_ent_nodes: list[dict[str, Any]] = []

    for r in ent_rows:
        eid = str(r["entity_id"])
        kind = str(r["kind"])
        name = str(r["canonical_name"])
        aliases = list(dict.fromkeys(aliases_by_ent.get(eid, [])))
        entity_ids.add(eid)
        if kind == "user" and (not user_eid or eid == "player"):
            user_eid = eid
        ent_lookup[eid.lower()] = eid
        norm_name = normalize_name(name, strip_possessive=False)
        if norm_name:
            ent_lookup[norm_name] = eid
        if kind == "location":
            loc_lookup[eid.lower()] = eid
            if norm_name:
                loc_lookup[norm_name] = eid
        for a in aliases:
            na = normalize_name(a, strip_possessive=False)
            if na:
                ent_lookup.setdefault(na, eid)
                if kind == "location":
                    loc_lookup.setdefault(na, eid)

        nid = f"entity:{eid}"
        node_ids.add(nid)
        pending_ent_nodes.append(
            {
                "id": nid,
                "ref_id": eid,
                "group": kind,
                "label": name,
                "canonical_name": name,
                "kind": kind,
                "version": int(r["version"]),
                "active": bool(r["active"]),
                "aliases": aliases,
                "fields": fields_by_ent.get(eid, []),
                "has_hard_lock": eid in hard_lock_ents,
                "current_location": "",
                "degree": 0,
            }
        )

    def resolve_graph_entity(raw_id: str) -> str | None:
        raw = (raw_id or "").strip()
        if not raw:
            return None
        if raw in entity_ids:
            return raw
        low = raw.lower()
        if low in ent_lookup:
            return ent_lookup[low]
        if user_eid and low in ("player", "user", "{{user}}", "user_player", "user_user"):
            return user_eid
        if low.startswith("new:"):
            tail = low[4:].strip()
            for cand in (
                tail,
                f"npc_{tail}",
                f"location_{tail}",
                f"faction_{tail}",
                f"item_{tail}",
                f"user_{tail}",
            ):
                if cand in ent_lookup:
                    return ent_lookup[cand]
            norm_tail = normalize_name(tail.replace("_", " "), strip_possessive=False)
            if norm_tail and norm_tail in ent_lookup:
                return ent_lookup[norm_tail]
        if low.startswith("loc_"):
            tail = low[4:].strip()
            cand = f"location_{tail}"
            if cand in ent_lookup:
                return ent_lookup[cand]
            norm_tail = normalize_name(tail.replace("_", " "), strip_possessive=False)
            if norm_tail and norm_tail in ent_lookup:
                return ent_lookup[norm_tail]
        norm = normalize_name(raw.replace("_", " "), strip_possessive=False)
        if norm and norm in ent_lookup:
            return ent_lookup[norm]
        return None

    loc_by_entity: dict[str, str] = {}
    for tr in trackers_snap["trackers"]:
        if tr["key"].startswith("loc.") and isinstance(tr["value"], str):
            raw_k = tr["key"].split(".", 1)[1]
            rk = resolve_graph_entity(raw_k) or raw_k
            if raw_k == rk or rk not in loc_by_entity:
                loc_by_entity[rk] = tr["value"]

    for ent_node in pending_ent_nodes:
        ent_node["current_location"] = loc_by_entity.get(ent_node["ref_id"], "")
        nodes.append(ent_node)

    def resolve_loc_entity(raw_loc: str) -> str | None:
        if not raw_loc:
            return None
        low = raw_loc.strip().lower()
        if low in loc_lookup:
            return loc_lookup[low]
        norm = normalize_name(raw_loc, strip_possessive=False)
        if norm in loc_lookup:
            return loc_lookup[norm]
        if low in ent_lookup:
            return ent_lookup[low]
        if norm in ent_lookup:
            return ent_lookup[norm]
        return resolve_graph_entity(raw_loc)

    edges: list[dict[str, Any]] = []
    co_counts: dict[tuple[str, str], int] = defaultdict(int)

    # Episodes
    ep_rows = conn.execute(
        "SELECT * FROM episodes WHERE chat_id=? AND status='active' ORDER BY ord_from ASC, episode_id ASC",
        (chat_id,),
    ).fetchall()
    for r in ep_rows:
        ep_id = str(r["episode_id"])
        nid = f"episode:{ep_id}"
        node_ids.add(nid)
        ents = [str(e) for e in json.loads(r["entities"] or "[]")]
        wits = [str(w) for w in json.loads(r["witnesses"] or "[]")]
        quotes = json.loads(r["quotes"] or "[]")
        nodes.append(
            {
                "id": nid,
                "ref_id": ep_id,
                "group": "episode",
                "label": _short_label(str(r["summary_en"])),
                "summary_en": str(r["summary_en"]),
                "keywords": str(r["keywords"] or ""),
                "ig_time": str(r["ig_time"] or ""),
                "ord_from": float(r["ord_from"]),
                "ord_to": float(r["ord_to"]),
                "location_id": str(r["location_id"] or ""),
                "entities": ents,
                "witnesses": wits,
                "quotes": quotes,
                "visibility": str(r["visibility"]),
                "importance": int(r["importance"]),
                "degree": 0,
            }
        )
        wit_resolved = {
            rw for w in wits if (rw := resolve_graph_entity(w)) is not None
        }
        valid_ep_ents = []
        seen_e: set[str] = set()
        for e in [*ents, *wits]:
            reid = resolve_graph_entity(e)
            if reid and reid in entity_ids and reid not in seen_e:
                seen_e.add(reid)
                valid_ep_ents.append(reid)
                edges.append(
                    {
                        "id": f"epent:{ep_id}:{reid}",
                        "source": f"entity:{reid}",
                        "target": nid,
                        "type": "episode_entity",
                        "role": "witness" if reid in wit_resolved else "participant",
                        "label": "witness" if reid in wit_resolved else "present",
                        "directed": False,
                    }
                )
        for i in range(len(valid_ep_ents)):
            for j in range(i + 1, len(valid_ep_ents)):
                a, b = sorted((valid_ep_ents[i], valid_ep_ents[j]))
                co_counts[(a, b)] += 1

        loc_eid = resolve_loc_entity(str(r["location_id"] or ""))
        if loc_eid and loc_eid in entity_ids:
            edges.append(
                {
                    "id": f"eploc:{ep_id}:{loc_eid}",
                    "source": nid,
                    "target": f"entity:{loc_eid}",
                    "type": "episode_location",
                    "label": "at",
                    "directed": True,
                }
            )

    for (a, b), cnt in sorted(co_counts.items()):
        edges.append(
            {
                "id": f"co:{a}:{b}",
                "source": f"entity:{a}",
                "target": f"entity:{b}",
                "type": "co_occurrence",
                "weight": cnt,
                "label": f"{cnt}x",
                "directed": False,
            }
        )

    # Knowledge + Facts
    know_rows = conn.execute(
        "SELECT entity_id, fact_id, stance, via, ord FROM knowledge WHERE chat_id=?",
        (chat_id,),
    ).fetchall()
    stances_by_fact: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    best_know_key: dict[tuple[str, str], tuple[float, bool, bool]] = {}
    for k in know_rows:
        fid = str(k["fact_id"])
        raw_eid = str(k["entity_id"])
        reid = resolve_graph_entity(raw_eid)
        if not reid:
            continue
        k_ord = float(k["ord"])
        k_stance = str(k["stance"])
        rank_key = (k_ord, k_stance != "unaware", raw_eid == reid)
        prev_key = best_know_key.get((fid, reid))
        if prev_key is not None and rank_key <= prev_key:
            continue
        best_know_key[(fid, reid)] = rank_key
        stances_by_fact[fid][reid] = {
            "stance": k_stance,
            "via": str(k["via"]),
            "ord": k_ord,
        }

    fact_rows = conn.execute(
        "SELECT * FROM facts WHERE chat_id=? AND status='active' ORDER BY rowid ASC",
        (chat_id,),
    ).fetchall()
    for r in fact_rows:
        fid = str(r["fact_id"])
        nid = f"fact:{fid}"
        node_ids.add(nid)
        subjs = [str(s) for s in json.loads(r["subjects"] or "[]")]
        knowers = [str(k) for k in json.loads(r["knowers"] or "[]")]
        unaware = [str(u) for u in json.loads(r["unaware"] or "[]")]
        stances = stances_by_fact.get(fid, {})
        nodes.append(
            {
                "id": nid,
                "ref_id": fid,
                "group": "fact",
                "label": _short_label(str(r["statement_en"])),
                "statement_en": str(r["statement_en"]),
                "truth": str(r["truth"]),
                "secrecy": str(r["secrecy"]),
                "subjects": subjs,
                "knowers": knowers,
                "unaware": unaware,
                "stances": stances,
                "degree": 0,
            }
        )
        seen_s: set[str] = set()
        for s in subjs:
            rs = resolve_graph_entity(s)
            if rs and rs in entity_ids and rs not in seen_s:
                seen_s.add(rs)
                edges.append(
                    {
                        "id": f"fsubj:{fid}:{rs}",
                        "source": nid,
                        "target": f"entity:{rs}",
                        "type": "fact_subject",
                        "label": "about",
                        "directed": True,
                    }
                )
        for eid, info in stances.items():
            if eid in entity_ids:
                edges.append(
                    {
                        "id": f"know:{eid}:{fid}",
                        "source": f"entity:{eid}",
                        "target": nid,
                        "type": "knowledge",
                        "entity_id": eid,
                        "fact_id": fid,
                        "stance": info["stance"],
                        "via": info["via"],
                        "label": info["stance"],
                        "directed": True,
                    }
                )

    # Relations
    rel_rows = conn.execute(
        "SELECT a, b, metric, value, last_reason, updated_ord FROM relations WHERE chat_id=?",
        (chat_id,),
    ).fetchall()
    resolved_rels: dict[tuple[str, str, str], tuple[float, bool, float, str]] = {}
    for r in rel_rows:
        raw_a = str(r["a"])
        raw_b = str(r["b"])
        ra = resolve_graph_entity(raw_a)
        rb = resolve_graph_entity(raw_b)
        metric = str(r["metric"])
        if not ra or not rb or ra == rb:
            continue
        upd = float(r["updated_ord"])
        is_exact = raw_a == ra and raw_b == rb
        val = float(r["value"])
        reason = str(r["last_reason"] or "")
        key = (ra, rb, metric)
        prev = resolved_rels.get(key)
        if prev is not None and (upd, is_exact) <= (prev[0], prev[1]):
            continue
        resolved_rels[key] = (upd, is_exact, val, reason)

    for (ra, rb, metric), (upd, _ex, val, reason) in resolved_rels.items():
        edges.append(
            {
                "id": f"rel:{ra}:{rb}:{metric}",
                "source": f"entity:{ra}",
                "target": f"entity:{rb}",
                "type": "relation",
                "a": ra,
                "b": rb,
                "metric": metric,
                "value": val,
                "reason": reason,
                "updated_ord": upd,
                "label": f"{metric} {val:+.0f}",
                "directed": True,
            }
        )

    # Entity -> Current Location trackers
    for eid, loc_raw in loc_by_entity.items():
        if eid not in entity_ids:
            continue
        loc_eid = resolve_loc_entity(loc_raw)
        if loc_eid and loc_eid in entity_ids and loc_eid != eid:
            edges.append(
                {
                    "id": f"entloc:{eid}:{loc_eid}",
                    "source": f"entity:{eid}",
                    "target": f"entity:{loc_eid}",
                    "type": "entity_location",
                    "label": "located at",
                    "directed": True,
                }
            )

    # Threads
    thr_rows = conn.execute(
        "SELECT * FROM threads WHERE chat_id=? ORDER BY status ASC, due_abs_min ASC, rowid DESC",
        (chat_id,),
    ).fetchall()
    for r in thr_rows:
        tid = str(r["thread_id"])
        nid = f"thread:{tid}"
        node_ids.add(nid)
        ents = [str(e) for e in json.loads(r["entities"] or "[]")]
        nodes.append(
            {
                "id": nid,
                "ref_id": tid,
                "group": "thread",
                "label": _short_label(str(r["text_en"])),
                "text_en": str(r["text_en"]),
                "due_ig_time": str(r["due_ig_time"] or ""),
                "due_abs_min": r["due_abs_min"],
                "status": str(r["status"]),
                "entities": ents,
                "degree": 0,
            }
        )
        seen_te: set[str] = set()
        for e in ents:
            reid = resolve_graph_entity(e)
            if reid and reid in entity_ids and reid not in seen_te:
                seen_te.add(reid)
                edges.append(
                    {
                        "id": f"thrent:{tid}:{reid}",
                        "source": nid,
                        "target": f"entity:{reid}",
                        "type": "thread_entity",
                        "label": str(r["status"]),
                        "directed": False,
                    }
                )

    # Compute node degree
    deg: dict[str, int] = defaultdict(int)
    for e in edges:
        if e["type"] == "knowledge" and e.get("stance") == "unaware":
            continue
        deg[e["source"]] += 1
        deg[e["target"]] += 1
    for n in nodes:
        n["degree"] = deg.get(n["id"], 0)

    pending_rev = conn.execute(
        "SELECT COUNT(*) FROM ops WHERE chat_id=? AND status='pending_review'", (chat_id,)
    ).fetchone()[0]

    return {
        "chat": {
            "chat_id": chat_id,
            "st_chat_file": chat_row["st_chat_file"],
            "narrator_name": chat_row["narrator_name"],
            "user_name": chat_row["user_name"],
            "calendar_name": cal.name,
            "world_id": str(chat_row["world_id"]) if "world_id" in chat_row.keys() else "",
        },
        "clock": trackers_snap["clock"],
        "scene": trackers_snap["scene"],
        "derived_trackers": trackers_snap["derived"],
        "calendar": cal.model_dump(),
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "entities": len(entity_ids),
            "episodes": len(ep_rows),
            "facts": len(fact_rows),
            "relations": len([e for e in edges if e["type"] == "relation"]),
            "threads": len(thr_rows),
            "pending_review": int(pending_rev),
        },
    }


def merge_entities(
    db: Database, chat_id: str, source_entity_id: str, target_entity_id: str
) -> dict[str, Any]:
    """Merge a duplicate entity (source) into target via manual event-sourced ops."""
    src = source_entity_id.strip()
    dst = target_entity_id.strip()
    if not src or not dst or src == dst:
        raise ValueError("Source and target entities must be distinct non-empty IDs")

    conn = db.read()
    src_row = conn.execute(
        "SELECT * FROM entities WHERE chat_id=? AND entity_id=?", (chat_id, src)
    ).fetchone()
    dst_row = conn.execute(
        "SELECT * FROM entities WHERE chat_id=? AND entity_id=?", (chat_id, dst)
    ).fetchone()
    if not src_row:
        raise KeyError(f"Source entity '{src}' not found")
    if not dst_row:
        raise KeyError(f"Target entity '{dst}' not found")

    ops: list[OpEnvelope] = []
    counts = {
        "aliases_transferred": 0,
        "fields_transferred": 0,
        "episodes_updated": 0,
        "facts_updated": 0,
        "knowledge_migrated": 0,
        "relations_updated": 0,
        "threads_updated": 0,
    }

    # 1. Transfer canonical name + aliases
    dst_aliases = {
        str(r["alias_display"]).strip().lower()
        for r in conn.execute(
            "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
            (chat_id, dst),
        ).fetchall()
    }
    src_aliases = [str(src_row["canonical_name"])] + [
        str(r["alias_display"])
        for r in conn.execute(
            "SELECT alias_display FROM entity_aliases WHERE chat_id=? AND entity_id=?",
            (chat_id, src),
        ).fetchall()
    ]
    seen_alias_low: set[str] = set()
    for al in src_aliases:
        al_clean = al.strip()
        if not al_clean or al_clean.lower() in dst_aliases or al_clean.lower() in seen_alias_low:
            continue
        seen_alias_low.add(al_clean.lower())
        ops.append(OpEnvelope(op="entity.alias.add", entity=dst, alias=al_clean))
        counts["aliases_transferred"] += 1

    # 2. Transfer non-conflicting fields
    dst_field_keys = {
        (str(r["path"]), str(r["layer"]))
        for r in conn.execute(
            "SELECT path, layer FROM entity_state WHERE chat_id=? AND entity_id=?",
            (chat_id, dst),
        ).fetchall()
    }
    for r in conn.execute(
        "SELECT path, value, lock, layer, expires_on FROM entity_state WHERE chat_id=? AND entity_id=?",
        (chat_id, src),
    ).fetchall():
        key = (str(r["path"]), str(r["layer"]))
        if key not in dst_field_keys:
            ops.append(
                OpEnvelope(
                    op="entity.field.set",
                    entity=dst,
                    path=key[0],
                    value=json.loads(r["value"]),
                    lock=str(r["lock"]),
                    layer=key[1],
                    expires_on=str(r["expires_on"] or ""),
                )
            )
            counts["fields_transferred"] += 1

    def swap_list(items: list[str]) -> tuple[list[str], bool]:
        changed = False
        new_list: list[str] = []
        seen_ids: set[str] = set()
        for item in items:
            val = dst if item == src else item
            if item == src:
                changed = True
            if val and val not in seen_ids:
                seen_ids.add(val)
                new_list.append(val)
        return new_list, changed

    # 3. Re-target episodes
    for r in conn.execute(
        "SELECT * FROM episodes WHERE chat_id=? AND status='active'", (chat_id,)
    ).fetchall():
        ents, c1 = swap_list(json.loads(r["entities"] or "[]"))
        wits, c2 = swap_list(json.loads(r["witnesses"] or "[]"))
        loc = str(r["location_id"] or "")
        c3 = loc == src
        if c3:
            loc = dst
        if c1 or c2 or c3:
            ops.append(
                OpEnvelope(
                    op="episode.add",
                    episode_id=str(r["episode_id"]),
                    ord_from=float(r["ord_from"]),
                    ord_to=float(r["ord_to"]),
                    source_uids=json.loads(r["source_uids"] or "[]"),
                    ig_time=str(r["ig_time"] or ""),
                    location=loc,
                    summary_en=str(r["summary_en"]),
                    keywords=str(r["keywords"] or ""),
                    quotes=json.loads(r["quotes"] or "[]"),
                    entities=ents,
                    witnesses=wits,
                    visibility=str(r["visibility"]),
                    importance=int(r["importance"]),
                )
            )
            counts["episodes_updated"] += 1

    # 4. Re-target facts & knowledge
    for r in conn.execute(
        "SELECT * FROM facts WHERE chat_id=? AND status='active'", (chat_id,)
    ).fetchall():
        subjs, c1 = swap_list(json.loads(r["subjects"] or "[]"))
        knw, c2 = swap_list(json.loads(r["knowers"] or "[]"))
        unw, c3 = swap_list(json.loads(r["unaware"] or "[]"))
        if c1 or c2 or c3:
            ops.append(
                OpEnvelope(
                    op="fact.add",
                    fact_id=str(r["fact_id"]),
                    statement_en=str(r["statement_en"]),
                    truth=str(r["truth"]),
                    secrecy=str(r["secrecy"]),
                    subjects=subjs,
                    knowers=knw,
                    unaware=unw,
                )
            )
            counts["facts_updated"] += 1

    dst_know_facts = {
        str(r["fact_id"])
        for r in conn.execute(
            "SELECT fact_id FROM knowledge WHERE chat_id=? AND entity_id=?", (chat_id, dst)
        ).fetchall()
    }
    for r in conn.execute(
        "SELECT fact_id, stance, via FROM knowledge WHERE chat_id=? AND entity_id=?",
        (chat_id, src),
    ).fetchall():
        fid = str(r["fact_id"])
        if fid not in dst_know_facts:
            ops.append(
                OpEnvelope(
                    op="knowledge.set",
                    entity=dst,
                    fact=fid,
                    stance=str(r["stance"]),
                    via=str(r["via"] or "merged"),
                )
            )
            counts["knowledge_migrated"] += 1

    # 5. Re-target relations
    existing_rel_vals = {
        (str(r["a"]), str(r["b"]), str(r["metric"])): (float(r["value"]), str(r["last_reason"] or ""))
        for r in conn.execute("SELECT a, b, metric, value, last_reason FROM relations WHERE chat_id=?", (chat_id,)).fetchall()
    }
    combined_rels: dict[tuple[str, str, str], tuple[float, str]] = {}
    for (a, b, metric), (val, reason) in existing_rel_vals.items():
        if a != src and b != src:
            continue
        new_a = dst if a == src else a
        new_b = dst if b == src else b
        ops.append(
            OpEnvelope(
                op="relation.set",
                a=a,
                b=b,
                metric=metric,
                deleted=True,
                reason=f"merged {src}->{dst}",
            )
        )
        if new_a == new_b:
            continue
        base_val, base_reason = existing_rel_vals.get((new_a, new_b, metric), (0.0, ""))
        prev_val, prev_reason = combined_rels.get((new_a, new_b, metric), (base_val, base_reason))
        new_total = max(-100.0, min(100.0, prev_val + val))
        combined_rels[(new_a, new_b, metric)] = (new_total, reason or prev_reason)

    for (new_a, new_b, metric), (val, reason) in combined_rels.items():
        ops.append(
            OpEnvelope(
                op="relation.set",
                a=new_a,
                b=new_b,
                metric=metric,
                value=val,
                reason=reason,
            )
        )
        counts["relations_updated"] += 1

    # 6. Re-target threads
    for r in conn.execute("SELECT * FROM threads WHERE chat_id=?", (chat_id,)).fetchall():
        ents, changed = swap_list(json.loads(r["entities"] or "[]"))
        if changed:
            ops.append(
                OpEnvelope(
                    op="thread.upsert",
                    thread_id=str(r["thread_id"]),
                    text_en=str(r["text_en"]),
                    entities=ents,
                    due_ig_time=str(r["due_ig_time"] or ""),
                    status=str(r["status"]),
                )
            )
            counts["threads_updated"] += 1

    # 7. Migrate entity-keyed trackers (loc., preg., cycle.)
    existing_tracker_keys = {
        str(r["key"])
        for r in conn.execute("SELECT key FROM trackers WHERE chat_id=?", (chat_id,)).fetchall()
    }
    for prefix in ("loc.", "preg.", "cycle."):
        old_k = f"{prefix}{src}"
        if old_k in existing_tracker_keys:
            new_k = f"{prefix}{dst}"
            if new_k not in existing_tracker_keys:
                row = conn.execute(
                    "SELECT value FROM trackers WHERE chat_id=? AND key=?", (chat_id, old_k)
                ).fetchone()
                if row:
                    ops.append(
                        OpEnvelope(
                            op="tracker.set",
                            key=new_k,
                            value=json.loads(row["value"]),
                        )
                    )
            ops.append(OpEnvelope(op="tracker.delete", key=old_k))

    # 8. Delete source entity
    ops.append(OpEnvelope(op="entity.delete", entity=src, reason=f"merged into {dst}"))

    res = commit_manual_ops(db, chat_id, ops, source_uid="studio_merge")
    return {
        "ok": True,
        "merged_from": src,
        "merged_into": dst,
        **counts,
        "applied_ops": res["applied"],
    }


def delete_chat(db: Database, chat_id: str) -> dict[str, Any]:
    """Permanently delete a chat and all dependent FTS/cascaded memory rows."""
    row = db.read().execute(
        "SELECT chat_id, st_chat_file, narrator_name FROM chats WHERE chat_id=?",
        (chat_id,),
    ).fetchone()
    if not row:
        raise KeyError(f"Chat '{chat_id}' not found")
    label = str(row["st_chat_file"] or row["narrator_name"] or chat_id)
    with db.transaction() as conn:
        for fts_tbl in ("episodes_fts", "names_fts", "consolidations_fts"):
            conn.execute(f"DELETE FROM {fts_tbl} WHERE chat_id=?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE chat_id=?", (chat_id,))
    return {"deleted": True, "chat_id": chat_id, "label": label}


def get_studio_revision(db: Database, chat_id: str = "") -> dict[str, Any]:
    """Return lightweight deterministic signatures so Studio polls only when data actually changed."""
    conn = db.read()
    chat_rows = conn.execute(
        "SELECT chat_id, st_chat_file, narrator_name, updated_at, world_id FROM chats ORDER BY chat_id"
    ).fetchall()
    sig_src = "\n".join(
        f"{r['chat_id']}|{r['st_chat_file']}|{r['narrator_name']}|{r['updated_at']}|{r['world_id']}"
        for r in chat_rows
    )
    # Include lightweight per-chat op/episode counts in chats_sig so chat dropdown badges stay fresh too
    op_counts = conn.execute(
        "SELECT chat_id, COALESCE(MAX(op_id), 0) AS max_op, COUNT(*) AS cnt FROM ops GROUP BY chat_id"
    ).fetchall()
    ops_sig = ";".join(f"{r['chat_id']}:{r['max_op']}:{r['cnt']}" for r in op_counts)
    chats_sig = hashlib.sha1(f"{sig_src}\n--\n{ops_sig}".encode("utf-8")).hexdigest()[:16]

    cid = chat_id.strip()
    chat_row = conn.execute(
        "SELECT updated_at, world_id FROM chats WHERE chat_id=?", (cid,)
    ).fetchone() if cid else None
    if not cid or not chat_row:
        return {
            "chats_sig": chats_sig,
            "chat_count": len(chat_rows),
            "chat_id": cid,
            "chat_exists": False,
            "chat_rev": "",
        }

    op_r = conn.execute(
        """
        SELECT COALESCE(MAX(op_id), 0) AS max_id,
               COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN status='applied' THEN 1 ELSE 0 END), 0) AS app_cnt,
               COALESCE(SUM(CASE WHEN status='pending_review' THEN 1 ELSE 0 END), 0) AS rev_cnt,
               COALESCE(SUM(CASE WHEN status='invalidated' THEN 1 ELSE 0 END), 0) AS inv_cnt
        FROM ops WHERE chat_id=?
        """,
        (cid,),
    ).fetchone()
    msg_cnt = conn.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (cid,)).fetchone()[0]
    cons_cnt = conn.execute(
        "SELECT COUNT(*) FROM consolidations WHERE chat_id=? AND status='active'", (cid,)
    ).fetchone()[0]
    ag_cnt = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM world_agendas WHERE chat_id=?", (cid,)
    ).fetchone()
    sim_r = conn.execute(
        "SELECT COALESCE(MAX(sim_id), 0), COUNT(*), COALESCE(SUM(CASE WHEN status='proposed' THEN 1 ELSE 0 END), 0) FROM world_sim_log WHERE chat_id=?",
        (cid,),
    ).fetchone()
    w_r = conn.execute("SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM worlds").fetchone()
    u_r = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(usage_id), 0) FROM token_usage WHERE chat_id=?", (cid,)
    ).fetchone()
    rev_raw = "|".join(
        [
            str(chat_row["updated_at"]),
            str(chat_row["world_id"]),
            f"ops:{op_r['max_id']}:{op_r['total']}:{op_r['app_cnt']}:{op_r['rev_cnt']}:{op_r['inv_cnt']}",
            f"msg:{msg_cnt}",
            f"cons:{cons_cnt}",
            f"ag:{ag_cnt[0]}:{ag_cnt[1]}",
            f"sim:{sim_r[0]}:{sim_r[1]}:{sim_r[2]}",
            f"worlds:{w_r[0]}:{w_r[1]}",
            f"usage:{u_r[0]}:{u_r[1]}",
        ]
    )
    chat_rev = hashlib.sha1(rev_raw.encode("utf-8")).hexdigest()[:16]
    return {
        "chats_sig": chats_sig,
        "chat_count": len(chat_rows),
        "chat_id": cid,
        "chat_exists": True,
        "chat_rev": chat_rev,
    }
