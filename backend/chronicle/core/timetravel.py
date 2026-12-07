"""Time-Travel Engine: read-only deterministic snapshots at any ord & structural state diffs."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from chronicle.core.alias import normalize_name
from chronicle.core.calendar import (
    compute_cycle_phase,
    compute_p_day,
    parse_due_abs_min,
)
from chronicle.core.studio import load_calendar_config
from chronicle.db.database import Database


def _short_label(text: str, limit: int = 44) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def get_timeline_bounds(db: Database, chat_id: str) -> dict[str, Any]:
    """Return min/max ord bounds and scrubber milestones for time-travel navigation."""
    conn = db.read()
    chat_row = conn.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise KeyError(f"Chat '{chat_id}' not found")

    row = conn.execute(
        """
        SELECT COALESCE(MIN(ord), 0.0) AS mn, COALESCE(MAX(ord), 0.0) AS mx, COUNT(*) AS cnt
        FROM ops WHERE chat_id=? AND status='applied'
        """,
        (chat_id,),
    ).fetchone()
    min_ord = float(row["mn"]) if row else 0.0
    max_ord = float(row["mx"]) if row else 0.0
    total_ops = int(row["cnt"]) if row else 0

    # Build human-readable milestones from distinct ord values with episodes/clock/entities
    op_rows = conn.execute(
        """
        SELECT ord, op_type, payload FROM ops
        WHERE chat_id=? AND status='applied'
          AND op_type IN ('episode.add', 'entity.create', 'fact.add', 'time.set')
        ORDER BY ord ASC, op_id ASC
        """,
        (chat_id,),
    ).fetchall()

    by_ord: dict[float, dict[str, Any]] = {}
    for r in op_rows:
        ov = float(r["ord"])
        p = json.loads(r["payload"])
        entry = by_ord.setdefault(ov, {"ord": ov, "label": f"ord {ov:g}", "ig_time": ""})
        if r["op_type"] == "episode.add" and p.get("summary_en"):
            entry["label"] = _short_label(str(p["summary_en"]), 52)
            if p.get("ig_time"):
                entry["ig_time"] = str(p["ig_time"])
        elif r["op_type"] == "entity.create" and entry["label"].startswith("ord "):
            entry["label"] = f"+ {p.get('canonical_name', p.get('entity_id', ''))}"
        elif r["op_type"] == "time.set" and p.get("ig_time"):
            entry["ig_time"] = str(p["ig_time"])

    milestones = sorted(by_ord.values(), key=lambda m: m["ord"])
    return {
        "chat_id": chat_id,
        "min_ord": min_ord,
        "max_ord": max_ord,
        "total_ops": total_ops,
        "milestones": milestones,
    }


def _fold_state_until_ord(
    db: Database, chat_id: str, target_ord: float
) -> dict[str, Any]:
    """Pure read-only in-memory fold of applied ops with ord <= target_ord."""
    conn = db.read()
    chat_row = conn.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not chat_row:
        raise KeyError(f"Chat '{chat_id}' not found")

    cal = load_calendar_config(chat_row["calendar_config"])
    rows = conn.execute(
        """
        SELECT op_id, ord, source_uid, source_kind, op_type, target, payload
        FROM ops
        WHERE chat_id=? AND status='applied' AND ord <= ?
        ORDER BY ord ASC, op_id ASC
        """,
        (chat_id, float(target_ord)),
    ).fetchall()

    entities: dict[str, dict[str, Any]] = {}
    deleted_entities: set[str] = set()
    aliases: dict[str, dict[str, str]] = defaultdict(dict)  # eid -> {norm_key: display}
    fields: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    relations: dict[tuple[str, str, str], dict[str, Any]] = {}
    episodes: dict[str, dict[str, Any]] = {}
    facts: dict[str, dict[str, Any]] = {}
    knowledge: dict[tuple[str, str], dict[str, Any]] = {}
    threads: dict[str, dict[str, Any]] = {}
    trackers: dict[str, Any] = {}
    clock_abs: int | None = None
    scene_val: dict[str, Any] | None = None

    # Pre-index facts by (source_uid, ord) as they get added for witness propagation
    facts_by_src: dict[tuple[str, float], list[str]] = defaultdict(list)

    for r in rows:
        op_type = str(r["op_type"])
        target = str(r["target"])
        ord_val = float(r["ord"])
        src_uid = str(r["source_uid"] or "")
        src_kind = str(r["source_kind"] or "")
        p = json.loads(r["payload"])

        if op_type == "entity.create":
            eid = str(p.get("entity_id") or target.split(":", 1)[1])
            deleted_entities.discard(eid)
            prev_ver = entities[eid]["version"] if eid in entities else 0
            entities[eid] = {
                "entity_id": eid,
                "kind": str(p.get("kind", "npc")),
                "canonical_name": str(p.get("canonical_name", eid)),
                "version": prev_ver + 1,
                "active": True,
            }
            cands = list(p.get("aliases", []))
            if p.get("canonical_name"):
                cands = [p["canonical_name"], *cands]
            for disp in cands:
                d_str = str(disp).strip()
                k = normalize_name(d_str, strip_honorific=False, strip_possessive=False)
                if k and d_str:
                    aliases[eid][k] = d_str

        elif op_type == "entity.delete":
            eid = str(p.get("entity_id") or target.split(":", 1)[1])
            deleted_entities.add(eid)
            entities.pop(eid, None)
            aliases.pop(eid, None)
            fields.pop(eid, None)
            for rk in [k for k in relations if k[0] == eid or k[1] == eid]:
                relations.pop(rk, None)
            for kk in [k for k in knowledge if k[0] == eid]:
                knowledge.pop(kk, None)

        elif op_type == "entity.alias.add":
            eid = str(p.get("entity_id", ""))
            if eid in deleted_entities:
                continue
            d_str = str(p.get("alias", "")).strip()
            k = normalize_name(d_str, strip_honorific=False, strip_possessive=False)
            if k and d_str:
                aliases[eid][k] = d_str

        elif op_type == "entity.alias.remove":
            eid = str(p.get("entity_id", ""))
            d_str = str(p.get("alias", "")).strip()
            k = normalize_name(d_str, strip_honorific=False, strip_possessive=False)
            aliases[eid].pop(k, None)

        elif op_type == "entity.field.set":
            eid = str(p.get("entity_id", ""))
            if eid in deleted_entities:
                continue
            path = str(p.get("path", "")).strip()
            layer = str(p.get("layer", "base"))
            fields[eid][(path, layer)] = {
                "path": path,
                "value": p.get("value"),
                "lock": str(p.get("lock", "none")),
                "layer": layer,
                "expires_on": str(p.get("expires_on", "")),
            }

        elif op_type == "entity.field.delete":
            eid = str(p.get("entity_id", ""))
            path = str(p.get("path", "")).strip()
            del_layer = str(p.get("layer", "base"))
            if del_layer == "*":
                for fk in [k for k in fields[eid] if k[0] == path]:
                    fields[eid].pop(fk, None)
            else:
                fields[eid].pop((path, del_layer), None)

        elif op_type in ("relation.delta", "relation.set"):
            a = str(p.get("a", ""))
            b = str(p.get("b", ""))
            metric = str(p.get("metric", "trust"))
            if a in deleted_entities or b in deleted_entities:
                continue
            rk = (a, b, metric)
            if op_type == "relation.set" and p.get("deleted"):
                relations.pop(rk, None)
                continue
            cur = relations.get(rk, {"a": a, "b": b, "metric": metric, "value": 0.0, "reason": "", "updated_ord": ord_val})
            new_val = float(p.get("value", 0.0)) if op_type == "relation.set" else cur["value"] + float(p.get("delta", 0.0))
            cur["value"] = max(-100.0, min(100.0, new_val))
            if p.get("reason"):
                cur["reason"] = str(p["reason"])
            cur["updated_ord"] = ord_val
            relations[rk] = cur

        elif op_type == "time.set":
            prop = p.get("abs_min")
            if prop is not None:
                prop_int = int(prop)
                if clock_abs is None or prop_int >= clock_abs or src_kind == "manual":
                    clock_abs = prop_int

        elif op_type == "time.advance":
            mins = int(p.get("minutes", 0))
            if clock_abs is not None and mins > 0:
                clock_abs += mins

        elif op_type == "scene.set":
            prev_loc = (scene_val.get("location_name") or scene_val.get("location_id") or "") if scene_val else ""
            scene_val = dict(p)
            new_loc = scene_val.get("location_name") or scene_val.get("location_id") or ""
            trackers["scene"] = scene_val
            if prev_loc and new_loc and prev_loc.lower() != new_loc.lower():
                for eid_k in list(fields.keys()):
                    for fk in [k for k, fv in fields[eid_k].items() if fv["layer"] == "transient" and fv["expires_on"] == "scene_change"]:
                        fields[eid_k].pop(fk, None)

        elif op_type == "tracker.set":
            key = str(p.get("key", ""))
            if key:
                trackers[key] = p.get("value")

        elif op_type == "tracker.delete":
            key = str(p.get("key", ""))
            trackers.pop(key, None)

        elif op_type == "episode.add":
            ep_id = str(p.get("episode_id") or target.split(":", 1)[1])
            episodes[ep_id] = {
                "episode_id": ep_id,
                "ord_from": float(p.get("ord_from", ord_val)),
                "ord_to": float(p.get("ord_to", ord_val)),
                "ig_time": str(p.get("ig_time", "") or ""),
                "location_id": str(p.get("location_id", "") or ""),
                "summary_en": str(p.get("summary_en", "")),
                "keywords": str(p.get("keywords") if p.get("keywords") is not None else (p.get("keywords_id", "") or "")),
                "quotes": list(p.get("quotes", [])),
                "entities": [str(e) for e in p.get("entities", [])],
                "witnesses": [str(w) for w in p.get("witnesses", [])],
                "visibility": str(p.get("visibility", "public")),
                "importance": int(p.get("importance", 3)),
            }
            if episodes[ep_id]["visibility"] == "public":
                wits = episodes[ep_id]["witnesses"]
                for fid in facts_by_src.get((src_uid, ord_val), []):
                    f = facts.get(fid)
                    if not f or f["secrecy"] == "secret":
                        continue
                    unaw = set(f["unaware"])
                    for w in wits:
                        if w not in unaw and (w, fid) not in knowledge:
                            knowledge[(w, fid)] = {"entity_id": w, "fact_id": fid, "stance": "knows", "via": "witnessed", "ord": ord_val}

        elif op_type == "episode.delete":
            ep_id = str(p.get("episode_id") or target.split(":", 1)[1])
            episodes.pop(ep_id, None)

        elif op_type == "fact.add":
            fid = str(p.get("fact_id") or target.split(":", 1)[1])
            knowers = [str(k) for k in p.get("knowers", [])]
            unaware = [str(u) for u in p.get("unaware", [])]
            facts[fid] = {
                "fact_id": fid,
                "statement_en": str(p.get("statement_en", "")),
                "truth": str(p.get("truth", "true")),
                "secrecy": str(p.get("secrecy", "public")),
                "subjects": [str(s) for s in p.get("subjects", [])],
                "knowers": knowers,
                "unaware": unaware,
            }
            facts_by_src[(src_uid, ord_val)].append(fid)
            for eid in knowers:
                if eid in deleted_entities:
                    continue
                prev = knowledge.get((eid, fid))
                if not prev or prev["ord"] <= ord_val:
                    knowledge[(eid, fid)] = {"entity_id": eid, "fact_id": fid, "stance": "knows", "via": "seed", "ord": ord_val}
            for eid in unaware:
                if eid in deleted_entities:
                    continue
                prev = knowledge.get((eid, fid))
                if not prev or prev["ord"] <= ord_val:
                    knowledge[(eid, fid)] = {"entity_id": eid, "fact_id": fid, "stance": "unaware", "via": "seed", "ord": ord_val}

        elif op_type == "fact.delete":
            fid = str(p.get("fact_id") or target.split(":", 1)[1])
            facts.pop(fid, None)
            for kk in [k for k in knowledge if k[1] == fid]:
                knowledge.pop(kk, None)

        elif op_type in ("knowledge.set", "knowledge.told"):
            if op_type == "knowledge.set":
                eid = str(p.get("entity_id", ""))
                fid = str(p.get("fact_id", ""))
                stance = str(p.get("stance", "knows"))
                via = str(p.get("via", "inferred"))
            else:
                eid = str(p.get("entity_id", ""))
                fid = str(p.get("fact_id", ""))
                stance = str(p.get("stance", "knows"))
                via = str(p.get("via", "told"))
            if eid not in deleted_entities and fid in facts:
                knowledge[(eid, fid)] = {"entity_id": eid, "fact_id": fid, "stance": stance, "via": via, "ord": ord_val}

        elif op_type == "thread.upsert":
            tid = str(p.get("thread_id") or target.split(":", 1)[1])
            due_ig = str(p.get("due_ig_time", "") or "")
            threads[tid] = {
                "thread_id": tid,
                "text_en": str(p.get("text_en", "")),
                "entities": [str(e) for e in p.get("entities", [])],
                "due_ig_time": due_ig,
                "due_abs_min": parse_due_abs_min(due_ig, cal, clock_abs) if due_ig else None,
                "status": str(p.get("status", "open")),
            }

        elif op_type == "thread.delete":
            tid = str(p.get("thread_id") or target.split(":", 1)[1])
            threads.pop(tid, None)

    return {
        "chat_row": dict(chat_row),
        "cal": cal,
        "clock_abs": clock_abs,
        "scene": scene_val,
        "trackers": trackers,
        "entities": entities,
        "aliases": {eid: list(dict.fromkeys(al.values())) for eid, al in aliases.items()},
        "fields": {eid: list(fd.values()) for eid, fd in fields.items()},
        "relations": relations,
        "episodes": episodes,
        "facts": facts,
        "knowledge": knowledge,
        "threads": threads,
    }


def snapshot_at_ord(db: Database, chat_id: str, target_ord: float) -> dict[str, Any]:
    """Return a graph-compatible historical snapshot at target_ord without mutating SQLite."""
    st = _fold_state_until_ord(db, chat_id, target_ord)
    cal = st["cal"]
    clock_abs = st["clock_abs"]
    clock_info = cal.from_abs_minutes(clock_abs) if clock_abs is not None else None

    derived: list[dict[str, Any]] = []
    loc_by_entity: dict[str, str] = {}
    for k, val in st["trackers"].items():
        if k.startswith("loc.") and isinstance(val, str):
            loc_by_entity[k.split(".", 1)[1]] = val
        elif clock_abs is not None and isinstance(val, dict):
            if k.startswith("preg.") and val.get("conception_abs_min") is not None:
                pd = compute_p_day(clock_abs, int(val["conception_abs_min"]))
                derived.append({"key": k, "kind": "pregnancy", "p_day": pd, "label": f"P-Day {pd}"})
            elif k.startswith("cycle.") and val.get("start_abs_min") is not None:
                cyc = compute_cycle_phase(clock_abs, int(val["start_abs_min"]), int(val.get("length_days", 28)))
                derived.append({"key": k, "kind": "cycle", **cyc, "label": f"Cycle Day {cyc['day']}/{cyc['length']} ({cyc['phase']})"})

    nodes: list[dict[str, Any]] = []
    entity_ids = set(st["entities"].keys())
    loc_lookup: dict[str, str] = {}
    ent_lookup: dict[str, str] = {}

    for eid, ent in sorted(st["entities"].items(), key=lambda x: x[1]["canonical_name"]):
        al_list = st["aliases"].get(eid, [])
        fl_list = st["fields"].get(eid, [])
        kind = ent["kind"]
        name = ent["canonical_name"]
        ent_lookup[eid.lower()] = eid
        nm = normalize_name(name, strip_possessive=False)
        if nm:
            ent_lookup[nm] = eid
        if kind == "location":
            loc_lookup[eid.lower()] = eid
            if nm:
                loc_lookup[nm] = eid
        nodes.append(
            {
                "id": f"entity:{eid}",
                "ref_id": eid,
                "group": kind,
                "label": name,
                "canonical_name": name,
                "kind": kind,
                "version": ent["version"],
                "active": True,
                "aliases": al_list,
                "fields": fl_list,
                "has_hard_lock": any(f["lock"] == "hard" for f in fl_list),
                "current_location": loc_by_entity.get(eid, ""),
                "degree": 0,
            }
        )

    def resolve_loc(raw_loc: str) -> str | None:
        if not raw_loc:
            return None
        low = raw_loc.strip().lower()
        norm = normalize_name(raw_loc, strip_possessive=False)
        return loc_lookup.get(low) or loc_lookup.get(norm) or ent_lookup.get(low) or ent_lookup.get(norm)

    edges: list[dict[str, Any]] = []
    co_counts: dict[tuple[str, str], int] = defaultdict(int)

    for ep_id, ep in sorted(st["episodes"].items(), key=lambda x: (x[1]["ord_from"], x[0])):
        nid = f"episode:{ep_id}"
        nodes.append(
            {
                "id": nid,
                "ref_id": ep_id,
                "group": "episode",
                "label": _short_label(ep["summary_en"]),
                **ep,
                "degree": 0,
            }
        )
        wit_set = set(ep["witnesses"])
        seen_e: set[str] = set()
        valid_ents = []
        for e in [*ep["entities"], *ep["witnesses"]]:
            if e in entity_ids and e not in seen_e:
                seen_e.add(e)
                valid_ents.append(e)
                edges.append(
                    {
                        "id": f"epent:{ep_id}:{e}",
                        "source": f"entity:{e}",
                        "target": nid,
                        "type": "episode_entity",
                        "role": "witness" if e in wit_set else "participant",
                        "label": "witness" if e in wit_set else "present",
                        "directed": False,
                    }
                )
        for i in range(len(valid_ents)):
            for j in range(i + 1, len(valid_ents)):
                a, b = sorted((valid_ents[i], valid_ents[j]))
                co_counts[(a, b)] += 1
        loc_eid = resolve_loc(ep["location_id"])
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

    stances_by_fact: dict[str, dict[str, Any]] = defaultdict(dict)
    for (eid, fid), info in st["knowledge"].items():
        stances_by_fact[fid][eid] = info

    for fid, f in st["facts"].items():
        nid = f"fact:{fid}"
        stances = stances_by_fact.get(fid, {})
        nodes.append(
            {
                "id": nid,
                "ref_id": fid,
                "group": "fact",
                "label": _short_label(f["statement_en"]),
                **f,
                "stances": stances,
                "degree": 0,
            }
        )
        for s in f["subjects"]:
            if s in entity_ids:
                edges.append({"id": f"fsubj:{fid}:{s}", "source": nid, "target": f"entity:{s}", "type": "fact_subject", "label": "about", "directed": True})
        for eid, info in stances.items():
            if eid in entity_ids:
                edges.append({"id": f"know:{eid}:{fid}", "source": f"entity:{eid}", "target": nid, "type": "knowledge", "entity_id": eid, "fact_id": fid, "stance": info["stance"], "via": info["via"], "label": info["stance"], "directed": True})

    for (a, b, metric), rel in st["relations"].items():
        if a in entity_ids and b in entity_ids:
            edges.append(
                {
                    "id": f"rel:{a}:{b}:{metric}",
                    "source": f"entity:{a}",
                    "target": f"entity:{b}",
                    "type": "relation",
                    "a": a,
                    "b": b,
                    "metric": metric,
                    "value": rel["value"],
                    "reason": rel["reason"],
                    "updated_ord": rel["updated_ord"],
                    "label": f"{metric} {rel['value']:+.0f}",
                    "directed": True,
                }
            )

    for eid, loc_raw in loc_by_entity.items():
        if eid in entity_ids:
            loc_eid = resolve_loc(loc_raw)
            if loc_eid and loc_eid in entity_ids and loc_eid != eid:
                edges.append({"id": f"entloc:{eid}:{loc_eid}", "source": f"entity:{eid}", "target": f"entity:{loc_eid}", "type": "entity_location", "label": "located at", "directed": True})

    for tid, tr in st["threads"].items():
        nid = f"thread:{tid}"
        nodes.append({"id": nid, "ref_id": tid, "group": "thread", "label": _short_label(tr["text_en"]), **tr, "degree": 0})
        for e in tr["entities"]:
            if e in entity_ids:
                edges.append({"id": f"thrent:{tid}:{e}", "source": nid, "target": f"entity:{e}", "type": "thread_entity", "label": tr["status"], "directed": False})

    deg: dict[str, int] = defaultdict(int)
    for e in edges:
        if e["type"] == "knowledge" and e.get("stance") == "unaware":
            continue
        deg[e["source"]] += 1
        deg[e["target"]] += 1
    for n in nodes:
        n["degree"] = deg.get(n["id"], 0)

    c_row = st["chat_row"]
    return {
        "as_of_ord": float(target_ord),
        "chat": {
            "chat_id": chat_id,
            "st_chat_file": c_row["st_chat_file"],
            "narrator_name": c_row["narrator_name"],
            "user_name": c_row["user_name"],
            "calendar_name": cal.name,
        },
        "clock": clock_info,
        "scene": st["scene"],
        "derived_trackers": derived,
        "calendar": cal.model_dump(),
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "entities": len(entity_ids),
            "episodes": len(st["episodes"]),
            "facts": len(st["facts"]),
            "relations": len([e for e in edges if e["type"] == "relation"]),
            "threads": len(st["threads"]),
        },
    }


def diff_between_ords(
    db: Database, chat_id: str, from_ord: float, to_ord: float
) -> dict[str, Any]:
    """Compute structured state differences between from_ord and to_ord."""
    a = _fold_state_until_ord(db, chat_id, from_ord)
    b = _fold_state_until_ord(db, chat_id, to_ord)

    clock_a = a["cal"].from_abs_minutes(a["clock_abs"]) if a["clock_abs"] is not None else None
    clock_b = b["cal"].from_abs_minutes(b["clock_abs"]) if b["clock_abs"] is not None else None

    ents_a, ents_b = a["entities"], b["entities"]
    entities_added = [
        {"entity_id": eid, "canonical_name": ents_b[eid]["canonical_name"], "kind": ents_b[eid]["kind"]}
        for eid in sorted(ents_b.keys() - ents_a.keys())
    ]
    entities_removed = [
        {"entity_id": eid, "canonical_name": ents_a[eid]["canonical_name"], "kind": ents_a[eid]["kind"]}
        for eid in sorted(ents_a.keys() - ents_b.keys())
    ]

    entities_changed: list[dict[str, Any]] = []
    for eid in sorted(ents_a.keys() & ents_b.keys()):
        diffs: list[str] = []
        if ents_a[eid]["canonical_name"] != ents_b[eid]["canonical_name"]:
            diffs.append(f"name: {ents_a[eid]['canonical_name']} -> {ents_b[eid]['canonical_name']}")
        fa = {(f["path"], f["layer"]): f["value"] for f in a["fields"].get(eid, [])}
        fb = {(f["path"], f["layer"]): f["value"] for f in b["fields"].get(eid, [])}
        for fk in sorted(fa.keys() | fb.keys()):
            if fa.get(fk) != fb.get(fk):
                diffs.append(f"{fk[0]}({fk[1]}): {fa.get(fk)!r} -> {fb.get(fk)!r}")
        if diffs:
            entities_changed.append({"entity_id": eid, "canonical_name": ents_b[eid]["canonical_name"], "changes": diffs})

    rels_a, rels_b = a["relations"], b["relations"]
    relations_changed: list[dict[str, Any]] = []
    for rk in sorted(rels_a.keys() | rels_b.keys()):
        va = rels_a[rk]["value"] if rk in rels_a else None
        vb = rels_b[rk]["value"] if rk in rels_b else None
        if va != vb:
            relations_changed.append(
                {
                    "a": rk[0],
                    "b": rk[1],
                    "metric": rk[2],
                    "from": va,
                    "to": vb,
                    "reason": (rels_b.get(rk) or rels_a.get(rk) or {}).get("reason", ""),
                }
            )

    eps_a, eps_b = a["episodes"], b["episodes"]
    episodes_added = [
        {"episode_id": eid, "ig_time": eps_b[eid]["ig_time"], "summary_en": eps_b[eid]["summary_en"]}
        for eid in sorted(eps_b.keys() - eps_a.keys(), key=lambda x: eps_b[x]["ord_from"])
    ]
    episodes_removed = [
        {"episode_id": eid, "summary_en": eps_a[eid]["summary_en"]}
        for eid in sorted(eps_a.keys() - eps_b.keys())
    ]

    facts_a, facts_b = a["facts"], b["facts"]
    facts_added = [{"fact_id": fid, "statement_en": facts_b[fid]["statement_en"]} for fid in sorted(facts_b.keys() - facts_a.keys())]
    facts_removed = [{"fact_id": fid, "statement_en": facts_a[fid]["statement_en"]} for fid in sorted(facts_a.keys() - facts_b.keys())]

    ka, kb = a["knowledge"], b["knowledge"]
    knowledge_changed: list[dict[str, Any]] = []
    for kk in sorted(ka.keys() | kb.keys()):
        sa = ka[kk]["stance"] if kk in ka else None
        sb = kb[kk]["stance"] if kk in kb else None
        if sa != sb:
            knowledge_changed.append({"entity_id": kk[0], "fact_id": kk[1], "from": sa, "to": sb})

    ta, tb = a["threads"], b["threads"]
    threads_changed: list[dict[str, Any]] = []
    for tid in sorted(ta.keys() | tb.keys()):
        if ta.get(tid) != tb.get(tid):
            threads_changed.append(
                {
                    "thread_id": tid,
                    "from_status": ta[tid]["status"] if tid in ta else None,
                    "to_status": tb[tid]["status"] if tid in tb else None,
                    "text_en": (tb.get(tid) or ta.get(tid))["text_en"],
                }
            )

    return {
        "from_ord": float(from_ord),
        "to_ord": float(to_ord),
        "clock_from": clock_a["formatted"] if clock_a else None,
        "clock_to": clock_b["formatted"] if clock_b else None,
        "entities_added": entities_added,
        "entities_removed": entities_removed,
        "entities_changed": entities_changed,
        "relations_changed": relations_changed,
        "episodes_added": episodes_added,
        "episodes_removed": episodes_removed,
        "facts_added": facts_added,
        "facts_removed": facts_removed,
        "knowledge_changed": knowledge_changed,
        "threads_changed": threads_changed,
    }
