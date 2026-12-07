"""Hierarchical Memory Consolidation (Episode -> Arc -> Saga), non-destructive."""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable

from chronicle.core.projector import normalize_search_text
from chronicle.db.database import Database, utc_now_iso


def _row_to_consolidation(r: Any) -> dict[str, Any]:
    return {
        "consolidation_id": str(r["consolidation_id"]),
        "level": str(r["level"]),
        "title": str(r["title"]),
        "summary_en": str(r["summary_en"]),
        "keywords": str(r["keywords"] or ""),
        "ord_from": float(r["ord_from"]),
        "ord_to": float(r["ord_to"]),
        "ig_time_from": str(r["ig_time_from"] or ""),
        "ig_time_to": str(r["ig_time_to"] or ""),
        "child_ids": json.loads(r["child_ids"] or "[]"),
        "entities": json.loads(r["entities"] or "[]"),
        "status": str(r["status"]),
        "created_at": str(r["created_at"]),
    }


def list_consolidations(db: Database, chat_id: str) -> dict[str, Any]:
    """Return active Arcs, Sagas, and uncovered item counts for a chat."""
    conn = db.read()
    rows = conn.execute(
        """
        SELECT * FROM consolidations
        WHERE chat_id=? AND status='active'
        ORDER BY ord_from ASC, consolidation_id ASC
        """,
        (chat_id,),
    ).fetchall()
    arcs = [_row_to_consolidation(r) for r in rows if r["level"] == "arc"]
    sagas = [_row_to_consolidation(r) for r in rows if r["level"] == "saga"]

    covered_ep_ids = {cid for a in arcs for cid in a["child_ids"]}
    covered_arc_ids = {cid for s in sagas for cid in s["child_ids"]}

    ep_rows = conn.execute(
        "SELECT episode_id FROM episodes WHERE chat_id=? AND status='active'",
        (chat_id,),
    ).fetchall()
    uncovered_episodes = sum(1 for r in ep_rows if str(r["episode_id"]) not in covered_ep_ids)
    uncovered_arcs = sum(1 for a in arcs if a["consolidation_id"] not in covered_arc_ids)

    return {
        "arcs": arcs,
        "sagas": sagas,
        "uncovered_episodes": uncovered_episodes,
        "uncovered_arcs": uncovered_arcs,
    }


def _synthesize_deterministic_arc(
    batch: list[dict[str, Any]],
    arc_num: int,
    ent_names: dict[str, str],
) -> tuple[str, str, str, list[str]]:
    sorted_by_imp = sorted(batch, key=lambda e: (-int(e["importance"]), float(e["ord_from"])))
    highlights = []
    seen_sums: set[str] = set()
    # Keep first, top important beats, and final beat in chronological order
    picked = {batch[0]["episode_id"], batch[-1]["episode_id"]}
    for item in sorted_by_imp[:3]:
        picked.add(item["episode_id"])

    for ep in batch:
        if ep["episode_id"] in picked:
            s = str(ep["summary_en"]).strip().rstrip(".")
            if s and s.lower() not in seen_sums:
                seen_sums.add(s.lower())
                highlights.append(s)

    summary_en = ". ".join(highlights[:4])
    if summary_en:
        summary_en += "."

    ent_counts: dict[str, int] = {}
    kw_seen: list[str] = []
    kw_low: set[str] = set()
    locs: list[str] = []
    for ep in batch:
        for eid in json.loads(ep["entities"] or "[]"):
            ent_counts[eid] = ent_counts.get(eid, 0) + 1
        loc = str(ep["location_id"] or "").strip()
        if loc and loc not in locs:
            locs.append(loc)
        for k in str(ep["keywords"] or "").split(","):
            clean_k = k.strip()
            if clean_k and clean_k.lower() not in kw_low:
                kw_low.add(clean_k.lower())
                kw_seen.append(clean_k)

    top_ents = [k for k, _ in sorted(ent_counts.items(), key=lambda kv: -kv[1])[:8]]
    lead_names = [ent_names.get(e, e) for e in top_ents[:2]]
    loc_hint = locs[0] if locs else (batch[0]["ig_time"] or f"Msgs {int(batch[0]['ord_from'])}-{int(batch[-1]['ord_to'])}")
    if lead_names:
        title = f"Arc {arc_num}: {', '.join(lead_names)} — {loc_hint}"
    else:
        title = f"Arc {arc_num}: {loc_hint}"
    return title[:96], summary_en, ", ".join(kw_seen[:14]), top_ents


def _synthesize_deterministic_saga(
    batch: list[dict[str, Any]],
    saga_num: int,
) -> tuple[str, str, str, list[str]]:
    first_t = batch[0]["ig_time_from"] or f"ord {int(batch[0]['ord_from'])}"
    last_t = batch[-1]["ig_time_to"] or f"ord {int(batch[-1]['ord_to'])}"
    title = f"Saga {saga_num}: {first_t} → {last_t}"[:96]
    parts = [str(a["title"]).strip() + ": " + str(a["summary_en"]).strip() for a in batch[:4]]
    summary_en = " | ".join(parts)[:680]

    ents: list[str] = []
    kw_seen: list[str] = []
    kw_low: set[str] = set()
    for a in batch:
        for eid in a["entities"]:
            if eid not in ents:
                ents.append(eid)
        for k in str(a["keywords"] or "").split(","):
            ck = k.strip()
            if ck and ck.lower() not in kw_low:
                kw_low.add(ck.lower())
                kw_seen.append(ck)
    return title, summary_en, ", ".join(kw_seen[:16]), ents[:10]


def _index_consolidation_fts(conn, chat_id: str, cid: str, title: str, summary_en: str, keywords: str, entities: list[str]) -> None:
    conn.execute(
        "DELETE FROM consolidations_fts WHERE chat_id=? AND consolidation_id=?",
        (chat_id, cid),
    )
    raw = " ".join([title, summary_en, keywords, " ".join(entities)])
    conn.execute(
        "INSERT INTO consolidations_fts (consolidation_id, chat_id, fts_text) VALUES (?, ?, ?)",
        (cid, chat_id, normalize_search_text(raw)),
    )


def consolidate_chat(
    db: Database,
    chat_id: str,
    *,
    episodes_per_arc: int = 8,
    arcs_per_saga: int = 4,
    min_episodes: int = 4,
    llm_summarize_fn: Callable[[str, list[dict[str, Any]]], tuple[str, str] | None] | None = None,
) -> dict[str, Any]:
    """Non-destructively roll up uncovered episodes into Arcs, and uncovered Arcs into Sagas."""
    ep_batch_sz = max(2, int(episodes_per_arc))
    arc_batch_sz = max(2, int(arcs_per_saga))
    min_ep = max(2, min(ep_batch_sz, int(min_episodes)))

    snap = list_consolidations(db, chat_id)
    covered_eps = {cid for a in snap["arcs"] for cid in a["child_ids"]}
    ent_names = {
        str(r["entity_id"]): str(r["canonical_name"])
        for r in db.read()
        .execute("SELECT entity_id, canonical_name FROM entities WHERE chat_id=?", (chat_id,))
        .fetchall()
    }

    uncovered_ep_rows = [
        dict(r)
        for r in db.read()
        .execute(
            "SELECT * FROM episodes WHERE chat_id=? AND status='active' ORDER BY ord_from ASC, episode_id ASC",
            (chat_id,),
        )
        .fetchall()
        if str(r["episode_id"]) not in covered_eps
    ]

    created_arcs: list[dict[str, Any]] = []
    arc_counter = len(snap["arcs"])
    now = utc_now_iso()

    with db.transaction() as conn:
        for idx in range(0, len(uncovered_ep_rows), ep_batch_sz):
            batch = uncovered_ep_rows[idx : idx + ep_batch_sz]
            if len(batch) < min_ep:
                break
            arc_counter += 1
            title, summary_en, keywords, top_ents = _synthesize_deterministic_arc(
                batch, arc_counter, ent_names
            )
            if llm_summarize_fn is not None:
                try:
                    llm_out = llm_summarize_fn("arc", batch)
                    if llm_out and llm_out[1].strip():
                        title = llm_out[0].strip() or title
                        summary_en = llm_out[1].strip()
                except Exception:
                    pass

            cid = f"arc_{uuid.uuid4().hex[:10]}"
            ord_from = min(float(e["ord_from"]) for e in batch)
            ord_to = max(float(e["ord_to"]) for e in batch)
            ig_from = next((str(e["ig_time"]) for e in batch if e["ig_time"]), "")
            ig_to = next((str(e["ig_time"]) for e in reversed(batch) if e["ig_time"]), "")
            child_ids = [str(e["episode_id"]) for e in batch]

            conn.execute(
                """
                INSERT INTO consolidations (
                    consolidation_id, chat_id, level, title, summary_en, keywords,
                    ord_from, ord_to, ig_time_from, ig_time_to, child_ids, entities, status, created_at
                ) VALUES (?, ?, 'arc', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    cid,
                    chat_id,
                    title,
                    summary_en,
                    keywords,
                    ord_from,
                    ord_to,
                    ig_from,
                    ig_to,
                    json.dumps(child_ids),
                    json.dumps(top_ents),
                    now,
                ),
            )
            _index_consolidation_fts(conn, chat_id, cid, title, summary_en, keywords, top_ents)
            created_arcs.append(
                {
                    "consolidation_id": cid,
                    "level": "arc",
                    "title": title,
                    "summary_en": summary_en,
                    "keywords": keywords,
                    "ord_from": ord_from,
                    "ord_to": ord_to,
                    "ig_time_from": ig_from,
                    "ig_time_to": ig_to,
                    "child_ids": child_ids,
                    "entities": top_ents,
                    "status": "active",
                    "created_at": now,
                }
            )

        # Roll up uncovered Arcs into Sagas
        all_arcs = [*snap["arcs"], *created_arcs]
        covered_arcs = {cid for s in snap["sagas"] for cid in s["child_ids"]}
        uncovered_arc_list = [a for a in all_arcs if a["consolidation_id"] not in covered_arcs]
        created_sagas: list[dict[str, Any]] = []
        saga_counter = len(snap["sagas"])

        for idx in range(0, len(uncovered_arc_list), arc_batch_sz):
            batch = uncovered_arc_list[idx : idx + arc_batch_sz]
            if len(batch) < arc_batch_sz:
                break
            saga_counter += 1
            title, summary_en, keywords, ents = _synthesize_deterministic_saga(batch, saga_counter)
            if llm_summarize_fn is not None:
                try:
                    llm_out = llm_summarize_fn("saga", batch)
                    if llm_out and llm_out[1].strip():
                        title = llm_out[0].strip() or title
                        summary_en = llm_out[1].strip()
                except Exception:
                    pass

            sid = f"saga_{uuid.uuid4().hex[:10]}"
            ord_from = min(float(a["ord_from"]) for a in batch)
            ord_to = max(float(a["ord_to"]) for a in batch)
            ig_from = next((str(a["ig_time_from"]) for a in batch if a["ig_time_from"]), "")
            ig_to = next((str(a["ig_time_to"]) for a in reversed(batch) if a["ig_time_to"]), "")
            child_ids = [str(a["consolidation_id"]) for a in batch]

            conn.execute(
                """
                INSERT INTO consolidations (
                    consolidation_id, chat_id, level, title, summary_en, keywords,
                    ord_from, ord_to, ig_time_from, ig_time_to, child_ids, entities, status, created_at
                ) VALUES (?, ?, 'saga', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
                """,
                (
                    sid,
                    chat_id,
                    title,
                    summary_en,
                    keywords,
                    ord_from,
                    ord_to,
                    ig_from,
                    ig_to,
                    json.dumps(child_ids),
                    json.dumps(ents),
                    now,
                ),
            )
            _index_consolidation_fts(conn, chat_id, sid, title, summary_en, keywords, ents)
            created_sagas.append({"consolidation_id": sid, "title": title})

        conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))

    after = list_consolidations(db, chat_id)
    return {
        "ok": True,
        "arcs_created": len(created_arcs),
        "sagas_created": len(created_sagas),
        **after,
    }


def update_consolidation(
    db: Database,
    chat_id: str,
    consolidation_id: str,
    *,
    title: str | None = None,
    summary_en: str | None = None,
    keywords: str | None = None,
) -> dict[str, Any]:
    """Edit title, summary, or keywords of an Arc/Saga and refresh its FTS index."""
    row = db.read().execute(
        "SELECT * FROM consolidations WHERE chat_id=? AND consolidation_id=?",
        (chat_id, consolidation_id),
    ).fetchone()
    if not row:
        raise KeyError(f"Consolidation '{consolidation_id}' not found")

    new_title = title.strip() if title is not None else str(row["title"])
    new_sum = summary_en.strip() if summary_en is not None else str(row["summary_en"])
    new_kw = keywords.strip() if keywords is not None else str(row["keywords"] or "")
    ents = json.loads(row["entities"] or "[]")

    with db.transaction() as conn:
        conn.execute(
            """
            UPDATE consolidations SET title=?, summary_en=?, keywords=?
            WHERE chat_id=? AND consolidation_id=?
            """,
            (new_title, new_sum, new_kw, chat_id, consolidation_id),
        )
        _index_consolidation_fts(conn, chat_id, consolidation_id, new_title, new_sum, new_kw, ents)
        conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))

    updated = db.read().execute(
        "SELECT * FROM consolidations WHERE chat_id=? AND consolidation_id=?",
        (chat_id, consolidation_id),
    ).fetchone()
    return _row_to_consolidation(updated)


def delete_consolidation(db: Database, chat_id: str, consolidation_id: str) -> dict[str, Any]:
    """Delete an Arc/Saga without affecting underlying raw episodes."""
    with db.transaction() as conn:
        res = conn.execute(
            "DELETE FROM consolidations WHERE chat_id=? AND consolidation_id=?",
            (chat_id, consolidation_id),
        )
        if res.rowcount == 0:
            raise KeyError(f"Consolidation '{consolidation_id}' not found")
        conn.execute(
            "DELETE FROM consolidations_fts WHERE chat_id=? AND consolidation_id=?",
            (chat_id, consolidation_id),
        )
        conn.execute("DELETE FROM retrieval_cache WHERE chat_id=?", (chat_id,))
    return {"deleted": True, "consolidation_id": consolidation_id}


def search_consolidations(
    db: Database,
    chat_id: str,
    query_text: str,
    active_cast: set[str],
    ord_cutoff: float,
    *,
    limit: int = 2,
    prefer_high_level: bool = False,
) -> list[dict[str, Any]]:
    """Find relevant Arc/Saga summaries for recap or sparse-budget background retrieval."""
    rows = db.read().execute(
        """
        SELECT * FROM consolidations
        WHERE chat_id=? AND status='active' AND ord_from < ?
        ORDER BY ord_to DESC
        """,
        (chat_id, ord_cutoff),
    ).fetchall()
    if not rows:
        return []

    fts_ranks: dict[str, int] = {}
    q_stem = normalize_search_text(query_text)
    q_tokens = [t for t in dict.fromkeys(q_stem.split()) if len(t) >= 3][:10]
    if q_tokens:
        fts_query = " OR ".join(f'"{t}"' for t in q_tokens)
        try:
            f_rows = db.read().execute(
                """
                SELECT consolidation_id, bm25(consolidations_fts) AS rank_score
                FROM consolidations_fts
                WHERE chat_id=? AND consolidations_fts MATCH ?
                ORDER BY rank_score ASC LIMIT 10
                """,
                (chat_id, fts_query),
            ).fetchall()
            for idx, fr in enumerate(f_rows, start=1):
                fts_ranks[str(fr["consolidation_id"])] = idx
        except Exception:
            pass

    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        item = _row_to_consolidation(r)
        cid = item["consolidation_id"]
        c_ents = set(item["entities"])
        cast_ov = len(c_ents & active_cast) / max(1, len(active_cast)) if active_cast else 0.0
        fts_score = (1.0 / (10.0 + fts_ranks[cid])) if cid in fts_ranks else 0.0
        lvl_bonus = 0.25 if (prefer_high_level and item["level"] == "saga") else (0.1 if prefer_high_level else 0.0)
        total = fts_score * 3.0 + cast_ov * 0.6 + lvl_bonus
        if prefer_high_level or fts_score > 0.0 or cast_ov > 0.0:
            scored.append((total, item))

    scored.sort(key=lambda x: (-x[0], -x[1]["ord_to"]))
    return [item for _, item in scored[:limit]]
