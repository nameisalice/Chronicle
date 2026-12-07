"""Continuity Linter (K9): detect calendar weekday drift, visual lock violations, and knowledge leaks."""

from __future__ import annotations

import json
import re
from typing import Any

from chronicle.core.alias import AliasResolver
from chronicle.core.calendar import CalendarConfig, default_generic_calendar, parse_header_datetime
from chronicle.core.embeddings import EmbeddingClient, search_vectors
from chronicle.core.harvester import strip_gfx
from chronicle.core.knowledge import get_entity_knowledge
from chronicle.db.database import Database

_EYE_COLORS: dict[str, tuple[str, ...]] = {
    "blue": ("blue eyes", "azure eyes", "cobalt eyes", "sapphire eyes"),
    "green": ("green eyes", "emerald eyes", "jade eyes"),
    "brown": ("brown eyes", "hazel eyes", "amber eyes"),
    "black": ("black eyes", "dark eyes", "obsidian eyes"),
    "grey": ("grey eyes", "gray eyes", "silver eyes"),
    "red": ("red eyes", "crimson eyes", "scarlet eyes"),
}

_HAIR_COLORS: dict[str, tuple[str, ...]] = {
    "black": ("black hair", "dark hair", "raven hair"),
    "blonde": ("blonde hair", "blond hair", "golden hair"),
    "auburn": ("auburn hair", "red hair", "ginger hair"),
    "brown": ("brown hair", "chestnut hair", "brunette hair"),
    "silver": ("silver hair", "white hair", "grey hair", "gray hair"),
}

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "about", "into", "their",
        "there", "where", "what", "when", "have", "has", "had", "were", "was", "are",
        "not", "but", "you", "she", "her", "his", "him", "they", "them",
        "unaware", "knows", "suspects", "secret", "restricted",
    }
)

_QUOTED_DIALOGUE_RE = re.compile(r'[“"]([^”"\n]{8,300})[”"]')


def _detect_color_family(text_low: str, palette: dict[str, tuple[str, ...]]) -> str | None:
    for fam, phrases in palette.items():
        if any(p in text_low for p in phrases):
            return fam
    return None


def _load_resolver_and_locks(db: Database, chat_id: str) -> tuple[AliasResolver, dict[str, str], dict[str, dict[str, str]]]:
    chat_row = db.read().execute(
        "SELECT narrator_name FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    narrator = chat_row["narrator_name"] if chat_row else ""

    ent_rows = db.read().execute(
        """
        SELECT e.entity_id, e.canonical_name, COALESCE(a.alias_display, e.canonical_name) AS alias_display
        FROM entities e
        LEFT JOIN entity_aliases a ON e.chat_id = a.chat_id AND e.entity_id = a.entity_id
        WHERE e.chat_id=? AND e.active=1
        """,
        (chat_id,),
    ).fetchall()
    resolver = AliasResolver(
        [(r["entity_id"], r["canonical_name"], r["alias_display"]) for r in ent_rows],
        excluded_names=[narrator] if narrator else [],
    )
    names = {r["entity_id"]: r["canonical_name"] for r in ent_rows}

    locks: dict[str, dict[str, str]] = {}
    st_rows = db.read().execute(
        """
        SELECT entity_id, path, value FROM entity_state
        WHERE chat_id=? AND lock='hard' AND path LIKE 'visual.%'
        """,
        (chat_id,),
    ).fetchall()
    for sr in st_rows:
        locks.setdefault(sr["entity_id"], {})[sr["path"]] = str(json.loads(sr["value"]))
    return resolver, names, locks


async def lint_reply(
    db: Database,
    chat_id: str,
    reply_text: str,
    embed_client: EmbeddingClient | None = None,
) -> dict[str, Any]:
    """Check an AI reply for calendar drift, locked visual violations, and knowledge leaks."""
    warnings: list[dict[str, Any]] = []

    chat_row = db.read().execute(
        "SELECT calendar_config FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    cal = (
        CalendarConfig.model_validate(json.loads(chat_row["calendar_config"]))
        if chat_row and chat_row["calendar_config"]
        else default_generic_calendar()
    )

    # 1. Calendar weekday drift check
    hdr = parse_header_datetime(reply_text, cal)
    if hdr and hdr.weekday_drift:
        warnings.append(
            {
                "kind": "calendar_weekday_drift",
                "severity": "warning",
                "message": f"Calendar drift: header says '{hdr.reported_weekday}', canonical day is '{hdr.expected_weekday}'.",
                "snippet": hdr.raw_header[:120],
            }
        )

    clean_text = strip_gfx(reply_text)
    if hdr and clean_text.startswith(hdr.raw_header):
        clean_text = clean_text[len(hdr.raw_header) :].strip()

    resolver, ent_names, locked_visuals = _load_resolver_and_locks(db, chat_id)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean_text) if s.strip()]

    # Track speaker attribution across paragraphs/sentences
    current_actor: str | None = None
    unaware_dialogue_candidates: list[tuple[str, str, str]] = []  # (eid, cname, sentence)

    for sent in sentences:
        scan = resolver.scan_text(sent)
        if scan.entity_ids:
            current_actor = scan.entity_ids[0]
        target_eids = scan.entity_ids if scan.entity_ids else ([current_actor] if current_actor else [])
        sent_low = sent.lower()

        # 2. Locked visual violation check
        for eid in target_eids:
            vis_map = locked_visuals.get(eid)
            if not vis_map:
                continue
            combined_vis = " ".join(vis_map.values()).lower()
            cname = ent_names.get(eid, eid)

            # Eye color mismatch
            locked_eye = _detect_color_family(combined_vis, _EYE_COLORS)
            sent_eye = _detect_color_family(sent_low, _EYE_COLORS)
            if locked_eye and sent_eye and locked_eye != sent_eye:
                warnings.append(
                    {
                        "kind": "visual_lock_violation",
                        "severity": "warning",
                        "entity_id": eid,
                        "canonical_name": cname,
                        "message": f"{cname}: locked {locked_eye} eyes, reply mentions {sent_eye} eyes.",
                        "snippet": sent[:160],
                    }
                )

            # Hair color mismatch
            locked_hair = _detect_color_family(combined_vis, _HAIR_COLORS)
            sent_hair = _detect_color_family(sent_low, _HAIR_COLORS)
            if locked_hair and sent_hair and locked_hair != sent_hair:
                warnings.append(
                    {
                        "kind": "visual_lock_violation",
                        "severity": "warning",
                        "entity_id": eid,
                        "canonical_name": cname,
                        "message": f"{cname}: locked {locked_hair} hair, reply mentions {sent_hair} hair.",
                        "snippet": sent[:160],
                    }
                )

            # Negative visual constraints (no glasses / no freckles)
            if "no glasses" in combined_vis or "no freckles/glasses" in combined_vis:
                if re.search(r"\b(kacamata|berkacamata|glasses|spectacles)\b", sent_low) and not re.search(
                    r"\b(tanpa kacamata|no glasses|without glasses)\b", sent_low
                ):
                    warnings.append(
                        {
                            "kind": "visual_lock_violation",
                            "severity": "warning",
                            "entity_id": eid,
                            "canonical_name": cname,
                            "message": f"{cname}: locked 'no glasses', reply mentions glasses.",
                            "snippet": sent[:160],
                        }
                    )

        # 3. Knowledge leak check on spoken dialogue by unaware NPCs
        quotes = _QUOTED_DIALOGUE_RE.findall(sent)
        if quotes and target_eids:
            speaker_eid = target_eids[0]
            k_items = get_entity_knowledge(db, chat_id, speaker_eid)
            unaware_facts = [
                k for k in k_items if k["stance"] == "unaware" and k["secrecy"] in ("secret", "restricted")
            ]
            if unaware_facts:
                quote_text = " ".join(quotes)
                q_low = quote_text.lower()
                q_tokens = {t for t in re.findall(r"[a-z0-9]{4,}", q_low) if t not in _STOPWORDS}
                cname = ent_names.get(speaker_eid, speaker_eid)

                for uf in unaware_facts:
                    f_tokens = {
                        t
                        for t in re.findall(r"[a-z0-9]{4,}", str(uf["statement_en"]).lower())
                        if t not in _STOPWORDS
                    }
                    overlap = q_tokens & f_tokens
                    if len(overlap) >= 2:
                        warnings.append(
                            {
                                "kind": "possible_knowledge_leak",
                                "severity": "warning",
                                "entity_id": speaker_eid,
                                "canonical_name": cname,
                                "fact_id": uf["fact_id"],
                                "message": f"{cname} is UNAWARE of '{uf['statement_en'][:80]}', but dialogue overlaps ({', '.join(sorted(overlap)[:4])}).",
                                "snippet": quote_text[:160],
                            }
                        )
                    elif embed_client is not None:
                        unaware_dialogue_candidates.append((speaker_eid, cname, quote_text))

    # Optional embedding-based semantic leak detection (catches cross-lingual ID dialogue -> EN fact)
    if embed_client is not None and unaware_dialogue_candidates:
        seen_eids = set()
        for speaker_eid, cname, quote_text in unaware_dialogue_candidates[:4]:
            if (speaker_eid, quote_text) in seen_eids:
                continue
            seen_eids.add((speaker_eid, quote_text))
            k_items = get_entity_knowledge(db, chat_id, speaker_eid)
            unaware_fids = {
                k["fact_id"]: k["statement_en"]
                for k in k_items
                if k["stance"] == "unaware" and k["secrecy"] in ("secret", "restricted")
            }
            if not unaware_fids:
                continue
            try:
                q_vec = await embed_client.embed_query(quote_text)
                if q_vec is not None:
                    hits = search_vectors(db, chat_id, q_vec, item_types=("fact",), top_k=5)
                    for h in hits:
                        if h["ref_id"] in unaware_fids and h["score"] >= 0.72:
                            warnings.append(
                                {
                                    "kind": "possible_knowledge_leak",
                                    "severity": "warning",
                                    "entity_id": speaker_eid,
                                    "canonical_name": cname,
                                    "fact_id": h["ref_id"],
                                    "message": f"{cname} dialogue semantically matches secret fact (sim={h['score']:.2f}): '{unaware_fids[h['ref_id']][:80]}'.",
                                    "snippet": quote_text[:160],
                                }
                            )
            except Exception:
                pass

    # Deduplicate identical warnings
    deduped = []
    seen_keys = set()
    for w in warnings:
        k = (w["kind"], w.get("entity_id", ""), w.get("fact_id", ""), w["message"])
        if k not in seen_keys:
            seen_keys.add(k)
            deduped.append(w)

    return {"ok": len(deduped) == 0, "warnings": deduped}
