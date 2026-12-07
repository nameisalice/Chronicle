"""Layered visual state resolution and hybrid Qwen-0.6B prompt compiler for anima-base."""

from __future__ import annotations

import json
import re
from typing import Any

from chronicle.core.calendar import compute_p_day
from chronicle.core.sanitizer import sanitize_visual_text
from chronicle.db.database import Database

DEFAULT_QUALITY_PREFIX = (
    "masterpiece, best quality, very aesthetic, absurdres, score_9, ultra detailed"
)

DEFAULT_PREGNANCY_STAGE_RULES: list[dict[str, Any]] = [
    {"lt": 90, "tags": []},
    {"gte": 90, "lt": 150, "tags": ["subtle small baby bump"]},
    {"gte": 150, "lt": 220, "tags": ["visible pregnant belly", "baby bump"]},
    {"gte": 220, "tags": ["heavily pregnant", "large round pregnant belly"]},
]


def _merge_layers_for_entity(
    db: Database, chat_id: str, entity_id: str
) -> dict[str, Any]:
    """Merge entity_state rows for visual.* and attire.* with base < persistent < transient."""
    rows = db.read().execute(
        """
        SELECT path, value, lock, layer FROM entity_state
        WHERE chat_id=? AND entity_id=? AND (path LIKE 'visual.%' OR path LIKE 'attire.%')
        """,
        (chat_id, entity_id),
    ).fetchall()

    order = {"base": 1, "persistent": 2, "transient": 3}
    merged: dict[str, dict[str, Any]] = {}
    for r in rows:
        path = str(r["path"])
        layer = str(r["layer"])
        val = json.loads(r["value"])
        prev = merged.get(path)
        if prev is None or order.get(layer, 0) >= order.get(prev["layer"], 0):
            merged[path] = {"value": val, "lock": str(r["lock"]), "layer": layer}
    return merged


def _derived_stage_tags(db: Database, chat_id: str, entity_id: str) -> list[str]:
    """Compute derived visual tags purely from numeric trackers (e.g., P-Day thresholds)."""
    clock_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key='clock'", (chat_id,)
    ).fetchone()
    preg_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id=? AND key=?", (chat_id, f"preg.{entity_id}")
    ).fetchone()
    if not preg_row:
        return []

    preg_val = json.loads(preg_row["value"])
    p_day: int | None = None
    if isinstance(preg_val, dict):
        if "p_day" in preg_val and preg_val["p_day"] is not None:
            p_day = int(preg_val["p_day"])
        if clock_row and preg_val.get("conception_abs_min") is not None:
            clock_abs = int(json.loads(clock_row["value"])["abs_min"])
            p_day = compute_p_day(clock_abs, int(preg_val["conception_abs_min"]))

    if p_day is None:
        return []

    chat_row = db.read().execute(
        "SELECT visual_rules FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    custom_rules = json.loads(chat_row["visual_rules"] or "[]") if chat_row else []
    ranges = (
        custom_rules[0].get("ranges", DEFAULT_PREGNANCY_STAGE_RULES)
        if custom_rules
        else DEFAULT_PREGNANCY_STAGE_RULES
    )

    for rule in ranges:
        gte = rule.get("gte")
        lt = rule.get("lt")
        if (gte is None or p_day >= gte) and (lt is None or p_day < lt):
            return list(rule.get("tags", []))
    return []


_ANATOMY_LEAVES = {
    "nose", "hair", "eyes", "face", "lips", "skin", "scars", "scar",
    "build", "height", "age", "ears", "hands", "beard", "mustache", "brows",
}
_MALE_HINT_RE = re.compile(
    r"\b(?:male|boy|man|men|gentleman|husband|father|brother|pria|laki-laki|suami|ayah|tuan|bapak)\b",
    re.IGNORECASE,
)
_FEMALE_HINT_RE = re.compile(
    r"\b(?:female|girl|woman|women|lady|widow|wife|mother|sister|wanita|perempuan|janda|istri|ibu|nyonya|nona)\b",
    re.IGNORECASE,
)


def _infer_character_gender(db: Database, chat_id: str, entity_id: str) -> str:
    rows = db.read().execute(
        "SELECT value FROM entity_state WHERE chat_id=? AND entity_id=? AND (path LIKE 'bio.%' OR path LIKE 'persona.%' OR path LIKE 'visual.%')",
        (chat_id, entity_id),
    ).fetchall()
    blob = " ".join(str(r["value"]) for r in rows)
    male_hits = len(_MALE_HINT_RE.findall(blob))
    female_hits = len(_FEMALE_HINT_RE.findall(blob))
    if male_hits > 0 and female_hits == 0:
        return "male"
    return "female"


def _format_visual_segment(path: str, clean_val: str) -> str:
    trimmed = re.sub(r"[.,;\s]+$", "", clean_val).strip()
    if not trimmed:
        return ""
    leaf = path.rsplit(".", 1)[-1].strip().lower()
    if leaf in _ANATOMY_LEAVES and not re.search(rf"\b{re.escape(leaf)}\b", trimmed, re.IGNORECASE):
        lowered = trimmed[0].lower() + trimmed[1:] if len(trimmed) > 1 else trimmed.lower()
        return f"{leaf}: {lowered}"
    return trimmed


def _guess_count_tag(entities_info: list[dict[str, Any]]) -> str:
    char_infos = [i for i in entities_info if i.get("kind", "npc") in ("npc", "user")]
    if not char_infos:
        return ""
    girls = 0
    boys = 0
    for info in char_infos:
        g = str(info.get("gender", "female")).lower()
        if g in ("male", "boy", "man", "m"):
            boys += 1
        else:
            girls += 1
    parts = []
    if girls == 1:
        parts.append("1girl")
    elif girls > 1:
        parts.append(f"{girls}girls")
    if boys == 1:
        parts.append("1boy")
    elif boys > 1:
        parts.append(f"{boys}boys")
    return ", ".join(parts)


def compile_visual_prompt(
    db: Database,
    chat_id: str,
    entity_ids: list[str],
    *,
    quality_prefix: str = DEFAULT_QUALITY_PREFIX,
    scene_tags: str = "",
) -> dict[str, Any]:
    """Compile locked visual.* + attire.* + derived stage tags into hybrid Qwen-0.6B prompt."""
    compiled_entities: list[dict[str, Any]] = []
    clauses: list[str] = []
    neg_terms: list[str] = ["lowres", "bad anatomy", "worst quality", "low quality"]

    for eid in entity_ids:
        ent_row = db.read().execute(
            "SELECT canonical_name, version, kind FROM entities WHERE chat_id=? AND entity_id=?",
            (chat_id, eid),
        ).fetchone()
        name = str(ent_row["canonical_name"]) if ent_row else eid
        version = int(ent_row["version"]) if ent_row else 1
        kind = str(ent_row["kind"]) if ent_row else "npc"

        merged = _merge_layers_for_entity(db, chat_id, eid)

        # Pull strictly from visual.* and attire.*, passing through sanitizer defensively
        vis_parts: list[str] = []
        attire_parts: list[str] = []
        gender = ""
        body_type = ""

        for path, meta in sorted(merged.items()):
            raw_val = str(meta["value"]).strip()
            if not raw_val or "not yet established" in raw_val.lower() or "not established" in raw_val.lower():
                continue
            san = sanitize_visual_text(raw_val)
            clean_val = re.sub(r"[.,;\s]+$", "", san.clean_value).strip()
            if not clean_val:
                continue
            if path == "visual.gender":
                gender = clean_val
            elif path == "visual.body_type":
                body_type = clean_val
                vis_parts.append(clean_val)
            elif path.startswith("visual."):
                seg = _format_visual_segment(path, clean_val)
                if seg:
                    vis_parts.append(seg)
            elif path.startswith("attire."):
                attire_parts.append(clean_val)

        if kind in ("npc", "user"):
            if not gender:
                gender = _infer_character_gender(db, chat_id, eid)
            derived_tags = _derived_stage_tags(db, chat_id, eid)
            if not derived_tags and body_type.lower() in ("slim", "slender", "lean", "petite", "athletic"):
                for neg in ("fat", "chubby", "plump", "pregnant"):
                    if neg not in neg_terms:
                        neg_terms.append(neg)
            appearance_str = ", ".join(vis_parts)
            attire_str = ", ".join(attire_parts)
            stage_str = ", ".join(derived_tags)

            noun = "man" if gender.lower() in ("male", "boy", "man", "m") else "woman"
            sentence = f"{name} is a {noun}"
            if appearance_str:
                sentence += f" with {appearance_str}"
            if stage_str:
                sentence += f", {stage_str}"
            if attire_str:
                sentence += f", wearing {attire_str}"
            sentence = sentence.rstrip(".") + "."
        else:
            derived_tags = []
            appearance_str = ", ".join([*vis_parts, *attire_parts])
            attire_str = ", ".join(attire_parts)
            sentence = f"{name}, {appearance_str}." if appearance_str else f"{name}."

        clauses.append(sentence)
        compiled_entities.append(
            {
                "entity_id": eid,
                "canonical_name": name,
                "kind": kind,
                "version": version,
                "gender": gender or "neutral",
                "visual_str": appearance_str,
                "attire_str": attire_str,
                "derived_tags": derived_tags,
                "sentence": sentence,
            }
        )

    count_tag = _guess_count_tag(compiled_entities)
    positive_parts = [p for p in [quality_prefix.strip(), count_tag, *clauses, scene_tags.strip()] if p]
    if len(positive_parts) >= 2 and count_tag:
        positive = ", ".join(positive_parts[:2])
        if len(positive_parts) > 2:
            positive += ", " + " ".join(positive_parts[2:])
    elif len(positive_parts) > 1:
        positive = positive_parts[0] + ", " + " ".join(positive_parts[1:])
    else:
        positive = positive_parts[0] if positive_parts else ""

    return {
        "positive": positive.strip(),
        "negative": ", ".join(neg_terms),
        "entities": compiled_entities,
    }


_QUALITY_TOKENS = (
    "masterpiece",
    "best quality",
    "very aesthetic",
    "absurdres",
    "score_9",
    "ultra detailed",
    "highres",
    "highly detailed",
)
_COUNT_TAG_RE = re.compile(r"^\d+(?:girl|girls|boy|boys)$", re.IGNORECASE)


def rewrite_image_tag_prompt(
    db: Database,
    chat_id: str,
    raw_prompt: str,
    resolver: Any,
) -> dict[str, Any]:
    """Rewrite an LLM-emitted <pic>/<image> prompt by injecting locked visual identities and sanitizing RP words."""
    san = sanitize_visual_text(raw_prompt)
    cleaned_raw = san.clean_value or raw_prompt
    scan = resolver.scan_text(raw_prompt)
    entity_ids = scan.entity_ids

    if not entity_ids:
        return {
            "rewritten": cleaned_raw,
            "negative": "lowres, bad anatomy, worst quality, low quality",
            "entities": [],
            "changed": cleaned_raw != raw_prompt,
        }

    compiled = compile_visual_prompt(db, chat_id, entity_ids, quality_prefix="", scene_tags="")
    # Preserve existing quality tags at front; strip count tags & raw entity names replaced by locked sentences
    tokens = [t.strip() for t in re.split(r",", cleaned_raw) if t.strip()]
    quality_kept: list[str] = []
    scene_kept: list[str] = []

    locked_names_low = {c["canonical_name"].lower() for c in compiled["entities"]}
    for tok in tokens:
        tlow = tok.lower()
        if any(q in tlow for q in _QUALITY_TOKENS):
            quality_kept.append(tok)
        elif _COUNT_TAG_RE.match(tlow):
            continue
        elif tlow in locked_names_low:
            continue
        else:
            scene_kept.append(tok)

    prefix = ", ".join(quality_kept) if quality_kept else DEFAULT_QUALITY_PREFIX
    scene_str = ", ".join(scene_kept)
    full = compile_visual_prompt(
        db,
        chat_id,
        entity_ids,
        quality_prefix=prefix,
        scene_tags=scene_str,
    )
    return {
        "rewritten": full["positive"],
        "negative": full["negative"],
        "entities": entity_ids,
        "changed": True,
    }
