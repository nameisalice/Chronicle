"""Deterministic STMB Lorebook (NPC Registery & Living World State) importer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from chronicle.core.calendar import CalendarConfig
from chronicle.core.ops import OpEnvelope, slugify_entity_id, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.db.database import Database

_NPC_HEADER_RE = re.compile(r"^###\s+(.+)$", re.MULTILINE)
_ALIASES_PAREN_RE = re.compile(r"\(\s*Aliases?\s*:\s*([^)]+)\)", re.IGNORECASE)
_PDAY_RE = re.compile(r"P-?Day\s*(\d+)", re.IGNORECASE)
_DAY1_RE = re.compile(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)", re.IGNORECASE)


def _clean_md(text: str) -> str:
    return re.sub(r"\*\*(.*?)\*\*", r"\1", text).strip()


def _split_top_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown by '### Heading' into (heading, body) pairs."""
    matches = list(_NPC_HEADER_RE.finditer(markdown))
    sections: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        sections.append((heading, markdown[start:end].strip()))
    return sections


def parse_stmb_npc_registry(markdown: str, cal: CalendarConfig | None = None, current_abs_min: int | None = None) -> list[OpEnvelope]:
    """Deterministically parse STMB 'NPC Registery (STMB SidePrompt)' markdown into Chronicle ops."""
    ops: list[OpEnvelope] = []
    # Cut off trailing CONTINUITY NOTES section if present
    body = re.split(r"^##\s+CONTINUITY NOTES", markdown, flags=re.MULTILINE | re.IGNORECASE)[0]

    for raw_heading, sec_body in _split_top_sections(body):
        aliases: list[str] = []
        alias_m = _ALIASES_PAREN_RE.search(raw_heading)
        heading_no_alias = _ALIASES_PAREN_RE.sub("", raw_heading).strip()
        if alias_m:
            raw_aliases = [a.strip(' "“”') for a in alias_m.group(1).split(",") if a.strip()]
            aliases.extend(raw_aliases)

        # Also extract title in parentheses e.g. "Isolde (Empress Dowager)"
        title_m = re.search(r"\(([^)]+)\)", heading_no_alias)
        canon_name = re.sub(r"\([^)]+\)", "", heading_no_alias).strip()
        if title_m:
            aliases.append(title_m.group(1).strip())
        # Add first-name / stripped-honorific short alias when multi-word
        parts = canon_name.split()
        if len(parts) >= 2 and parts[0].lower() not in ("lady", "lord", "sir", "dr", "doctor", "captain", "princess", "prince"):
            aliases.append(parts[0])
        elif len(parts) >= 2:
            aliases.append(parts[1])

        eid = slugify_entity_id(canon_name, "npc")
        ops.append(
            OpEnvelope(
                op="entity.create",
                entity=eid,
                kind="npc",
                canonical_name=canon_name,
                aliases=list(dict.fromkeys([canon_name, *aliases])),
            )
        )

        # Parse bullet lines: '- Key: Value'
        for line in sec_body.splitlines():
            line = line.strip()
            if not line.startswith("-") or ":" not in line:
                continue
            key_raw, val_raw = line[1:].split(":", 1)
            key = key_raw.strip().lower()
            val = _clean_md(val_raw)
            if not val:
                continue

            if "visual lock" in key:
                if "not yet established" in val.lower() and len(val) < 30:
                    continue
                ops.append(
                    OpEnvelope(
                        op="entity.field.set",
                        entity=eid,
                        path="visual.summary",
                        value=val,
                        lock="hard",
                        layer="base",
                    )
                )
            elif "default attire" in key:
                if "not established" in val.lower() and len(val) < 25:
                    continue
                # Split optional '; temp: ...'
                temp_parts = re.split(r";\s*temp\s*:", val, flags=re.IGNORECASE)
                ops.append(
                    OpEnvelope(
                        op="entity.field.set",
                        entity=eid,
                        path="attire.default",
                        value=temp_parts[0].strip(),
                        lock="hard",
                        layer="base",
                    )
                )
                if len(temp_parts) > 1 and temp_parts[1].strip():
                    ops.append(
                        OpEnvelope(
                            op="entity.field.set",
                            entity=eid,
                            path="attire.temp",
                            value=temp_parts[1].strip(),
                            lock="none",
                            layer="transient",
                            expires_on="scene_change",
                        )
                    )
            elif "role & loc" in key:
                segments = [s.strip() for s in val.split("|")]
                for seg in segments:
                    if seg.lower().startswith("loc:"):
                        loc = seg[4:].strip()
                        ops.append(OpEnvelope(op="tracker.set", key=f"loc.{eid}", value=loc))
                    elif seg.lower().startswith("status:"):
                        status_txt = seg[7:].strip()
                        ops.append(
                            OpEnvelope(
                                op="entity.field.set",
                                entity=eid,
                                path="status.summary",
                                value=status_txt,
                            )
                        )
                        pm = _PDAY_RE.search(status_txt)
                        if pm:
                            p_day = int(pm.group(1))
                            preg_payload: dict[str, Any] = {"p_day": p_day}
                            if current_abs_min is not None:
                                preg_payload["conception_abs_min"] = current_abs_min - p_day * 1440
                            ops.append(
                                OpEnvelope(
                                    op="tracker.set",
                                    key=f"preg.{eid}",
                                    value=preg_payload,
                                )
                            )
                    else:
                        ops.append(
                            OpEnvelope(
                                op="entity.field.set",
                                entity=eid,
                                path="bio.role",
                                value=seg,
                            )
                        )
            elif "persona" in key:
                ops.append(
                    OpEnvelope(
                        op="entity.field.set",
                        entity=eid,
                        path="persona.summary",
                        value=val,
                    )
                )
            elif "hidden from" in key:
                ops.append(
                    OpEnvelope(
                        op="fact.add",
                        statement_en=f"[{canon_name}] {val}",
                        truth="true",
                        secrecy="secret",
                        subjects=[eid],
                        knowers=[eid],
                    )
                )
            elif "knowledge limits" in key:
                for seg_idx, seg in enumerate(val.split("|")):
                    seg = seg.strip()
                    low = seg.lower()
                    if low.startswith("unaware:"):
                        txt = seg[8:].strip()
                        ref = f"new:imp_{eid}_u_{seg_idx}"
                        ops.append(
                            OpEnvelope(
                                op="fact.add",
                                ref=ref,
                                statement_en=txt,
                                truth="true",
                                secrecy="restricted",
                                subjects=[eid],
                                unaware=[eid],
                            )
                        )
                        ops.append(
                            OpEnvelope(
                                op="knowledge.set",
                                entity=eid,
                                fact=ref,
                                stance="unaware",
                                via="import",
                            )
                        )
                    elif low.startswith("knows:"):
                        txt = seg[6:].strip()
                        ref = f"new:imp_{eid}_k_{seg_idx}"
                        ops.append(
                            OpEnvelope(
                                op="fact.add",
                                ref=ref,
                                statement_en=txt,
                                truth="true",
                                secrecy="restricted",
                                subjects=[eid],
                                knowers=[eid],
                            )
                        )
                        ops.append(
                            OpEnvelope(
                                op="knowledge.set",
                                entity=eid,
                                fact=ref,
                                stance="knows",
                                via="import",
                            )
                        )
                    elif low.startswith("suspects:"):
                        txt = seg[9:].strip()
                        ref = f"new:imp_{eid}_s_{seg_idx}"
                        ops.append(
                            OpEnvelope(
                                op="fact.add",
                                ref=ref,
                                statement_en=txt,
                                truth="unknown",
                                secrecy="restricted",
                                subjects=[eid],
                            )
                        )
                        ops.append(
                            OpEnvelope(
                                op="knowledge.set",
                                entity=eid,
                                fact=ref,
                                stance="suspects",
                                via="import",
                            )
                        )
                    elif low.startswith("misled:"):
                        txt = seg[7:].strip()
                        ref = f"new:imp_{eid}_m_{seg_idx}"
                        ops.append(
                            OpEnvelope(
                                op="fact.add",
                                ref=ref,
                                statement_en=txt,
                                truth="false",
                                secrecy="restricted",
                                subjects=[eid],
                            )
                        )
                        ops.append(
                            OpEnvelope(
                                op="knowledge.set",
                                entity=eid,
                                fact=ref,
                                stance="believes_false",
                                via="import",
                            )
                        )
            elif "bonds" in key:
                ops.append(
                    OpEnvelope(
                        op="entity.field.set",
                        entity=eid,
                        path="social.bonds",
                        value=val,
                    )
                )

    return ops


def import_stmb_lorebook(
    db: Database,
    chat_id: str,
    lorebook_data: dict[str, Any],
    *,
    current_abs_min: int | None = None,
) -> dict[str, Any]:
    """Import NPC Registery and Continuity Notes from an STMB/World Info JSON structure."""
    entries = list((lorebook_data.get("entries") or {}).values())
    all_ops: list[OpEnvelope] = []
    matched_entries: list[str] = []

    for entry in entries:
        comment = str(entry.get("comment") or "")
        content = str(entry.get("content") or "")
        if "NPC Registery" in comment or "NPC Registry" in comment:
            matched_entries.append(comment)
            all_ops.extend(parse_stmb_npc_registry(content, current_abs_min=current_abs_min))
        elif "Living World State" in comment:
            matched_entries.append(comment)
            # Extract unresolved threads as open threads
            m_thr = re.search(r"##\s+5\.\s+ACTIVE QUESTS.*?(?=##\s+6\.|$)", content, re.DOTALL | re.IGNORECASE)
            if m_thr:
                for heading, _ in _split_top_sections(m_thr.group(0)):
                    all_ops.append(
                        OpEnvelope(
                            op="thread.upsert",
                            thread_id=slugify_entity_id(heading, "item"),
                            text_en=heading,
                            status="open",
                        )
                    )

    if not all_ops:
        return {"matched_entries": matched_entries, "applied": 0, "entities_created": 0}

    val_res = validate_and_insert_ops(
        db,
        chat_id,
        all_ops,
        source_uid="stmb_import",
        source_hash="stmb_import_v1",
        ord_val=0.0,
        source_kind="import",
        extractor_model="stmb-deterministic-importer",
    )
    reproject_targets(db, chat_id, val_res["affected_targets"])
    ent_count = sum(1 for o in all_ops if o.op == "entity.create")
    lock_count = sum(1 for o in all_ops if o.op == "entity.field.set" and o.lock == "hard")
    preg_count = sum(1 for o in all_ops if o.op == "tracker.set" and o.key.startswith("preg."))
    return {
        "matched_entries": matched_entries,
        "entities_created": ent_count,
        "hard_locked_fields": lock_count,
        "pregnancy_trackers": preg_count,
        "applied": val_res["applied"],
        "sanitized": val_res["sanitized"],
    }


def load_lorebook_file(path: str | Path) -> dict[str, Any]:
    """Read ST World Info / STMB JSON file read-only."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
