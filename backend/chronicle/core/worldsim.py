"""Off-screen World Simulation: opt-in NPC/faction agendas with daily tick budget."""

from __future__ import annotations

import json
import uuid
from typing import Any

from chronicle.core.manifest import ensure_chat
from chronicle.core.ops import OpEnvelope
from chronicle.core.studio import build_trackers_snapshot, commit_manual_ops
from chronicle.db.database import Database, utc_now_iso


def _agenda_to_dict(r: Any, ent_names: dict[str, str] | None = None) -> dict[str, Any]:
    eid = str(r["entity_id"])
    return {
        "agenda_id": str(r["agenda_id"]),
        "entity_id": eid,
        "entity_name": (ent_names or {}).get(eid, eid),
        "goal": str(r["goal"]),
        "current_step": str(r["current_step"] or ""),
        "progress": int(r["progress"]),
        "target_steps": int(r["target_steps"]),
        "cadence_days": int(r["cadence_days"]),
        "last_tick_day": r["last_tick_day"],
        "active": bool(r["active"]),
        "auto_apply": bool(r["auto_apply"]),
        "created_at": str(r["created_at"]),
        "updated_at": str(r["updated_at"]),
    }


def _sim_log_to_dict(r: Any, ent_names: dict[str, str] | None = None) -> dict[str, Any]:
    eid = str(r["entity_id"])
    return {
        "sim_id": int(r["sim_id"]),
        "agenda_id": str(r["agenda_id"]),
        "entity_id": eid,
        "entity_name": (ent_names or {}).get(eid, eid),
        "day_index": int(r["day_index"]),
        "ig_time": str(r["ig_time"] or ""),
        "summary_en": str(r["summary_en"]),
        "applied_op_ids": json.loads(r["applied_op_ids"] or "[]"),
        "status": str(r["status"]),
        "created_at": str(r["created_at"]),
    }


def list_worldsim(db: Database, chat_id: str) -> dict[str, Any]:
    """Return current day, clock, agendas, and simulation log for a chat."""
    snap = build_trackers_snapshot(db, chat_id)
    clock = snap["clock"]
    current_day = int(clock["day_index"]) if clock and clock.get("day_index") is not None else 1

    conn = db.read()
    ent_names = {
        str(r["entity_id"]): str(r["canonical_name"])
        for r in conn.execute(
            "SELECT entity_id, canonical_name FROM entities WHERE chat_id=?", (chat_id,)
        ).fetchall()
    }
    ag_rows = conn.execute(
        "SELECT * FROM world_agendas WHERE chat_id=? ORDER BY active DESC, updated_at DESC",
        (chat_id,),
    ).fetchall()
    log_rows = conn.execute(
        "SELECT * FROM world_sim_log WHERE chat_id=? ORDER BY sim_id DESC LIMIT 60",
        (chat_id,),
    ).fetchall()
    return {
        "current_day": current_day,
        "clock": clock,
        "agendas": [_agenda_to_dict(r, ent_names) for r in ag_rows],
        "log": [_sim_log_to_dict(r, ent_names) for r in log_rows],
    }


def create_agenda(
    db: Database,
    chat_id: str,
    *,
    entity_id: str,
    goal: str,
    current_step: str = "",
    target_steps: int = 3,
    cadence_days: int = 1,
    auto_apply: bool = False,
) -> dict[str, Any]:
    """Register an opt-in off-screen NPC or faction agenda."""
    ensure_chat(db, chat_id)
    aid = f"ag_{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO world_agendas (
                agenda_id, chat_id, entity_id, goal, current_step, progress,
                target_steps, cadence_days, last_tick_day, active, auto_apply,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, NULL, 1, ?, ?, ?)
            """,
            (
                aid,
                chat_id,
                entity_id.strip(),
                goal.strip(),
                current_step.strip(),
                max(1, min(20, int(target_steps))),
                max(1, min(30, int(cadence_days))),
                1 if auto_apply else 0,
                now,
                now,
            ),
        )
    row = db.read().execute(
        "SELECT * FROM world_agendas WHERE chat_id=? AND agenda_id=?", (chat_id, aid)
    ).fetchone()
    return _agenda_to_dict(row)


def update_agenda(
    db: Database,
    chat_id: str,
    agenda_id: str,
    *,
    goal: str | None = None,
    current_step: str | None = None,
    target_steps: int | None = None,
    cadence_days: int | None = None,
    active: bool | None = None,
    auto_apply: bool | None = None,
) -> dict[str, Any]:
    """Update an existing off-screen agenda."""
    row = db.read().execute(
        "SELECT * FROM world_agendas WHERE chat_id=? AND agenda_id=?",
        (chat_id, agenda_id),
    ).fetchone()
    if not row:
        raise KeyError(f"Agenda '{agenda_id}' not found")

    with db.transaction() as conn:
        conn.execute(
            """
            UPDATE world_agendas SET
                goal=?, current_step=?, target_steps=?, cadence_days=?,
                active=?, auto_apply=?, updated_at=?
            WHERE chat_id=? AND agenda_id=?
            """,
            (
                goal.strip() if goal is not None else str(row["goal"]),
                current_step.strip() if current_step is not None else str(row["current_step"]),
                max(1, min(20, int(target_steps))) if target_steps is not None else int(row["target_steps"]),
                max(1, min(30, int(cadence_days))) if cadence_days is not None else int(row["cadence_days"]),
                (1 if active else 0) if active is not None else int(row["active"]),
                (1 if auto_apply else 0) if auto_apply is not None else int(row["auto_apply"]),
                utc_now_iso(),
                chat_id,
                agenda_id,
            ),
        )
    updated = db.read().execute(
        "SELECT * FROM world_agendas WHERE chat_id=? AND agenda_id=?", (chat_id, agenda_id)
    ).fetchone()
    return _agenda_to_dict(updated)


def delete_agenda(db: Database, chat_id: str, agenda_id: str) -> dict[str, Any]:
    """Delete an off-screen agenda."""
    with db.transaction() as conn:
        res = conn.execute(
            "DELETE FROM world_agendas WHERE chat_id=? AND agenda_id=?",
            (chat_id, agenda_id),
        )
        if res.rowcount == 0:
            raise KeyError(f"Agenda '{agenda_id}' not found")
    return {"deleted": True, "agenda_id": agenda_id}


def apply_sim_event(db: Database, chat_id: str, sim_id: int) -> dict[str, Any]:
    """Commit a proposed off-screen sim event as a private episode witnessed only by its actor."""
    row = db.read().execute(
        "SELECT * FROM world_sim_log WHERE chat_id=? AND sim_id=?",
        (chat_id, sim_id),
    ).fetchone()
    if not row:
        raise KeyError(f"Simulation event #{sim_id} not found")
    if row["status"] == "applied":
        raise ValueError(f"Simulation event #{sim_id} is already applied")

    eid = str(row["entity_id"])
    aid = str(row["agenda_id"])
    day_idx = int(row["day_index"])
    op = OpEnvelope(
        op="episode.add",
        episode_id=f"ep_sim_{sim_id}",
        ig_time=str(row["ig_time"] or ""),
        summary_en=str(row["summary_en"]),
        keywords="off-screen agenda",
        entities=[eid],
        witnesses=[eid],
        visibility="private",
        importance=3,
    )
    res = commit_manual_ops(db, chat_id, [op], source_uid="world_sim")

    now = utc_now_iso()
    with db.transaction() as conn:
        conn.execute(
            "UPDATE world_sim_log SET status='applied', applied_op_ids=? WHERE chat_id=? AND sim_id=?",
            (json.dumps(res["op_ids"]), chat_id, sim_id),
        )
        conn.execute(
            """
            UPDATE world_agendas SET
                progress = MIN(target_steps, progress + 1),
                last_tick_day = ?,
                updated_at = ?
            WHERE chat_id=? AND agenda_id=?
            """,
            (day_idx, now, chat_id, aid),
        )

    updated = db.read().execute(
        "SELECT * FROM world_sim_log WHERE chat_id=? AND sim_id=?", (chat_id, sim_id)
    ).fetchone()
    return {"ok": True, "event": _sim_log_to_dict(updated), "applied_ops": res["applied"]}


def dismiss_sim_event(db: Database, chat_id: str, sim_id: int) -> dict[str, Any]:
    """Dismiss a proposed off-screen simulation event."""
    with db.transaction() as conn:
        res = conn.execute(
            "UPDATE world_sim_log SET status='dismissed' WHERE chat_id=? AND sim_id=? AND status='proposed'",
            (chat_id, sim_id),
        )
        if res.rowcount == 0:
            raise KeyError(f"Proposed simulation event #{sim_id} not found")
    return {"dismissed": True, "sim_id": sim_id}


def tick_world_simulation(
    db: Database,
    chat_id: str,
    *,
    max_ticks_per_day: int = 3,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Advance eligible off-screen agendas respecting daily tick budget."""
    snap = build_trackers_snapshot(db, chat_id)
    clock = snap["clock"]
    current_day = int(clock["day_index"]) if clock and clock.get("day_index") is not None else 1
    ig_time = str(clock["iso_ig"]) if clock and clock.get("iso_ig") else f"Day {current_day}"

    conn = db.read()
    already_today = int(
        conn.execute(
            "SELECT COUNT(*) FROM world_sim_log WHERE chat_id=? AND day_index=? AND status != 'dismissed'",
            (chat_id, current_day),
        ).fetchone()[0]
    )
    budget_left = max(0, int(max_ticks_per_day) - already_today)

    if budget_left == 0:
        return {
            "current_day": current_day,
            "budget_left": 0,
            "generated": [],
            **list_worldsim(db, chat_id),
        }

    ent_names = {
        str(r["entity_id"]): str(r["canonical_name"])
        for r in conn.execute(
            "SELECT entity_id, canonical_name FROM entities WHERE chat_id=?", (chat_id,)
        ).fetchall()
    }
    ag_rows = conn.execute(
        """
        SELECT * FROM world_agendas
        WHERE chat_id=? AND active=1 AND progress < target_steps
          AND (last_tick_day IS NULL OR (? - last_tick_day) >= cadence_days)
        ORDER BY progress ASC, created_at ASC
        LIMIT ?
        """,
        (chat_id, current_day, budget_left),
    ).fetchall()

    generated: list[dict[str, Any]] = []
    now = utc_now_iso()

    for ag in ag_rows:
        aid = str(ag["agenda_id"])
        eid = str(ag["entity_id"])
        ent_name = ent_names.get(eid, eid)
        next_p = int(ag["progress"]) + 1
        tgt = int(ag["target_steps"])
        step_note = f" ({ag['current_step']})" if ag["current_step"] else ""
        summary_en = (
            f"[Off-screen] {ent_name} advanced goal '{ag['goal']}'{step_note} "
            f"(stage {next_p}/{tgt})."
        )
        if dry_run:
            generated.append(
                {
                    "agenda_id": aid,
                    "entity_id": eid,
                    "entity_name": ent_name,
                    "day_index": current_day,
                    "ig_time": ig_time,
                    "summary_en": summary_en,
                    "status": "preview",
                }
            )
            continue

        with db.transaction() as wconn:
            cur = wconn.execute(
                """
                INSERT INTO world_sim_log (
                    chat_id, agenda_id, entity_id, day_index, ig_time,
                    summary_en, applied_op_ids, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, '[]', 'proposed', ?)
                """,
                (chat_id, aid, eid, current_day, ig_time, summary_en, now),
            )
            sim_id = int(cur.lastrowid)
            # Mark last_tick_day so repeated ticks on the same day do not double-propose the same agenda
            wconn.execute(
                "UPDATE world_agendas SET last_tick_day=?, updated_at=? WHERE chat_id=? AND agenda_id=?",
                (current_day, now, chat_id, aid),
            )

        if bool(ag["auto_apply"]):
            res = apply_sim_event(db, chat_id, sim_id)
            generated.append(res["event"])
        else:
            row = db.read().execute(
                "SELECT * FROM world_sim_log WHERE sim_id=?", (sim_id,)
            ).fetchone()
            generated.append(_sim_log_to_dict(row, ent_names))

    state_after = list_worldsim(db, chat_id)
    return {
        "current_day": current_day,
        "budget_left": max(0, budget_left - len(generated)),
        "generated": generated,
        **state_after,
    }
