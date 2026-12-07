"""Phase 4 Power Features REST APIs: Consolidation, Time-Travel, World Sim, Shared Worlds, VPS Fallback."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import AliasChoices, BaseModel, Field

from chronicle.config import Settings
from chronicle.core.calendar import CalendarConfig
from chronicle.core.consolidation import (
    consolidate_chat,
    delete_consolidation,
    list_consolidations,
    update_consolidation,
)
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.shared_world import (
    attach_chat_to_world,
    create_world,
    delete_world,
    get_world,
    list_worlds,
    promote_chat_to_world,
)
from chronicle.core.timetravel import (
    diff_between_ords,
    get_timeline_bounds,
    snapshot_at_ord,
)
from chronicle.core.vps_worker import process_one_stale_job
from chronicle.core.worldsim import (
    apply_sim_event,
    create_agenda,
    delete_agenda,
    dismiss_sim_event,
    list_worldsim,
    tick_world_simulation,
    update_agenda,
)
from chronicle.db.database import Database

router = APIRouter(prefix="/v1", tags=["power"])


def _get_db(request: Request) -> Database:
    return request.app.state.db


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_embed(request: Request) -> EmbeddingClient | None:
    return request.app.state.embed_client


class ConsolidationRunRequest(BaseModel):
    episodes_per_arc: int = Field(default=8, ge=2, le=50)
    arcs_per_saga: int = Field(default=4, ge=2, le=20)
    min_episodes: int = Field(default=4, ge=2, le=50)


class ConsolidationPatchRequest(BaseModel):
    title: str | None = None
    summary_en: str | None = None
    keywords: str | None = Field(
        default=None,
        validation_alias=AliasChoices("keywords", "keywords_id"),
    )


class AgendaCreateRequest(BaseModel):
    entity_id: str
    goal: str
    current_step: str = ""
    target_steps: int = Field(default=3, ge=1, le=20)
    cadence_days: int = Field(default=1, ge=1, le=30)
    auto_apply: bool = False


class AgendaPatchRequest(BaseModel):
    goal: str | None = None
    current_step: str | None = None
    target_steps: int | None = Field(default=None, ge=1, le=20)
    cadence_days: int | None = Field(default=None, ge=1, le=30)
    active: bool | None = None
    auto_apply: bool | None = None


class WorldSimTickRequest(BaseModel):
    max_ticks_per_day: int = Field(default=3, ge=1, le=20)
    dry_run: bool = False


class WorldCreateRequest(BaseModel):
    name: str
    description: str = ""
    calendar: CalendarConfig | None = None


class WorldLinkRequest(BaseModel):
    world_id: str
    sync_overlay: bool = True


class WorldPromoteRequest(BaseModel):
    world_id: str
    entity_ids: list[str] | None = None
    include_public_facts: bool = True
    copy_calendar: bool = True


class FallbackProcessRequest(BaseModel):
    chat_id: str | None = None
    min_age_sec: int = Field(default=0, ge=0)


# ==================== HIERARCHICAL CONSOLIDATION ====================
@router.get("/chats/{chat_id}/consolidations")
def get_consolidations(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    return list_consolidations(db, chat_id)


@router.post("/chats/{chat_id}/consolidations/run")
def run_consolidation_endpoint(
    chat_id: str, req: ConsolidationRunRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    return consolidate_chat(
        db,
        chat_id,
        episodes_per_arc=req.episodes_per_arc,
        arcs_per_saga=req.arcs_per_saga,
        min_episodes=req.min_episodes,
    )


@router.patch("/chats/{chat_id}/consolidations/{consolidation_id}")
def patch_consolidation_endpoint(
    chat_id: str,
    consolidation_id: str,
    req: ConsolidationPatchRequest,
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    try:
        return update_consolidation(
            db,
            chat_id,
            consolidation_id,
            title=req.title,
            summary_en=req.summary_en,
            keywords=req.keywords,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/chats/{chat_id}/consolidations/{consolidation_id}")
def delete_consolidation_endpoint(
    chat_id: str, consolidation_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return delete_consolidation(db, chat_id, consolidation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ==================== TIME-TRAVEL ENGINE ====================
@router.get("/chats/{chat_id}/timetravel/bounds")
def timetravel_bounds_endpoint(
    chat_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return get_timeline_bounds(db, chat_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/chats/{chat_id}/timetravel/snapshot")
def timetravel_snapshot_endpoint(
    chat_id: str,
    ord: float = Query(..., description="Historical ord cutoff"),
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    try:
        return snapshot_at_ord(db, chat_id, ord)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/chats/{chat_id}/timetravel/diff")
def timetravel_diff_endpoint(
    chat_id: str,
    from_ord: float = Query(...),
    to_ord: float = Query(...),
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    try:
        return diff_between_ords(db, chat_id, from_ord, to_ord)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ==================== OFF-SCREEN WORLD SIMULATION ====================
@router.get("/chats/{chat_id}/worldsim")
def get_worldsim_endpoint(chat_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    try:
        return list_worldsim(db, chat_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chats/{chat_id}/worldsim/agendas")
def create_agenda_endpoint(
    chat_id: str, req: AgendaCreateRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    return create_agenda(
        db,
        chat_id,
        entity_id=req.entity_id,
        goal=req.goal,
        current_step=req.current_step,
        target_steps=req.target_steps,
        cadence_days=req.cadence_days,
        auto_apply=req.auto_apply,
    )


@router.patch("/chats/{chat_id}/worldsim/agendas/{agenda_id}")
def patch_agenda_endpoint(
    chat_id: str,
    agenda_id: str,
    req: AgendaPatchRequest,
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    try:
        return update_agenda(
            db,
            chat_id,
            agenda_id,
            goal=req.goal,
            current_step=req.current_step,
            target_steps=req.target_steps,
            cadence_days=req.cadence_days,
            active=req.active,
            auto_apply=req.auto_apply,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/chats/{chat_id}/worldsim/agendas/{agenda_id}")
def delete_agenda_endpoint(
    chat_id: str, agenda_id: str, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return delete_agenda(db, chat_id, agenda_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chats/{chat_id}/worldsim/tick")
def tick_worldsim_endpoint(
    chat_id: str, req: WorldSimTickRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return tick_world_simulation(
            db,
            chat_id,
            max_ticks_per_day=req.max_ticks_per_day,
            dry_run=req.dry_run,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chats/{chat_id}/worldsim/log/{sim_id}/apply")
def apply_worldsim_event_endpoint(
    chat_id: str, sim_id: int, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return apply_sim_event(db, chat_id, sim_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/chats/{chat_id}/worldsim/log/{sim_id}/dismiss")
def dismiss_worldsim_event_endpoint(
    chat_id: str, sim_id: int, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return dismiss_sim_event(db, chat_id, sim_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ==================== SHARED WORLDS ====================
@router.get("/worlds")
def list_worlds_endpoint(db: Database = Depends(_get_db)) -> dict[str, Any]:
    return {"worlds": list_worlds(db)}


@router.post("/worlds")
def create_world_endpoint(
    req: WorldCreateRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    return create_world(
        db,
        req.name,
        description=req.description,
        calendar_config=req.calendar,
    )


@router.get("/worlds/{world_id}")
def get_world_endpoint(world_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    try:
        return get_world(db, world_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/worlds/{world_id}")
def delete_world_endpoint(world_id: str, db: Database = Depends(_get_db)) -> dict[str, Any]:
    try:
        return delete_world(db, world_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chats/{chat_id}/world/attach")
def attach_world_endpoint(
    chat_id: str, req: WorldLinkRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return attach_chat_to_world(
            db, chat_id, req.world_id, sync_overlay=req.sync_overlay
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/chats/{chat_id}/world/promote")
def promote_world_endpoint(
    chat_id: str, req: WorldPromoteRequest, db: Database = Depends(_get_db)
) -> dict[str, Any]:
    try:
        return promote_chat_to_world(
            db,
            chat_id,
            req.world_id,
            entity_ids=req.entity_ids,
            include_public_facts=req.include_public_facts,
            copy_calendar=req.copy_calendar,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ==================== VPS FALLBACK EXTRACTOR ====================
@router.post("/jobs/process-fallback")
async def trigger_vps_fallback_endpoint(
    req: FallbackProcessRequest,
    db: Database = Depends(_get_db),
    settings: Settings = Depends(_get_settings),
    embed_client: EmbeddingClient | None = Depends(_get_embed),
) -> dict[str, Any]:
    return await process_one_stale_job(
        db,
        settings,
        embed_client=embed_client,
        min_age_sec=req.min_age_sec,
        chat_id=req.chat_id,
    )
