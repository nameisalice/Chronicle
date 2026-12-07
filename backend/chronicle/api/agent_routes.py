"""FastAPI routes for Chronicle Studio's on-demand Archivist & Lore Oracle Agent."""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from chronicle.core.agent import (
    AGENT_TOOLS,
    DEFAULT_AGENT_SYSTEM_PROMPT,
    apply_agent_proposals,
    execute_agent_tool,
    run_agent_chat,
    validate_agent_url,
)
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.usage import record_token_usage
from chronicle.db.database import Database

router = APIRouter(prefix="/v1", tags=["agent"])
logger = logging.getLogger("uvicorn.error")


def _get_db(request: Request) -> Database:
    return request.app.state.db


def _get_embed(request: Request) -> EmbeddingClient | None:
    return request.app.state.embed_client


class AgentChatRequest(BaseModel):
    message: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    system_prompt: str = ""
    max_steps: int = Field(default=5, ge=1, le=10)


class AgentToolRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentApplyRequest(BaseModel):
    proposals: list[dict[str, Any]] = Field(default_factory=list)


@router.get("/agent/meta")
def get_agent_meta(request: Request) -> dict[str, Any]:
    """Return default system prompt, OpenAI tool schemas, and server fallback status."""
    cfg = request.app.state.settings
    return {
        "default_system_prompt": DEFAULT_AGENT_SYSTEM_PROMPT,
        "tools": AGENT_TOOLS,
        "server_fallback_configured": bool(cfg.agent_url.strip() and cfg.agent_model.strip()),
    }


@router.post("/chats/{chat_id}/agent/chat")
async def agent_chat_endpoint(
    chat_id: str,
    req: AgentChatRequest,
    request: Request,
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Run Server-Proxy multi-step tool-calling loop with per-browser LLM config (never logged/stored)."""
    row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Chat '{chat_id}' not found")
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    cfg = request.app.state.settings
    use_url = req.base_url.strip() or cfg.agent_url.strip()
    use_model = req.model.strip() or cfg.agent_model.strip()
    use_key = req.api_key if req.base_url.strip() else cfg.agent_api_key

    if not use_url or not use_model:
        raise HTTPException(
            status_code=400,
            detail="Configure Agent Base URL and Model ID in Studio Agent Settings first.",
        )
    try:
        clean_url = validate_agent_url(use_url, allow_private=cfg.agent_allow_private_urls)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    t0 = time.monotonic()
    host = urlparse(clean_url).hostname or "upstream"
    try:
        res = await run_agent_chat(
            db,
            chat_id,
            message=req.message,
            history=req.history,
            base_url=clean_url,
            model=use_model,
            api_key=use_key,
            system_prompt=req.system_prompt,
            max_steps=req.max_steps,
            timeout_sec=cfg.agent_timeout_sec,
        )
        try:
            u = res.get("usage") if isinstance(res, dict) else None
            record_token_usage(
                db,
                chat_id,
                source="agent_chat",
                model=use_model,
                usage=u,
                fallback_prompt_text=req.message,
                fallback_completion_text=str(res.get("reply") or "") if isinstance(res, dict) else "",
                default_llm_calls=int((u or {}).get("llm_calls") or 1),
            )
        except Exception:
            pass
        return res
    except httpx.TimeoutException as exc:
        elapsed = time.monotonic() - t0
        logger.warning(
            "Agent upstream timeout chat=%s host=%s elapsed=%.2fs err=%s",
            chat_id,
            host,
            elapsed,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=504,
            detail=(
                f"LLM timeout after {elapsed:.0f}s ({type(exc).__name__}) contacting {host}. "
                "For slow local models, switch Agent Route Mode to Browser Direct or increase timeout."
            ),
        )
    except httpx.HTTPError as exc:
        elapsed = time.monotonic() - t0
        logger.warning(
            "Agent upstream HTTP error chat=%s host=%s elapsed=%.2fs err=%s",
            chat_id,
            host,
            elapsed,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail=(
                f"LLM network error ({type(exc).__name__}) contacting {host}. "
                "Verify your LM Studio tunnel is active."
            ),
        )
    except RuntimeError as exc:
        elapsed = time.monotonic() - t0
        logger.warning(
            "Agent runtime error chat=%s host=%s elapsed=%.2fs detail=%s",
            chat_id,
            host,
            elapsed,
            str(exc)[:220],
        )
        raise HTTPException(status_code=502, detail=str(exc))


@router.post("/chats/{chat_id}/agent/tool")
def agent_tool_endpoint(
    chat_id: str,
    req: AgentToolRequest,
    db: Database = Depends(_get_db),
) -> dict[str, Any]:
    """Execute one Agent read or write-proposal tool cleanly (used by Browser Direct mode)."""
    row = db.read().execute("SELECT 1 FROM chats WHERE chat_id=?", (chat_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Chat '{chat_id}' not found")
    return execute_agent_tool(db, chat_id, req.tool_name, req.arguments)


@router.post("/chats/{chat_id}/agent/apply")
async def agent_apply_endpoint(
    chat_id: str,
    req: AgentApplyRequest,
    db: Database = Depends(_get_db),
    embed_client: EmbeddingClient | None = Depends(_get_embed),
) -> dict[str, Any]:
    """Apply user-approved Agent proposals via event-sourced manual ops and re-embed."""
    try:
        return await apply_agent_proposals(db, chat_id, req.proposals, embed_client=embed_client)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
