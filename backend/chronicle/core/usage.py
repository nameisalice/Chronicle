"""Chronicle-only LLM token consumption tracking and historical job estimation."""

from __future__ import annotations

import json
from typing import Any

from chronicle.db.database import Database, utc_now_iso

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

VALID_USAGE_SOURCES: tuple[str, ...] = (
    "extract_chunk",
    "card_seed",
    "agent_chat",
    "vps_worker",
)

SOURCE_LABELS: dict[str, str] = {
    "extract_chunk": "Extraction",
    "card_seed": "Card Seed",
    "agent_chat": "Archivist Agent",
    "vps_worker": "VPS Worker",
}

_SKIPPED_HISTORICAL_ERRORS = ("orphaned_source", "skipped_by_user")


def count_text_tokens(text: str) -> int:
    """Count tokens using cl100k_base (or safe chars/4 fallback) without inflation padding."""
    raw = str(text or "")
    if not raw:
        return 0
    if _ENC is not None:
        try:
            return len(_ENC.encode(raw))
        except Exception:
            pass
    return max(1, len(raw) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]] | None) -> int:
    """Estimate OpenAI-style chat messages prompt tokens."""
    if not messages:
        return 0
    total = 2
    for msg in messages:
        if not isinstance(msg, dict):
            total += count_text_tokens(str(msg)) + 4
            continue
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item.get("text")))
                elif item:
                    parts.append(str(item))
            text_val = "\n".join(parts)
        else:
            text_val = str(content or "")
        total += count_text_tokens(text_val) + 4
        if msg.get("tool_calls"):
            try:
                total += count_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
            except Exception:
                pass
    return total


def _safe_nonneg_int(val: Any) -> int:
    try:
        num = int(val or 0)
        return max(0, num)
    except Exception:
        return 0


def normalize_usage(
    usage: dict[str, Any] | None,
    *,
    fallback_messages: list[dict[str, Any]] | None = None,
    fallback_prompt_text: str = "",
    fallback_completion_text: str = "",
    default_llm_calls: int = 1,
) -> dict[str, Any]:
    """Normalize provider-reported token usage or fall back to tiktoken estimation."""
    u = usage if isinstance(usage, dict) else {}
    prompt_tok = _safe_nonneg_int(u.get("prompt_tokens") if u.get("prompt_tokens") is not None else u.get("input_tokens"))
    comp_tok = _safe_nonneg_int(
        u.get("completion_tokens") if u.get("completion_tokens") is not None else u.get("output_tokens")
    )
    total_tok = _safe_nonneg_int(u.get("total_tokens"))
    llm_calls = max(1, _safe_nonneg_int(u.get("llm_calls") or default_llm_calls))

    if prompt_tok + comp_tok > 0 or total_tok > 0:
        if total_tok == 0:
            total_tok = prompt_tok + comp_tok
        return {
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": total_tok,
            "llm_calls": llm_calls,
            "estimated": False,
        }

    est_prompt = (
        estimate_messages_tokens(fallback_messages)
        if fallback_messages
        else count_text_tokens(fallback_prompt_text)
    )
    est_comp = count_text_tokens(fallback_completion_text)
    return {
        "prompt_tokens": est_prompt,
        "completion_tokens": est_comp,
        "total_tokens": est_prompt + est_comp,
        "llm_calls": llm_calls,
        "estimated": True,
    }


def _row_to_usage_dict(r: Any) -> dict[str, Any]:
    src = str(r["source"])
    return {
        "usage_id": int(r["usage_id"]),
        "chat_id": str(r["chat_id"]),
        "source": src,
        "label": SOURCE_LABELS.get(src, src),
        "model": str(r["model"] or ""),
        "prompt_tokens": int(r["prompt_tokens"] or 0),
        "completion_tokens": int(r["completion_tokens"] or 0),
        "total_tokens": int(r["total_tokens"] or 0),
        "llm_calls": int(r["llm_calls"] or 1),
        "estimated": bool(r["estimated"]),
        "ref_id": str(r["ref_id"] or ""),
        "created_at": str(r["created_at"] or ""),
    }


def record_token_usage(
    db: Database,
    chat_id: str,
    *,
    source: str,
    model: str = "",
    usage: dict[str, Any] | None = None,
    fallback_messages: list[dict[str, Any]] | None = None,
    fallback_prompt_text: str = "",
    fallback_completion_text: str = "",
    default_llm_calls: int = 1,
    ref_id: str = "",
    created_at: str | None = None,
) -> dict[str, Any] | None:
    """Record a Chronicle LLM call's token usage idempotently (by ref_id when supplied)."""
    if source not in VALID_USAGE_SOURCES:
        raise ValueError(f"Unsupported usage source: {source}")

    norm = normalize_usage(
        usage,
        fallback_messages=fallback_messages,
        fallback_prompt_text=fallback_prompt_text,
        fallback_completion_text=fallback_completion_text,
        default_llm_calls=default_llm_calls,
    )
    if norm["total_tokens"] <= 0 and norm["prompt_tokens"] <= 0 and norm["completion_tokens"] <= 0:
        return None

    clean_ref = str(ref_id or "").strip()
    clean_model = str(model or "").strip()[:160]
    ts = str(created_at or utc_now_iso())

    with db.transaction() as conn:
        if clean_ref:
            existing = conn.execute(
                "SELECT * FROM token_usage WHERE chat_id=? AND ref_id=? LIMIT 1",
                (chat_id, clean_ref),
            ).fetchone()
            if existing:
                return _row_to_usage_dict(existing)

        cur = conn.execute(
            """
            INSERT INTO token_usage (
                chat_id, source, model, prompt_tokens, completion_tokens,
                total_tokens, llm_calls, estimated, ref_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                source,
                clean_model,
                int(norm["prompt_tokens"]),
                int(norm["completion_tokens"]),
                int(norm["total_tokens"]),
                int(norm["llm_calls"]),
                1 if norm["estimated"] else 0,
                clean_ref,
                ts,
            ),
        )
        new_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM token_usage WHERE usage_id=?", (new_id,)).fetchone()
    return _row_to_usage_dict(row) if row else None


def backfill_historical_job_usage(db: Database, chat_id: str) -> int:
    """Idempotently estimate token usage for pre-tracking completed extraction jobs."""
    conn = db.read()
    job_rows = conn.execute(
        """
        SELECT job_id, payload, error, created_at
        FROM jobs
        WHERE chat_id=? AND status='done'
        ORDER BY job_id ASC
        """,
        (chat_id,),
    ).fetchall()
    if not job_rows:
        return 0

    existing_refs = {
        str(r["ref_id"])
        for r in conn.execute(
            "SELECT ref_id FROM token_usage WHERE chat_id=? AND ref_id LIKE 'job:%'",
            (chat_id,),
        ).fetchall()
    }

    extract_ops = [
        {
            "op_id": int(r["op_id"]),
            "ord": float(r["ord"]),
            "source_uid": str(r["source_uid"] or ""),
            "op_type": str(r["op_type"] or ""),
            "payload": str(r["payload"] or ""),
            "evidence_quote": str(r["evidence_quote"] or ""),
            "extractor_model": str(r["extractor_model"] or ""),
        }
        for r in conn.execute(
            """
            SELECT op_id, ord, source_uid, op_type, payload, evidence_quote, extractor_model
            FROM ops
            WHERE chat_id=? AND source_kind='extract'
            ORDER BY op_id ASC
            """,
            (chat_id,),
        ).fetchall()
    ]

    claimed_op_ids: set[int] = set()
    to_insert: list[tuple[Any, ...]] = []

    for j in job_rows:
        err_txt = str(j["error"] or "").strip()
        if err_txt in _SKIPPED_HISTORICAL_ERRORS:
            continue

        job_id = int(j["job_id"])
        ref_id = f"job:{job_id}"
        try:
            payload = json.loads(j["payload"] or "{}")
        except Exception:
            payload = {}

        lm_req = payload.get("lm_request") if isinstance(payload, dict) else {}
        if not isinstance(lm_req, dict):
            lm_req = {}
        messages = lm_req.get("messages") if isinstance(lm_req.get("messages"), list) else []
        chunk_uids = {str(u) for u in (payload.get("chunk_uids") or []) if u}
        max_ord = float(payload.get("max_ord") or 0.0)

        matched_ops: list[dict[str, Any]] = []
        for op in extract_ops:
            if op["op_id"] in claimed_op_ids:
                continue
            if max_ord > 0.0 and abs(op["ord"] - max_ord) < 1e-6:
                matched_ops.append(op)
            elif max_ord <= 0.0 and chunk_uids and op["source_uid"] in chunk_uids:
                matched_ops.append(op)

        if matched_ops:
            for op in matched_ops:
                claimed_op_ids.add(op["op_id"])

        if ref_id in existing_refs:
            continue

        prompt_tok = estimate_messages_tokens(messages)
        if matched_ops:
            comp_tok = sum(
                count_text_tokens(op["op_type"])
                + count_text_tokens(op["payload"])
                + count_text_tokens(op["evidence_quote"])
                + 14
                for op in matched_ops
            )
        else:
            comp_tok = 12 if prompt_tok > 0 else 0

        total_tok = prompt_tok + comp_tok
        if total_tok <= 0:
            continue

        model_name = next((op["extractor_model"] for op in matched_ops if op["extractor_model"]), "")
        if not model_name:
            model_name = str(lm_req.get("model") or "").strip()

        to_insert.append(
            (
                chat_id,
                "extract_chunk",
                model_name[:160],
                prompt_tok,
                comp_tok,
                total_tok,
                1,
                1,
                ref_id,
                str(j["created_at"] or utc_now_iso()),
            )
        )

    if not to_insert:
        return 0

    with db.transaction() as wconn:
        # Re-verify ref_ids inside transaction in case of concurrent requests
        cur_refs = {
            str(r["ref_id"])
            for r in wconn.execute(
                "SELECT ref_id FROM token_usage WHERE chat_id=? AND ref_id LIKE 'job:%'",
                (chat_id,),
            ).fetchall()
        }
        filtered = [row for row in to_insert if row[8] not in cur_refs]
        if filtered:
            wconn.executemany(
                """
                INSERT INTO token_usage (
                    chat_id, source, model, prompt_tokens, completion_tokens,
                    total_tokens, llm_calls, estimated, ref_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                filtered,
            )
        return len(filtered)


def backfill_all_historical_jobs(db: Database) -> int:
    """Backfill pre-tracking completed jobs across every chat that still has untracked done jobs."""
    rows = db.read().execute(
        """
        SELECT DISTINCT j.chat_id
        FROM jobs j
        WHERE j.status='done'
          AND COALESCE(j.error, '') NOT IN ('orphaned_source', 'skipped_by_user')
          AND NOT EXISTS (
              SELECT 1 FROM token_usage tu
              WHERE tu.chat_id = j.chat_id AND tu.ref_id = ('job:' || j.job_id)
          )
        """
    ).fetchall()
    total_backfilled = 0
    for r in rows:
        total_backfilled += backfill_historical_job_usage(db, str(r["chat_id"]))
    return total_backfilled


def get_chat_token_usage(
    db: Database,
    chat_id: str,
    *,
    include_recent: bool = True,
    recent_limit: int = 15,
) -> dict[str, Any]:
    """Return aggregated per-chat Chronicle token consumption across all Chronicle LLM sources."""
    conn = db.read()
    active_msgs = int(
        conn.execute(
            "SELECT COUNT(*) FROM messages WHERE chat_id=? AND status != 'orphaned'",
            (chat_id,),
        ).fetchone()[0]
    )
    untracked_done_jobs = int(
        conn.execute(
            """
            SELECT COUNT(*)
            FROM jobs j
            WHERE j.chat_id=? AND j.status='done'
              AND COALESCE(j.error, '') NOT IN ('orphaned_source', 'skipped_by_user')
              AND NOT EXISTS (
                  SELECT 1 FROM token_usage tu
                  WHERE tu.chat_id = j.chat_id AND tu.ref_id = ('job:' || j.job_id)
              )
            """,
            (chat_id,),
        ).fetchone()[0]
    )

    tot_row = conn.execute(
        """
        SELECT
            COALESCE(SUM(prompt_tokens), 0) AS p_tok,
            COALESCE(SUM(completion_tokens), 0) AS c_tok,
            COALESCE(SUM(total_tokens), 0) AS t_tok,
            COALESCE(SUM(llm_calls), 0) AS calls,
            COALESCE(SUM(CASE WHEN estimated=0 THEN llm_calls ELSE 0 END), 0) AS m_calls,
            COALESCE(SUM(CASE WHEN estimated=1 THEN llm_calls ELSE 0 END), 0) AS e_calls,
            COALESCE(SUM(CASE WHEN estimated=0 THEN total_tokens ELSE 0 END), 0) AS m_tok,
            COALESCE(SUM(CASE WHEN estimated=1 THEN total_tokens ELSE 0 END), 0) AS e_tok
        FROM token_usage
        WHERE chat_id=?
        """,
        (chat_id,),
    ).fetchone()

    total_tokens = int(tot_row["t_tok"] or 0)
    total_block = {
        "prompt_tokens": int(tot_row["p_tok"] or 0),
        "completion_tokens": int(tot_row["c_tok"] or 0),
        "total_tokens": total_tokens,
        "llm_calls": int(tot_row["calls"] or 0),
        "measured_calls": int(tot_row["m_calls"] or 0),
        "estimated_calls": int(tot_row["e_calls"] or 0),
        "measured_tokens": int(tot_row["m_tok"] or 0),
        "estimated_tokens": int(tot_row["e_tok"] or 0),
        "avg_tokens_per_message": round(total_tokens / active_msgs, 1) if active_msgs > 0 else 0.0,
    }

    src_rows = conn.execute(
        """
        SELECT
            source,
            COALESCE(SUM(prompt_tokens), 0) AS p_tok,
            COALESCE(SUM(completion_tokens), 0) AS c_tok,
            COALESCE(SUM(total_tokens), 0) AS t_tok,
            COALESCE(SUM(llm_calls), 0) AS calls,
            COALESCE(SUM(CASE WHEN estimated=1 THEN llm_calls ELSE 0 END), 0) AS e_calls
        FROM token_usage
        WHERE chat_id=?
        GROUP BY source
        ORDER BY t_tok DESC, source ASC
        """,
        (chat_id,),
    ).fetchall()
    by_source = [
        {
            "source": str(r["source"]),
            "label": SOURCE_LABELS.get(str(r["source"]), str(r["source"])),
            "prompt_tokens": int(r["p_tok"] or 0),
            "completion_tokens": int(r["c_tok"] or 0),
            "total_tokens": int(r["t_tok"] or 0),
            "llm_calls": int(r["calls"] or 0),
            "estimated_calls": int(r["e_calls"] or 0),
        }
        for r in src_rows
    ]

    mdl_rows = conn.execute(
        """
        SELECT
            CASE WHEN TRIM(model)='' THEN '(unspecified)' ELSE model END AS mdl,
            COALESCE(SUM(prompt_tokens), 0) AS p_tok,
            COALESCE(SUM(completion_tokens), 0) AS c_tok,
            COALESCE(SUM(total_tokens), 0) AS t_tok,
            COALESCE(SUM(llm_calls), 0) AS calls
        FROM token_usage
        WHERE chat_id=?
        GROUP BY mdl
        ORDER BY t_tok DESC, mdl ASC
        """,
        (chat_id,),
    ).fetchall()
    by_model = [
        {
            "model": str(r["mdl"]),
            "prompt_tokens": int(r["p_tok"] or 0),
            "completion_tokens": int(r["c_tok"] or 0),
            "total_tokens": int(r["t_tok"] or 0),
            "llm_calls": int(r["calls"] or 0),
        }
        for r in mdl_rows
    ]

    recent: list[dict[str, Any]] = []
    if include_recent:
        rec_rows = conn.execute(
            """
            SELECT *
            FROM token_usage
            WHERE chat_id=?
            ORDER BY usage_id DESC
            LIMIT ?
            """,
            (chat_id, max(1, int(recent_limit))),
        ).fetchall()
        recent = [_row_to_usage_dict(r) for r in rec_rows]

    return {
        "chat_id": chat_id,
        "scope": "chronicle_only",
        "active_messages": active_msgs,
        "total": total_block,
        "by_source": by_source,
        "by_model": by_model,
        "untracked_done_jobs": untracked_done_jobs,
        "recent": recent,
    }
