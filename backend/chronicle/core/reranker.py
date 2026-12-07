"""Lightweight pluggable reranker for retrieved episode candidates (zero heavy local model dependency)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from chronicle.core.projector import normalize_search_text

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "was",
        "were",
        "are",
        "not",
        "but",
        "you",
        "your",
        "she",
        "her",
        "his",
        "him",
        "they",
        "them",
        "their",
        "what",
        "when",
        "where",
        "how",
        "who",
        "why",
        "about",
        "into",
        "onto",
        "then",
        "just",
        "only",
        "also",
    }
)


@dataclass
class RerankerConfig:
    """Configuration for optional second-stage episode reranking."""

    mode: str = "off"  # off | hybrid_lexical | remote_http
    url: str = ""
    api_key: str = ""
    model: str = ""
    timeout_sec: float = 1.5


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _candidate_doc_text(cand: dict[str, Any]) -> str:
    ep = cand.get("ep") or {}
    quotes = json.loads(ep["quotes"] or "[]") if isinstance(ep.get("quotes"), str) else (ep.get("quotes") or [])
    kw_val = ep.get("keywords") if ep.get("keywords") is not None else ep.get("keywords_id", "")
    parts = [
        str(ep.get("summary_en", "")),
        str(kw_val),
        str(ep.get("location_id", "")),
        " ".join(str(q) for q in quotes),
    ]
    return " ".join(p for p in parts if p).strip()


def _hybrid_lexical_rerank(
    query: str,
    candidates: list[dict[str, Any]],
    active_cast: set[str] | None = None,
) -> list[dict[str, Any]]:
    raw_q_toks = _tokenize(query)
    if not raw_q_toks:
        return candidates
    q_toks = [t for t in raw_q_toks if t not in _STOPWORDS] or raw_q_toks
    q_set = set(q_toks)
    q_bi = _bigrams(q_toks)
    q_stem_set = q_set | {
        t
        for t in _tokenize(normalize_search_text(" ".join(q_toks)))
        if t not in _STOPWORDS
    }
    query_low = (query or "").lower()
    max_base = max((float(c.get("score", 0.0)) for c in candidates), default=1.0) or 1.0

    reranked: list[dict[str, Any]] = []
    for cand in candidates:
        doc = _candidate_doc_text(cand)
        d_toks = _tokenize(doc)
        d_set = set(d_toks)
        d_bi = _bigrams(d_toks)

        uni_recall = len(q_set & d_set) / max(1, len(q_set))
        bi_recall = (len(q_bi & d_bi) / len(q_bi)) if q_bi else 0.0

        ep = cand.get("ep") or {}
        kw_raw = ep.get("keywords") if ep.get("keywords") is not None else ep.get("keywords_id", "")
        if isinstance(kw_raw, str) and kw_raw.strip().startswith("["):
            try:
                kw_items = [str(k).strip().lower() for k in json.loads(kw_raw)]
            except Exception:
                kw_items = [k.strip().lower() for k in kw_raw.split(",")]
        elif isinstance(kw_raw, list):
            kw_items = [str(k).strip().lower() for k in kw_raw]
        else:
            kw_items = [k.strip().lower() for k in str(kw_raw).split(",")]

        exact_kw_bonus = 0.0
        for kw in (k for k in kw_items if len(k) >= 3):
            if kw in query_low:
                exact_kw_bonus = min(0.40, exact_kw_bonus + 0.18)
                continue
            kw_toks = {t for t in _tokenize(kw) if t not in _STOPWORDS and len(t) >= 3}
            if kw_toks:
                stem_matched = sum(
                    1
                    for t in kw_toks
                    if (set(_tokenize(normalize_search_text(t))) & q_stem_set)
                )
                if (len(kw_toks & q_set) / len(kw_toks)) >= 0.5 or (
                    stem_matched / len(kw_toks)
                ) >= 0.5:
                    exact_kw_bonus = min(0.40, exact_kw_bonus + 0.16)

        cast_bonus = 0.0
        if active_cast:
            ep_ents = (
                json.loads(ep["entities"] or "[]")
                if isinstance(ep.get("entities"), str)
                else (ep.get("entities") or [])
            )
            if set(ep_ents) & active_cast:
                cast_bonus = 0.1

        lex_score = min(1.0, 0.55 * uni_recall + 0.30 * bi_recall + exact_kw_bonus + cast_bonus)
        base_norm = float(cand.get("score", 0.0)) / max_base
        blended = 0.65 * base_norm + 0.35 * lex_score

        updated = dict(cand)
        ch = list(updated.get("channels") or [])
        if "rerank:lex" not in ch:
            ch.append("rerank:lex")
        updated["channels"] = ch
        updated["rerank_score"] = round(blended, 4)
        updated["score"] = blended
        reranked.append(updated)

    reranked.sort(key=lambda x: -float(x["score"]))
    return reranked


async def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    config: RerankerConfig,
    active_cast: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Rerank retrieval candidates using the configured lightweight strategy."""
    mode = (config.mode or "off").strip().lower()
    if mode == "off" or len(candidates) <= 1:
        return candidates

    if mode == "remote_http" and config.url.strip():
        docs = [_candidate_doc_text(c) for c in candidates]
        headers = {"Content-Type": "application/json"}
        if config.api_key.strip():
            headers["Authorization"] = f"Bearer {config.api_key.strip()}"
        payload: dict[str, Any] = {
            "query": query,
            "documents": docs,
            "top_n": len(docs),
        }
        if config.model.strip():
            payload["model"] = config.model.strip()
        try:
            async with httpx.AsyncClient(timeout=config.timeout_sec) as client:
                resp = await client.post(config.url.strip(), headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            results = data.get("results") or data.get("data") or []
            if results:
                score_by_idx = {
                    int(r["index"]): float(r.get("relevance_score", r.get("score", 0.0)))
                    for r in results
                    if "index" in r
                }
                reranked = []
                for idx, cand in enumerate(candidates):
                    updated = dict(cand)
                    rs = score_by_idx.get(idx, 0.0)
                    ch = list(updated.get("channels") or [])
                    if "rerank:http" not in ch:
                        ch.append("rerank:http")
                    updated["channels"] = ch
                    updated["rerank_score"] = round(rs, 4)
                    updated["score"] = rs
                    reranked.append(updated)
                reranked.sort(key=lambda x: -float(x["score"]))
                return reranked
        except Exception:
            # Graceful fallback to deterministic lexical rerank if remote reranker unavailable
            pass

    if mode in ("hybrid_lexical", "remote_http"):
        return _hybrid_lexical_rerank(query, candidates, active_cast=active_cast)

    return candidates
