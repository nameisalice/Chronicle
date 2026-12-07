"""EmbeddingGemma-2 client with official task prefixes and vectorized SQLite+numpy search."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

import httpx
import numpy as np

from chronicle.db.database import Database, utc_now_iso

QUERY_PREFIX = "task: search result | query: "
SIMILARITY_PREFIX = "task: sentence similarity | query: "


def format_query_text(query: str) -> str:
    """Prepend official EmbeddingGemma-2 query instruction prefix."""
    return f"{QUERY_PREFIX}{query.strip()}"


def format_doc_text(content: str, title: str = "none") -> str:
    """Prepend official EmbeddingGemma-2 document instruction prefix."""
    t = title.strip() if title and title.strip() else "none"
    return f"title: {t} | text: {content.strip()}"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 numpy array safely."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class EmbeddingClient:
    """Async client for llama-server EmbeddingGemma-2 (/v1/embeddings)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8118/v1/embeddings",
        model: str = "embeddinggemma-2",
        api_key: str = "",
        dim: int = 768,
        timeout_sec: float = 5.0,
    ) -> None:
        self.url = url
        self.model = model
        self.api_key = api_key
        self.dim = dim
        self.timeout_sec = timeout_sec

    async def embed_texts(self, formatted_inputs: list[str]) -> list[np.ndarray]:
        """Batch-embed already prefixed strings and return L2-normalized float32 vectors."""
        if not formatted_inputs:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": formatted_inputs}
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(self.url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        items = sorted(data.get("data", []), key=lambda x: int(x.get("index", 0)))
        out: list[np.ndarray] = []
        for item in items:
            raw = np.asarray(item["embedding"], dtype=np.float32)[: self.dim]
            out.append(l2_normalize(raw))
        return out

    async def embed_query(self, query: str) -> np.ndarray | None:
        """Embed one search query using the asymmetric query prefix."""
        vecs = await self.embed_texts([format_query_text(query)])
        return vecs[0] if vecs else None


def upsert_embeddings(
    db: Database,
    chat_id: str,
    records: Iterable[tuple[str, str, str, np.ndarray, str]],
) -> int:
    """Store (item_id, item_type, ref_id, vector, text_hash) rows in SQLite."""
    now = utc_now_iso()
    count = 0
    with db.transaction() as conn:
        for item_id, item_type, ref_id, vec, text_hash in records:
            norm_vec = l2_normalize(vec)
            conn.execute(
                """
                INSERT INTO embeddings (item_id, chat_id, item_type, ref_id, dim, vector, text_hash, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (item_id) DO UPDATE SET
                    dim=excluded.dim, vector=excluded.vector,
                    text_hash=excluded.text_hash, updated_at=excluded.updated_at
                """,
                (
                    item_id,
                    chat_id,
                    item_type,
                    ref_id,
                    int(norm_vec.shape[0]),
                    norm_vec.tobytes(),
                    text_hash,
                    now,
                ),
            )
            count += 1
    return count


def search_vectors(
    db: Database,
    chat_id: str,
    query_vec: np.ndarray,
    *,
    item_types: tuple[str, ...] = ("episode", "fact"),
    top_k: int = 12,
) -> list[dict]:
    """Run exact cosine top-K similarity search via vectorized numpy over chat embeddings."""
    if query_vec is None or query_vec.size == 0:
        return []
    q = l2_normalize(query_vec)
    placeholders = ",".join("?" for _ in item_types)
    rows = db.read().execute(
        f"""
        SELECT item_id, item_type, ref_id, dim, vector
        FROM embeddings
        WHERE chat_id=? AND item_type IN ({placeholders})
        """,
        (chat_id, *item_types),
    ).fetchall()
    if not rows:
        return []

    valid_rows = []
    vecs = []
    for r in rows:
        if int(r["dim"]) != q.shape[0]:
            continue
        arr = np.frombuffer(r["vector"], dtype=np.float32)
        if arr.shape[0] == q.shape[0]:
            valid_rows.append(r)
            vecs.append(arr)
    if not vecs:
        return []

    mat = np.vstack(vecs)
    scores = mat @ q
    k = min(top_k, len(valid_rows))
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    results = []
    for idx in top_idx:
        r = valid_rows[int(idx)]
        results.append(
            {
                "item_id": r["item_id"],
                "item_type": r["item_type"],
                "ref_id": r["ref_id"],
                "score": float(scores[int(idx)]),
            }
        )
    return results


async def index_pending_embeddings(
    db: Database,
    chat_id: str,
    embed_client: EmbeddingClient,
    *,
    batch_size: int = 24,
) -> int:
    """Embed episodes and facts whose text_hash is missing or outdated."""
    existing = {
        r["item_id"]: r["text_hash"]
        for r in db.read()
        .execute("SELECT item_id, text_hash FROM embeddings WHERE chat_id=?", (chat_id,))
        .fetchall()
    }

    to_embed: list[tuple[str, str, str, str, str]] = []  # (item_id, type, ref_id, formatted, hash)

    ep_rows = db.read().execute(
        """
        SELECT episode_id, ig_time, location_id, summary_en, keywords, entities
        FROM episodes WHERE chat_id=? AND status='active'
        """,
        (chat_id,),
    ).fetchall()
    for r in ep_rows:
        item_id = f"ep:{chat_id}:{r['episode_id']}"
        title = " · ".join(p for p in [r["ig_time"], r["location_id"]] if p) or "Episode"
        body = f"{r['summary_en']} (keywords: {r['keywords']})"
        formatted = format_doc_text(body, title=title)
        th = hashlib.sha1(formatted.encode("utf-8")).hexdigest()
        if existing.get(item_id) != th:
            to_embed.append((item_id, "episode", r["episode_id"], formatted, th))

    fact_rows = db.read().execute(
        "SELECT fact_id, statement_en, subjects FROM facts WHERE chat_id=? AND status='active'",
        (chat_id,),
    ).fetchall()
    for r in fact_rows:
        item_id = f"fact:{chat_id}:{r['fact_id']}"
        subjs = ", ".join(json.loads(r["subjects"] or "[]"))
        title = f"Fact: {subjs}" if subjs else "World Fact"
        formatted = format_doc_text(r["statement_en"], title=title)
        th = hashlib.sha1(formatted.encode("utf-8")).hexdigest()
        if existing.get(item_id) != th:
            to_embed.append((item_id, "fact", r["fact_id"], formatted, th))

    total = 0
    for i in range(0, len(to_embed), batch_size):
        batch = to_embed[i : i + batch_size]
        vecs = await embed_client.embed_texts([b[3] for b in batch])
        records = [
            (b[0], b[1], b[2], vecs[j], b[4]) for j, b in enumerate(batch) if j < len(vecs)
        ]
        total += upsert_embeddings(db, chat_id, records)
    return total
