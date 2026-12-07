"""Tests for Chronicle-only LLM token consumption tracking and historical backfill."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

import chronicle.api.agent_routes as agent_routes
from chronicle.api.main import create_app
from chronicle.config import Settings
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.manifest import ManifestItem, SyncRequest, reconcile_manifest
from chronicle.core.usage import (
    backfill_all_historical_jobs,
    backfill_historical_job_usage,
    get_chat_token_usage,
    record_token_usage,
)
from chronicle.core.vps_worker import process_one_stale_job
from chronicle.db.database import Database


class _MockEmbed(EmbeddingClient):
    async def embed_texts(self, formatted_inputs: list[str]) -> list[np.ndarray]:
        out = []
        for _ in formatted_inputs:
            v = np.zeros(768, dtype=np.float32)
            v[0] = 1.0
            out.append(v)
        return out

    async def embed_query(self, query: str) -> np.ndarray:
        v = np.zeros(768, dtype=np.float32)
        v[0] = 1.0
        return v


def _make_client(tmp_path, token: str = "tok_usage"):
    db_path = tmp_path / "usage.db"
    db = Database(db_path)
    emb = _MockEmbed()
    cfg = Settings(db_path=db_path, api_token=token)
    app = create_app(settings=cfg, db=db, embed_client=emb)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client, db, cfg, emb, headers


def _seed_sync_messages(client: TestClient, headers: dict[str, str], chat_id: str, count: int = 4) -> None:
    items = []
    for i in range(1, count + 1):
        role = "user" if i % 2 == 1 else "char"
        items.append(
            {
                "uid": f"u_{i}",
                "ord": float(i),
                "role": role,
                "is_system": False,
                "content_hash": f"h_{i}",
                "content": f"Turn {i}: Alice met Bob near the harbor clocktower to exchange a sealed letter.",
            }
        )
    res = client.post(
        "/v1/sync",
        headers=headers,
        json={
            "chat_id": chat_id,
            "st_chat_file": "TestChat",
            "rolling_hash": f"rh_{count}",
            "settled_lag": 0,
            "chunk_size": count,
            "messages": items,
        },
    )
    assert res.status_code == 200


def test_extract_job_records_exact_and_fallback_usage_idempotently(tmp_path):
    client, db, _, _, headers = _make_client(tmp_path)
    _seed_sync_messages(client, headers, "c_ext", count=4)

    claim = client.post("/v1/jobs/claim", headers=headers, json={"chat_id": "c_ext"}).json()
    job_id = claim["job"]["job_id"]

    submit = client.post(
        f"/v1/jobs/{job_id}/result",
        headers=headers,
        json={
            "raw_content": json.dumps({"ops": [{"op": "entity.create", "ref": "npc_bob", "kind": "npc", "canonical_name": "Bob", "evidence": {"uid": "u_1", "quote": "Alice met Bob"}}]}),
            "extractor_model": "test-model (json_schema)",
            "usage": {"prompt_tokens": 1200, "completion_tokens": 340, "total_tokens": 1540},
        },
    )
    assert submit.status_code == 200
    body = submit.json()
    assert body["token_usage"]["prompt_tokens"] == 1200
    assert body["token_usage"]["completion_tokens"] == 340
    assert body["token_usage"]["total_tokens"] == 1540
    assert body["token_usage"]["estimated"] is False

    # Re-posting with the same job_id ref stays idempotent (no duplicate token rows)
    dup = record_token_usage(
        db,
        "c_ext",
        source="extract_chunk",
        model="test-model",
        usage={"prompt_tokens": 9999, "completion_tokens": 1, "total_tokens": 10000},
        ref_id=f"job:{job_id}",
    )
    assert dup is not None and dup["total_tokens"] == 1540

    # Sync second chunk, claim, and submit WITHOUT provider usage -> tiktoken fallback estimated=True
    res2 = client.post(
        "/v1/sync",
        headers=headers,
        json={
            "chat_id": "c_ext",
            "st_chat_file": "TestChat",
            "rolling_hash": "rh_8",
            "settled_lag": 0,
            "chunk_size": 4,
            "messages": [
                {"uid": f"u_{i}", "ord": float(i), "role": "user" if i % 2 else "char", "is_system": False, "content_hash": f"h_{i}", "content": f"Message {i} content around the square."}
                for i in range(1, 9)
            ],
        },
    )
    assert res2.status_code == 200
    claim2 = client.post("/v1/jobs/claim", headers=headers, json={"chat_id": "c_ext"}).json()
    job_id2 = claim2["job"]["job_id"]
    submit2 = client.post(
        f"/v1/jobs/{job_id2}/result",
        headers=headers,
        json={
            "raw_content": json.dumps({"ops": [{"op": "entity.create", "ref": "loc_square", "kind": "location", "canonical_name": "Town Square", "evidence": {"uid": "u_5", "quote": "around the square"}}]}),
            "extractor_model": "local-model",
        },
    )
    assert submit2.status_code == 200
    tu2 = submit2.json()["token_usage"]
    assert tu2["estimated"] is True
    assert tu2["prompt_tokens"] > 50
    assert tu2["completion_tokens"] > 5

    summary = client.get("/v1/chats/c_ext/usage", headers=headers).json()
    assert summary["scope"] == "chronicle_only"
    assert summary["total"]["measured_calls"] == 1
    assert summary["total"]["estimated_calls"] == 1
    assert summary["total"]["total_tokens"] == 1540 + tu2["total_tokens"]
    assert len(summary["recent"]) == 2

    st = client.get("/v1/chats/c_ext/status", headers=headers).json()
    assert st["token_usage"]["total"]["total_tokens"] == summary["total"]["total_tokens"]
    db.close()


def test_parse_error_job_still_records_consumed_tokens(tmp_path):
    client, db, _, _, headers = _make_client(tmp_path)
    _seed_sync_messages(client, headers, "c_err", count=2)
    claim = client.post("/v1/jobs/claim", headers=headers, json={"chat_id": "c_err"}).json()
    job_id = claim["job"]["job_id"]

    bad = client.post(
        f"/v1/jobs/{job_id}/result",
        headers=headers,
        json={
            "raw_content": "not valid json output at all",
            "extractor_model": "broken-model",
            "usage": {"prompt_tokens": 500, "completion_tokens": 42, "total_tokens": 542},
        },
    )
    assert bad.status_code == 422

    u = get_chat_token_usage(db, "c_err")
    assert u["total"]["total_tokens"] == 542
    assert u["total"]["measured_calls"] == 1
    db.close()


def test_card_seed_agent_routes_and_browser_usage_endpoint(tmp_path, monkeypatch):
    client, db, _, _, headers = _make_client(tmp_path)
    _seed_sync_messages(client, headers, "c_all", count=2)

    # 1) Card seed commit with usage
    seed_res = client.post(
        "/v1/chats/c_all/seed/card/commit",
        headers=headers,
        json={
            "raw_content": json.dumps({"ops": [{"op": "entity.upsert", "id": "npc_mira", "kind": "npc", "canonical_name": "Mira Thorne"}]}),
            "extractor_model": "seed-llm",
            "usage": {"prompt_tokens": 800, "completion_tokens": 120, "total_tokens": 920},
        },
    )
    assert seed_res.status_code == 200
    assert seed_res.json()["token_usage"]["source"] == "card_seed"
    assert seed_res.json()["token_usage"]["total_tokens"] == 920

    # 2) Server-proxy agent chat records agent_chat usage
    async def _fake_run_agent_chat(*args, **kwargs):
        return {
            "reply": "Audit complete.",
            "proposals": [],
            "tool_trace": [],
            "usage": {"prompt_tokens": 610, "completion_tokens": 90, "total_tokens": 700, "llm_calls": 2, "tool_calls": 1},
            "route": "server",
        }

    monkeypatch.setattr(agent_routes, "run_agent_chat", _fake_run_agent_chat)
    ag_res = client.post(
        "/v1/chats/c_all/agent/chat",
        headers=headers,
        json={
            "message": "Audit entities",
            "base_url": "https://example.invalid/v1",
            "model": "agent-pro",
            "api_key": "k_test",
        },
    )
    assert ag_res.status_code == 200

    # 3) Browser-direct POST /usage fallback estimation when counts omitted
    br_res = client.post(
        "/v1/chats/c_all/usage",
        headers=headers,
        json={
            "source": "agent_chat",
            "model": "local-agent",
            "llm_calls": 1,
            "fallback_prompt_text": "Summarize the recent harbor clues for Mira.",
            "fallback_completion_text": "Mira met Bob near the harbor clocktower.",
        },
    )
    assert br_res.status_code == 200
    assert br_res.json()["recorded"]["estimated"] is True
    br_tot = br_res.json()["recorded"]["total_tokens"]
    assert br_tot > 0

    full = client.get("/v1/chats/c_all/usage", headers=headers).json()
    by_src = {x["source"]: x for x in full["by_source"]}
    assert by_src["card_seed"]["total_tokens"] == 920
    assert by_src["agent_chat"]["total_tokens"] == 700 + br_tot
    assert by_src["agent_chat"]["llm_calls"] == 3

    # 4) Delete chat cascades cleanly to token_usage
    del_res = client.delete("/v1/chats/c_all", headers=headers)
    assert del_res.status_code == 200
    rem = db.read().execute("SELECT COUNT(*) FROM token_usage WHERE chat_id='c_all'").fetchone()[0]
    assert rem == 0
    db.close()


@pytest.mark.asyncio
async def test_vps_worker_records_usage_and_keeps_two_tuple_compat(tmp_path):
    db = Database(tmp_path / "vps.db")
    db.init_db()
    emb = _MockEmbed()
    cfg = Settings(
        db_path=tmp_path / "vps.db",
        extractor_url="http://127.0.0.1:9999/v1",
        extractor_model="vps-test",
    )
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_vps",
            rolling_hash="rh1",
            settled_lag=0,
            chunk_size=2,
            messages=[
                ManifestItem(uid="m1", ord=1, role="user", content_hash="h1", content="Hello guildhall."),
                ManifestItem(uid="m2", ord=2, role="char", content_hash="h2", content="Welcome inside."),
            ],
        ),
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat(timespec="seconds")
    with db.transaction() as conn:
        conn.execute("UPDATE jobs SET created_at=? WHERE chat_id='c_vps'", (old_ts,))

    async def _two_tuple_ext(_lm_req):
        return (
            json.dumps({"ops": [{"op": "entity.upsert", "id": "loc_hall", "kind": "location", "canonical_name": "Guildhall"}]}),
            "json_schema",
        )

    res = await process_one_stale_job(db, cfg, embed_client=emb, min_age_sec=60, extractor_fn=_two_tuple_ext)
    assert res["processed"] is True
    assert res["token_usage"]["source"] == "vps_worker"
    assert res["token_usage"]["estimated"] is True
    assert res["token_usage"]["total_tokens"] > 0
    db.close()


def test_historical_backfill_is_accurate_and_idempotent(tmp_path):
    client, db, _, _, headers = _make_client(tmp_path)
    _seed_sync_messages(client, headers, "c_hist", count=4)
    claim = client.post("/v1/jobs/claim", headers=headers, json={"chat_id": "c_hist"}).json()
    job_id = claim["job"]["job_id"]

    # Submit result cleanly then delete token_usage row to simulate pre-upgrade completed job
    sub = client.post(
        f"/v1/jobs/{job_id}/result",
        headers=headers,
        json={
            "raw_content": json.dumps({
                "ops": [
                    {
                        "op": "entity.create",
                        "ref": "npc_alice",
                        "kind": "npc",
                        "canonical_name": "Alice",
                        "aliases": ["Al"],
                        "evidence": {"uid": "u_1", "quote": "Alice met Bob near the harbor clocktower"},
                    }
                ]
            }),
            "extractor_model": "legacy-extractor",
        },
    )
    assert sub.status_code == 200 and sub.json()["applied"] == 1
    with db.transaction() as conn:
        conn.execute("DELETE FROM token_usage WHERE chat_id='c_hist'")

    pre = client.get("/v1/chats/c_hist/usage", headers=headers).json()
    assert pre["total"]["total_tokens"] == 0
    assert pre["untracked_done_jobs"] == 1

    bf = client.post("/v1/chats/c_hist/usage/backfill", headers=headers)
    assert bf.status_code == 200
    bf_body = bf.json()
    assert bf_body["backfilled_jobs"] == 1
    assert bf_body["usage"]["untracked_done_jobs"] == 0
    assert bf_body["usage"]["total"]["estimated_calls"] == 1
    assert bf_body["usage"]["total"]["prompt_tokens"] > 50
    assert bf_body["usage"]["total"]["completion_tokens"] >= 12
    assert bf_body["usage"]["by_model"][0]["model"] == "legacy-extractor"

    # Repeated backfill runs add 0 duplicate rows
    assert backfill_historical_job_usage(db, "c_hist") == 0
    assert backfill_all_historical_jobs(db) == 0
    db.close()


def test_migrate_phase5_renames_legacy_keywords_id_idempotently(tmp_path):
    import sqlite3

    db_path = tmp_path / "legacy_p5.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE episodes (
            chat_id TEXT NOT NULL,
            episode_id TEXT NOT NULL,
            ord_from REAL NOT NULL,
            ord_to REAL NOT NULL,
            source_uids TEXT NOT NULL DEFAULT '[]',
            ig_time TEXT NOT NULL DEFAULT '',
            location_id TEXT NOT NULL DEFAULT '',
            summary_en TEXT NOT NULL,
            keywords_id TEXT NOT NULL DEFAULT '',
            quotes TEXT NOT NULL DEFAULT '[]',
            entities TEXT NOT NULL DEFAULT '[]',
            witnesses TEXT NOT NULL DEFAULT '[]',
            importance INTEGER NOT NULL DEFAULT 3,
            status TEXT NOT NULL DEFAULT 'active',
            PRIMARY KEY (chat_id, episode_id)
        );
        CREATE TABLE consolidations (
            chat_id TEXT NOT NULL,
            consolidation_id TEXT NOT NULL,
            level TEXT NOT NULL,
            seq INTEGER NOT NULL DEFAULT 1,
            ord_from REAL NOT NULL,
            ord_to REAL NOT NULL,
            ig_time_from TEXT NOT NULL DEFAULT '',
            ig_time_to TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            summary_en TEXT NOT NULL,
            keywords_id TEXT NOT NULL DEFAULT '',
            source_ids TEXT NOT NULL DEFAULT '[]',
            entities TEXT NOT NULL DEFAULT '[]',
            importance INTEGER NOT NULL DEFAULT 3,
            status TEXT NOT NULL DEFAULT 'active',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (chat_id, consolidation_id)
        );
        INSERT INTO episodes (chat_id, episode_id, ord_from, ord_to, summary_en, keywords_id)
        VALUES ('c1', 'ep1', 1.0, 1.0, 'Met at harbor', 'harbor, lantern');
        INSERT INTO consolidations (chat_id, consolidation_id, level, ord_from, ord_to, title, summary_en, keywords_id, updated_at)
        VALUES ('c1', 'arc1', 'arc', 1.0, 5.0, 'Arc I', 'Harbor arc', 'harbor', 'now');
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    db.init_db()
    # Second init_db call must remain idempotent
    db.init_db()

    ep_cols = [r["name"] for r in db.read().execute("PRAGMA table_info(episodes)").fetchall()]
    con_cols = [r["name"] for r in db.read().execute("PRAGMA table_info(consolidations)").fetchall()]
    assert "keywords" in ep_cols and "keywords_id" not in ep_cols
    assert "keywords" in con_cols and "keywords_id" not in con_cols
    assert db.read().execute("SELECT keywords FROM episodes WHERE episode_id='ep1'").fetchone()["keywords"] == "harbor, lantern"
    assert db.read().execute("SELECT keywords FROM consolidations WHERE consolidation_id='arc1'").fetchone()["keywords"] == "harbor"
    db.close()
