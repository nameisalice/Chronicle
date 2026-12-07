"""End-to-end FastAPI TestClient verification for Chronicle Phase 1 API."""

import json
import numpy as np
from fastapi.testclient import TestClient

from chronicle.api.main import create_app
from chronicle.config import Settings
from chronicle.core.embeddings import EmbeddingClient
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


def test_api_end_to_end_flow(tmp_path):
    db = Database(tmp_path / "e2e.db")
    cfg = Settings(db_path=tmp_path / "e2e.db", api_token="secret123", settled_lag=1, chunk_size=2)
    app = create_app(settings=cfg, db=db, embed_client=_MockEmbed())
    client = TestClient(app)

    # /health works without token
    assert client.get("/health").status_code == 200
    # Protected endpoint enforces Bearer token
    assert client.post("/v1/sync", json={}).status_code == 401

    headers = {"Authorization": "Bearer secret123"}

    # 1. Create NPC with hard visual lock
    r_ent = client.post(
        "/v1/chats/c_e2e/entities",
        headers=headers,
        json={
            "canonical_name": "Elena Vance",
            "aliases": ["Elena", "Lady Elena"],
            "fields": {
                "visual.summary": {"value": "light-tan skin, dark brown eyes, black hair in low bun", "lock": "hard"},
                "attire.default": {"value": "gray-lavender clinic work dress, white apron", "lock": "hard"},
            },
        },
    )
    assert r_ent.status_code == 200
    eid = r_ent.json()["entity_id"]

    # 2. Sync 3 messages -> first 2 settle and queue an extraction chunk
    r_sync = client.post(
        "/v1/sync",
        headers=headers,
        json={
            "chat_id": "c_e2e",
            "narrator_name": "Grand Physician",
            "mode": "full",
            "settled_lag": 1,
            "chunk_size": 2,
            "messages": [
                {"uid": "m1", "ord": 1, "role": "user", "content_hash": "h1", "content": "Elena, how is the clinic ledger coming along?"},
                {"uid": "m2", "ord": 2, "role": "char", "content_hash": "h2", "content": "[ 🕰️ Time 08:00 AM | 🗓️ Thursday, October 14, 742 Crown Era | 📍 Harbor Clinic | 🌥️ Clear ]\nElena opened the four-column clinic ledger. 'All records are ready, my lord.'"},
                {"uid": "m3", "ord": 3, "role": "user", "content_hash": "h3", "content": "Good, keep it safe."},
            ],
        },
    )
    assert r_sync.status_code == 200
    assert r_sync.json()["jobs_queued"] == 1

    # 3. Claim job for LM Studio relay
    r_claim = client.post("/v1/jobs/claim", headers=headers, json={"chat_id": "c_e2e"})
    assert r_claim.status_code == 200
    job = r_claim.json()["job"]
    assert job is not None
    assert "lm_request" in job

    # 4. Submit LM Studio JSON result with valid evidence quote
    fake_lm_json = json.dumps(
        {
            "ops": [
                {
                    "op": "episode.add",
                    "summary_en": "Elena reported that all four-column clinic records were ready.",
                    "keywords": ["ledger", "four-column", "clinic report"],
                    "quotes": ["All records are ready, my lord."],
                    "entities": [eid],
                    "witnesses": [eid],
                    "location": "Harbor Clinic",
                    "importance": 4,
                    "evidence": {"uid": "m2", "quote": "Elena opened the four-column clinic ledger"},
                }
            ]
        }
    )
    r_res = client.post(
        f"/v1/jobs/{job['job_id']}/result",
        headers=headers,
        json={"raw_content": fake_lm_json, "extractor_model": "gemma-e4b"},
    )
    assert r_res.status_code == 200
    assert r_res.json()["applied"] == 1
    assert r_res.json()["embedded"] == 1

    # 5. Retrieve memory block and compile visual prompt
    r_ret = client.post(
        "/v1/retrieve",
        headers=headers,
        json={"chat_id": "c_e2e", "user_text": "Lady Elena, where is that clinic ledger?", "live_window_from_ord": 3.0, "budget": 900},
    )
    assert r_ret.status_code == 200
    ret = r_ret.json()
    assert ret["tokens"] <= 900
    assert "four-column clinic records" in ret["block"]

    r_vis = client.get(f"/v1/chats/c_e2e/visual/compile?entities={eid}", headers=headers)
    assert r_vis.status_code == 200
    assert "black hair in low bun" in r_vis.json()["positive"]

    r_st = client.get("/v1/chats/c_e2e/status", headers=headers)
    assert r_st.status_code == 200
    assert r_st.json()["messages"].get("extracted") == 2
    db.close()
