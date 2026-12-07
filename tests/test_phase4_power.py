"""Phase 4 tests: Hierarchical Consolidation, Time-Travel & Diff, World Sim, Shared Worlds, Reranker, VPS Fallback."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chronicle.api.main import create_app
from chronicle.config import Settings
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.manifest import ManifestItem, SyncRequest, reconcile_manifest
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.core.reranker import RerankerConfig, rerank_candidates
from chronicle.core.retrieval import RetrieveRequest, retrieve_memory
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


def _make_client(tmp_path, token: str = "tok_p4"):
    db_path = tmp_path / "phase4.db"
    db = Database(db_path)
    emb = _MockEmbed()
    cfg = Settings(db_path=db_path, api_token=token)
    app = create_app(settings=cfg, db=db, embed_client=emb)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client, db, cfg, emb, headers


@pytest.mark.asyncio
async def test_hierarchical_consolidation_non_destructive_and_recap_retrieval(tmp_path):
    client, db, _, emb, headers = _make_client(tmp_path)

    client.post(
        "/v1/chats/c_hc/entities",
        headers=headers,
        json={"entity_id": "npc_elena", "canonical_name": "Elena Vance"},
    )
    for i in range(1, 11):
        client.post(
            "/v1/chats/c_hc/episodes",
            headers=headers,
            json={
                "episode_id": f"ep_{i}",
                "ord_from": float(i),
                "ord_to": float(i),
                "ig_time": f"0001-01-{i:02d} 10:00",
                "location_id": "Clinic" if i <= 5 else "Harbor",
                "summary_en": f"Elena investigated herb supply batch #{i} for the northern plague.",
                "keywords": ["herbs", "plague"],
                "entities": ["npc_elena"],
                "witnesses": ["npc_elena"],
                "importance": 4 if i in (1, 5, 10) else 2,
            },
        )

    # Consolidate with 5 episodes/arc and 2 arcs/saga -> 2 Arcs + 1 Saga
    r_run = client.post(
        "/v1/chats/c_hc/consolidations/run",
        headers=headers,
        json={"episodes_per_arc": 5, "arcs_per_saga": 2, "min_episodes": 4},
    )
    assert r_run.status_code == 200
    data = r_run.json()
    assert data["arcs_created"] == 2
    assert data["sagas_created"] == 1
    assert data["uncovered_episodes"] == 0
    assert data["uncovered_arcs"] == 0

    # Raw episodes must remain completely untouched (non-destructive)
    raw_eps = client.get("/v1/chats/c_hc/episodes", headers=headers).json()["episodes"]
    assert len(raw_eps) == 10

    # Edit & retrieval recap check
    arc_id = data["arcs"][0]["consolidation_id"]
    r_patch = client.patch(
        f"/v1/chats/c_hc/consolidations/{arc_id}",
        headers=headers,
        json={"title": "Northern Plague Inquiry", "summary_en": "Elena traced tainted herb batches across Clinic."},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "Northern Plague Inquiry"

    recap = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c_hc",
            user_text="[OOC: RECAP Elena herbs plague]",
            live_window_from_ord=99.0,
            budget=900,
        ),
        embed_client=emb,
    )
    assert recap["tokens"] <= 900
    assert "Story Arcs:" in recap["block"]
    assert len(recap["debug"]["consolidations_used"]) >= 1

    # Delete consolidation leaves raw episodes intact
    assert (
        client.delete(f"/v1/chats/c_hc/consolidations/{arc_id}", headers=headers).status_code == 200
    )
    assert len(client.get("/v1/chats/c_hc/episodes", headers=headers).json()["episodes"]) == 10
    db.close()


def test_timetravel_snapshot_and_diff_accuracy(tmp_path):
    client, db, _, _, headers = _make_client(tmp_path)

    # ord 1..15 staged history
    v1 = validate_and_insert_ops(
        db,
        "c_tt",
        [OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha")],
        source_uid="m1",
        source_hash="h1",
        ord_val=1.0,
        source_kind="manual",
    )
    v2 = validate_and_insert_ops(
        db,
        "c_tt",
        [
            OpEnvelope(op="time.set", ig_time="0001-01-01 08:00"),
            OpEnvelope(op="relation.delta", a="npc_martha", b="user", metric="trust", delta=10, reason="first meeting"),
        ],
        source_uid="m2",
        source_hash="h2",
        ord_val=2.0,
        source_kind="manual",
    )
    v5 = validate_and_insert_ops(
        db,
        "c_tt",
        [
            OpEnvelope(
                op="episode.add",
                episode_id="ep_ledger",
                summary_en="Martha opened the locked cellar ledger.",
                entities=["npc_martha"],
                witnesses=["npc_martha"],
            ),
            OpEnvelope(
                op="fact.add",
                fact_id="f_cellar",
                statement_en="The cellar key is hidden in the clock.",
                secrecy="secret",
                subjects=["npc_martha"],
                knowers=["npc_martha"],
            ),
        ],
        source_uid="m5",
        source_hash="h5",
        ord_val=5.0,
        source_kind="manual",
    )
    v10 = validate_and_insert_ops(
        db,
        "c_tt",
        [
            OpEnvelope(op="entity.create", entity="npc_elise", canonical_name="Elise"),
            OpEnvelope(op="relation.set", a="npc_martha", b="npc_elise", metric="trust", value=40, reason="ally"),
        ],
        source_uid="m10",
        source_hash="h10",
        ord_val=10.0,
        source_kind="manual",
    )
    v15 = validate_and_insert_ops(
        db,
        "c_tt",
        [OpEnvelope(op="entity.delete", entity="npc_elise", reason="left story")],
        source_uid="m15",
        source_hash="h15",
        ord_val=15.0,
        source_kind="manual",
    )
    reproject_targets(
        db,
        "c_tt",
        [
            *v1["affected_targets"],
            *v2["affected_targets"],
            *v5["affected_targets"],
            *v10["affected_targets"],
            *v15["affected_targets"],
        ],
    )

    bounds = client.get("/v1/chats/c_tt/timetravel/bounds", headers=headers).json()
    assert bounds["min_ord"] == 1.0
    assert bounds["max_ord"] == 15.0
    assert len(bounds["milestones"]) >= 4

    # Snapshot at ord=3: only Martha exists, no episode/fact/Elise yet
    s3 = client.get("/v1/chats/c_tt/timetravel/snapshot?ord=3", headers=headers).json()
    s3_ids = {n["id"] for n in s3["nodes"]}
    assert "entity:npc_martha" in s3_ids
    assert "entity:npc_elise" not in s3_ids
    assert "episode:ep_ledger" not in s3_ids
    assert "fact:f_cellar" not in s3_ids

    # Snapshot at ord=12: Elise is alive, ep_ledger & f_cellar exist, trust relation=40
    s12 = client.get("/v1/chats/c_tt/timetravel/snapshot?ord=12", headers=headers).json()
    s12_ids = {n["id"] for n in s12["nodes"]}
    assert {"entity:npc_martha", "entity:npc_elise", "episode:ep_ledger", "fact:f_cellar"} <= s12_ids
    rel_12 = [e for e in s12["edges"] if e["type"] == "relation" and e["a"] == "npc_martha" and e["b"] == "npc_elise"]
    assert len(rel_12) == 1 and rel_12[0]["value"] == 40.0

    # Diff ord 3 -> ord 12
    diff = client.get("/v1/chats/c_tt/timetravel/diff?from_ord=3&to_ord=12", headers=headers).json()
    assert [e["entity_id"] for e in diff["entities_added"]] == ["npc_elise"]
    assert [ep["episode_id"] for ep in diff["episodes_added"]] == ["ep_ledger"]
    assert [f["fact_id"] for f in diff["facts_added"]] == ["f_cellar"]
    assert any(r["a"] == "npc_martha" and r["b"] == "npc_elise" and r["to"] == 40.0 for r in diff["relations_changed"])

    # Read-only guarantee: live DB at ord=15 still has npc_elise deleted!
    live_ents = {
        e["entity_id"]
        for e in client.get("/v1/chats/c_tt/entities", headers=headers).json()["entities"]
    }
    assert live_ents == {"npc_martha"}
    db.close()


@pytest.mark.asyncio
async def test_offscreen_world_sim_agendas_daily_budget_and_apply(tmp_path):
    client, db, _, emb, headers = _make_client(tmp_path)

    client.post(
        "/v1/chats/c_ws/entities",
        headers=headers,
        json={"entity_id": "npc_marcus", "canonical_name": "Marcus Vance"},
    )
    client.post(
        "/v1/chats/c_ws/entities",
        headers=headers,
        json={"entity_id": "npc_elena", "canonical_name": "Elena"},
    )
    client.put(
        "/v1/chats/c_ws/trackers/clock",
        headers=headers,
        json={"ig_time": "0001-01-05 09:00"},
    )

    ag1 = client.post(
        "/v1/chats/c_ws/worldsim/agendas",
        headers=headers,
        json={
            "entity_id": "npc_marcus",
            "goal": "Smuggle guild manifests out of the harbor",
            "current_step": "Bribe night watchman",
            "target_steps": 3,
            "cadence_days": 1,
            "auto_apply": False,
        },
    ).json()
    ag2 = client.post(
        "/v1/chats/c_ws/worldsim/agendas",
        headers=headers,
        json={
            "entity_id": "npc_elena",
            "goal": "Catalog rare nightshade roots",
            "target_steps": 2,
            "cadence_days": 1,
            "auto_apply": True,
        },
    ).json()
    assert ag1["entity_id"] == "npc_marcus"
    assert ag2["entity_id"] == "npc_elena"

    # Tick with daily budget = 1 -> only 1 event generated on Day 5
    r_tick = client.post(
        "/v1/chats/c_ws/worldsim/tick",
        headers=headers,
        json={"max_ticks_per_day": 1},
    )
    assert r_tick.status_code == 200
    tk = r_tick.json()
    assert len(tk["generated"]) == 1
    assert tk["budget_left"] == 0

    # Running tick again on Day 5 respects daily cap (0 new events)
    r_tick2 = client.post(
        "/v1/chats/c_ws/worldsim/tick",
        headers=headers,
        json={"max_ticks_per_day": 1},
    ).json()
    assert len(r_tick2["generated"]) == 0

    # Apply the proposed sim event -> creates private episode witnessed ONLY by Marcus
    sim_id = tk["generated"][0]["sim_id"]
    if tk["generated"][0]["status"] == "proposed":
        r_app = client.post(
            f"/v1/chats/c_ws/worldsim/log/{sim_id}/apply", headers=headers
        )
        assert r_app.status_code == 200

    eps = client.get("/v1/chats/c_ws/episodes", headers=headers).json()["episodes"]
    assert len(eps) == 1
    assert eps[0]["visibility"] == "private"
    assert eps[0]["witnesses"] == [tk["generated"][0]["entity_id"]]

    # Verify agenda progressed to 1
    ws_state = client.get("/v1/chats/c_ws/worldsim", headers=headers).json()
    progressed = [a for a in ws_state["agendas"] if a["entity_id"] == tk["generated"][0]["entity_id"]][0]
    assert progressed["progress"] == 1

    # Advance day -> another tick succeeds; dismiss works for proposed event
    client.put("/v1/chats/c_ws/trackers/clock", headers=headers, json={"ig_time": "0001-01-06 09:00"})
    tk_next = client.post("/v1/chats/c_ws/worldsim/tick", headers=headers, json={"max_ticks_per_day": 1}).json()
    assert len(tk_next["generated"]) == 1
    if tk_next["generated"][0]["status"] == "proposed":
        assert (
            client.post(
                f"/v1/chats/c_ws/worldsim/log/{tk_next['generated'][0]['sim_id']}/dismiss",
                headers=headers,
            ).status_code
            == 200
        )

    # Anti-omniscience check: Elena present alone should see off-scene note if Marcus's event is recalled
    client.put(
        "/v1/chats/c_ws/trackers/scene",
        headers=headers,
        json={"value": {"location_name": "Clinic", "present_entities": ["npc_elena"]}},
    )
    ret = await retrieve_memory(
        db,
        RetrieveRequest(chat_id="c_ws", user_text="What is Marcus smuggling at harbor?", budget=800),
        embed_client=emb,
    )
    assert "(off-scene; present NPCs don't know)" in ret["block"]
    db.close()


def test_shared_world_promote_and_cross_chat_overlay_isolation(tmp_path):
    client, db, _, _, headers = _make_client(tmp_path)

    # Create chat_a with canonical NPC + hard lock + public fact + custom calendar
    client.post(
        "/v1/chats/chat_a/entities",
        headers=headers,
        json={
            "entity_id": "npc_soren",
            "canonical_name": "Lady Soren",
            "aliases": ["Soren"],
            "fields": {"visual.summary": {"value": "silver hair, amber eyes", "lock": "hard"}},
        },
    )
    client.post(
        "/v1/chats/chat_a/facts",
        headers=headers,
        json={
            "fact_id": "f_treaty",
            "statement_en": "The northern salt treaty lasts ten years.",
            "secrecy": "public",
            "subjects": ["npc_soren"],
        },
    )
    client.post(
        "/v1/chats/chat_a/facts",
        headers=headers,
        json={
            "fact_id": "f_private_secret",
            "statement_en": "Chat A private secret must stay out of shared world.",
            "secrecy": "secret",
            "subjects": ["npc_soren"],
        },
    )

    cal_a = client.get("/v1/chats/chat_a/calendar", headers=headers).json()
    cal_a["name"] = "Valdris Chronology"
    cal_a["era_suffix"] = "CE"
    client.put("/v1/chats/chat_a/calendar", headers=headers, json=cal_a)

    # Create Shared World & promote chat_a
    w = client.post(
        "/v1/worlds",
        headers=headers,
        json={"name": "Shared Realm", "description": "Cross-card canonical registry"},
    ).json()
    wid = w["world_id"]

    prom = client.post(
        "/v1/chats/chat_a/world/promote",
        headers=headers,
        json={"world_id": wid, "include_public_facts": True, "copy_calendar": True},
    ).json()
    assert prom["entities_promoted"] == 1
    assert prom["facts_promoted"] == 1  # secret fact excluded!

    # Attach brand-new chat_b to Shared World -> inherits canonical entity, hard lock, public fact, calendar
    att = client.post(
        "/v1/chats/chat_b/world/attach",
        headers=headers,
        json={"world_id": wid, "sync_overlay": True},
    ).json()
    assert att["entities_added"] == 1
    assert att["facts_added"] == 1
    assert att["calendar_copied"] is True

    cal_b = client.get("/v1/chats/chat_b/calendar", headers=headers).json()
    assert cal_b["name"] == "Valdris Chronology"

    # Local edit inside chat_b MUST NOT leak to chat_a and MUST survive re-attaching
    client.patch(
        "/v1/chats/chat_b/entities/npc_soren",
        headers=headers,
        json={"fields": {"status.summary": {"value": "injured in chat_b only", "lock": "none"}}},
    )
    client.patch(
        "/v1/chats/chat_b/entities/npc_soren",
        headers=headers,
        json={"fields": {"visual.summary": {"value": "silver hair, scarred cheek in chat_b", "lock": "hard"}}},
    )

    att2 = client.post(
        "/v1/chats/chat_b/world/attach",
        headers=headers,
        json={"world_id": wid, "sync_overlay": True},
    ).json()
    assert att2["entities_added"] == 0
    assert att2["fields_added"] == 0

    ents_b = {e["entity_id"]: e for e in client.get("/v1/chats/chat_b/entities", headers=headers).json()["entities"]}
    flds_b = {f["path"]: f["value"] for f in ents_b["npc_soren"]["fields"]}
    assert flds_b["visual.summary"] == "silver hair, scarred cheek in chat_b"
    assert flds_b["status.summary"] == "injured in chat_b only"

    ents_a = {e["entity_id"]: e for e in client.get("/v1/chats/chat_a/entities", headers=headers).json()["entities"]}
    flds_a = {f["path"]: f["value"] for f in ents_a["npc_soren"]["fields"]}
    assert flds_a["visual.summary"] == "silver hair, amber eyes"
    assert "status.summary" not in flds_a
    db.close()


@pytest.mark.asyncio
async def test_reranker_hybrid_lexical_and_remote_fallback(tmp_path):
    _, db, _, emb, _ = _make_client(tmp_path)

    cands = [
        {
            "episode_id": "ep_noise",
            "score": 0.032,
            "channels": ["vec#1"],
            "ep": {
                "summary_en": "Guests dined in the main hall discussing autumn weather.",
                "keywords": "dinner, weather",
                "quotes": json.dumps(["The evening breeze feels cool tonight."]),
                "location_id": "Main Hall",
                "entities": json.dumps(["npc_other"]),
            },
        },
        {
            "episode_id": "ep_target",
            "score": 0.025,
            "channels": ["fts#2"],
            "ep": {
                "summary_en": "Martha hid the brass ledger key inside the cold wine cellar.",
                "keywords": "brass key, wine cellar",
                "quotes": json.dumps(["Keep the brass key in the wine cellar."]),
                "location_id": "Wine Cellar",
                "entities": json.dumps(["npc_martha"]),
            },
        },
    ]

    # Off mode leaves order untouched
    same = await rerank_candidates("brass key wine cellar", cands, config=RerankerConfig(mode="off"))
    assert same[0]["episode_id"] == "ep_noise"

    # Hybrid lexical mode flips exact phrase match to top 1
    lex = await rerank_candidates(
        "Martha where is the brass key in the wine cellar?",
        cands,
        config=RerankerConfig(mode="hybrid_lexical"),
        active_cast={"npc_martha"},
    )
    assert lex[0]["episode_id"] == "ep_target"
    assert "rerank:lex" in lex[0]["channels"]

    # Remote unreachable mode falls back cleanly to hybrid_lexical without raising
    fb = await rerank_candidates(
        "Martha where is the brass key in the wine cellar?",
        cands,
        config=RerankerConfig(mode="remote_http", url="http://127.0.0.1:59999/rerank", timeout_sec=0.2),
        active_cast={"npc_martha"},
    )
    assert fb[0]["episode_id"] == "ep_target"

    # End-to-end RetrieveRequest with reranker_mode='hybrid_lexical'
    v = validate_and_insert_ops(
        db,
        "c_rr",
        [
            OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha"),
            OpEnvelope(
                op="episode.add",
                episode_id="ep_k1",
                summary_en="Martha discussed routine laundry duties.",
                keywords="laundry",
                entities=["npc_martha"],
            ),
            OpEnvelope(
                op="episode.add",
                episode_id="ep_k2",
                summary_en="Martha locked the brass cellar key in the wine barrel.",
                keywords="brass key, cellar",
                entities=["npc_martha"],
            ),
        ],
        source_uid="m1",
        source_hash="h1",
        ord_val=1.0,
        source_kind="manual",
    )
    reproject_targets(db, "c_rr", v["affected_targets"])

    res = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c_rr",
            user_text="Martha where is the brass key?",
            live_window_from_ord=10.0,
            budget=800,
            reranker_mode="hybrid_lexical",
        ),
        embed_client=emb,
    )
    assert res["debug"]["reranker_used"] == "hybrid_lexical"
    assert "brass cellar key" in res["block"]
    db.close()


@pytest.mark.asyncio
async def test_vps_fallback_worker_processes_stale_job_e2e(tmp_path):
    _, db, cfg, emb, _ = _make_client(tmp_path)

    msgs = [
        ManifestItem(uid="u1", ord=1, role="user", content_hash="h1", content="Elena, is the tonic ready yet?"),
        ManifestItem(uid="a1", ord=2, role="char", content_hash="h2", content="Elena nodded calmly. 'The blue-fever tonic has already been bottled.'"),
        ManifestItem(uid="u2", ord=3, role="user", content_hash="h3", content="Good."),
    ]
    sync_res = reconcile_manifest(
        db,
        SyncRequest(chat_id="c_vps", messages=msgs, settled_lag=1, chunk_size=2, enqueue_extraction=True),
    )
    assert sync_res["jobs_queued"] == 1

    async def _fake_remote(_lm_req):
        payload = {
            "ops": [
                {
                    "op": "entity.create",
                    "ref": "new:elena",
                    "kind": "npc",
                    "canonical_name": "Elena",
                    "evidence": {"uid": "a1", "quote": "Elena nodded calmly"},
                },
                {
                    "op": "episode.add",
                    "summary_en": "Elena poured the blue-fever tonic into a bottle.",
                    "keywords": ["blue-fever tonic"],
                    "entities": ["new:elena"],
                    "witnesses": ["new:elena"],
                    "importance": 4,
                    "evidence": {"uid": "a1", "quote": "blue-fever tonic has already been bottled"},
                },
            ]
        }
        return json.dumps(payload), "json_schema"

    # Fresh job is skipped when min_age_sec=120
    skip_res = await process_one_stale_job(
        db, cfg, embed_client=emb, min_age_sec=120, extractor_fn=_fake_remote
    )
    assert skip_res["processed"] is False
    assert skip_res["reason"] == "no_stale_pending_jobs"

    # Backdate job created_at to simulate stale job abandoned by PC relay
    old_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(timespec="seconds")
    with db.transaction() as conn:
        conn.execute("UPDATE jobs SET created_at=? WHERE chat_id='c_vps'", (old_iso,))

    run_res = await process_one_stale_job(
        db, cfg, embed_client=emb, min_age_sec=120, extractor_fn=_fake_remote
    )
    assert run_res["processed"] is True
    assert run_res["applied"] == 2
    assert run_res["embedded"] == 1

    # Messages marked extracted & job marked done
    ext_cnt = db.read().execute(
        "SELECT COUNT(*) FROM messages WHERE chat_id='c_vps' AND status='extracted'"
    ).fetchone()[0]
    assert ext_cnt == 2
    job_st = db.read().execute("SELECT status FROM jobs WHERE chat_id='c_vps'").fetchone()["status"]
    assert job_st == "done"
    db.close()
