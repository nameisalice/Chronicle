"""Phase 3 tests: Chronicle Studio UI static serving, graph API, full CRUD overrides, merge, and provenance."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chronicle.api.main import create_app
from chronicle.config import Settings
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_all, reproject_targets
from chronicle.db.database import Database


class _TrackingMockEmbed(EmbeddingClient):
    def __init__(self) -> None:
        super().__init__()
        self.embedded_calls: list[list[str]] = []

    async def embed_texts(self, formatted_inputs: list[str]) -> list[np.ndarray]:
        self.embedded_calls.append(list(formatted_inputs))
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


def _make_client(tmp_path, token: str = "secret123"):
    db_path = tmp_path / "studio.db"
    db = Database(db_path)
    emb = _TrackingMockEmbed()
    cfg = Settings(db_path=db_path, api_token=token)
    app = create_app(settings=cfg, db=db, embed_client=emb)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client, db, emb, headers


def test_studio_ui_static_and_auth_boundary(tmp_path):
    client, db, _, headers = _make_client(tmp_path, token="tok_studio")

    # Root redirects to /ui/, static shell is accessible without token (zero user data inside)
    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code in (302, 307)
    assert r_root.headers["location"].endswith("/ui/")

    r_ui = client.get("/ui/")
    assert r_ui.status_code == 200
    assert "Chronicle Studio" in r_ui.text
    assert 'href="/ui/docs.html"' in r_ui.text

    r_docs = client.get("/ui/docs.html")
    assert r_docs.status_code == 200
    assert "Chronicle Documentation" in r_docs.text

    r_js = client.get("/ui/graph.js")
    assert r_js.status_code == 200
    assert "no-store" in r_js.headers.get("cache-control", "")
    assert "ForceGraph" in r_js.text

    # Protected /v1/chats and /graph strictly reject missing/invalid tokens
    # while still returning CORS headers for Tauri/local WebView origins.
    r_unauth = client.get("/v1/chats", headers={"Origin": "http://tauri.localhost"})
    assert r_unauth.status_code == 401
    assert r_unauth.headers.get("access-control-allow-origin") == "http://tauri.localhost"
    assert client.get("/v1/chats", headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert client.get("/v1/chats", headers=headers).status_code == 200
    db.close()


def test_episode_edit_preserves_ord_updates_fts_and_delete(tmp_path):
    client, db, emb, headers = _make_client(tmp_path)

    # Seed chat + extracted episode at ord=10.0 with a typo
    v0 = validate_and_insert_ops(
        db,
        "c_ep",
        [
            OpEnvelope(op="entity.create", entity="npc_elena", canonical_name="Elena"),
            OpEnvelope(
                op="episode.add",
                episode_id="ep_10",
                ig_time="Nov 14, 742 08:00",
                location="Harbor Clinc",
                summary_en="Elena treated injured patients at Harbor Clinc.",
                keywords=["harbor clinc", "medicine"],
                entities=["npc_elena"],
                witnesses=["npc_elena"],
                importance=4,
            ),
        ],
        source_uid="m10",
        source_hash="h10",
        ord_val=10.0,
        source_kind="manual",
    )
    reproject_targets(db, "c_ep", v0["affected_targets"])

    # Edit spelling + date via Studio PATCH
    r_patch = client.patch(
        "/v1/chats/c_ep/episodes/ep_10",
        headers=headers,
        json={
            "summary_en": "Elena treated injured patients at Harbor Clinic.",
            "location_id": "Harbor Clinic",
            "keywords": ["harbor clinic", "medicine"],
            "ig_time": "Nov 15, 742 09:30",
        },
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["embedded"] >= 1

    # Verify ord preserved, summary/date updated, FTS5 matches fixed spelling only
    ep = db.read().execute(
        "SELECT * FROM episodes WHERE chat_id='c_ep' AND episode_id='ep_10'"
    ).fetchone()
    assert ep["ord_from"] == 10.0
    assert ep["ig_time"] == "Nov 15, 742 09:30"
    assert "Harbor Clinic" in ep["summary_en"]

    fts_good = db.read().execute(
        "SELECT episode_id FROM episodes_fts WHERE chat_id='c_ep' AND episodes_fts MATCH 'clinic'"
    ).fetchall()
    fts_old = db.read().execute(
        "SELECT episode_id FROM episodes_fts WHERE chat_id='c_ep' AND episodes_fts MATCH 'clinc'"
    ).fetchall()
    assert len(fts_good) == 1
    assert len(fts_old) == 0

    # Survives full deterministic reprojection
    reproject_all(db, "c_ep")
    ep2 = db.read().execute(
        "SELECT summary_en FROM episodes WHERE chat_id='c_ep' AND episode_id='ep_10'"
    ).fetchone()
    assert "Clinic" in ep2["summary_en"]

    # Delete episode -> gone from episodes, FTS, embeddings, and graph; survives reproject_all
    r_del = client.delete("/v1/chats/c_ep/episodes/ep_10", headers=headers)
    assert r_del.status_code == 200
    assert (
        db.read()
        .execute("SELECT 1 FROM episodes WHERE chat_id='c_ep' AND episode_id='ep_10'")
        .fetchone()
        is None
    )
    assert (
        db.read()
        .execute("SELECT 1 FROM episodes_fts WHERE chat_id='c_ep' AND episode_id='ep_10'")
        .fetchone()
        is None
    )
    assert (
        db.read()
        .execute(
            "SELECT 1 FROM embeddings WHERE chat_id='c_ep' AND item_type='episode' AND ref_id='ep_10'"
        )
        .fetchone()
        is None
    )
    reproject_all(db, "c_ep")
    assert (
        db.read()
        .execute("SELECT 1 FROM episodes WHERE chat_id='c_ep' AND episode_id='ep_10'")
        .fetchone()
        is None
    )
    db.close()


def test_facts_knowledge_matrix_and_relations_crud(tmp_path):
    client, db, _, headers = _make_client(tmp_path)

    client.post(
        "/v1/chats/c_kr/entities",
        headers=headers,
        json={"entity_id": "npc_a", "canonical_name": "Elena"},
    )
    client.post(
        "/v1/chats/c_kr/entities",
        headers=headers,
        json={"entity_id": "npc_b", "canonical_name": "Marcus"},
    )

    # Create fact & edit it
    r_f = client.post(
        "/v1/chats/c_kr/facts",
        headers=headers,
        json={
            "fact_id": "f_vault",
            "statement_en": "The duke hid gold under the altar.",
            "truth": "true",
            "secrecy": "secret",
            "subjects": ["npc_a"],
            "knowers": ["npc_a"],
        },
    )
    assert r_f.status_code == 200
    assert (
        client.patch(
            "/v1/chats/c_kr/facts/f_vault",
            headers=headers,
            json={"statement_en": "The duke hid silver coins under the altar."},
        ).status_code
        == 200
    )

    # Toggle knowledge stances via Matrix API
    assert (
        client.put(
            "/v1/chats/c_kr/knowledge",
            headers=headers,
            json={"entity_id": "npc_b", "fact_id": "f_vault", "stance": "believes_false", "via": "rumor"},
        ).status_code
        == 200
    )
    graph = client.get("/v1/chats/c_kr/graph", headers=headers).json()
    know_edges = [e for e in graph["edges"] if e["type"] == "knowledge" and e["fact_id"] == "f_vault"]
    by_ent = {e["entity_id"]: e["stance"] for e in know_edges}
    assert by_ent["npc_a"] == "knows"
    assert by_ent["npc_b"] == "believes_false"

    # Relation delta accumulated then directly overridden via PUT /relations & deleted via DELETE /relations
    v_rel = validate_and_insert_ops(
        db,
        "c_kr",
        [
            OpEnvelope(op="relation.delta", a="npc_a", b="npc_b", metric="trust", delta=10),
            OpEnvelope(op="relation.delta", a="npc_a", b="npc_b", metric="trust", delta=10),
        ],
        source_uid="m1",
        source_hash="h1",
        ord_val=2.0,
        source_kind="manual",
    )
    reproject_targets(db, "c_kr", v_rel["affected_targets"])

    assert (
        client.put(
            "/v1/chats/c_kr/relations",
            headers=headers,
            json={"a": "npc_a", "b": "npc_b", "metric": "trust", "value": -35, "reason": "Betrayal"},
        ).status_code
        == 200
    )
    reproject_all(db, "c_kr")
    rel_row = db.read().execute(
        "SELECT value, last_reason FROM relations WHERE chat_id='c_kr' AND a='npc_a' AND b='npc_b'"
    ).fetchone()
    assert rel_row["value"] == -35.0
    assert rel_row["last_reason"] == "Betrayal"

    assert (
        client.delete(
            "/v1/chats/c_kr/relations?a=npc_a&b=npc_b&metric=trust", headers=headers
        ).status_code
        == 200
    )
    reproject_all(db, "c_kr")
    assert (
        db.read()
        .execute("SELECT 1 FROM relations WHERE chat_id='c_kr' AND a='npc_a' AND b='npc_b'")
        .fetchone()
        is None
    )

    # Delete fact cleans facts + knowledge + embeddings
    assert client.delete("/v1/chats/c_kr/facts/f_vault", headers=headers).status_code == 200
    reproject_all(db, "c_kr")
    assert db.read().execute("SELECT 1 FROM facts WHERE chat_id='c_kr'").fetchone() is None
    assert db.read().execute("SELECT 1 FROM knowledge WHERE chat_id='c_kr'").fetchone() is None
    db.close()


def test_entity_edit_alias_field_delete_and_merge(tmp_path):
    client, db, _, headers = _make_client(tmp_path)

    # Create canonical npc_martha (initially misspelled as 'Marthaa') + duplicate npc_marta
    client.post(
        "/v1/chats/c_mrg/entities",
        headers=headers,
        json={
            "entity_id": "npc_martha",
            "canonical_name": "Marthaa",
            "aliases": ["WrongAlias", "Lady Martha"],
            "fields": {
                "visual.summary": {"value": "dark hair", "lock": "hard"},
                "bio.temp": {"value": "remove me", "lock": "none"},
            },
        },
    )
    client.post(
        "/v1/chats/c_mrg/entities",
        headers=headers,
        json={
            "entity_id": "npc_marta",
            "canonical_name": "Marta",
            "aliases": ["Sister Marta"],
            "fields": {
                "visual.summary": {"value": "should not overwrite martha"},
                "bio.hobby": {"value": "gardening"},
            },
        },
    )
    client.post(
        "/v1/chats/c_mrg/entities",
        headers=headers,
        json={"entity_id": "npc_clara", "canonical_name": "Clara"},
    )

    # Fix spelling, remove WrongAlias, delete bio.temp
    assert (
        client.patch(
            "/v1/chats/c_mrg/entities/npc_martha",
            headers=headers,
            json={
                "canonical_name": "Martha",
                "aliases_remove": ["WrongAlias", "Marthaa"],
                "fields_delete": [{"path": "bio.temp", "layer": "base"}],
            },
        ).status_code
        == 200
    )

    # Verify AI extract entity.create cannot revert manual spelling fix
    ext = validate_and_insert_ops(
        db,
        "c_mrg",
        [
            OpEnvelope(
                op="entity.create",
                entity="npc_martha",
                canonical_name="Marthaa",
                evidence={"uid": "m5", "quote": "Marthaa waved"},
            )
        ],
        source_uid="m5",
        source_hash="h5",
        ord_val=5.0,
        source_kind="extract",
        fallback_text="Marthaa waved warmly.",
    )
    reproject_targets(db, "c_mrg", ext["affected_targets"])

    # Attach episode, fact, relation, thread to duplicate npc_marta
    client.post(
        "/v1/chats/c_mrg/episodes",
        headers=headers,
        json={
            "episode_id": "ep_m",
            "summary_en": "Marta gave bread to Clara.",
            "entities": ["npc_marta", "npc_clara"],
            "witnesses": ["npc_marta"],
        },
    )
    client.put(
        "/v1/chats/c_mrg/relations",
        headers=headers,
        json={"a": "npc_marta", "b": "npc_clara", "metric": "trust", "value": 40, "reason": "helped"},
    )
    client.put(
        "/v1/chats/c_mrg/relations",
        headers=headers,
        json={"a": "npc_martha", "b": "npc_clara", "metric": "trust", "value": 15, "reason": "older"},
    )
    client.post(
        "/v1/chats/c_mrg/threads",
        headers=headers,
        json={"thread_id": "thr_m", "text_en": "Return basket to Marta", "entities": ["npc_marta"]},
    )

    # Merge npc_marta -> npc_martha
    r_mrg = client.post(
        "/v1/chats/c_mrg/entities/merge",
        headers=headers,
        json={"source_entity_id": "npc_marta", "target_entity_id": "npc_martha"},
    )
    assert r_mrg.status_code == 200
    assert r_mrg.json()["episodes_updated"] == 1
    assert r_mrg.json()["threads_updated"] == 1

    reproject_all(db, "c_mrg")

    ents = {
        e["entity_id"]: e
        for e in client.get("/v1/chats/c_mrg/entities", headers=headers).json()["entities"]
    }
    assert "npc_marta" not in ents
    assert ents["npc_martha"]["canonical_name"] == "Martha"
    assert "Marta" in ents["npc_martha"]["aliases"]
    assert "Sister Marta" in ents["npc_martha"]["aliases"]
    assert "WrongAlias" not in ents["npc_martha"]["aliases"]

    flds = {f["path"]: f["value"] for f in ents["npc_martha"]["fields"]}
    assert flds["visual.summary"] == "dark hair"
    assert flds["bio.hobby"] == "gardening"
    assert "bio.temp" not in flds

    rels = client.get("/v1/chats/c_mrg/relations", headers=headers).json()["relations"]
    assert len(rels) == 1
    assert rels[0]["a"] == "npc_martha"
    assert rels[0]["value"] == 55.0

    eps = client.get("/v1/chats/c_mrg/episodes", headers=headers).json()["episodes"]
    assert eps[0]["entities"] == ["npc_martha", "npc_clara"]
    assert eps[0]["witnesses"] == ["npc_martha"]
    db.close()


def test_threads_trackers_clock_override_and_graph_payload(tmp_path):
    client, db, _, headers = _make_client(tmp_path)

    # Entities: npc + location
    client.post(
        "/v1/chats/c_gr/entities",
        headers=headers,
        json={"entity_id": "npc_elena", "kind": "npc", "canonical_name": "Elena"},
    )
    client.post(
        "/v1/chats/c_gr/entities",
        headers=headers,
        json={"entity_id": "npc_clara", "kind": "npc", "canonical_name": "Clara"},
    )
    client.post(
        "/v1/chats/c_gr/entities",
        headers=headers,
        json={"entity_id": "loc_clinic", "kind": "location", "canonical_name": "Clinic"},
    )

    # Clock set forward then manually overridden BACKWARDS
    assert (
        client.put(
            "/v1/chats/c_gr/trackers/clock",
            headers=headers,
            json={"ig_time": "0001-01-10 12:00"},
        ).status_code
        == 200
    )
    r_back = client.put(
        "/v1/chats/c_gr/trackers/clock",
        headers=headers,
        json={"ig_time": "0001-01-05 09:00"},
    )
    assert r_back.status_code == 200
    assert r_back.json()["clock"]["iso_ig"] == "0001-01-05 09:00"

    # Location tracker + Thread + Episode + Fact + Relation
    client.put(
        "/v1/chats/c_gr/trackers/loc.npc_elena",
        headers=headers,
        json={"value": "Clinic"},
    )
    client.post(
        "/v1/chats/c_gr/episodes",
        headers=headers,
        json={
            "episode_id": "ep_1",
            "summary_en": "Elena and Clara examined herbs at Clinic.",
            "location_id": "Clinic",
            "entities": ["npc_elena", "npc_clara"],
            "witnesses": ["npc_elena", "npc_clara"],
        },
    )
    client.post(
        "/v1/chats/c_gr/facts",
        headers=headers,
        json={
            "fact_id": "f_herb",
            "statement_en": "Nightshade is kept in the top drawer.",
            "secrecy": "secret",
            "subjects": ["npc_elena"],
            "knowers": ["npc_elena"],
        },
    )
    client.put(
        "/v1/chats/c_gr/relations",
        headers=headers,
        json={"a": "npc_elena", "b": "npc_clara", "metric": "trust", "value": 30},
    )
    r_thr = client.post(
        "/v1/chats/c_gr/threads",
        headers=headers,
        json={"thread_id": "thr_1", "text_en": "Deliver tonic", "entities": ["npc_elena"], "due_ig_time": "+2d"},
    )
    assert r_thr.status_code == 200
    assert (
        client.patch(
            "/v1/chats/c_gr/threads/thr_1",
            headers=headers,
            json={"status": "resolved"},
        ).status_code
        == 200
    )

    graph = client.get("/v1/chats/c_gr/graph", headers=headers).json()
    node_groups = {n["group"] for n in graph["nodes"]}
    edge_types = {e["type"] for e in graph["edges"]}
    assert {"npc", "location", "episode", "fact", "thread"} <= node_groups
    assert {
        "relation",
        "knowledge",
        "episode_entity",
        "episode_location",
        "entity_location",
        "fact_subject",
        "thread_entity",
        "co_occurrence",
    } <= edge_types

    # Ops audit trail + thread/tracker delete
    ops_res = client.get("/v1/chats/c_gr/ops?entity_id=npc_elena", headers=headers).json()
    assert len(ops_res["ops"]) >= 1
    assert client.delete("/v1/chats/c_gr/threads/thr_1", headers=headers).status_code == 200
    assert client.delete("/v1/chats/c_gr/trackers/loc.npc_elena", headers=headers).status_code == 200
    assert client.delete("/v1/chats/c_gr/entities/npc_clara", headers=headers).status_code == 200

    reproject_all(db, "c_gr")
    graph_after = client.get("/v1/chats/c_gr/graph", headers=headers).json()
    node_ids_after = {n["id"] for n in graph_after["nodes"]}
    assert "thread:thr_1" not in node_ids_after
    assert "entity:npc_clara" not in node_ids_after
    assert len([e for e in graph_after["edges"] if e["type"] == "entity_location"]) == 0
    db.close()


def test_delete_chat_cascades_cleanly_and_revision_endpoint(tmp_path):
    client, db, _, headers = _make_client(tmp_path)

    r_rev0 = client.get("/v1/studio/revision", headers=headers).json()
    assert r_rev0["chat_count"] == 0
    assert r_rev0["chat_exists"] is False

    # Create chat + entity + episode
    assert (
        client.post(
            "/v1/chats/c_del/entities",
            headers=headers,
            json={"entity_id": "npc_mira", "kind": "npc", "canonical_name": "Mira", "aliases": ["Lady Mira"]},
        ).status_code
        == 200
    )
    r_rev1 = client.get("/v1/studio/revision?chat_id=c_del", headers=headers).json()
    assert r_rev1["chat_count"] == 1
    assert r_rev1["chat_exists"] is True
    assert r_rev1["chats_sig"] != r_rev0["chats_sig"]
    assert r_rev1["chat_rev"]

    assert (
        client.post(
            "/v1/chats/c_del/episodes",
            headers=headers,
            json={"summary_en": "Mira arrived at dawn.", "entities": ["npc_mira"], "importance": 3},
        ).status_code
        == 200
    )
    r_rev2 = client.get("/v1/studio/revision?chat_id=c_del", headers=headers).json()
    assert r_rev2["chat_rev"] != r_rev1["chat_rev"]

    # Delete chat permanently & confirm FTS + relational rows are wiped
    r_del = client.delete("/v1/chats/c_del", headers=headers)
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True

    assert db.read().execute("SELECT COUNT(*) FROM episodes_fts WHERE chat_id='c_del'").fetchone()[0] == 0
    assert db.read().execute("SELECT COUNT(*) FROM names_fts WHERE chat_id='c_del'").fetchone()[0] == 0
    assert db.read().execute("SELECT COUNT(*) FROM consolidations_fts WHERE chat_id='c_del'").fetchone()[0] == 0
    assert db.read().execute("SELECT COUNT(*) FROM chats WHERE chat_id='c_del'").fetchone()[0] == 0

    r_rev3 = client.get("/v1/studio/revision?chat_id=c_del", headers=headers).json()
    assert r_rev3["chat_count"] == 0
    assert r_rev3["chat_exists"] is False
    assert r_rev3["chats_sig"] != r_rev2["chats_sig"]

    assert client.delete("/v1/chats/c_del", headers=headers).status_code == 404
    db.close()


def test_extractor_prompt_default_and_retry_failed_jobs(tmp_path):
    from chronicle.core.extractor_prompt import EXTRACTOR_SYSTEM_PROMPT

    client, db, _, headers = _make_client(tmp_path)

    r_prompt = client.get("/v1/extractor/prompt-default", headers=headers)
    assert r_prompt.status_code == 200
    assert r_prompt.json()["system_prompt"] == EXTRACTOR_SYSTEM_PROMPT

    # Seed chat + a failed job
    assert (
        client.post(
            "/v1/chats/c_retry/entities",
            headers=headers,
            json={"entity_id": "npc_nora", "canonical_name": "Nora"},
        ).status_code
        == 200
    )
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO jobs (chat_id, job_key, kind, payload, status, attempts, error, created_at)
            VALUES ('c_retry', 'jk_fail_1', 'extract_chunk', '{"lm_request":{}}', 'failed', 3, 'parse_error', '2026-12-01T00:00:00Z')
            """
        )

    r_retry = client.post("/v1/chats/c_retry/jobs/retry-failed", headers=headers)
    assert r_retry.status_code == 200
    assert r_retry.json() == {"ok": True, "chat_id": "c_retry", "retried": 1}

    row = db.read().execute("SELECT status, attempts, error FROM jobs WHERE job_key='jk_fail_1'").fetchone()
    assert row["status"] == "pending"
    assert row["attempts"] == 0
    assert row["error"] == ""
    db.close()


def test_auto_player_entity_user_ref_normalization_and_graph_alias_resolution(tmp_path):
    from chronicle.core.manifest import ManifestItem, SyncRequest, reconcile_manifest
    from chronicle.core.shared_world import create_world, promote_chat_to_world

    client, db, _, headers = _make_client(tmp_path)

    # 1. Initial sync auto-creates generic 'player' entity (kind='user') idempotently
    msgs = [
        ManifestItem(uid="m1", ord=1.0, role="user", content_hash="h1", content="Hello Aria."),
        ManifestItem(uid="m2", ord=2.0, role="char", content_hash="h2", content="Welcome to Clinic."),
    ]
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_plr",
            user_name="Aria",
            messages=msgs,
            settled_lag=1,
            enqueue_extraction=False,
            run_harvester=False,
        ),
    )
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_plr",
            user_name="Aria",
            messages=msgs,
            settled_lag=1,
            enqueue_extraction=False,
            run_harvester=False,
        ),
    )

    plr_ent = db.read().execute(
        "SELECT * FROM entities WHERE chat_id='c_plr' AND entity_id='player'"
    ).fetchone()
    assert plr_ent is not None
    assert plr_ent["kind"] == "user"
    assert plr_ent["canonical_name"] == "Player"
    plr_ops_cnt = db.read().execute(
        "SELECT COUNT(*) FROM ops WHERE chat_id='c_plr' AND target='entity:player'"
    ).fetchone()[0]
    assert plr_ops_cnt == 1

    aliases = {
        r["alias_display"].lower()
        for r in db.read()
        .execute("SELECT alias_display FROM entity_aliases WHERE chat_id='c_plr' AND entity_id='player'")
        .fetchall()
    }
    assert {"player", "user"} <= aliases

    # 2. Manual rename survives subsequent sync
    assert (
        client.patch(
            "/v1/chats/c_plr/entities/player",
            headers=headers,
            json={"canonical_name": "Protagonist"},
        ).status_code
        == 200
    )
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_plr",
            messages=msgs,
            settled_lag=1,
            enqueue_extraction=False,
            run_harvester=False,
        ),
    )
    plr_after_rename = db.read().execute(
        "SELECT canonical_name FROM entities WHERE chat_id='c_plr' AND entity_id='player'"
    ).fetchone()
    assert plr_after_rename["canonical_name"] == "Protagonist"

    # 3. Op normalization maps 'user' / '{{user}}' / 'loc.user' -> 'player' when user entity exists
    v_norm = validate_and_insert_ops(
        db,
        "c_plr",
        [
            OpEnvelope(op="entity.create", entity="npc_marcus", kind="npc", canonical_name="Marcus"),
            OpEnvelope(op="entity.create", entity="location_clinic", kind="location", canonical_name="Clinic"),
            OpEnvelope(op="entity.create", entity="npc_tenant", kind="npc", canonical_name="Tenant"),
            OpEnvelope(op="relation.delta", a="npc_marcus", b="user", metric="trust", delta=10, reason="helped"),
            OpEnvelope(op="tracker.set", key="loc.user", value="location_clinic"),
            OpEnvelope(
                op="fact.add",
                fact_id="f_shared",
                statement_en="Clinic ledger is locked.",
                secrecy="public",
                subjects=["npc_marcus", "{{user}}"],
                knowers=["player", "user"],
            ),
        ],
        source_uid="m1",
        source_hash="h1",
        ord_val=1.0,
        source_kind="manual",
    )
    # Simulate an extractor trying to spawn duplicate 'user' entity -> collapses onto 'player'
    v_ext = validate_and_insert_ops(
        db,
        "c_plr",
        [
            OpEnvelope(
                op="entity.create",
                ref="new:dup_usr",
                kind="user",
                canonical_name="user",
                evidence={"uid": "m1", "quote": "Hello Aria"},
            ),
            OpEnvelope(
                op="relation.delta",
                a="npc_tenant",
                b="new:dup_usr",
                metric="respect",
                delta=8,
                reason="polite",
                evidence={"uid": "m1", "quote": "Hello Aria"},
            ),
        ],
        source_uid="m1",
        source_hash="h1",
        ord_val=1.5,
        source_kind="extract",
        source_texts_by_uid={"m1": "Hello Aria. Welcome to Clinic."},
    )
    reproject_targets(db, "c_plr", [*v_norm["affected_targets"], *v_ext["affected_targets"]])

    assert (
        db.read()
        .execute("SELECT COUNT(*) FROM entities WHERE chat_id='c_plr' AND kind='user' AND active=1")
        .fetchone()[0]
        == 1
    )
    rel_row = db.read().execute(
        "SELECT value FROM relations WHERE chat_id='c_plr' AND a='npc_marcus' AND b='player' AND metric='trust'"
    ).fetchone()
    assert rel_row is not None and rel_row["value"] == 10.0
    rel_tenant = db.read().execute(
        "SELECT value FROM relations WHERE chat_id='c_plr' AND a='npc_tenant' AND b='player' AND metric='respect'"
    ).fetchone()
    assert rel_tenant is not None and rel_tenant["value"] == 8.0
    assert (
        db.read()
        .execute("SELECT value FROM trackers WHERE chat_id='c_plr' AND key='loc.player'")
        .fetchone()
        is not None
    )

    # 4. Simulate legacy/dangling refs directly in materialized tables & verify graph resolves them with unique edge IDs
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO relations (chat_id, a, b, metric, value, last_reason, updated_ord)
            VALUES ('c_plr', 'npc_marcus', 'user', 'affection', 15.0, 'legacy alias', 2.0)
            """
        )
        conn.execute(
            """
            INSERT INTO episodes (chat_id, episode_id, ord_from, ord_to, source_uids, ig_time, location_id, summary_en, entities, witnesses, importance, status)
            VALUES ('c_plr', 'ep_legacy', 2.0, 2.0, '["m2"]', '', 'loc_clinic', 'Legacy event.', '["user", "new:tenant"]', '["player"]', 3, 'active')
            """
        )
        conn.execute(
            """
            INSERT INTO threads (chat_id, thread_id, text_en, entities, due_ig_time, status)
            VALUES ('c_plr', 'thr_legacy', 'Check clinic key', '["new:marcus", "user"]', 'open', 'open')
            """
        )

    graph = client.get("/v1/chats/c_plr/graph", headers=headers).json()
    edge_ids = [e["id"] for e in graph["edges"]]
    assert len(edge_ids) == len(set(edge_ids))
    nodes_by_id = {n["id"]: n for n in graph["nodes"]}
    assert "entity:player" in nodes_by_id
    assert nodes_by_id["entity:player"]["degree"] > 0
    assert nodes_by_id["entity:player"]["current_location"] == "location_clinic"
    assert nodes_by_id["entity:npc_tenant"]["degree"] > 0
    assert any(
        e["type"] == "relation" and e["a"] == "npc_marcus" and e["b"] == "player" and e["metric"] == "affection"
        for e in graph["edges"]
    )
    assert any(
        e["type"] == "episode_entity" and e["source"] == "entity:npc_tenant" and e["target"] == "episode:ep_legacy"
        for e in graph["edges"]
    )
    assert any(
        e["type"] == "episode_location" and e["source"] == "episode:ep_legacy" and e["target"] == "entity:location_clinic"
        for e in graph["edges"]
    )
    assert any(
        e["type"] == "thread_entity" and e["source"] == "thread:thr_legacy" and e["target"] == "entity:npc_marcus"
        for e in graph["edges"]
    )

    # 5. Default Shared World promotion skips kind='user'
    w = create_world(db, "Generic World")
    prom = promote_chat_to_world(db, "c_plr", w["world_id"], entity_ids=None)
    assert prom["entities_promoted"] == 3  # npc_marcus, location_clinic, npc_tenant (not 'player')

    # 6. Deliberate deletion prevents auto-resurrection on subsequent syncs
    assert client.delete("/v1/chats/c_plr/entities/player", headers=headers).status_code == 200
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_plr",
            messages=msgs,
            settled_lag=1,
            enqueue_extraction=False,
            run_harvester=False,
        ),
    )
    assert (
        db.read()
        .execute("SELECT COUNT(*) FROM entities WHERE chat_id='c_plr' AND kind='user' AND active=1")
        .fetchone()[0]
        == 0
    )
    db.close()


def test_job_status_single_retry_skip_unblocks_trim_and_hardened_parser(tmp_path):
    import json

    from chronicle.core.extractor_prompt import parse_extractor_json
    from chronicle.core.retrieval import _compute_trim_cutoff

    client, db, _, headers = _make_client(tmp_path)

    # 1. Seed chat with 25 messages: 1-2 extracted, 3-4 settled (stuck failed job A), 5-6 extracted, 7-8 settled (failed job B), 9-25 extracted/live
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO chats (chat_id, narrator_name, user_name, calendar_config, created_at, updated_at) "
            "VALUES ('c_job', 'Chronicle', 'Player', '{}', 'now', 'now')"
        )
        for i in range(1, 26):
            st = "live" if i >= 24 else ("settled" if i in (3, 4, 7, 8) else "extracted")
            conn.execute(
                "INSERT INTO messages (chat_id, uid, ord, role, is_system, content_hash, content, status) "
                "VALUES ('c_job', ?, ?, ?, 0, ?, ?, ?)",
                (f"u{i}", float(i), "user" if i % 2 else "char", f"h{i}", f"msg {i}", st),
            )
        p_a = json.dumps({"chunk_uids": ["u3", "u4"], "chunk_hashes": {"u3": "h3", "u4": "h4"}, "max_ord": 4.0})
        p_b = json.dumps({"chunk_uids": ["u7", "u8"], "chunk_hashes": {"u7": "h7", "u8": "h8"}, "max_ord": 8.0})
        conn.execute(
            "INSERT INTO jobs (chat_id, job_key, kind, payload, status, attempts, error, created_at) "
            "VALUES ('c_job', 'jk_a', 'extract_chunk', ?, 'failed', 3, 'TypeError: Failed to fetch', '2026-12-03T00:00:00Z')",
            (p_a,),
        )
        conn.execute(
            "INSERT INTO jobs (chat_id, job_key, kind, payload, status, attempts, error, created_at) "
            "VALUES ('c_job', 'jk_b', 'extract_chunk', ?, 'failed', 5, 'HTTP 422 parse error', '2026-12-03T00:05:00Z')",
            (p_b,),
        )

    # Gapless trim stops right before ord=3 while job A is settled
    assert _compute_trim_cutoff(db, "c_job", min_live_window=4, trim_stride=1)["trimmed_count"] == 2

    st0 = client.get("/v1/chats/c_job/status", headers=headers).json()
    assert st0["failed_jobs_count"] == 2
    assert st0["pending_jobs_count"] == 0
    assert len(st0["active_jobs"]) == 2
    assert st0["active_jobs"][0]["ord_from"] == 3.0
    assert st0["active_jobs"][0]["ord_to"] == 4.0
    assert st0["active_jobs"][0]["chunk_size"] == 2
    assert "Failed to fetch" in st0["active_jobs"][0]["error"]

    job_a_id = st0["active_jobs"][0]["job_id"]
    job_b_id = st0["active_jobs"][1]["job_id"]

    # 2. Retry single job B -> only B moves to pending; A remains failed
    r_one = client.post(f"/v1/chats/c_job/jobs/{job_b_id}/retry", headers=headers)
    assert r_one.status_code == 200
    assert r_one.json()["status"] == "pending"

    st1 = client.get("/v1/chats/c_job/status", headers=headers).json()
    assert st1["failed_jobs_count"] == 1
    assert st1["pending_jobs_count"] == 1

    # 3. Skip stuck job A -> A marks done (skipped_by_user), u3 & u4 become extracted, trim advances to ord 7!
    r_skip = client.post(f"/v1/chats/c_job/jobs/{job_a_id}/skip", headers=headers)
    assert r_skip.status_code == 200
    assert r_skip.json()["marked_extracted"] == 2

    trim_after_skip = _compute_trim_cutoff(db, "c_job", min_live_window=4, trim_stride=1)
    assert trim_after_skip["trimmed_count"] == 6
    assert trim_after_skip["trim_before_ord"] == 7.0

    st2 = client.get("/v1/chats/c_job/status", headers=headers).json()
    assert st2["failed_jobs_count"] == 0
    assert st2["pending_jobs_count"] == 1

    # 4. Hardened parse_extractor_json tolerates prose + {noise}, trailing commas, and unclosed <think>
    noisy = (
        "<think>considering entity {temp_id} before answering\n"
        'Here is the output: {"ops": [{"op": "time.advance", "minutes": 15,},],}'
    )
    parsed = parse_extractor_json(noisy)
    assert len(parsed) == 1
    assert parsed[0]["op"] == "time.advance"
    assert parsed[0]["minutes"] == 15

    with pytest.raises(Exception):
        parse_extractor_json("<think>unfinished without any json")
    db.close()


def test_card_seed_digest_prepare_commit_and_idempotency(tmp_path):
    import json

    from chronicle.core.card_seed import extract_card_digest
    from chronicle.core.manifest import ManifestItem, SyncRequest, reconcile_manifest

    client, db, _, headers = _make_client(tmp_path)

    # 1. Digest supports CCV3 wrapped card + enabled/disabled lorebook entries, standalone lorebook, and groups
    ccv3 = {
        "spec": "chara_card_v3",
        "data": {
            "name": "Velvet Tavern",
            "description": "Elyndra and Elaria are twin elf sisters running the Silk Lantern.",
            "personality": "Sharp-witted and guarded.",
            "scenario": "Autumn evening in the South Ward.",
            "first_mes": "Welcome inside.",
            "character_book": {
                "entries": [
                    {"name": "Elyndra", "keys": ["Elyndra"], "enabled": True, "content": "Left-handed silver hair twin."},
                    {"name": "Disabled Draft", "keys": ["skip"], "enabled": False, "content": "Should not appear."},
                ]
            },
        },
    }
    d_ccv3 = extract_card_digest(ccv3)
    assert d_ccv3["name"] == "Velvet Tavern"
    assert d_ccv3["spec"] == "chara_card_v3"
    assert d_ccv3["lorebook_entries_count"] == 1
    assert "Elyndra" in d_ccv3["digest_text"]
    assert "Should not appear" not in d_ccv3["digest_text"]

    d_lb = extract_card_digest(
        {
            "name": "City Lore",
            "entries": {
                "0": {"comment": "North Gate", "key": ["gate"], "content": "Guarded by wardens.", "disable": False},
                "1": {"comment": "Hidden Draft", "key": ["x"], "content": "Disabled entry.", "disable": True},
            },
        }
    )
    assert d_lb["spec"] == "lorebook"
    assert d_lb["lorebook_entries_count"] == 1
    assert "North Gate" in d_lb["digest_text"]
    assert "Disabled entry" not in d_lb["digest_text"]

    d_grp = extract_card_digest(
        {
            "name": "Twin Quartet",
            "members": [
                {"name": "Elyndra", "description": "Elder twin."},
                {"name": "Elaria", "description": "Younger twin."},
            ],
        }
    )
    assert d_grp["spec"] == "group_chat"
    assert "Elyndra" in d_grp["digest_text"] and "Elaria" in d_grp["digest_text"]

    # 2. Seed a chat (auto-creates canonical 'player') with a pre-existing hard-locked visual on Elyndra
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_seed",
            messages=[
                ManifestItem(uid="m1", ord=1.0, role="user", content_hash="h1", content="Hello."),
                ManifestItem(uid="m2", ord=2.0, role="char", content_hash="h2", content="Welcome."),
            ],
            settled_lag=1,
            enqueue_extraction=False,
        ),
    )
    assert (
        client.post(
            "/v1/chats/c_seed/entities",
            headers=headers,
            json={
                "entity_id": "npc_elyndra",
                "kind": "npc",
                "canonical_name": "Elyndra",
                "fields": {"visual.summary": {"value": "silver hair, violet eyes (hard locked)", "lock": "hard"}},
            },
        ).status_code
        == 200
    )

    # 3. Prepare returns structured lm_request with card digest & Cheat Sheet
    r_prep = client.post(
        "/v1/chats/c_seed/seed/card/prepare",
        headers=headers,
        json={"card": ccv3, "model": "test-model"},
    )
    assert r_prep.status_code == 200
    prep = r_prep.json()
    assert prep["card_name"] == "Velvet Tavern"
    assert prep["lorebook_entries_count"] == 1
    assert "Silk Lantern" in prep["lm_request"]["messages"][1]["content"]
    assert "player" in prep["lm_request"]["messages"][1]["content"]

    # 4. Commit processes valid ops, drops episode.add, collapses duplicate player, defaults soft locks, skips hard lock
    llm_raw = json.dumps(
        {
            "ops": [
                {"op": "entity.create", "ref": "new:p", "kind": "user", "canonical_name": "Player", "aliases": ["Me"]},
                {"op": "entity.create", "ref": "new:e1", "kind": "npc", "canonical_name": "Elyndra", "aliases": ["Lyn", "Elyndra"]},
                {"op": "entity.create", "ref": "new:e2", "kind": "npc", "canonical_name": "Elaria", "aliases": ["Lari"]},
                {"op": "entity.create", "ref": "new:mira", "kind": "npc", "canonical_name": "Mira", "aliases": []},
                {"op": "entity.create", "ref": "new:loc", "kind": "location", "canonical_name": "Silk Lantern"},
                {"op": "entity.field.set", "entity": "new:e1", "path": "visual.summary", "value": "blonde hair override"},
                {"op": "entity.field.set", "entity": "new:e2", "path": "visual.summary", "value": "twin silver hair, emerald eyes"},
                {"op": "entity.field.set", "entity": "new:e2", "path": "bio.role", "value": "Hostess twin at the Silk Lantern."},
                {"op": "entity.field.set", "entity": "new:mira", "path": "bio.role", "value": "Bookkeeper at the Silk Lantern."},
                {"op": "relation.set", "a": "new:e2", "b": "new:p", "metric": "trust", "value": 15, "reason": "regular guest"},
                {"op": "relation.set", "a": "new:mira", "b": "new:e2", "metric": "trust", "value": 60, "reason": "trusted colleague"},
                {"op": "tracker.set", "key": "loc.new:e2", "value": "Silk Lantern"},
                {"op": "tracker.set", "key": "loc.new:mira", "value": "new:loc"},
                {"op": "episode.add", "summary_en": "Forbidden episode from card seed must be dropped."},
            ]
        }
    )
    r_com = client.post(
        "/v1/chats/c_seed/seed/card/commit",
        headers=headers,
        json={"raw_content": llm_raw, "extractor_model": "test-model"},
    )
    assert r_com.status_code == 200
    com = r_com.json()
    assert com["ok"] is True
    assert com["dropped_schema"] == 1
    assert com["skipped_hard_locked"] == 1
    assert com["entities_seeded"] == 3  # Elaria + Mira + Silk Lantern (Player & Elyndra deduplicated)
    assert com["relations_seeded"] == 2

    # Verify DB state: Elaria & Mira created with resolved refs/locations/relations, Elyndra kept hard lock & gained alias 'Lyn'
    ents = {
        e["entity_id"]: e
        for e in client.get("/v1/chats/c_seed/entities", headers=headers).json()["entities"]
    }
    assert "npc_elaria" in ents
    assert "npc_mira" in ents
    assert "location_silk_lantern" in ents
    assert "player" in ents
    assert len([k for k in ents if ents[k]["kind"] == "user"]) == 1
    assert "Lyn" in ents["npc_elyndra"]["aliases"]

    ely_vis = next(f for f in ents["npc_elyndra"]["fields"] if f["path"] == "visual.summary")
    assert ely_vis["value"] == "silver hair, violet eyes (hard locked)"
    assert ely_vis["lock"] == "hard"

    ela_vis = next(f for f in ents["npc_elaria"]["fields"] if f["path"] == "visual.summary")
    assert ela_vis["lock"] == "soft"

    rel = db.read().execute(
        "SELECT a, b, metric, value FROM relations WHERE chat_id='c_seed' AND a='npc_elaria' AND b='player'"
    ).fetchone()
    assert rel is not None and rel["value"] == 15.0
    rel_mira = db.read().execute(
        "SELECT a, b, metric, value FROM relations WHERE chat_id='c_seed' AND a='npc_mira' AND b='npc_elaria'"
    ).fetchone()
    assert rel_mira is not None and rel_mira["value"] == 60.0

    # Verify tracker loc.new:mira & value new:loc resolved cleanly and appear in Graph edges without dangling new: refs
    mira_loc = db.read().execute(
        "SELECT key, value FROM trackers WHERE chat_id='c_seed' AND key='loc.npc_mira'"
    ).fetchone()
    assert mira_loc is not None and json.loads(mira_loc["value"]) == "location_silk_lantern"

    graph = client.get("/v1/chats/c_seed/graph", headers=headers).json()
    assert all(not n["ref_id"].startswith("new:") for n in graph["nodes"])
    assert any(
        e["type"] == "relation" and e["source"] == "entity:npc_mira" and e["target"] == "entity:npc_elaria"
        for e in graph["edges"]
    )
    assert any(
        e["type"] == "entity_location" and e["source"] == "entity:npc_mira" and e["target"] == "entity:location_silk_lantern"
        for e in graph["edges"]
    )
    assert db.read().execute("SELECT COUNT(*) FROM episodes WHERE chat_id='c_seed'").fetchone()[0] == 0
    db.close()
