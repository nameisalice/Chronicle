"""Phase 2 tests: Knowledge Matrix, Review Queue, CoW Branching, Linter, Prefetch, Staged Trim, Visual Rewrite, and E2E."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chronicle.api.main import create_app
from chronicle.config import Settings
from chronicle.core.embeddings import EmbeddingClient, upsert_embeddings
from chronicle.core.linter import lint_reply
from chronicle.core.manifest import ManifestItem, SyncRequest, reconcile_manifest
from chronicle.core.ops import OpEnvelope, approve_review_op, list_review_ops, reject_review_op, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.core.retrieval import PrefetchRequest, RetrieveRequest, prefetch_memory, retrieve_memory
from chronicle.db.database import Database


class _Phase2MockEmbed(EmbeddingClient):
    async def embed_query(self, query: str):
        v = np.zeros(768, dtype=np.float32)
        if "poison" in query.lower() or "venom" in query.lower():
            v[0] = 1.0
        else:
            v[1] = 1.0
        return v


@pytest.mark.asyncio
async def test_knowledge_matrix_misbelief_witnesses_and_anti_priming(tmp_path):
    db = Database(tmp_path / "know.db")
    db.init_db()

    # Create Elsbeth (unaware of secret poison), Martha (believes_false), Elena (witness)
    seed = [
        OpEnvelope(op="entity.create", entity="npc_elsbeth", canonical_name="Elsbeth"),
        OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha"),
        OpEnvelope(op="entity.create", entity="npc_elena", canonical_name="Elena"),
        OpEnvelope(op="scene.set", location_name="Clinic", present_entities=["npc_elsbeth", "npc_martha"]),
        OpEnvelope(
            op="fact.add",
            fact_id="f_poison",
            statement_en="The black candle contains swamp-dragon poison.",
            truth="true",
            secrecy="secret",
            subjects=["npc_elena"],
            knowers=["npc_elena"],
            unaware=["npc_elsbeth"],
        ),
        OpEnvelope(
            op="knowledge.set",
            entity="npc_elsbeth",
            fact="f_poison",
            stance="unaware",
            via="harvest",
        ),
        OpEnvelope(
            op="fact.add",
            fact_id="f_lie",
            statement_en="Clara is merely ill from fatigue.",
            truth="false",
            secrecy="restricted",
            subjects=["npc_martha"],
        ),
        OpEnvelope(
            op="knowledge.told",
            speaker="user",
            listener="npc_martha",
            fact="f_lie",
            truthful=False,
        ),
        # Public episode witnessed ONLY by Elena (not Elsbeth/Martha)
        OpEnvelope(
            op="episode.add",
            episode_id="ep_vault",
            summary_en="Elena hid the poison ledger inside the cold cabinet.",
            keywords=["black candle", "cold cabinet"],
            entities=["npc_elena", "npc_elsbeth"],
            witnesses=["npc_elena"],
            visibility="public",
            importance=4,
        ),
    ]
    res = validate_and_insert_ops(db, "c1", seed, source_uid="m1", source_hash="h1", ord_val=1.0, source_kind="manual")
    reproject_targets(db, "c1", res["affected_targets"])

    # 1. Anti-priming: Unrelated turn about tea MUST NOT mention swamp-dragon poison!
    r_tea = await retrieve_memory(
        db,
        RetrieveRequest(chat_id="c1", user_text="Elsbeth, please drink this warm tea.", budget=1000),
    )
    assert "swamp-dragon poison" not in r_tea["block"]
    # Misbelief is shown for Martha since truth=false and she is present
    assert "Martha believes (false)" in r_tea["block"]

    # 2. Topic-relevant turn about black candle poison MUST trigger UNAWARE boundary + off-scene tag
    r_topic = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c1",
            user_text="Elsbeth, do you know about the black candle swamp-dragon poison in the cold cabinet?",
            budget=1000,
        ),
    )
    assert "UNAWARE (must not reference or hint)" in r_topic["block"]
    assert "Elsbeth" in r_topic["block"]
    assert "(off-scene; present NPCs don't know)" in r_topic["block"]
    db.close()


def test_review_queue_approve_reject_and_contradiction(tmp_path):
    db = Database(tmp_path / "rev.db")
    db.init_db()

    seed = [
        OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.eyes", value="blue eyes", lock="hard"),
        OpEnvelope(
            op="fact.add",
            fact_id="f_seal",
            statement_en="The black candle seal came from the eastern gate.",
            truth="true",
            subjects=["npc_martha"],
        ),
    ]
    r0 = validate_and_insert_ops(db, "c1", seed, source_uid="m0", source_hash="h0", ord_val=1.0, source_kind="import")
    reproject_targets(db, "c1", r0["affected_targets"])

    src = {"m1": "Martha's eyes turned green. The black candle seal came from the eastern gate."}
    extracted = [
        OpEnvelope(
            op="entity.field.set",
            entity="npc_martha",
            path="visual.eyes",
            value="green eyes",
            evidence={"uid": "m1", "quote": "Martha's eyes turned green"},
        ),
        OpEnvelope(
            op="fact.add",
            fact_id="f_seal_contra",
            statement_en="The black candle seal came from the eastern gate.",
            truth="false",
            subjects=["npc_martha"],
            evidence={"uid": "m1", "quote": "black candle seal came from the eastern gate"},
        ),
    ]
    val = validate_and_insert_ops(
        db, "c1", extracted, source_uid="m1", source_hash="h1", ord_val=2.0, source_kind="extract", source_texts_by_uid=src
    )
    assert val["pending_review"] == 2
    assert val["applied"] == 0

    reviews = list_review_ops(db, "c1")
    assert len(reviews) == 2
    eye_op_id = next(r["op_id"] for r in reviews if r["op_type"] == "entity.field.set")
    contra_op_id = next(r["op_id"] for r in reviews if r["op_type"] == "fact.add")
    assert reviews[0]["current_value"] is not None

    # Reject contradiction, approve eye change (should go to persistent layer and preserve hard lock)
    reject_review_op(db, "c1", contra_op_id)
    app_res = approve_review_op(db, "c1", eye_op_id)
    reproject_targets(db, "c1", [app_res["target"]])

    assert len(list_review_ops(db, "c1")) == 0
    pers = db.read().execute(
        "SELECT value, lock FROM entity_state WHERE chat_id='c1' AND entity_id='npc_martha' AND path='visual.eyes' AND layer='persistent'"
    ).fetchone()
    assert pers is not None
    assert "green eyes" in pers["value"]
    assert pers["lock"] == "hard"
    db.close()


def test_cow_branching_automatic_fork(tmp_path):
    db = Database(tmp_path / "cow.db")
    db.init_db()

    msgs = [
        ManifestItem(uid="u1", ord=1, role="user", content_hash="h1", content="Hello Elena"),
        ManifestItem(uid="a1", ord=2, role="char", content_hash="ha1", content="Good morning, my lord."),
        ManifestItem(uid="u2", ord=3, role="user", content_hash="h2", content="How are you?"),
        ManifestItem(uid="a2", ord=4, role="char", content_hash="ha2", content="Quite well."),
        ManifestItem(uid="u3", ord=5, role="user", content_hash="h3", content="Continue."),
    ]
    reconcile_manifest(db, SyncRequest(chat_id="parent", messages=msgs, settled_lag=1, enqueue_extraction=False))
    # Mark parent prefix extracted and attach ops at ord=2 and ord=4
    with db.transaction() as conn:
        conn.execute("UPDATE messages SET status='extracted' WHERE chat_id='parent' AND ord <= 4")
    v = validate_and_insert_ops(
        db,
        "parent",
        [
            OpEnvelope(op="entity.create", entity="npc_elena", canonical_name="Elena"),
            OpEnvelope(op="relation.delta", a="npc_elena", b="user", metric="trust", delta=12),
        ],
        source_uid="a1",
        source_hash="ha1",
        ord_val=2.0,
        source_kind="manual",
    )
    v_later = validate_and_insert_ops(
        db,
        "parent",
        [OpEnvelope(op="relation.delta", a="npc_elena", b="user", metric="trust", delta=10)],
        source_uid="a2",
        source_hash="ha2",
        ord_val=4.0,
        source_kind="manual",
    )
    reproject_targets(db, "parent", [*v["affected_targets"], *v_later["affected_targets"]])

    # Branch after a1 (ord=2) with diverging u2_alt
    branch_msgs = [
        msgs[0],
        msgs[1],
        ManifestItem(uid="u2_alt", ord=3, role="user", content_hash="halt", content="New diverging branch!"),
    ]
    br_res = reconcile_manifest(
        db,
        SyncRequest(chat_id="child_branch", messages=branch_msgs, settled_lag=1, enqueue_extraction=False),
    )
    assert br_res["branch_forked"] is True
    assert br_res["fork_info"]["parent_chat_id"] == "parent"
    assert br_res["fork_info"]["fork_ord"] == 2.0

    # Child has trust=12 (from ord=2), NOT +10 from parent's ord=4; parent stays trust=22!
    child_rel = db.read().execute("SELECT value FROM relations WHERE chat_id='child_branch' AND a='npc_elena'").fetchone()["value"]
    parent_rel = db.read().execute("SELECT value FROM relations WHERE chat_id='parent' AND a='npc_elena'").fetchone()["value"]
    assert child_rel == 12.0
    assert parent_rel == 22.0
    db.close()


@pytest.mark.asyncio
async def test_continuity_linter_catches_drift_visual_and_leak(tmp_path):
    db = Database(tmp_path / "lint.db")
    db.init_db()

    seed = [
        OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha"),
        OpEnvelope(
            op="entity.field.set",
            entity="npc_martha",
            path="visual.eyes",
            value="blue eyes, no glasses",
            lock="hard",
        ),
        OpEnvelope(
            op="entity.field.set",
            entity="npc_martha",
            path="visual.hair",
            value="auburn hair in low bun",
            lock="hard",
        ),
        OpEnvelope(
            op="fact.add",
            fact_id="f_venom",
            statement_en="The cellar vial holds swamp-dragon venom.",
            truth="true",
            secrecy="secret",
            unaware=["npc_martha"],
        ),
        OpEnvelope(op="knowledge.set", entity="npc_martha", fact="f_venom", stance="unaware"),
    ]
    r0 = validate_and_insert_ops(db, "c1", seed, source_uid="s0", source_hash="hs0", ord_val=1.0, source_kind="import")
    reproject_targets(db, "c1", r0["affected_targets"])

    # Anchor calendar to Thursday, Oct 14, 742
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c1",
            messages=[
                ManifestItem(
                    uid="h0",
                    ord=1,
                    role="char",
                    content_hash="hh0",
                    content="[ 🕰️ Time 08:00 AM | 🗓️ Thursday, October 14, 742 Crown Era | 📍 Clinic ]\nBegin.",
                ),
                ManifestItem(uid="u0", ord=2, role="user", content_hash="hu0", content="Proceed."),
            ],
            settled_lag=1,
            enqueue_extraction=False,
        ),
    )

    bad_reply = (
        "[ 🕰️ Time 08:00 AM | 🗓️ Monday, November 18, 742 Crown Era | 📍 Clinic ]\n\n"
        'Martha stared at you with glowing green eyes behind new spectacles, her blonde hair loose. '
        '"I know the cellar vial holds swamp-dragon venom!"'
    )
    res = await lint_reply(db, "c1", bad_reply)
    assert res["ok"] is False
    kinds = {w["kind"] for w in res["warnings"]}
    assert "calendar_weekday_drift" in kinds
    assert "visual_lock_violation" in kinds
    assert "possible_knowledge_leak" in kinds
    db.close()


@pytest.mark.asyncio
async def test_prefetch_staged_trim_deadlines_and_slim_hint(tmp_path):
    db = Database(tmp_path / "pf.db")
    db.init_db()

    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO chats (chat_id, narrator_name, user_name, calendar_config, created_at, updated_at) VALUES ('c1', 'GM', 'User', '{}', 'now', 'now')"
        )
        # 30 messages: first 24 extracted, 25..30 live/settled. With min_live_window=16, raw_trimmed=14 -> staged(stride=10)=10!
        for i in range(1, 31):
            st = "extracted" if i <= 24 else "live"
            conn.execute(
                "INSERT INTO messages (chat_id, uid, ord, role, is_system, content_hash, content, status) VALUES ('c1', ?, ?, ?, 0, ?, 'txt', ?)",
                (f"m{i}", float(i), "user" if i % 2 else "char", f"h{i}", st),
            )

    ops = [
        OpEnvelope(op="time.set", ig_time="2026-06-01 08:00"),
        OpEnvelope(op="thread.upsert", thread_id="t_late", text_en="Submit tax ledger", due_ig_time="2026-06-05 12:00"),
        OpEnvelope(op="thread.upsert", thread_id="t_urgent", text_en="Iris check-up", due_ig_time="2026-06-01 16:00"),
        OpEnvelope(op="episode.add", episode_id="ep_p", summary_en="Found poison trace in storage.", keywords=["poison"], importance=4),
    ]
    v = validate_and_insert_ops(db, "c1", ops, source_uid="m2", source_hash="h2", ord_val=2.0, source_kind="manual")
    reproject_targets(db, "c1", v["affected_targets"])
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0
    upsert_embeddings(db, "c1", [("ep:c1:ep_p", "episode", "ep_p", vec, "th")])

    pf = await prefetch_memory(db, PrefetchRequest(chat_id="c1", last_ai_tail="poison storage"), embed_client=_Phase2MockEmbed())
    ret = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c1",
            user_text="Continue.",
            live_window_from_ord=15.0,
            min_live_window=16,
            trim_stride=10,
            prefetch_id=pf["prefetch_id"],
            slim_output_hint=True,
        ),
        embed_client=_Phase2MockEmbed(),
    )
    assert ret["prefetch_hit"] is True
    assert ret["trimmed_count"] == 10  # quantized from raw 14 down to multiple of 10
    assert ret["raw_extractable_count"] == 14
    assert "Iris check-up (due in 8h)" in ret["block"]
    assert "omit redundant world-state blocks" in ret["block"]
    db.close()


def test_phase2_api_endpoints_e2e(tmp_path):
    db = Database(tmp_path / "p2e2e.db")
    cfg = Settings(db_path=tmp_path / "p2e2e.db", api_token="tok2")
    app = create_app(settings=cfg, db=db, embed_client=_Phase2MockEmbed())
    client = TestClient(app)
    hdr = {"Authorization": "Bearer tok2"}

    # Create entity with hard visual lock & P-Day 120
    client.post(
        "/v1/chats/cp2/entities",
        headers=hdr,
        json={
            "entity_id": "npc_elena",
            "canonical_name": "Elena Vance",
            "aliases": ["Elena"],
            "fields": {
                "visual.summary": {"value": "dark brown eyes, black hair in low bun", "lock": "hard"},
                "attire.default": {"value": "gray-lavender clinic dress", "lock": "hard"},
            },
        },
    )

    # Trigger pending_review via extract op touching locked visual.summary
    val = validate_and_insert_ops(
        db,
        "cp2",
        [
            OpEnvelope(
                op="entity.field.set",
                entity="npc_elena",
                path="visual.summary",
                value="blonde hair",
                evidence={"uid": "m1", "quote": "Elena smiled"},
            )
        ],
        source_uid="m1",
        source_hash="hm1",
        ord_val=2.0,
        source_kind="extract",
        fallback_text="Elena smiled gently.",
    )
    assert val["pending_review"] == 1

    rev = client.get("/v1/chats/cp2/review", headers=hdr).json()
    assert len(rev["items"]) == 1
    op_id = rev["items"][0]["op_id"]
    assert client.post(f"/v1/chats/cp2/review/{op_id}/reject", headers=hdr).status_code == 200
    assert len(client.get("/v1/chats/cp2/review", headers=hdr).json()["items"]) == 0

    pf = client.post("/v1/prefetch", headers=hdr, json={"chat_id": "cp2", "last_ai_tail": "Elena"}).json()
    assert pf["prefetch_id"].startswith("pf_")

    rw = client.post(
        "/v1/chats/cp2/visual/rewrite",
        headers=hdr,
        json={"raw_prompt": "masterpiece, 1girl, Elena, fertile build, sitting at wooden desk, warm lamp"},
    ).json()
    assert "black hair in low bun" in rw["rewritten"]
    assert "fertile" not in rw["rewritten"].lower()
    assert "sitting at wooden desk" in rw["rewritten"]

    ln = client.post(
        "/v1/lint",
        headers=hdr,
        json={"chat_id": "cp2", "reply_text": "Elena gazed at you with bright blue eyes and blonde hair."},
    ).json()
    assert ln["ok"] is False
    db.close()
