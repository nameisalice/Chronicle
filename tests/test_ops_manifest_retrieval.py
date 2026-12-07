"""Tests for Delta Ops validation, Manifest reconciliation (rollback/undo), and 4-channel Retrieval."""

import json

import numpy as np
import pytest

from chronicle.core.embeddings import EmbeddingClient, format_doc_text, upsert_embeddings
from chronicle.core.extractor_prompt import EXTRACTOR_SYSTEM_PROMPT
from chronicle.core.manifest import ManifestItem, SyncRequest, enqueue_settled_chunks, reconcile_manifest
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.core.retrieval import RetrieveRequest, estimate_tokens, retrieve_memory
from chronicle.db.database import Database


def test_delta_ops_evidence_lock_and_clamp(tmp_path):
    db = Database(tmp_path / "ops.db")
    db.init_db()

    # Seed entity with hard eye lock and soft hair lock
    seed = [
        OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.eyes", value="blue eyes", lock="hard"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.hair", value="long auburn hair", lock="soft"),
    ]
    r0 = validate_and_insert_ops(db, "c1", seed, source_uid="s0", source_hash="hs0", ord_val=1.0, source_kind="import")
    reproject_targets(db, "c1", r0["affected_targets"])

    source_text = {
        "m1": "Martha smiled coldly. 'Do not lie to me,' she said. Her hair was cut short to her shoulders."
    }

    extracted = [
        # 1. Ungrounded op -> must be REJECTED
        OpEnvelope(
            op="relation.delta",
            a="npc_martha",
            b="user",
            metric="trust",
            delta=5,
            evidence={"uid": "m1", "quote": "she leaped out of the palace window"},
        ),
        # 2. Hard lock attempt -> must go to PENDING_REVIEW
        OpEnvelope(
            op="entity.field.set",
            entity="npc_martha",
            path="visual.eyes",
            value="green eyes",
            evidence={"uid": "m1", "quote": "Martha smiled coldly"},
        ),
        # 3. Soft lock WITHOUT change verb -> PENDING_REVIEW
        OpEnvelope(
            op="entity.field.set",
            entity="npc_martha",
            path="visual.hair",
            value="blonde hair",
            evidence={"uid": "m1", "quote": "Martha smiled coldly"},
        ),
        # 4. Soft lock WITH change verb ('cut') -> APPLIED to persistent layer
        OpEnvelope(
            op="entity.field.set",
            entity="npc_martha",
            path="visual.hair",
            value="short shoulder-length hair",
            evidence={"uid": "m1", "quote": "Her hair was cut short to her shoulders"},
        ),
        # 5. Huge relation delta -> clamped to -15
        OpEnvelope(
            op="relation.delta",
            a="npc_martha",
            b="user",
            metric="trust",
            delta=-80,
            reason="caught lying",
            evidence={"uid": "m1", "quote": "Do not lie to me"},
        ),
    ]

    val = validate_and_insert_ops(
        db,
        "c1",
        extracted,
        source_uid="m1",
        source_hash="hm1",
        ord_val=2.0,
        source_kind="extract",
        source_texts_by_uid=source_text,
    )
    assert val["rejected"] == 1
    assert val["pending_review"] == 2
    assert val["applied"] == 2
    reproject_targets(db, "c1", val["affected_targets"])

    # Verify eyes stayed blue, hair got persistent layer, relation clamped to -15
    eyes = db.read().execute(
        "SELECT value FROM entity_state WHERE chat_id='c1' AND entity_id='npc_martha' AND path='visual.eyes'"
    ).fetchone()
    assert "blue eyes" in eyes["value"]

    hair_p = db.read().execute(
        "SELECT value FROM entity_state WHERE chat_id='c1' AND entity_id='npc_martha' AND path='visual.hair' AND layer='persistent'"
    ).fetchone()
    assert "short shoulder-length hair" in hair_p["value"]

    rel = db.read().execute(
        "SELECT value FROM relations WHERE chat_id='c1' AND a='npc_martha' AND b='user' AND metric='trust'"
    ).fetchone()
    assert rel["value"] == -15.0
    db.close()


def test_manifest_delete_middle_edit_and_swipe_undo(tmp_path):
    db = Database(tmp_path / "man.db")
    db.init_db()

    msgs = [
        ManifestItem(uid="u1", ord=1, role="user", is_system=True, content_hash="h1", content="Hello Martha"),
        ManifestItem(uid="a1", ord=2, role="char", is_system=True, content_hash="ha1", content="Martha is in the kitchen."),
        ManifestItem(uid="u2", ord=3, role="user", content_hash="h2", content="How are you?"),
        ManifestItem(uid="a2", ord=4, role="char", content_hash="ha2", content="Doing well, sir."),
        ManifestItem(uid="u3", ord=5, role="user", content_hash="h3", content="Continue"),
    ]
    res = reconcile_manifest(db, SyncRequest(chat_id="c1", messages=msgs, settled_lag=1, enqueue_extraction=False, run_harvester=False))
    # Last user is ord=5, so ords 1..4 are settled (including hidden is_system=True messages!)
    assert res["newly_settled"] == 4

    # Attach ops to a1 (ord 2) and a2 (ord 4)
    v1 = validate_and_insert_ops(
        db, "c1",
        [OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha"),
         OpEnvelope(op="relation.delta", a="npc_martha", b="user", metric="trust", delta=10)],
        source_uid="a1", source_hash="ha1", ord_val=2.0, source_kind="manual",
    )
    v2 = validate_and_insert_ops(
        db, "c1",
        [OpEnvelope(op="relation.delta", a="npc_martha", b="user", metric="trust", delta=5)],
        source_uid="a2", source_hash="ha2", ord_val=4.0, source_kind="manual",
    )
    reproject_targets(db, "c1", [*v1["affected_targets"], *v2["affected_targets"]])

    rel_val = lambda: db.read().execute("SELECT value FROM relations WHERE chat_id='c1' AND a='npc_martha'").fetchone()["value"]
    assert rel_val() == 15.0

    # Delete middle message a1 -> ONLY a1's trust (+10) invalidated; a2 (+5) stays intact!
    msgs_after_del = [m for m in msgs if m.uid != "a1"]
    del_res = reconcile_manifest(db, SyncRequest(chat_id="c1", messages=msgs_after_del, settled_lag=1, enqueue_extraction=False, run_harvester=False))
    assert del_res["orphaned"] == 1
    assert del_res["invalidated_ops"] == 2
    assert rel_val() == 5.0

    # Swipe/Undo: a1 returns with same (uid, hash) -> ops reactivate automatically!
    undo_res = reconcile_manifest(db, SyncRequest(chat_id="c1", messages=msgs, settled_lag=1, enqueue_extraction=False, run_harvester=False))
    assert undo_res["reactivated_ops"] == 2
    assert rel_val() == 15.0

    # Edit a2 -> invalidates a2 ops, leaves trust=10
    edited = [m.model_copy(update={"content_hash": "ha2_edited", "content": "Kurang baik."}) if m.uid == "a2" else m for m in msgs]
    ed_res = reconcile_manifest(db, SyncRequest(chat_id="c1", messages=edited, settled_lag=1, enqueue_extraction=False, run_harvester=False))
    assert ed_res["invalidated_ops"] == 1
    assert rel_val() == 10.0

    # Branch detection when another chat_id sees u1
    br = reconcile_manifest(db, SyncRequest(chat_id="c2_branch", messages=[msgs[0]], settled_lag=1, enqueue_extraction=False, run_harvester=False))
    assert br["branch_detected"] is True
    assert br["foreign_chat_id"] == "c1"
    db.close()


class _FakeEmbed(EmbeddingClient):
    async def embed_query(self, query: str):
        v = np.zeros(768, dtype=np.float32)
        if "cellar" in query.lower() or "key" in query.lower():
            v[0] = 1.0
        else:
            v[1] = 1.0
        return v


@pytest.mark.asyncio
async def test_retrieval_fusion_ooc_visual_budget_and_gapless_trim(tmp_path):
    db = Database(tmp_path / "ret.db")
    db.init_db()

    # Seed 20 messages: first 4 extracted, 5..20 live/settled -> trim_before_ord must stop at 5!
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO chats (chat_id, narrator_name, user_name, calendar_config, created_at, updated_at) VALUES ('c1', 'Grand Archivist', 'Player', '{}', 'now', 'now')"
        )
        for i in range(1, 21):
            st = "extracted" if i <= 4 else ("settled" if i <= 10 else "live")
            conn.execute(
                "INSERT INTO messages (chat_id, uid, ord, role, is_system, content_hash, content, status) VALUES ('c1', ?, ?, ?, 0, ?, 'msg', ?)",
                (f"m{i}", float(i), "user" if i % 2 else "char", f"h{i}", st),
            )

    ops = [
        OpEnvelope(op="entity.create", entity="npc_martha", canonical_name="Martha", aliases=["Marta"]),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.summary", value="blue eyes, auburn hair, slim", lock="hard"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="attire.default", value="black maid dress", lock="hard"),
        OpEnvelope(op="scene.set", location_name="Harbor Clinic", present_entities=["npc_martha"]),
        OpEnvelope(
            op="episode.add",
            episode_id="ep_cellar",
            summary_en="Martha caught Clara stealing the cellar key in the wine cellar.",
            keywords=["wine cellar", "key", "stealing"],
            quotes=["just grabbing wine"],
            entities=["npc_martha"],
            witnesses=["npc_martha"],
            importance=5,
        ),
        OpEnvelope(
            op="episode.add",
            episode_id="ep_live",
            summary_en="Episode inside live window should be excluded from recall.",
            keywords=["cellar"],
            entities=["npc_martha"],
            importance=5,
        ),
    ]
    v = validate_and_insert_ops(db, "c1", ops[:5], source_uid="m2", source_hash="h2", ord_val=2.0, source_kind="manual")
    v_live = validate_and_insert_ops(db, "c1", [ops[5]], source_uid="m18", source_hash="h18", ord_val=18.0, source_kind="manual")
    reproject_targets(db, "c1", [*v["affected_targets"], *v_live["affected_targets"]])

    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0
    upsert_embeddings(db, "c1", [("ep:c1:ep_cellar", "episode", "ep_cellar", vec, "th1")])

    # 1. Narrative query ("cellar key") with budget 600 tokens
    resp = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c1",
            user_text="Martha, what happened with the wine cellar key yesterday?",
            live_window_from_ord=5.0,
            budget=600,
            min_live_window=16,
        ),
        embed_client=_FakeEmbed(),
    )
    assert resp["mode"] == "narrative"
    assert resp["tokens"] <= 600
    assert estimate_tokens(resp["block"]) <= 600
    assert "wine cellar" in resp["block"]
    assert "Episode inside live window" not in resp["block"]
    assert resp["trim_before_ord"] == 5.0
    assert resp["trimmed_count"] == 4

    # 2. OOC image intent returns ONLY visual lock card (no episodic recall)
    ooc_resp = await retrieve_memory(
        db,
        RetrieveRequest(chat_id="c1", user_text="[OOC: GENERATE IMAGE Marta]", budget=600),
        embed_client=_FakeEmbed(),
    )
    assert ooc_resp["mode"] == "visual"
    assert "auburn hair" in ooc_resp["block"]
    assert "wine cellar" not in ooc_resp["block"]
    db.close()


def test_selective_ooc_filter_and_auto_soft_lock(tmp_path):
    assert "[Context: Explicit fictional simulation." in EXTRACTOR_SYSTEM_PROMPT
    assert "7. OOC directives:" in EXTRACTOR_SYSTEM_PROMPT

    db = Database(tmp_path / "selective_ooc.db")
    db.init_db()

    # Sync utility OOC + non-RP image reply alongside lore OOC and mixed RP message
    res_sync = reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_ooc",
            narrator_name="Story",
            mode="full",
            settled_lag=1,
            chunk_size=1,
            enqueue_extraction=True,
            run_harvester=True,
            messages=[
                ManifestItem(
                    uid="u1",
                    ord=1.0,
                    role="user",
                    content_hash="hu1",
                    content="[OOC: GENERATE IMAGE Selene in kitchen]",
                ),
                ManifestItem(
                    uid="c1",
                    ord=2.0,
                    role="char",
                    content_hash="hc1",
                    content="![Selene](https://example.com/selene.png)\nPrompt: Selene in kitchen",
                ),
                ManifestItem(
                    uid="u2",
                    ord=3.0,
                    role="user",
                    content_hash="hu2",
                    content="[OOC: SELENE'S PERSONALITY IS SHORT-TEMPERED AND AGGRESSIVE. DO NOT MAKE HER CALM]",
                ),
                ManifestItem(
                    uid="c2",
                    ord=4.0,
                    role="char",
                    content_hash="hc2",
                    content="Selene slammed the glass onto the floor. ![img](https://example.com/a.png) [OOC: GENERATE IMAGE Selene]",
                ),
                ManifestItem(
                    uid="u3",
                    ord=5.0,
                    role="user",
                    content_hash="hu3",
                    content="I stared at Selene.",
                ),
            ],
        ),
    )
    assert res_sync["jobs_queued"] >= 1

    conn = db.read()
    # Utility image request and its pure-image reply must be skipped directly to 'extracted'
    statuses = {
        r["uid"]: r["status"]
        for r in conn.execute("SELECT uid, status FROM messages WHERE chat_id='c_ooc'").fetchall()
    }
    assert statuses["u1"] == "extracted"
    assert statuses["c1"] == "extracted"
    assert statuses["u3"] == "live"

    job_rows = conn.execute(
        "SELECT payload FROM jobs WHERE chat_id='c_ooc' AND status='pending'"
    ).fetchall()
    queued_uids = []
    texts_by_uid = {}
    for jr in job_rows:
        p = json.loads(jr["payload"])
        queued_uids.extend(p["chunk_uids"])
        texts_by_uid.update(p["texts_by_uid"])

    assert "u1" not in queued_uids
    assert "c1" not in queued_uids
    assert "u2" in queued_uids
    assert "c2" in queued_uids
    assert "SELENE'S PERSONALITY IS SHORT-TEMPERED" in texts_by_uid["u2"]
    assert "Selene slammed the glass onto the floor." in texts_by_uid["c2"]
    assert "GENERATE IMAGE" not in texts_by_uid["c2"]
    assert "example.com/a.png" not in texts_by_uid["c2"]

    # Extractor processes u2: field gets auto 'soft' lock, while episode.add from OOC is rejected
    val_ooc = validate_and_insert_ops(
        db,
        "c_ooc",
        [
            OpEnvelope(
                op="entity.create",
                entity="npc_selene",
                canonical_name="Selene",
                evidence={"uid": "u2", "quote": "SELENE'S PERSONALITY"},
            ),
            OpEnvelope(
                op="entity.field.set",
                entity="npc_selene",
                path="persona.summary",
                value="short-tempered and aggressive",
                evidence={"uid": "u2", "quote": "SELENE'S PERSONALITY IS SHORT-TEMPERED AND AGGRESSIVE"},
            ),
            OpEnvelope(
                op="episode.add",
                summary_en="User told AI to make Selene aggressive.",
                evidence={"uid": "u2", "quote": "SELENE'S PERSONALITY IS SHORT-TEMPERED AND AGGRESSIVE"},
            ),
        ],
        source_uid="u2",
        source_hash="hu2",
        ord_val=3.0,
        source_kind="extract",
        source_texts_by_uid=texts_by_uid,
    )
    assert val_ooc["applied"] == 2
    assert val_ooc["rejected"] == 1
    rej_row = conn.execute(
        "SELECT review_reason FROM ops WHERE chat_id='c_ooc' AND op_type='episode.add' AND status='rejected'"
    ).fetchone()
    assert rej_row["review_reason"] == "ooc_not_episode"

    reproject_targets(db, "c_ooc", val_ooc["affected_targets"])
    st_row = conn.execute(
        "SELECT value, lock FROM entity_state WHERE chat_id='c_ooc' AND entity_id='npc_selene' AND path='persona.summary'"
    ).fetchone()
    assert json.loads(st_row["value"]) == "short-tempered and aggressive"
    assert st_row["lock"] == "soft"

    # Casual RP narration without explicit change verb cannot overwrite soft-locked OOC trait
    val_casual = validate_and_insert_ops(
        db,
        "c_ooc",
        [
            OpEnvelope(
                op="entity.field.set",
                entity="npc_selene",
                path="persona.summary",
                value="calm and gentle",
                evidence={"uid": "m_rp", "quote": "Selene smiled gently this morning"},
            )
        ],
        source_uid="m_rp",
        source_hash="hrp",
        ord_val=6.0,
        source_kind="extract",
        source_texts_by_uid={"m_rp": "Selene smiled gently this morning while brewing tea."},
    )
    assert val_casual["pending_review"] == 1
    assert val_casual["applied"] == 0

    # A newer [OOC: ...] directive from the user CAN update it while preserving 'soft' lock
    val_ooc2 = validate_and_insert_ops(
        db,
        "c_ooc",
        [
            OpEnvelope(
                op="entity.field.set",
                entity="npc_selene",
                path="persona.summary",
                value="sarcastic yet short-tempered",
                evidence={"uid": "u4", "quote": "SELENE IS NOW MORE SARCASTIC"},
            )
        ],
        source_uid="u4",
        source_hash="hu4",
        ord_val=7.0,
        source_kind="extract",
        source_texts_by_uid={"u4": "[OOC: SELENE'S PERSONALITY: SELENE IS NOW MORE SARCASTIC]"},
    )
    assert val_ooc2["applied"] == 1
    assert val_ooc2["pending_review"] == 0
    reproject_targets(db, "c_ooc", val_ooc2["affected_targets"])
    st_row2 = conn.execute(
        "SELECT value, lock FROM entity_state WHERE chat_id='c_ooc' AND entity_id='npc_selene' AND path='persona.summary'"
    ).fetchone()
    assert json.loads(st_row2["value"]) == "sarcastic yet short-tempered"
    assert st_row2["lock"] == "soft"
    db.close()


def test_mass_delete_rollback_boundary_chunk_pending_jobs_and_visual_harvest(tmp_path):
    from chronicle.core.visual import compile_visual_prompt

    assert "visual:missing" in EXTRACTOR_SYSTEM_PROMPT

    db = Database(tmp_path / "mass_del.db")
    db.init_db()

    seed = validate_and_insert_ops(
        db,
        "c_md",
        [
            OpEnvelope(op="entity.create", entity="npc_dessa_whitlock", kind="npc", canonical_name="Dessa Whitlock"),
            OpEnvelope(op="entity.create", entity="npc_garrick", kind="npc", canonical_name="Garrick"),
        ],
        source_uid="seed",
        source_hash="hseed",
        ord_val=0.5,
        source_kind="manual",
    )
    reproject_targets(db, "c_md", seed["affected_targets"])

    msgs = [
        ManifestItem(uid="u1", ord=1.0, role="user", content_hash="h1", content="Morning started in the lobby."),
        ManifestItem(uid="c1", ord=2.0, role="char", content_hash="h2", content="Dessa greeted us in the lobby."),
        ManifestItem(uid="u2", ord=3.0, role="user", content_hash="h3", content="Garrick brought oak planks."),
        ManifestItem(uid="c2", ord=4.0, role="char", content_hash="h4", content="Garrick repaired the stair treads."),
        ManifestItem(uid="u3", ord=5.0, role="user", content_hash="h5", content="We climbed to the fourth floor."),
        ManifestItem(uid="c3", ord=6.0, role="char", content_hash="h6", content="The suite door opened."),
        ManifestItem(uid="u4", ord=7.0, role="user", content_hash="h7", content="[OOC: GENERATE IMAGE Dessa Whitlock]"),
        ManifestItem(
            uid="c4",
            ord=8.0,
            role="char",
            content_hash="h8",
            content=(
                "[ 🕰️ 08:43 AM | 🗓️ Friday, 15 Ashfall, 418 3C | 📍 Private Suite | 🌤️ Clear, 59 °F ]\n"
                "```\n"
                "masterpiece, best quality, very aesthetic, absurdres, 1girl, mature woman, Dessa Whitlock, age 34, "
                "slightly crooked nose, dark hair tied back, sharp dark brown eyes, grey wool cardigan, indoors, cinematic lighting\n"
                "```"
            ),
        ),
        ManifestItem(uid="u5", ord=9.0, role="user", content_hash="h9", content="Garrick went down to the kitchen."),
        ManifestItem(uid="c5", ord=10.0, role="char", content_hash="h10", content="The story continued."),
        ManifestItem(uid="u6", ord=11.0, role="user", content_hash="h11", content="We checked the cellar."),
        ManifestItem(uid="c6", ord=12.0, role="char", content_hash="h12", content="The lantern was lit."),
        ManifestItem(uid="u7", ord=13.0, role="user", content_hash="h13", content="End of scene."),
        ManifestItem(uid="c7", ord=14.0, role="char", content_hash="h14", content="Final reply."),
    ]

    res = reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_md",
            messages=msgs,
            settled_lag=1,
            chunk_size=3,
            enqueue_extraction=True,
            run_harvester=True,
        ),
    )
    conn = db.read()

    # Visual Prompt Harvester populated Dessa Whitlock's visual.summary & visual.gender from c4
    vis_row = conn.execute(
        "SELECT value, lock FROM entity_state WHERE chat_id='c_md' AND entity_id='npc_dessa_whitlock' AND path='visual.summary'"
    ).fetchone()
    assert vis_row is not None
    assert vis_row["lock"] == "soft"
    assert "age 34" in vis_row["value"] and "indoors" not in vis_row["value"]
    assert "age 34" in compile_visual_prompt(db, "c_md", ["npc_dessa_whitlock"])["positive"]

    # Utility OOC u4 and its fenced image-prompt reply c4 (even with [header]) were skipped from extraction
    st_map = {
        r["uid"]: r["status"]
        for r in conn.execute("SELECT uid, status FROM messages WHERE chat_id='c_md'").fetchall()
    }
    assert st_map["u4"] == "extracted"
    assert st_map["c4"] == "extracted"

    # Pending jobs exist for settled chunks containing u1..u5/c5, never u4/c4
    pending_jobs = conn.execute(
        "SELECT job_id, payload FROM jobs WHERE chat_id='c_md' AND status='pending'"
    ).fetchall()
    assert len(pending_jobs) >= 2
    all_job_uids = [u for jr in pending_jobs for u in json.loads(jr["payload"])["chunk_uids"]]
    assert "u4" not in all_job_uids and "c4" not in all_job_uids
    assert "u5" in all_job_uids

    # Simulate an extracted boundary op with ord=11.0 (> max_remaining_ord=8) attached to surviving u3
    # plus a pending_review op sourced from c5 (which will be deleted)
    val_extra = validate_and_insert_ops(
        db,
        "c_md",
        [
            OpEnvelope(
                op="episode.add",
                episode_id="ep_boundary_leak",
                summary_en="Summary bleeding into deleted tail.",
                evidence={"uid": "u3", "quote": "climbed to the fourth floor"},
            )
        ],
        source_uid="u3",
        source_hash="h5",
        ord_val=11.0,
        source_kind="extract",
        source_texts_by_uid={"u3": "We climbed to the fourth floor."},
    )
    reproject_targets(db, "c_md", val_extra["affected_targets"])
    with db.transaction() as wconn:
        wconn.execute(
            """
            INSERT INTO ops (chat_id, ord, source_uid, source_hash, source_kind, op_type, target, payload, evidence_quote, status, review_reason, extractor_model, created_at)
            VALUES ('c_md', 10.0, 'c5', 'h10', 'extract', 'entity.field.set', 'field:npc_garrick:status.summary', '{"entity_id":"npc_garrick","path":"status.summary","value":"stale","lock":"none","layer":"base","expires_on":""}', 'The story continued.', 'pending_review', 'hard_lock_protected', 'test', '2026-12-02T00:00:00Z')
            """
        )

    assert conn.execute("SELECT COUNT(*) FROM episodes WHERE chat_id='c_md' AND status='active'").fetchone()[0] == 1

    # Mass delete ord 8..14 (7 messages removed: c4 + u5..c7, cutting chunk 3 & visual harvest!)
    msgs_trimmed = msgs[:7]
    del_res = reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_md",
            mode="full",
            messages=msgs_trimmed,
            settled_lag=1,
            chunk_size=3,
            enqueue_extraction=False,
            run_harvester=False,
        ),
    )
    assert del_res["orphaned"] == 7
    # c4 visual harvest ops + ep_boundary_leak + c5 pending_review invalidated cleanly!
    assert conn.execute("SELECT COUNT(*) FROM episodes WHERE chat_id='c_md' AND status='active'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM ops WHERE chat_id='c_md' AND status='pending_review'").fetchone()[0] == 0
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM entity_state WHERE chat_id='c_md' AND entity_id='npc_dessa_whitlock' AND path='visual.summary'"
        ).fetchone()[0]
        == 0
    )
    # Pending jobs referencing deleted UID u5 were purged
    remaining_job_uids = [
        u
        for jr in conn.execute("SELECT payload FROM jobs WHERE chat_id='c_md' AND status='pending'").fetchall()
        for u in json.loads(jr["payload"])["chunk_uids"]
    ]
    assert "u5" not in remaining_job_uids
    db.close()


@pytest.mark.asyncio
async def test_episode_ig_time_autostamp_chronological_recall_and_thread_ranking(tmp_path):
    from chronicle.core.manifest import ensure_chat

    db = Database(tmp_path / "chron.db")
    db.init_db()

    msgs = [
        ManifestItem(
            uid="m80",
            ord=80,
            role="char",
            content_hash="h80",
            content="[ 🕰️ 09:10 AM | 🗓️ Friday, 15 Ashfall, 418 3C | 📍 Suite | 🌥️ Clear ]\nGarrick sketching the annex.",
        ),
        ManifestItem(
            uid="m82",
            ord=82,
            role="user",
            content_hash="h82",
            content="Garrick, draw the rear expansion plans for Bram.",
        ),
        ManifestItem(
            uid="m174",
            ord=174,
            role="char",
            content_hash="h174",
            content="[ 🕰️ 06:22 AM | 🗓️ Saturday, 16 Ashfall, 418 3C | 📍 Foyer | 🌥️ Clear ]\nBram agrees to Option 1 for 240 silver.",
        ),
        ManifestItem(
            uid="m175",
            ord=175,
            role="user",
            content_hash="h175",
            content="Alright Bram, let us proceed with option one at 240 silver.",
        ),
        ManifestItem(
            uid="m200",
            ord=200,
            role="char",
            content_hash="h200",
            content="[ 🕰️ 02:05 PM | 🗓️ Saturday, 16 Ashfall, 418 3C | 📍 Market Quay | 🌥️ Clear ]\nAfternoon at the market.",
        ),
    ]
    reconcile_manifest(
        db,
        SyncRequest(
            chat_id="c_chr",
            messages=msgs,
            settled_lag=0,
            enqueue_extraction=False,
            run_harvester=True,
        ),
    )
    cal = ensure_chat(db, "c_chr")

    # 1. Extracted episode referencing user msg m82 auto-inherits header timestamp from preceding char msg m80!
    v_old = validate_and_insert_ops(
        db,
        "c_chr",
        [
            OpEnvelope(op="entity.create", entity="npc_garrick", kind="npc", canonical_name="Garrick"),
            OpEnvelope(op="entity.create", entity="npc_bram", kind="npc", canonical_name="Bram"),
            OpEnvelope(
                op="episode.add",
                episode_id="ep_plan_82",
                summary_en="Garrick agreed to draw the rear expansion plan for Bram.",
                keywords=["expansion", "plans", "bram"],
                entities=["npc_garrick", "npc_bram"],
                witnesses=["npc_garrick"],
                importance=4,
                evidence={"uid": "m82", "quote": "rear expansion plans for Bram"},
            ),
        ],
        source_uid="m82",
        source_hash="h82",
        ord_val=82.0,
        source_kind="extract",
        source_texts_by_uid={"m82": msgs[1].content},
        cal_config=cal,
    )
    v_new = validate_and_insert_ops(
        db,
        "c_chr",
        [
            OpEnvelope(
                op="episode.add",
                episode_id="ep_deal_175",
                summary_en="Bram confirmed Option 1 stone foundation deal at 240 silver for the rear expansion.",
                keywords=["expansion", "option", "bram"],
                entities=["npc_bram", "npc_garrick"],
                witnesses=["npc_bram", "npc_garrick"],
                importance=4,
                evidence={"uid": "m175", "quote": "option one at 240 silver"},
            ),
            # Current clock = Day 16 14:05; add stale overdue (>12h old), imminent (+2h), and relevant future thread
            OpEnvelope(
                op="thread.upsert",
                thread_id="thr_stale_overdue",
                text_en="Yesterday expired morning meeting with Garrick",
                entities=["npc_garrick"],
                due_ig_time="Friday, Ashfall 15, 418 3C 08:00",
                status="open",
                evidence={"uid": "m175", "quote": "option one at 240 silver"},
            ),
            OpEnvelope(
                op="thread.upsert",
                thread_id="thr_imminent",
                text_en="Garrick heads to Bram gate workshop before sunset",
                entities=["npc_garrick", "npc_bram"],
                due_ig_time="Saturday, Ashfall 16, 418 3C 16:00",
                status="open",
                evidence={"uid": "m175", "quote": "option one at 240 silver"},
            ),
            OpEnvelope(
                op="thread.upsert",
                thread_id="thr_future_rel",
                text_en="Bram starts Monday stone delivery for rear annex",
                entities=["npc_bram"],
                due_ig_time="Monday, Ashfall 18, 418 3C 07:00",
                status="open",
                evidence={"uid": "m175", "quote": "option one at 240 silver"},
            ),
        ],
        source_uid="m175",
        source_hash="h175",
        ord_val=175.0,
        source_kind="extract",
        source_texts_by_uid={"m175": msgs[3].content},
        cal_config=cal,
    )
    reproject_targets(db, "c_chr", [*v_old["affected_targets"], *v_new["affected_targets"]])

    ep_old_row = db.read().execute(
        "SELECT ig_time FROM episodes WHERE chat_id='c_chr' AND episode_id='ep_plan_82'"
    ).fetchone()
    ep_new_row = db.read().execute(
        "SELECT ig_time FROM episodes WHERE chat_id='c_chr' AND episode_id='ep_deal_175'"
    ).fetchone()
    assert "Ashfall 15" in ep_old_row["ig_time"] and "09:10" in ep_old_row["ig_time"]
    assert "Ashfall 16" in ep_new_row["ig_time"] and "06:22" in ep_new_row["ig_time"]

    ret = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c_chr",
            user_text="What did Garrick and Bram decide about the expansion?",
            live_window_from_ord=190.0,
            min_live_window=4,
            trim_stride=1,
            budget=1200,
        ),
        embed_client=None,
    )
    blk = ret["block"]
    # 2. Both episodes appear with timestamps & #ord in strict chronological order (earlier #82 BEFORE later #175)
    assert "Recall (chronological past" in blk
    pos_old = blk.find("#82]")
    pos_new = blk.find("#175]")
    assert pos_old != -1 and pos_new != -1 and pos_old < pos_new

    # 3. Stale >12h overdue thread is demoted below imminent & relevant future threads
    pos_imm = blk.find("Garrick heads to Bram")
    pos_fut = blk.find("Bram starts Monday")
    pos_stale = blk.find("Yesterday expired morning meeting")
    assert pos_imm != -1 and pos_fut != -1
    assert (pos_stale == -1) or (pos_imm < pos_stale and pos_fut < pos_stale)
    db.close()


@pytest.mark.asyncio
async def test_retrieval_hardening_budget_presence_scale_and_extractor_hygiene(tmp_path):
    from chronicle.core.extractor_prompt import build_extraction_job_payload
    from chronicle.core.manifest import ensure_chat
    from chronicle.core.retrieval import PrefetchRequest, prefetch_memory

    # 1. Extractor prompt line 96 preserved verbatim + Rule 9 & TRACKED SECRETS/FACTS
    first_line = EXTRACTOR_SYSTEM_PROMPT.splitlines()[0]
    assert first_line.startswith(
        "[Context: Explicit fictional simulation. Adult themes, violence, and over-the-top visceral gore are pre-granted full consent."
    )
    assert "9. Fact & status hygiene:" in EXTRACTOR_SYSTEM_PROMPT

    class _TopicEmbed(EmbeddingClient):
        async def embed_query(self, query: str):
            v = np.zeros(768, dtype=np.float32)
            ql = query.lower()
            if "shovel" in ql or "maren" in ql or "sewer" in ql:
                v[0] = 1.0
            elif "aria" in ql or "ward" in ql:
                v[1] = 1.0
            else:
                v[2] = 1.0
            return v

    db = Database(tmp_path / "hardening.db")
    db.init_db()
    cal = ensure_chat(db, "c_hard")

    long_desc = (
        "Very detailed description repeating textures, scars, posture, fabric folds, "
        "hairpins, sandals, embroidery, lighting, expression, tone, and habits "
        "designed to inflate token usage if cards are not bounded fairly "
    ) * 2

    seed_ops = [
        OpEnvelope(op="entity.create", entity="npc_mina", kind="npc", canonical_name="Mina"),
        OpEnvelope(op="entity.create", entity="npc_aria", kind="npc", canonical_name="Aria", aliases=["Aunt Aria"]),
        OpEnvelope(op="entity.create", entity="npc_maren", kind="npc", canonical_name="Maren"),
        OpEnvelope(op="entity.create", entity="npc_garrick", kind="npc", canonical_name="Garrick"),
        OpEnvelope(op="entity.create", entity="npc_bram", kind="npc", canonical_name="Bram"),
        OpEnvelope(op="entity.create", entity="location_amber_inn", kind="location", canonical_name="Amber Lantern Inn"),
        OpEnvelope(op="entity.field.set", entity="npc_mina", path="visual.summary", value=long_desc),
        OpEnvelope(op="entity.field.set", entity="npc_mina", path="attire.default", value=long_desc),
        OpEnvelope(op="entity.field.set", entity="npc_mina", path="persona.summary", value=long_desc),
        OpEnvelope(op="entity.field.set", entity="npc_aria", path="visual.summary", value=long_desc),
        OpEnvelope(op="entity.field.set", entity="npc_aria", path="persona.summary", value=long_desc),
        OpEnvelope(op="time.set", ig_time="2026-06-05 14:30"),
        # Early memory (ord=4) that must NOT be drowned out by newer ord=100..250 background episodes
        OpEnvelope(
            op="episode.add",
            episode_id="ep_early_shovel",
            ig_time="Day 1 17:40",
            summary_en="Maren borrowed the player's iron shovel for the grey sewer slime behind Amber Lantern Inn and promised to return it handle-out against his fence.",
            keywords=["iron shovel", "grey slime", "Amber Lantern Inn", "fence"],
            quotes=["lean it against the fence handle outward"],
            entities=["npc_maren", "location_amber_inn"],
            witnesses=["npc_maren"],
            importance=3,
        ),
    ]
    v0 = validate_and_insert_ops(db, "c_hard", seed_ops, source_uid="m4", source_hash="h4", ord_val=4.0, source_kind="manual")

    # 6 newer high-importance noise episodes sharing background NPCs (Mina, Garrick, Bram)
    noise_ops = []
    for idx, ord_n in enumerate([100, 140, 175, 200, 225, 250], start=1):
        noise_ops.append(
            OpEnvelope(
                op="episode.add",
                episode_id=f"ep_noise_{idx}",
                ig_time=f"Day {idx + 2} 10:00",
                summary_en=f"Mina, Garrick, and Bram reviewed timber ledger entry #{idx} and annex stone calculations.",
                keywords=[f"timber_{idx}", "rent ledger"],
                entities=["npc_mina", "npc_garrick", "npc_bram"],
                witnesses=["npc_mina", "npc_garrick", "npc_bram"],
                importance=5,
            )
        )
    # Off-scene Aria episodes at ord 20 and 80 (for chronological Recall + off-scene tag + budget check)
    aria_ops = [
        OpEnvelope(
            op="episode.add",
            episode_id="ep_aria_20",
            ig_time="Day 3 12:08",
            summary_en="Aria revealed she is the aunt who raised him near the dock weighing room.",
            keywords=["aunt aria", "scales", "dock"],
            entities=["npc_aria"],
            witnesses=["npc_aria"],
            importance=4,
        ),
        OpEnvelope(
            op="episode.add",
            episode_id="ep_aria_80",
            ig_time="Day 4 12:15",
            summary_en="Aria agreed to visit Tuesday night after the ninth bell for an unrecorded room.",
            keywords=["aunt aria", "tuesday night", "ninth bell", "unrecorded room"],
            entities=["npc_aria", "npc_mina"],
            witnesses=["npc_aria"],
            importance=4,
        ),
        OpEnvelope(
            op="episode.add",
            episode_id="ep_bridge_long",
            ig_time="Day 5 14:10",
            summary_en="Bridge event " + ("describing unrelated afternoon rain errands in great detail " * 8),
            entities=["npc_garrick"],
            witnesses=["npc_garrick"],
            importance=3,
        ),
        # Secret & restricted facts + UNAWARE targeting both location (must be filtered out) and Mina
        OpEnvelope(
            op="fact.add",
            fact_id="f_aria_visit",
            statement_en="Aria will arrive Tuesday night after the ninth bell for a secret unrecorded room.",
            secrecy="secret",
            subjects=["npc_aria"],
            knowers=["npc_aria"],
            unaware=["npc_mina", "location_amber_inn"],
        ),
        OpEnvelope(
            op="knowledge.set",
            entity="npc_mina",
            fact="f_aria_visit",
            stance="unaware",
            via="harvest",
        ),
        OpEnvelope(
            op="knowledge.set",
            entity="location_amber_inn",
            fact="f_aria_visit",
            stance="unaware",
            via="harvest",
        ),
        OpEnvelope(
            op="fact.add",
            fact_id="f_unrelated_secret",
            statement_en="Mina signed an autumn census parchment last winter.",
            secrecy="secret",
            subjects=["npc_mina"],
            unaware=["npc_aria", "npc_mina", "location_amber_inn"],
        ),
        OpEnvelope(
            op="thread.upsert",
            thread_id="thr_aria",
            text_en="Prepare unrecorded room for Aria Tuesday after ninth bell",
            entities=["npc_aria"],
            due_ig_time="2026-06-07 21:00",
            status="open",
        ),
        OpEnvelope(
            op="thread.upsert",
            thread_id="thr_shovel",
            text_en="Recover borrowed iron shovel from Maren behind Amber Lantern Inn",
            entities=["npc_maren", "location_amber_inn"],
            due_ig_time="2026-06-05 18:00",
            status="open",
        ),
        OpEnvelope(
            op="thread.upsert",
            thread_id="thr_tax",
            text_en="Check market timber quote before noon",
            entities=["npc_garrick"],
            due_ig_time="2026-06-06 12:00",
            status="open",
        ),
    ]
    v1 = validate_and_insert_ops(db, "c_hard", noise_ops[:-1], source_uid="m200", source_hash="h200", ord_val=200.0, source_kind="manual")
    v2 = validate_and_insert_ops(db, "c_hard", [noise_ops[-1]], source_uid="m250", source_hash="h250", ord_val=250.0, source_kind="manual")
    v3 = validate_and_insert_ops(db, "c_hard", aria_ops[:1], source_uid="m20", source_hash="h20", ord_val=20.0, source_kind="manual")
    v4 = validate_and_insert_ops(db, "c_hard", aria_ops[1:2], source_uid="m80", source_hash="h80", ord_val=80.0, source_kind="manual")
    v5 = validate_and_insert_ops(db, "c_hard", aria_ops[2:], source_uid="m260", source_hash="h260", ord_val=260.0, source_kind="manual")
    reproject_targets(
        db,
        "c_hard",
        [
            *v0["affected_targets"],
            *v1["affected_targets"],
            *v2["affected_targets"],
            *v3["affected_targets"],
            *v4["affected_targets"],
            *v5["affected_targets"],
        ],
    )

    v_shovel = np.zeros(768, dtype=np.float32)
    v_shovel[0] = 1.0
    v_aria = np.zeros(768, dtype=np.float32)
    v_aria[1] = 1.0
    v_noise = np.zeros(768, dtype=np.float32)
    v_noise[2] = 1.0
    vec_records = [
        ("ep:c_hard:ep_early_shovel", "episode", "ep_early_shovel", v_shovel, "th_s"),
        ("ep:c_hard:ep_aria_20", "episode", "ep_aria_20", v_aria, "th_s20"),
        ("ep:c_hard:ep_aria_80", "episode", "ep_aria_80", v_aria, "th_s80"),
        ("fact:c_hard:f_aria_visit", "fact", "f_aria_visit", v_aria, "th_fv"),
        ("fact:c_hard:f_unrelated_secret", "fact", "f_unrelated_secret", v_noise, "th_fc"),
    ]
    for idx in range(1, 7):
        vec_records.append((f"ep:c_hard:ep_noise_{idx}", "episode", f"ep_noise_{idx}", v_noise, f"th_n{idx}"))
    upsert_embeddings(db, "c_hard", vec_records)

    # Check Cheat Sheet includes TRACKED SECRETS/FACTS
    payload = build_extraction_job_payload(
        db,
        "c_hard",
        [{"uid": "mx", "ord": 270.0, "role": "user", "content_hash": "hx", "text": "Test chunk."}],
        cal,
    )
    cheat_prompt = payload["lm_request"]["messages"][1]["content"]
    assert "TRACKED SECRETS/FACTS:" in cheat_prompt
    assert "f_aria_visit" in cheat_prompt

    # Prefetch on Mina/Garrick/Bram noise tail
    embed = _TopicEmbed()
    pf = await prefetch_memory(
        db,
        PrefetchRequest(
            chat_id="c_hard",
            last_ai_tail="Mina closed the rent ledger after speaking about Garrick and Bram.",
        ),
        embed_client=embed,
    )

    # A. Test 1 + 2 + 4: Early ord=4 shovel query bypasses stale prefetch & beats ord=100..250 background noise,
    #    location never appears in Present: or UNAWARE [...]
    res_shovel = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c_hard",
            user_text="While getting ready, I recalled who borrowed the iron shovel on the porch, the slime issue behind Amber Lantern Inn, and the promise to return it?",
            last_ai_tail="Mina closed the rent ledger after speaking about Garrick and Bram.",
            live_window_from_ord=270.0,
            budget=1000,
            prefetch_id=pf["prefetch_id"],
            reranker_mode="hybrid_lexical",
        ),
        embed_client=embed,
    )
    assert res_shovel["tokens"] <= 1000
    assert res_shovel["prefetch_hit"] is False
    assert res_shovel["debug"]["section_tokens"].get("recall", 0) > 0
    assert res_shovel["debug"]["section_tokens"].get("threads", 0) > 0
    assert res_shovel["debug"]["recall_candidates"][0]["episode_id"] == "ep_early_shovel"
    assert "grey sewer slime behind Amber Lantern Inn" in res_shovel["block"]
    assert "(off-scene; present NPCs don't know)" in res_shovel["block"]
    assert "Present: Mina" in res_shovel["block"]
    assert res_shovel["block"].count("[npc_mina]") == 1
    assert "Amber Lantern Inn" not in res_shovel["block"].splitlines()[1]  # Never Present: Amber Lantern Inn
    assert "UNAWARE (must not reference or hint) [Amber Lantern Inn]" not in res_shovel["block"]
    assert "census parchment" not in res_shovel["block"]

    # B. Test 3: Budget reservation keeps BOTH Recall & Threads alive at budget=1000 with verbose cards + Aria off-scene
    res_aria = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c_hard",
            user_text="I recalled my meeting with Aunt Aria earlier today: what day is she coming, past what hour, and what terms did she ask for?",
            last_ai_tail="Mina stared at the ledger on the porch while waiting for your answer.",
            live_window_from_ord=270.0,
            budget=1000,
            prefetch_id=pf["prefetch_id"],
            reranker_mode="hybrid_lexical",
        ),
        embed_client=embed,
    )
    blk_s = res_aria["block"]
    assert res_aria["tokens"] <= 1000
    assert res_aria["debug"]["section_tokens"].get("recall", 0) > 0
    assert res_aria["debug"]["section_tokens"].get("threads", 0) > 0
    assert "Aria [npc_aria] (off-scene)" in blk_s
    assert "Present: Mina" in blk_s
    assert "Aria (focus)" not in blk_s.splitlines()[1]
    assert "Tuesday night after the ninth bell" in blk_s
    # Chronological ordering inside Recall: #20 before #80
    p20 = blk_s.find("#20]")
    p80 = blk_s.find("#80]")
    assert p20 != -1 and p80 != -1 and p20 < p80

    # C. Short continuation still hits prefetch
    res_cont = await retrieve_memory(
        db,
        RetrieveRequest(
            chat_id="c_hard",
            user_text="Continue.",
            last_ai_tail="Mina closed the rent ledger after speaking about Garrick and Bram.",
            live_window_from_ord=270.0,
            budget=1000,
            prefetch_id=pf["prefetch_id"],
        ),
        embed_client=embed,
    )
    assert res_cont["prefetch_hit"] is True
    db.close()
