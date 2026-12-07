"""Phase 5 tests: Archivist AI Agent tools, SSRF guards, mock tool loop, and proposal apply."""

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from chronicle.api.main import create_app
from chronicle.config import Settings
from chronicle.core.agent import _build_compact_snapshot, run_agent_chat, validate_agent_url
from chronicle.core.embeddings import EmbeddingClient
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.db.database import Database


class _AgentMockEmbed(EmbeddingClient):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list[str]] = []

    async def embed_texts(self, formatted_inputs: list[str]) -> list[np.ndarray]:
        self.calls.append(list(formatted_inputs))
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


def _setup_chat(tmp_path):
    db_path = tmp_path / "agent.db"
    db = Database(db_path)
    emb = _AgentMockEmbed()
    cfg = Settings(db_path=db_path, api_token="tok_ag")
    app = create_app(settings=cfg, db=db, embed_client=emb)
    client = TestClient(app)
    headers = {"Authorization": "Bearer tok_ag"}

    client.post(
        "/v1/sync",
        headers=headers,
        json={
            "chat_id": "c_ag",
            "narrator_name": "Harbor Chronicles",
            "user_name": "Player",
            "mode": "full",
            "enqueue_extraction": False,
            "run_harvester": False,
            "messages": [
                {
                    "uid": "m1",
                    "ord": 1,
                    "role": "char",
                    "content_hash": "h1",
                    "content": "Mina handed Tenant #3 a brass key in Chalk Lane.",
                },
                {
                    "uid": "m2",
                    "ord": 2,
                    "role": "user",
                    "content_hash": "h2",
                    "content": "I check the wooden cellar door carefully.",
                },
            ],
        },
    )

    res = validate_and_insert_ops(
        db,
        "c_ag",
        [
            OpEnvelope(op="entity.create", entity="npc_mina", kind="npc", canonical_name="Mina", aliases=["Mina"]),
            OpEnvelope(op="entity.create", entity="npc_mina_typo", kind="npc", canonical_name="Minna", aliases=["Minna"]),
            OpEnvelope(op="entity.create", entity="npc_tenant3", kind="npc", canonical_name="Tenant #3"),
            OpEnvelope(op="entity.create", entity="loc_chalk_lane", kind="location", canonical_name="Chalk Lane"),
            OpEnvelope(
                op="episode.add",
                episode_id="ep_brass_key",
                ig_time="Nov 14, 742 08:30",
                location="loc_chalk_lane",
                summary_en="Mina gave Tenant #3 a brass key for room 3 in Chalk Lane.",
                keywords=["brass key", "mina", "chalk lane", "room 3"],
                entities=["npc_mina", "npc_tenant3"],
                witnesses=["npc_mina", "npc_tenant3"],
                importance=4,
            ),
            OpEnvelope(
                op="fact.add",
                fact_id="f_cellar",
                statement_en="The wooden cellar hides old ledgers.",
                truth="true",
                secrecy="secret",
                subjects=["npc_mina"],
                knowers=["npc_mina"],
            ),
            OpEnvelope(
                op="relation.set",
                a="npc_mina",
                b="npc_tenant3",
                metric="trust",
                value=35.0,
                reason="Paid rent promptly",
            ),
            OpEnvelope(
                op="thread.upsert",
                thread_id="thr_roof",
                text_en="Repair leaky third-floor roof beam",
                entities=["npc_mina"],
                status="open",
            ),
        ],
        source_uid="m1",
        source_hash="h1",
        ord_val=1.0,
        source_kind="manual",
    )
    reproject_targets(db, "c_ag", res["affected_targets"])
    return client, db, emb, headers


def test_agent_meta_and_url_ssrf_validation(tmp_path):
    client, db, _, headers = _setup_chat(tmp_path)

    r_meta = client.get("/v1/agent/meta", headers=headers)
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert len(meta["tools"]) == 14
    assert "Archivist" in meta["default_system_prompt"]

    # Cloud metadata URLs are ALWAYS blocked
    for bad in (
        "http://169.254.169.254/latest/meta-data",
        "https://metadata.google.internal/computeMetadata",
        "ftp://example.com/v1",
        "",
    ):
        with pytest.raises(ValueError):
            validate_agent_url(bad, allow_private=True)

    # Loopback/private URLs allowed in dev mode, blocked when allow_private=False
    assert validate_agent_url("http://127.0.0.1:1234/v1/", allow_private=True) == "http://127.0.0.1:1234/v1"
    with pytest.raises(ValueError):
        validate_agent_url("http://127.0.0.1:1234/v1", allow_private=False)
    with pytest.raises(ValueError):
        validate_agent_url("http://192.168.1.25:8000/v1", allow_private=False)
    assert validate_agent_url("https://openrouter.ai/api/v1", allow_private=False) == "https://openrouter.ai/api/v1"

    # API route returns HTTP 400 cleanly when blocked URL is sent
    r_bad = client.post(
        "/v1/chats/c_ag/agent/chat",
        headers=headers,
        json={"message": "hello", "base_url": "http://169.254.169.254/v1", "model": "gpt-4o-mini"},
    )
    assert r_bad.status_code == 400
    db.close()


def test_agent_read_tools_and_proposal_non_mutation(tmp_path):
    client, db, _, headers = _setup_chat(tmp_path)
    before_ops_cnt = db.read().execute("SELECT COUNT(*) FROM ops WHERE chat_id='c_ag'").fetchone()[0]

    def call_tool(name, arguments=None):
        r = client.post(
            "/v1/chats/c_ag/agent/tool",
            headers=headers,
            json={"tool_name": name, "arguments": arguments or {}},
        )
        assert r.status_code == 200
        return r.json()

    ov = call_tool("get_chat_overview")
    assert ov["counts"]["entities"] == 5
    assert ov["counts"]["episodes"] == 1

    det = call_tool("get_entity_detail", {"entity_id_or_name": "Mina"})
    assert det["found"] is True
    assert det["entity_id"] == "npc_mina"
    assert len(det["episodes"]) == 1

    eps = call_tool("search_episodes", {"query": "brass key"})
    assert eps["total_returned"] == 1
    assert eps["episodes"][0]["episode_id"] == "ep_brass_key"

    mx = call_tool("get_knowledge_matrix", {"secrecy": "secret"})
    assert len(mx["facts"]) == 1 and mx["facts"][0]["fact_id"] == "f_cellar"

    rt = call_tool("get_relations_and_threads", {"thread_status": "open"})
    assert len(rt["relations"]) == 1 and len(rt["threads"]) == 1

    raw = call_tool("search_raw_messages", {"query": "brass key"})
    assert raw["count"] == 1 and raw["messages"][0]["uid"] == "m1"

    dups = call_tool("find_duplicate_candidates", {"threshold": 70})
    pairs = {(c["a"]["entity_id"], c["b"]["entity_id"]) for c in dups["candidates"]}
    assert ("npc_mina", "npc_mina_typo") in pairs
    assert any(g["entity_id"] == "npc_tenant3" for g in dups["generic_placeholders"])

    # Every propose_* tool returns a proposal card WITHOUT mutating DB
    p1 = call_tool(
        "propose_merge_entities",
        {"source_entity_id": "npc_mina_typo", "target_entity_id": "npc_mina", "reason": "Typo duplicate"},
    )
    p2 = call_tool(
        "propose_entity_upsert",
        {
            "entity_id": "npc_mina",
            "aliases_add": ["Lady Mina"],
            "fields_set": [{"path": "visual.summary", "value": "sharp dark eyes, braided hair", "lock": "hard"}],
            "reason": "Add alias and hard-lock appearance",
        },
    )
    p3 = call_tool(
        "propose_episode_upsert",
        {"episode_id": "ep_brass_key", "summary_en": "Mina handed Tenant #3 the brass key.", "reason": "Fix spelling"},
    )
    p4 = call_tool(
        "propose_fact_and_knowledge",
        {
            "fact_id": "f_cellar",
            "stances": [{"entity_id": "npc_tenant3", "stance": "knows"}],
            "reason": "Tenant found ledger",
        },
    )
    p5 = call_tool(
        "propose_relation",
        {"a": "npc_mina", "b": "npc_tenant3", "metric": "trust", "value": 60, "reason": "Helped repair"},
    )
    p6 = call_tool(
        "propose_thread",
        {"thread_id": "thr_roof", "status": "resolved", "reason": "Roof repaired"},
    )
    for p in (p1, p2, p3, p4, p5, p6):
        assert p["queued"] is True and "proposal" in p

    after_ops_cnt = db.read().execute("SELECT COUNT(*) FROM ops WHERE chat_id='c_ag'").fetchone()[0]
    assert after_ops_cnt == before_ops_cnt
    db.close()


async def test_agent_chat_loop_and_apply_with_mock_llm(tmp_path):
    client, db, emb, headers = _setup_chat(tmp_path)
    calls_seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls_seen.append(body)
        idx = len(calls_seen)
        if idx == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "find_duplicate_candidates", "arguments": '{"threshold":70}'}},
                                    {"id": "c2", "type": "function", "function": {"name": "get_entity_detail", "arguments": '{"entity_id_or_name":"npc_mina"}'}},
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                },
            )
        if idx == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c3",
                                        "type": "function",
                                        "function": {
                                            "name": "propose_merge_entities",
                                            "arguments": json.dumps({
                                                "source_entity_id": "npc_mina_typo",
                                                "target_entity_id": "npc_mina",
                                                "reason": "Minna is a spelling duplicate of Mina",
                                            }),
                                        },
                                    },
                                    {
                                        "id": "c4",
                                        "type": "function",
                                        "function": {
                                            "name": "propose_entity_upsert",
                                            "arguments": json.dumps({
                                                "entity_id": "npc_mina",
                                                "aliases_add": ["Lady Mina"],
                                                "fields_set": [
                                                    {"path": "visual.summary", "value": "sharp dark eyes, bun hair", "lock": "hard"}
                                                ],
                                                "reason": "Lock visual appearance",
                                            }),
                                        },
                                    },
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 45, "total_tokens": 265},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Found duplicate `entity:npc_mina_typo` matching `entity:npc_mina`. Review the Action Plan below.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 260, "completion_tokens": 25, "total_tokens": 285},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
        res = await run_agent_chat(
            db,
            "c_ag",
            message="Audit duplicates for Mina",
            base_url="https://mock.llm/v1",
            model="mock-archivist",
            api_key="secret-k",
            http_client=mock_http,
        )

    assert res["route"] == "server"
    assert len(calls_seen) == 3
    assert len(res["tool_trace"]) == 4
    assert len(res["proposals"]) == 2
    assert res["usage"]["prompt_tokens"] == 600
    assert res["usage"]["completion_tokens"] == 100
    assert "entity:npc_mina" in res["reply"]
    # DB still has both entities until user approves
    assert db.read().execute("SELECT COUNT(*) FROM entities WHERE chat_id='c_ag' AND entity_id='npc_mina_typo'").fetchone()[0] == 1

    # Add an extra episode/relation/thread proposal and apply via HTTP endpoint
    extra_ep = client.post(
        "/v1/chats/c_ag/agent/tool",
        headers=headers,
        json={
            "tool_name": "propose_episode_upsert",
            "arguments": {"episode_id": "ep_brass_key", "summary_en": "Mina handed Tenant #3 the brass key.", "reason": "Edit wording"},
        },
    ).json()["proposal"]
    extra_thr = client.post(
        "/v1/chats/c_ag/agent/tool",
        headers=headers,
        json={
            "tool_name": "propose_thread",
            "arguments": {"thread_id": "thr_roof", "status": "resolved", "reason": "Fixed"},
        },
    ).json()["proposal"]

    r_apply = client.post(
        "/v1/chats/c_ag/agent/apply",
        headers=headers,
        json={"proposals": [*res["proposals"], extra_ep, extra_thr]},
    )
    assert r_apply.status_code == 200
    app_res = r_apply.json()
    assert app_res["applied"] == 4
    assert app_res["failed"] == 0
    assert app_res["embedded"] >= 1
    assert db.read().execute("SELECT COUNT(*) FROM entities WHERE chat_id='c_ag' AND entity_id='npc_mina_typo'").fetchone()[0] == 0
    vis_row = db.read().execute(
        "SELECT value, lock FROM entity_state WHERE chat_id='c_ag' AND entity_id='npc_mina' AND path='visual.summary'"
    ).fetchone()
    assert vis_row["lock"] == "hard"
    assert json.loads(vis_row["value"]) == "sharp dark eyes, bun hair"
    assert db.read().execute("SELECT status FROM threads WHERE chat_id='c_ag' AND thread_id='thr_roof'").fetchone()["status"] == "resolved"
    assert db.read().execute("SELECT COUNT(*) FROM ops WHERE chat_id='c_ag' AND source_uid='studio_agent'").fetchone()[0] >= 1

    # Test fallback without tools when provider returns HTTP 400 on tool schemas
    fb_calls = 0

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        nonlocal fb_calls
        fb_calls += 1
        b = json.loads(request.content.decode("utf-8"))
        if "tools" in b:
            return httpx.Response(400, json={"error": "tools unsupported"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Fallback summary from snapshot."}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(fallback_handler)) as fb_http:
        fb_res = await run_agent_chat(
            db,
            "c_ag",
            message="Briefing",
            base_url="https://mock.llm/v1",
            model="no-tools-model",
            http_client=fb_http,
        )
    assert fb_calls == 2
    assert fb_res["reply"] == "Fallback summary from snapshot."
    db.close()


async def test_agent_text_protocol_fallback_when_provider_drops_tools(tmp_path):
    from chronicle.core.agent import AGENT_TOOLS

    # Cross-provider schema compatibility: zero JSON Schema "default" keys and zero empty properties objects
    def _has_default_key(obj) -> bool:
        if isinstance(obj, dict):
            if "default" in obj:
                return True
            return any(_has_default_key(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_has_default_key(v) for v in obj)
        return False

    for t in AGENT_TOOLS:
        params = t["function"]["parameters"]
        props = params["properties"]
        assert len(props) >= 1, f"{t['function']['name']} has empty properties"
        assert not _has_default_key(params), f"{t['function']['name']} contains disallowed schema 'default' key"

    _, db, _, _ = _setup_chat(tmp_path)
    calls: list[dict] = []

    def gateway_ignores_tools(request: httpx.Request) -> httpx.Response:
        b = json.loads(request.content.decode("utf-8"))
        calls.append(b)
        if len(calls) == 1:
            # Verify live snapshot was pre-injected into system prompt at step 0
            assert "ACTIVE CHAT SNAPSHOT" in b["messages"][0]["content"]
            assert "npc_tenant3" in b["messages"][0]["content"]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": (
                                    '```chronicle_tool\n'
                                    '{"tool": "search_raw_messages", "arguments": {"query": "brass key"}}\n'
                                    '```\n'
                                    '```chronicle_tool\n'
                                    '{"tool": "propose_entity_upsert", "arguments": {"entity_id": "npc_tenant3", "aliases_add": ["Tenant Room 3"], "reason": "Add room alias"}}\n'
                                    '```'
                                ),
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 35, "total_tokens": 125},
                },
            )
        # Second call must include [CHRONICLE TOOL RESULTS] from server execution
        assert "[CHRONICLE TOOL RESULTS]" in b["messages"][-1]["content"]
        assert "Mina handed Tenant #3 a brass key" in b["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The occupant of Room 3 is `entity:npc_tenant3` (received a brass key from `entity:npc_mina`). Please review and Apply the alias proposal.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 22, "total_tokens": 202},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway_ignores_tools)) as http:
        res = await run_agent_chat(
            db,
            "c_ag",
            message="who occupies room 3?",
            base_url="https://mock.gateway/v1",
            model="proxy-no-tools",
            http_client=http,
        )

    assert len(calls) == 2
    assert res["usage"]["tool_calls"] == 2
    assert len(res["proposals"]) == 1
    assert res["proposals"][0]["kind"] == "entity_upsert"
    assert "npc_tenant3" in res["reply"]
    db.close()


async def test_agent_propose_clock_and_calendar_and_false_refusal_nudge(tmp_path):
    client, db, _, headers = _setup_chat(tmp_path)
    calls: list[dict] = []

    def refusal_then_proposal_handler(request: httpx.Request) -> httpx.Response:
        b = json.loads(request.content.decode("utf-8"))
        calls.append(b)
        step = len(calls)
        if step == 1:
            # Simulates strict anti-spoofing proxy falsely claiming proposal tools are unavailable
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "There is no Action Plan because no active Chronicle proposal tools are enabled in this session. I will not fabricate a fake command.",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95},
                },
            )
        assert "[CLARIFICATION]" in b["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Ready, please review the World Clock Action Plan below:\n"
                                "```json\n"
                                '{"proposal": "propose_clock_and_calendar", "arguments": {'
                                '"era_suffix": "3C", "year": 418, "month_name": "Ashfall", '
                                '"day": 15, "hour": 8, "minute": 22, "weekday": "Friday", "day_index": 1, '
                                '"location_name": "Harborford - Chalk Lane Boarding House, Ground Floor, Kitchen & Lobby", '
                                '"weather": "Clear & Misty, 57 °F", "reason": "Set initial clock"'
                                "}}\n"
                                "```"
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 140, "completion_tokens": 40, "total_tokens": 180},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(refusal_then_proposal_handler)) as http:
        res = await run_agent_chat(
            db,
            "c_ag",
            message="please set the clock from this header: [ 🕰️ 08:22 AM | 🗓️ Friday, 15 Ashfall, 418 3C | 📍 Harborford | 🌤️ Clear & Misty, 57 °F ]",
            base_url="https://mock.gateway/v1",
            model="proxy-reluctant",
            http_client=http,
        )

    assert len(calls) == 2
    assert len(res["proposals"]) == 1
    assert res["proposals"][0]["kind"] == "clock_calendar"
    assert "```" not in res["reply"]
    assert "Action Plan" in res["reply"]

    r_app = client.post(
        "/v1/chats/c_ag/agent/apply",
        headers=headers,
        json={"proposals": res["proposals"]},
    )
    assert r_app.status_code == 200
    app_json = r_app.json()
    assert app_json["applied"] == 1 and app_json["failed"] == 0
    assert app_json["results"][0]["clock"] == "Friday, Ashfall 15, 418 3C 08:22 (Day 1)"

    st = client.get("/v1/chats/c_ag/status", headers=headers).json()
    assert st["clock"]["formatted"] == "Friday, Ashfall 15, 418 3C 08:22 (Day 1)"
    assert st["calendar_name"] == "3C"
    db.close()


async def test_agent_single_turn_passive_json_proposal_and_snapshot_headers(tmp_path):
    client, db, _, headers = _setup_chat(tmp_path)

    # Add a third message with real RP status header while keeping clock unset (run_harvester=False)
    r_sync = client.post(
        "/v1/sync",
        headers=headers,
        json={
            "chat_id": "c_ag",
            "mode": "tail",
            "enqueue_extraction": False,
            "run_harvester": False,
            "messages": [
                {
                    "uid": "m3",
                    "ord": 3,
                    "role": "char",
                    "content_hash": "h3",
                    "content": (
                        "[ 🕰️ 08:22 AM | 🗓️ Friday, 15 Ashfall, 418 3C | "
                        "📍 Harborford - Chalk Lane Boarding House, Ground Floor, Kitchen & Lobby | "
                        "🌤️ Clear & Misty, 57 °F ]\nQuiet morning in the lobby."
                    ),
                }
            ],
        },
    )
    assert r_sync.status_code == 200

    snap_raw = _build_compact_snapshot(db, "c_ag", query="who occupies room 3?")
    snap = json.loads(snap_raw)
    assert snap["latest_rp_headers"], "latest_rp_headers should be populated in snapshot"
    hdr0 = snap["latest_rp_headers"][0]
    assert hdr0["year"] == 418
    assert hdr0["month_name"] == "Ashfall"
    assert hdr0["day"] == 15
    assert hdr0["hour"] == 8 and hdr0["minute"] == 22
    assert hdr0["weekday"] == "Friday"
    assert hdr0["era_suffix"] == "3C"
    qc = snap.get("query_context") or {}
    assert any("brass key" in (m.get("excerpt") or "").lower() for m in qc.get("matched_messages") or [])
    assert any("Tenant #3" in (ep.get("summary_en") or "") for ep in qc.get("matched_episodes") or [])

    calls: list[dict] = []

    def single_turn_handler(request: httpx.Request) -> httpx.Response:
        b = json.loads(request.content.decode("utf-8"))
        calls.append(b)
        assert "latest_rp_headers" in b["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Here is the draft World Clock Action Plan from the latest RP header:\n\n"
                                "```json\n"
                                '{"proposal": "propose_clock_and_calendar", "arguments": {'
                                '"year": 418, "month": "Ashfall", "day": 15, "time": "08:22 AM", '
                                '"weekday": "Friday", "era": "3C", "location": "Harborford", '
                                '"weather": "Clear & Misty, 57 °F", "reason": "Set from verified RP header"'
                                "}}\n"
                                "```\n\n"
                                "Click Apply Selected to commit it."
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 55, "total_tokens": 165},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(single_turn_handler)) as http:
        res = await run_agent_chat(
            db,
            "c_ag",
            message="yes, create the propose_clock_and_calendar Action Plan right away",
            base_url="https://mock.gateway/v1",
            model="single-turn-passive",
            http_client=http,
        )

    assert len(calls) == 1
    assert len(res["proposals"]) == 1
    assert res["proposals"][0]["kind"] == "clock_calendar"
    assert "```" not in res["reply"]
    assert "Here is the draft World Clock Action Plan" in res["reply"]
    assert "Click Apply Selected" in res["reply"]

    r_app = client.post(
        "/v1/chats/c_ag/agent/apply",
        headers=headers,
        json={"proposals": res["proposals"]},
    )
    assert r_app.status_code == 200
    assert r_app.json()["applied"] == 1
    assert r_app.json()["results"][0]["clock"] == "Friday, Ashfall 15, 418 3C 08:22 (Day 1)"
    db.close()


@pytest.mark.asyncio
async def test_agent_empty_thinking_retry_diagnostic_and_compact_detail(tmp_path):
    from chronicle.core.agent import _tool_get_entity_detail

    _, db, _, _ = _setup_chat(tmp_path)

    # 1. Seed heavy entity data (20 relations, 15 episodes, 20 facts+knowledge, 3 fields) -> verify compact caps
    heavy_ops = [OpEnvelope(op="entity.create", entity="npc_heavy", kind="npc", canonical_name="Heavy")]
    for i in range(3):
        heavy_ops.append(
            OpEnvelope(op="entity.field.set", entity="npc_heavy", path=f"bio.note_{i}", value=f"Field value {i}")
        )
    for i in range(20):
        target_npc = f"npc_peer_{i}"
        heavy_ops.append(OpEnvelope(op="entity.create", entity=target_npc, kind="npc", canonical_name=f"Peer {i}"))
        heavy_ops.append(
            OpEnvelope(
                op="relation.set",
                a="npc_heavy",
                b=target_npc,
                metric="trust",
                value=float(i + 1),
                reason=f"reason_{i}",
            )
        )
    for i in range(15):
        heavy_ops.append(
            OpEnvelope(
                op="episode.add",
                episode_id=f"ep_heavy_{i}",
                summary_en=f"Episode {i}: " + ("long summary detail " * 20),
                entities=["npc_heavy"],
                witnesses=["npc_heavy"],
                importance=3,
            )
        )
    for i in range(20):
        fid = f"f_heavy_{i}"
        heavy_ops.append(
            OpEnvelope(
                op="fact.add",
                fact_id=fid,
                statement_en=f"Fact {i}: " + ("important detail " * 18),
                secrecy="public",
                subjects=["npc_heavy"],
                knowers=["npc_heavy"],
            )
        )
    res_seed = validate_and_insert_ops(
        db, "c_ag", heavy_ops, source_uid="m1", source_hash="h1", ord_val=3.0, source_kind="manual"
    )
    reproject_targets(db, "c_ag", res_seed["affected_targets"])

    det = _tool_get_entity_detail(db, "c_ag", {"entity_id_or_name": "npc_heavy"})
    assert det["found"] is True
    assert len(det["fields"]) == 3
    assert len(det["relations"]) == 15
    assert len(det["episodes"]) == 10
    assert len(det["knowledge"]) == 15
    assert all(len(r["reason"]) <= 120 for r in det["relations"])
    assert all(len(ep["summary_en"]) <= 240 for ep in det["episodes"])
    assert all(len(k["statement_en"]) <= 180 for k in det["knowledge"])

    # 2. Empty-content thinking recovery after native tool call
    calls_rec: list[dict] = []

    def recovery_handler(request: httpx.Request) -> httpx.Response:
        b = json.loads(request.content.decode("utf-8"))
        calls_rec.append(b)
        step = len(calls_rec)
        if step == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_plr_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_entity_detail",
                                            "arguments": '{"entity_id_or_name":"player"}',
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                },
            )
        if step == 2:
            # Simulates Qwen3 / LM Studio putting reasoning in reasoning_content and leaving content empty
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "thinking about player skills...",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 180, "total_tokens": 380},
                },
            )
        # Call 3 MUST have NO tools key and NO role='tool' messages (flattened into [CHRONICLE TOOL RESULTS])
        assert "tools" not in b
        roles = [m["role"] for m in b["messages"]]
        assert "tool" not in roles
        assert all("tool_calls" not in m for m in b["messages"])
        assert any("[CHRONICLE TOOL RESULTS]" in m["content"] for m in b["messages"] if m["role"] == "user")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Player has no special recorded skills.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 210, "completion_tokens": 25, "total_tokens": 235},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(recovery_handler)) as http:
        res_rec = await run_agent_chat(
            db,
            "c_ag",
            message="do you know what skills the player has?",
            base_url="https://mock.gateway/v1",
            model="qwen3-mock",
            http_client=http,
        )
    assert res_rec["usage"]["llm_calls"] == 3
    assert res_rec["reply"] == "Player has no special recorded skills."

    # 3. Diagnostic fallbacks when retry stays empty (length vs reasoning_content)
    def empty_length_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "", "reasoning_content": "draft analysis"},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 200, "total_tokens": 250},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_length_handler)) as http:
        res_len = await run_agent_chat(
            db,
            "c_ag",
            message="do you know what happened?",
            base_url="https://mock.gateway/v1",
            model="qwen3-mock",
            http_client=http,
        )
    assert res_len["usage"]["llm_calls"] == 2
    assert res_len["reply"] != "Done."
    assert "finish_reason: length" in res_len["reply"]

    def empty_reason_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "", "reasoning_content": "draft analysis"},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 90, "total_tokens": 140},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_reason_handler)) as http:
        res_rsn = await run_agent_chat(
            db,
            "c_ag",
            message="do you know what happened?",
            base_url="https://mock.gateway/v1",
            model="qwen3-mock",
            http_client=http,
        )
    assert res_rsn["usage"]["llm_calls"] == 2
    assert res_rsn["reply"] != "Done."
    assert "draft analysis" in res_rsn["reply"]

    # 4. Inline <think>...</think> stripping
    def inline_think_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "<think>internal reasoning</think>Final answer.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(inline_think_handler)) as http:
        res_inl = await run_agent_chat(
            db,
            "c_ag",
            message="how are you?",
            base_url="https://mock.gateway/v1",
            model="qwen3-mock",
            http_client=http,
        )
    assert res_inl["reply"] == "Final answer."
    assert "<think>" not in res_inl["reply"]
    db.close()


@pytest.mark.asyncio
async def test_agent_upstream_html_502_strip_and_400_retry_fallback(tmp_path):
    _, db, _, _ = _setup_chat(tmp_path)

    # 1. Upstream HTML 502 page is stripped cleanly inside RuntimeError
    def html_502_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<!DOCTYPE html><html><body><h1>502 Bad Gateway</h1><p>Origin unreachable</p></body></html>")

    with pytest.raises(RuntimeError) as exc_info:
        async with httpx.AsyncClient(transport=httpx.MockTransport(html_502_handler)) as http:
            await run_agent_chat(
                db,
                "c_ag",
                message="hello",
                base_url="https://mock.gateway/v1",
                model="qwen3-mock",
                http_client=http,
            )
    err_msg = str(exc_info.value)
    assert err_msg.startswith("LLM HTTP 502: 502 Bad Gateway")
    assert "Origin unreachable" in err_msg
    assert "<" not in err_msg

    # 2. If empty-content flattened retry gets HTTP 400, fall back to reasoning diagnostic instead of crashing 502
    attempt = 0

    def retry_400_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "partial analysis before retry rejection",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 60, "total_tokens": 110},
                },
            )
        return httpx.Response(400, json={"error": "alternate roles rejected"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(retry_400_handler)) as http:
        res_400 = await run_agent_chat(
            db,
            "c_ag",
            message="do you know the player's abilities?",
            base_url="https://mock.gateway/v1",
            model="qwen3-mock",
            http_client=http,
        )
    assert attempt == 2
    assert "partial analysis before retry rejection" in res_400["reply"]
    assert res_400["reply"] != "Done."
    db.close()
