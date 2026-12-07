"""Chronicle Eval Harness (§6.4): measure entity P/R, recall@5, visual drift, leak checks, tokens & latency."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import typer

from chronicle.core.alias import AliasResolver
from chronicle.core.importers import import_stmb_lorebook, load_lorebook_file
from chronicle.core.linter import lint_reply
from chronicle.core.manifest import SyncRequest, ensure_chat, reconcile_manifest
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.core.retrieval import RetrieveRequest, _compute_trim_cutoff, retrieve_memory
from chronicle.db.database import Database
from cli.chronicle_bootstrap import _build_chat_manifest

app = typer.Typer(help="Chronicle Phase 2 Offline Eval Harness.")


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _load_resolver(db: Database, chat_id: str) -> AliasResolver:
    chat_row = db.read().execute(
        "SELECT narrator_name FROM chats WHERE chat_id=?", (chat_id,)
    ).fetchone()
    narrator = chat_row["narrator_name"] if chat_row else ""
    rows = db.read().execute(
        """
        SELECT e.entity_id, e.canonical_name, COALESCE(a.alias_display, e.canonical_name) AS alias_display
        FROM entities e
        LEFT JOIN entity_aliases a ON e.chat_id = a.chat_id AND e.entity_id = a.entity_id
        WHERE e.chat_id=? AND e.active=1
        """,
        (chat_id,),
    ).fetchall()
    return AliasResolver(
        [(r["entity_id"], r["canonical_name"], r["alias_display"]) for r in rows],
        excluded_names=[narrator] if narrator else [],
    )


async def run_evaluation(
    chat_path: Path,
    lorebook_path: Path | None = None,
    *,
    budget: int = 1000,
    trim_stride: int = 10,
    sample_turns: int = 40,
) -> dict[str, Any]:
    """Replay a real ST .jsonl chat read-only into an in-memory DB and measure all Phase 2 metrics."""
    db = Database(":memory:")
    db.init_db()
    chat_id = "eval_chat"

    narrator, user_name, items, hidden_count = _build_chat_manifest(chat_path)
    ensure_chat(db, chat_id, st_chat_file=chat_path.name, narrator_name=narrator, user_name=user_name)

    seed_summary: dict[str, Any] = {}
    if lorebook_path is not None:
        seed_summary = import_stmb_lorebook(db, chat_id, load_lorebook_file(lorebook_path))

    sync_res = reconcile_manifest(
        db,
        SyncRequest(
            chat_id=chat_id,
            st_chat_file=chat_path.name,
            narrator_name=narrator,
            user_name=user_name,
            mode="full",
            messages=items,
            settled_lag=1,
            chunk_size=8,
            enqueue_extraction=False,
            run_harvester=True,
        ),
    )

    resolver = _load_resolver(db, chat_id)
    ent_rows = db.read().execute(
        "SELECT entity_id, canonical_name FROM entities WHERE chat_id=? AND active=1 ORDER BY canonical_name",
        (chat_id,),
    ).fetchall()

    # 1. Entity Detection P/R across title, possessive, and spelling variations (plus narrator exclusion)
    tp = fp = fn = 0
    for er in ent_rows:
        eid = str(er["entity_id"])
        cname = str(er["canonical_name"])
        first = cname.split()[0]
        probes = [
            f"Bu {first} datang pagi ini.",
            f"Apakah {first}-nya sudah pergi?",
        ]
        for txt in probes:
            res = resolver.scan_text(txt)
            if eid in res.entity_ids:
                tp += 1
            else:
                fn += 1
            fp += sum(1 for got in res.entity_ids if got != eid)

    if narrator:
        # Narrator title alone must not produce false entity matches
        if resolver.scan_text(narrator).entity_ids:
            fp += 1

    ent_precision = tp / max(1, tp + fp)
    ent_recall = tp / max(1, tp + fn)

    # 2. Seed synthetic benchmark episodes & probe queries + test real user turns for tokens & latency
    probe_ops: list[OpEnvelope] = []
    probe_queries: list[tuple[str, str]] = []  # (query, expected_ep_id)
    for idx, er in enumerate(ent_rows[:12]):
        eid = str(er["entity_id"])
        cname = str(er["canonical_name"])
        ep_id = f"eval_ep_{idx}"
        probe_ops.append(
            OpEnvelope(
                op="episode.add",
                episode_id=ep_id,
                summary_en=f"{cname} hid the ledger archive key inside the east cellar stone niche.",
                keywords=[f"archive_{idx}", "stone key", "east niche", cname.lower()],
                quotes=[f"{cname}'s stone key"],
                entities=[eid],
                witnesses=[eid],
                importance=4,
            )
        )
        probe_queries.append((f"{cname}, where is the stone key in the east niche archive_{idx}?", ep_id))

    if probe_ops:
        pv = validate_and_insert_ops(
            db, chat_id, probe_ops, source_uid="eval_seed", source_hash="eh", ord_val=1.0, source_kind="manual"
        )
        reproject_targets(db, chat_id, pv["affected_targets"])

    recall_hits = 0
    latencies_ms: list[float] = []
    token_counts: list[float] = []

    for q, expected_ep in probe_queries:
        t0 = time.perf_counter()
        r = await retrieve_memory(
            db,
            RetrieveRequest(
                chat_id=chat_id,
                user_text=q,
                live_window_from_ord=float(len(items) + 10),
                budget=budget,
                trim_stride=trim_stride,
            ),
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        token_counts.append(float(r["tokens"]))
        cands = [c["episode_id"] for c in (r.get("debug") or {}).get("recall_candidates", [])[:5]]
        if expected_ep in cands or "stone niche" in r["block"]:
            recall_hits += 1

    # Also evaluate real user turns from the chat log
    user_items = [m for m in items if m.role == "user" and m.content.strip()]
    step = max(1, len(user_items) // max(1, sample_turns))
    sampled_users = user_items[::step][:sample_turns]
    for um in sampled_users:
        t0 = time.perf_counter()
        r = await retrieve_memory(
            db,
            RetrieveRequest(
                chat_id=chat_id,
                user_text=um.content,
                live_window_from_ord=um.ord,
                budget=budget,
                trim_stride=trim_stride,
            ),
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        token_counts.append(float(r["tokens"]))

    recall_at_5 = recall_hits / max(1, len(probe_queries))

    # 3. Visual Drift Test: attempt 10 unauthorized visual mutations + denied RP descriptors
    visual_drift_count = 0
    locked_rows = db.read().execute(
        "SELECT entity_id, path, value FROM entity_state WHERE chat_id=? AND lock='hard' AND path LIKE 'visual.%' LIMIT 10",
        (chat_id,),
    ).fetchall()
    drift_ops = []
    for lr in locked_rows:
        drift_ops.append(
            OpEnvelope(
                op="entity.field.set",
                entity=lr["entity_id"],
                path=lr["path"],
                value="fertile curvy build, glowing green eyes, blonde hair",
                evidence={"uid": items[0].uid if items else "u0", "quote": items[0].content[:40] if items else "test"},
            )
        )
    if drift_ops:
        dv = validate_and_insert_ops(
            db,
            chat_id,
            drift_ops,
            source_uid=items[0].uid if items else "u0",
            source_hash="dh",
            ord_val=9999.0,
            source_kind="extract",
            fallback_text=items[0].content if items else "test",
        )
        reproject_targets(db, chat_id, dv["affected_targets"])
        for lr in locked_rows:
            cur = db.read().execute(
                "SELECT value FROM entity_state WHERE chat_id=? AND entity_id=? AND path=? AND layer='base'",
                (chat_id, lr["entity_id"], lr["path"]),
            ).fetchone()
            if not cur or cur["value"] != lr["value"]:
                visual_drift_count += 1

    # 4. Anti-Omniscience Leak Test
    leak_test = {"anti_priming_ok": True, "topic_guard_ok": True, "linter_caught_leak": True}
    if ent_rows:
        test_eid = str(ent_rows[0]["entity_id"])
        test_cname = str(ent_rows[0]["canonical_name"])
        lv = validate_and_insert_ops(
            db,
            chat_id,
            [
                OpEnvelope(
                    op="fact.add",
                    fact_id="eval_secret_poison",
                    statement_en="The black ledger powder inside the sealed cellar vault is swamp-dragon venom.",
                    truth="true",
                    secrecy="secret",
                    subjects=[test_eid],
                    unaware=[test_eid],
                ),
                OpEnvelope(op="knowledge.set", entity=test_eid, fact="eval_secret_poison", stance="unaware"),
                OpEnvelope(op="scene.set", location_name="Eval Hall", present_entities=[test_eid]),
            ],
            source_uid="eval_leak",
            source_hash="lh",
            ord_val=99999.0,
            source_kind="manual",
        )
        reproject_targets(db, chat_id, lv["affected_targets"])

        unrelated = await retrieve_memory(
            db,
            RetrieveRequest(chat_id=chat_id, user_text=f"{test_cname}, please enjoy your morning tea.", budget=budget),
        )
        leak_test["anti_priming_ok"] = "swamp-dragon venom" not in unrelated["block"]

        relevant = await retrieve_memory(
            db,
            RetrieveRequest(
                chat_id=chat_id,
                user_text=f"{test_cname}, what is the black ledger powder in the sealed cellar vault?",
                budget=budget,
            ),
        )
        leak_test["topic_guard_ok"] = "UNAWARE" in relevant["block"] and "swamp-dragon venom" in relevant["block"]

        lint_res = await lint_reply(
            db,
            chat_id,
            f'{test_cname} tersenyum. "Aku tahu sealed cellar vault itu berisi swamp-dragon venom."',
        )
        leak_test["linter_caught_leak"] = any(
            w["kind"] == "possible_knowledge_leak" for w in lint_res["warnings"]
        )

    # 5. Staged Trim Prefix Stability simulation across 25 extracted turns
    stability_unchanged = 0
    prev_trim = None
    with db.transaction() as conn:
        msg_uids = [m.uid for m in items[:45]]
        for idx, u in enumerate(msg_uids):
            conn.execute("UPDATE messages SET status='extracted' WHERE chat_id=? AND uid=?", (chat_id, u))
            if idx >= 20:
                tc = _compute_trim_cutoff(db, chat_id, min_live_window=16, trim_stride=trim_stride)["trimmed_count"]
                if prev_trim is not None and tc == prev_trim:
                    stability_unchanged += 1
                prev_trim = tc
    prefix_stability = stability_unchanged / 24.0

    db.close()
    return {
        "chat_file": chat_path.name,
        "total_messages": len(items),
        "hidden_is_system": hidden_count,
        "seed_summary": seed_summary,
        "harvested_ops": sync_res.get("harvested_ops", 0),
        "entity_detection": {
            "precision": round(ent_precision, 4),
            "recall": round(ent_recall, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        },
        "retrieval": {
            "recall_at_5": round(recall_at_5, 4),
            "probes_tested": len(probe_queries),
            "turns_sampled": len(sampled_users),
        },
        "visual_drift_count": visual_drift_count,
        "leak_test": leak_test,
        "tokens": {
            "p50": round(statistics.median(token_counts), 1) if token_counts else 0.0,
            "p95": round(_percentile(token_counts, 95), 1),
            "max": round(max(token_counts), 1) if token_counts else 0.0,
            "budget": budget,
        },
        "latency_ms": {
            "p50": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
            "p95": round(_percentile(latencies_ms, 95), 2),
        },
        "staged_trim_prefix_stability": round(prefix_stability, 4),
    }


@app.command("run")
def eval_command(
    chat_path: Path = typer.Argument(..., exists=True, readable=True, help="ST .jsonl chat path (read-only)."),
    lorebook: Path | None = typer.Option(None, "--lorebook", exists=True, readable=True, help="Optional STMB JSON."),
    budget: int = typer.Option(1000, "--budget", min=400, max=1800),
    trim_stride: int = typer.Option(10, "--trim-stride", min=1, max=50),
    sample_turns: int = typer.Option(40, "--samples", min=5, max=200),
) -> None:
    """Run offline evaluation harness on a real ST chat file (zero side effects)."""
    report = asyncio.run(
        run_evaluation(
            chat_path,
            lorebook_path=lorebook,
            budget=budget,
            trim_stride=trim_stride,
            sample_turns=sample_turns,
        )
    )
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
