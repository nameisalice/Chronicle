"""Unit tests for Calendar, GFX Harvester, Alias Resolver, Visual Sanitizer, and Visual Compiler."""

from chronicle.core.alias import AliasResolver
from chronicle.core.calendar import (
    CalendarAnchor,
    CalendarConfig,
    MonthSpec,
    compute_cycle_phase,
    compute_p_day,
    default_crown_era_calendar,
    parse_header_datetime,
)
from chronicle.core.harvester import (
    harvest_message,
    parse_character_visual_from_prompt,
    strip_gfx,
)
from chronicle.core.manifest import ManifestItem, SyncRequest, ensure_chat, reconcile_manifest
from chronicle.core.ops import OpEnvelope, validate_and_insert_ops
from chronicle.core.projector import reproject_targets
from chronicle.core.sanitizer import sanitize_visual_text
from chronicle.core.visual import compile_visual_prompt
from chronicle.db.database import Database


def test_crown_era_calendar_and_weekday_drift():
    cal = default_crown_era_calendar()
    # Day 1 = Thursday, Oct 14, 742
    d1 = cal.to_abs_minutes(742, 10, 14, 8, 0)
    info1 = cal.from_abs_minutes(d1)
    assert info1["weekday"] == "Thursday"
    assert info1["day_index"] == 1

    # 35 days later = Nov 18, 742 -> still Thursday! Real AI chat drifted to Monday.
    hdr = "[ 🕰️ Time 08:06 AM | 🗓️ Monday, November 18, 742 Crown Era | 📍 Aurenholm - Grand Clinic | 🌥️ Thin Fog, 41 °F ]"
    parsed = parse_header_datetime(hdr, cal)
    assert parsed is not None
    assert parsed.abs_min is not None
    assert parsed.reported_weekday == "Monday"
    assert parsed.expected_weekday == "Thursday"
    assert parsed.weekday_drift is True
    assert parsed.hour == 8 and parsed.minute == 6
    assert "Aurenholm" in parsed.location

    # Custom non-Gregorian calendar (e.g., 10 months of 30 days, 5-day week)
    custom = CalendarConfig(
        name="Aetheris",
        era_suffix="AE",
        months=[MonthSpec(name=f"M{i}", days=30) for i in range(1, 11)],
        weekdays=["Sol", "Lun", "Ign", "Aqu", "Ter"],
        anchor=CalendarAnchor(year=1, month=1, day=1, weekday="Sol", day_index=1),
    )
    m_next = custom.to_abs_minutes(1, 2, 1, 0, 0)  # +30 days = 6 * 5-day weeks -> Sol
    assert custom.from_abs_minutes(m_next)["weekday"] == "Sol"
    assert custom.from_abs_minutes(m_next)["day_index"] == 31


def test_p_day_and_cycle_helpers():
    cal = default_crown_era_calendar()
    concep = cal.to_abs_minutes(742, 10, 14, 0, 0)
    now = cal.to_abs_minutes(742, 11, 18, 12, 0)
    assert compute_p_day(now, concep) == 35
    cyc = compute_cycle_phase(now, concep, length_days=28)
    assert cyc["day"] == 8
    assert cyc["phase"] == "follicular"


def test_gfx_harvester_and_strip():
    sample = (
        '[ 🕰️ Time 08:06 AM | 🗓️ Monday, November 18, 742 Crown Era | 📍 Harbor Clinic | 🌥️ Clear ]\n\n'
        'Iris : <font color="#009E73">"I have made my choice, Captain."</font>\n\n'
        '<!-- GFX_START -->\n'
        '<internal_states>\n'
        '<details><summary>🎬 INTERNAL STATES</summary>\n'
        '<details><summary>👤 NPC LOCATIONS</summary>\n'
        'Elena, Iris: third floor laboratory.<br>\n'
        'Martha: Academy. Clara: Ivory Lantern.\n'
        '</details>\n'
        '<details><summary>📓 GM\'S NOTEBOOK</summary>\n'
        '[R] Clara is unaware of the secret meeting.<br>\n'
        '[T] Note Iris choice.\n'
        '</details>\n'
        '</details>\n'
        '</internal_states>\n'
        '<!-- GFX_END -->'
    )
    res = harvest_message(sample, default_crown_era_calendar())
    assert "<internal_states>" not in res.cleaned_text
    assert "<font" not in res.cleaned_text
    assert "I have made my choice, Captain." in res.cleaned_text
    assert res.npc_locations["Elena"] == "third floor laboratory"
    assert res.npc_locations["Martha"] == "Academy"
    assert res.npc_locations["Clara"] == "Ivory Lantern"
    assert len(res.restricted_notes) == 1
    assert "Clara" in res.restricted_notes[0]
    assert strip_gfx(sample) == res.cleaned_text


def test_multilingual_alias_resolver_and_narrator_exclusion():
    entries = [
        ("npc_martha", "Martha", "Marta"),
        ("npc_elena", "Elena Vance", "Elena"),
        ("npc_clara", "Clara", "Clara"),
        ("npc_narrator", "Grand Empire: Archivist", "Archivist"),
    ]
    resolver = AliasResolver(entries, excluded_names=["Grand Empire: Archivist"])
    # Excluded narrator must never match
    assert resolver.resolve_name("Archivist") is None

    # Spelling variant Martha == Marta
    assert resolver.resolve_name("Marta").entity_id == "npc_martha"
    # Honorific + possessive stripping in English prose
    scan = resolver.scan_text("Lady Elena met Clara's courier and greeted Nurse Marta in the kitchen beside Lord Gideon.")
    assert "npc_elena" in scan.entity_ids
    assert "npc_clara" in scan.entity_ids
    assert "npc_martha" in scan.entity_ids
    assert "Gideon" in scan.unknown_candidates


def test_visual_sanitizer_and_compiler(tmp_path):
    san = sanitize_visual_text("slender figure, pregnant belly, fertile hips, auburn hair, plump build, thick belly")
    assert "auburn hair" in san.clean_value
    assert "slender figure" in san.clean_value
    for bad in ("fertile", "pregnant", "plump", "thick belly"):
        assert bad not in san.clean_value.lower()
        assert any(bad in p.lower() for p in san.rerouted_phrases)

    # Clothing/hair adjectives like "Thick wool sleeping robe" must pass untouched
    cloth_san = sanitize_visual_text("Thick wool sleeping robe, thick braid")
    assert cloth_san.blocked_terms == []
    assert cloth_san.clean_value == "Thick wool sleeping robe, thick braid"

    db = Database(tmp_path / "vis.db")
    db.init_db()
    cal = default_crown_era_calendar()
    now_min = cal.to_abs_minutes(742, 11, 18, 8, 0)
    concep_early = now_min - 45 * 1440  # P-Day 45 (<90 -> no baby bump)
    concep_mid = now_min - 115 * 1440   # P-Day 115 (90..149 -> subtle small baby bump)

    ops = [
        OpEnvelope(op="entity.create", entity="npc_martha", kind="npc", canonical_name="Martha"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.body_type", value="slim", lock="hard"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.hair", value="auburn hair in low bun", lock="hard"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="visual.polluted", value="fertile, blue eyes, plump", lock="hard"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="attire.default", value="navy academy tunic", lock="hard"),
        OpEnvelope(op="entity.field.set", entity="npc_martha", path="bio.fertility", value="pregnant, fertile build", lock="none"),
        OpEnvelope(op="tracker.set", key="clock", value={"abs_min": now_min}),
        OpEnvelope(op="time.set", abs_min=now_min),
        OpEnvelope(op="tracker.set", key="preg.npc_martha", value={"conception_abs_min": concep_early}),
    ]
    res = validate_and_insert_ops(db, "c1", ops, source_uid="u0", source_hash="h0", ord_val=1.0, source_kind="manual", cal_config=cal)
    reproject_targets(db, "c1", res["affected_targets"])

    compiled_early = compile_visual_prompt(db, "c1", ["npc_martha"])
    assert "1girl" in compiled_early["positive"]
    assert "blue eyes" in compiled_early["positive"]
    assert "fertile" not in compiled_early["positive"].lower()
    assert "plump" not in compiled_early["positive"].lower()
    assert "baby bump" not in compiled_early["positive"].lower()
    assert "fat" in compiled_early["negative"]

    # Advance conception offset to P-Day 115 -> derived stage rule triggers
    res2 = validate_and_insert_ops(
        db,
        "c1",
        [OpEnvelope(op="tracker.set", key="preg.npc_martha", value={"conception_abs_min": concep_mid})],
        source_uid="u1",
        source_hash="h1",
        ord_val=2.0,
        source_kind="manual",
        cal_config=cal,
    )
    reproject_targets(db, "c1", res2["affected_targets"])
    compiled_mid = compile_visual_prompt(db, "c1", ["npc_martha"])
    assert "subtle small baby bump" in compiled_mid["positive"]
    db.close()


def test_generic_calendar_auto_anchor_multi_card(tmp_path):
    db = Database(tmp_path / "multi_card.db")
    db.init_db()

    # 1. Brand-new chat starts completely neutral (no Crown Era bias)
    neutral = ensure_chat(db, "brand_new_chat")
    assert neutral.name == "Standard"
    assert neutral.era_suffix == ""
    assert neutral.auto_anchored is False
    assert neutral.anchor.year == 1

    # 2. Sci-Fi card auto-anchors to Galactic Era and detects weekday drift later
    scifi_msgs = [
        ManifestItem(
            uid="sf1",
            ord=1,
            role="char",
            content_hash="hsf1",
            content="[ 🕰️ Time 14:30 | 🗓️ Friday, March 3, 2099 Galactic Era | 📍 Deck 7 | 🌥️ Recycled Air ]\nCaptain powered up the console.",
        ),
        ManifestItem(
            uid="sf2",
            ord=2,
            role="user",
            content_hash="hsf2",
            content="Check exterior sensors.",
        ),
        ManifestItem(
            uid="sf3",
            ord=3,
            role="char",
            content_hash="hsf3",
            content="[ 🕰️ Time 15:00 | 🗓️ Sunday, March 4, 2099 Galactic Era | 📍 Deck 7 ]\nSensors clear.",
        ),
        ManifestItem(
            uid="sf4",
            ord=4,
            role="user",
            content_hash="hsf4",
            content="Good.",
        ),
    ]
    sf_res = reconcile_manifest(
        db,
        SyncRequest(chat_id="chat_scifi", messages=scifi_msgs, settled_lag=1, enqueue_extraction=False),
    )
    sf_cal = ensure_chat(db, "chat_scifi")
    assert sf_cal.auto_anchored is True
    assert sf_cal.era_suffix == "Galactic Era"
    assert sf_cal.anchor.year == 2099 and sf_cal.anchor.month == 3 and sf_cal.anchor.day == 3
    assert sf_cal.anchor.weekday == "Friday"
    # March 4 after Friday March 3 must be Saturday, not Sunday -> drift caught!
    assert len(sf_res["drift_warnings"]) == 1
    assert sf_res["drift_warnings"][0]["reported"] == "Sunday"
    assert sf_res["drift_warnings"][0]["expected"] == "Saturday"

    # 3. Modern 2026 card auto-anchors with empty era_suffix
    mod_msgs = [
        ManifestItem(
            uid="md1",
            ord=1,
            role="char",
            content_hash="hmd1",
            content="[ 🕰️ Time 09:00 AM | 🗓️ Monday, June 1, 2026 | 📍 Harbor Office ]\nMorning at the office.",
        ),
        ManifestItem(uid="md2", ord=2, role="user", content_hash="hmd2", content="Hello"),
    ]
    reconcile_manifest(
        db,
        SyncRequest(chat_id="chat_modern", messages=mod_msgs, settled_lag=1, enqueue_extraction=False),
    )
    mod_cal = ensure_chat(db, "chat_modern")
    assert mod_cal.auto_anchored is True
    assert mod_cal.era_suffix == ""
    assert mod_cal.name == "Standard"
    assert mod_cal.anchor.year == 2026 and mod_cal.anchor.weekday == "Monday"

    # 4. Crown Era chat auto-anchors Day 1 Thursday Oct 14, 742 and flags Nov 18 Monday -> Thursday
    ce_msgs = [
        ManifestItem(
            uid="ce1",
            ord=1,
            role="char",
            content_hash="hce1",
            content="[ 🕰️ Time 08:00 AM | 🗓️ Day 1 - 🗓️ Thursday, October 14, 742 Crown Era | 📍 Clinic ]\nBegin.",
        ),
        ManifestItem(uid="ce2", ord=2, role="user", content_hash="hce2", content="Continue."),
        ManifestItem(
            uid="ce3",
            ord=3,
            role="char",
            content_hash="hce3",
            content="[ 🕰️ Time 08:06 AM | 🗓️ Monday, November 18, 742 Crown Era | 📍 Clinic ]\nOne month later.",
        ),
        ManifestItem(uid="ce4", ord=4, role="user", content_hash="hce4", content="Okay."),
    ]
    ce_res = reconcile_manifest(
        db,
        SyncRequest(chat_id="chat_ce", messages=ce_msgs, settled_lag=1, enqueue_extraction=False),
    )
    ce_cal = ensure_chat(db, "chat_ce")
    assert ce_cal.auto_anchored is True
    assert ce_cal.era_suffix == "Crown Era"
    assert ce_cal.anchor.weekday == "Thursday"
    assert len(ce_res["drift_warnings"]) == 1
    assert ce_res["drift_warnings"][0]["reported"] == "Monday"
    assert ce_res["drift_warnings"][0]["expected"] == "Thursday"
    db.close()


def test_fantasy_dmy_header_auto_anchor_and_drift(tmp_path):
    db = Database(tmp_path / "fantasy_cal.db")
    db.init_db()

    msgs = [
        ManifestItem(
            uid="ash1",
            ord=1,
            role="char",
            content_hash="ha1",
            content=(
                "[ 🕰️ 08:22 AM | 🗓️ Friday, 15 Ashfall, 418 3C | "
                "📍 Harborford - Chalk Lane Inn, First Floor, Kitchen & Lobby | "
                "🌤️ Clear & Misty, 57 °F ]\nMisty morning at the inn."
            ),
        ),
        ManifestItem(uid="ash2", ord=2, role="user", content_hash="ha2", content="Good morning."),
    ]
    res1 = reconcile_manifest(
        db, SyncRequest(chat_id="chat_ash", messages=msgs, settled_lag=1, enqueue_extraction=False)
    )
    assert len(res1["drift_warnings"]) == 0
    cal = ensure_chat(db, "chat_ash")
    assert cal.auto_anchored is True
    assert cal.era_suffix == "3C"
    assert [m.name for m in cal.months] == ["Ashfall"]
    assert cal.weekdays == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    assert cal.anchor.year == 418 and cal.anchor.month == 1 and cal.anchor.day == 15
    assert cal.anchor.weekday == "Friday"

    import json as _json
    clock_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id='chat_ash' AND key='clock'"
    ).fetchone()
    assert clock_row is not None
    assert cal.from_abs_minutes(int(_json.loads(clock_row["value"])["abs_min"]))["formatted"] == "Friday, Ashfall 15, 418 3C 08:22 (Day 1)"

    scene_row = db.read().execute(
        "SELECT value FROM trackers WHERE chat_id='chat_ash' AND key='scene'"
    ).fetchone()
    sc = _json.loads(scene_row["value"])
    assert "Harborford" in sc["location_name"]
    assert "57 °F" in sc["weather"]

    # Day 2: Saturday (accurate, zero drift) + wrong weekday Sunday -> drift caught + adopt Frostwane month
    msgs.extend(
        [
            ManifestItem(
                uid="ash3",
                ord=3,
                role="char",
                content_hash="ha3",
                content="[ 🕰️ 09:10 AM | 🗓️ Saturday, 16 Ashfall, 418 3C | 📍 Lobby ]\nDay two.",
            ),
            ManifestItem(
                uid="ash4",
                ord=4,
                role="char",
                content_hash="ha4",
                content="[ 🕰️ 11:00 AM | 🗓️ Sunday, 16 Ashfall, 418 3C | 📍 Lobby ]\nWrong weekday.",
            ),
            ManifestItem(
                uid="ash5",
                ord=5,
                role="char",
                content_hash="ha5",
                content="[ 🕰️ 07:00 AM | 🗓️ Sunday, 1 Frostwane, 418 3C | 📍 Lobby ]\nNew month.",
            ),
            ManifestItem(uid="ash6", ord=6, role="user", content_hash="ha6", content="Okay."),
        ]
    )
    res2 = reconcile_manifest(
        db, SyncRequest(chat_id="chat_ash", messages=msgs, settled_lag=1, enqueue_extraction=False)
    )
    assert len(res2["drift_warnings"]) >= 1
    assert res2["drift_warnings"][0]["reported"] == "Sunday"
    assert res2["drift_warnings"][0]["expected"] == "Saturday"

    cal_after = ensure_chat(db, "chat_ash")
    assert [m.name for m in cal_after.months] == ["Ashfall", "Frostwane"]
    db.close()


def test_visual_prompt_harvest_subpath_labels_gender_and_sanitizer(tmp_path):
    # Negated/athletic phrases pass; fertility/pregnancy & bloat terms still block
    ok_san = sanitize_visual_text("toned soft belly not too fat, thick thighs")
    assert ok_san.blocked_terms == []
    assert "not too fat" in ok_san.clean_value
    assert "thick thighs" in ok_san.clean_value

    bad_san = sanitize_visual_text("fertile build, thick belly, fat")
    assert set(bad_san.blocked_terms) >= {"fertile", "thick belly", "fat"}

    resolver = AliasResolver(
        [
            ("npc_dessa_whitlock", "Dessa Whitlock", "Dessa Whitlock"),
            ("npc_dessa_whitlock", "Dessa Whitlock", "Dessa"),
            ("npc_maren", "Maren", "Maren"),
            ("location_suite", "4th Floor Suite", "4th Floor Suite"),
        ]
    )
    prompt = (
        "masterpiece, best quality, very aesthetic, absurdres, 1girl, mature woman, Dessa Whitlock, age 34, "
        "slightly crooked nose as if once broken, dark hair tied neatly back with loose strands at temples, "
        "sharp dark brown eyes, mature sensual face, huge breasts, wide hips, voluptuous hourglass figure, "
        "toned soft belly not too fat, visible cleavage, slightly slipping open grey wool cardigan over thin "
        "low-cut beige linen camisole blouse, practical dark work skirt clinging to thick thighs and heavy rear, "
        "indoors, 4th floor rustic timber suite, soft morning sunlight through window, cinematic lighting, "
        "photorealistic, highly detailed skin texture"
    )
    parsed = parse_character_visual_from_prompt(
        prompt, resolver, char_entity_ids={"npc_dessa_whitlock", "npc_maren"}
    )
    assert parsed is not None
    assert parsed["entity_id"] == "npc_dessa_whitlock"
    assert parsed["gender"] == "female"
    assert "age 34" in parsed["visual_summary"]
    assert "sharp dark brown eyes" in parsed["visual_summary"]
    assert "toned soft belly not too fat" in parsed["visual_summary"]
    assert "masterpiece" not in parsed["visual_summary"].lower()
    assert "indoors" not in parsed["visual_summary"].lower()
    assert "cinematic" not in parsed["visual_summary"].lower()
    assert "grey wool cardigan" in parsed["attire_default"]
    assert "dark work skirt" in parsed["attire_default"]

    # Multi-character prompt returns None safely
    multi = parse_character_visual_from_prompt(
        "masterpiece, 2girls, Dessa Whitlock, Maren, dark hair, aprons, indoors",
        resolver,
        char_entity_ids={"npc_dessa_whitlock", "npc_maren"},
    )
    assert multi is None

    # Compiler: sub-path label ('nose:'), no double periods '..', male bio inference, location neutrality
    db = Database(tmp_path / "vis_clean.db")
    db.init_db()
    res = validate_and_insert_ops(
        db,
        "c_vis",
        [
            OpEnvelope(op="entity.create", entity="npc_dessa", kind="npc", canonical_name="Dessa Whitlock"),
            OpEnvelope(
                op="entity.field.set",
                entity="npc_dessa",
                path="visual.face.nose",
                value="Slightly crooked, as if once broken.",
                lock="none",
            ),
            OpEnvelope(op="entity.create", entity="npc_garrick", kind="npc", canonical_name="Garrick"),
            OpEnvelope(
                op="entity.field.set",
                entity="npc_garrick",
                path="bio.role",
                value="Senior carpenter and husband from south ward.",
                lock="none",
            ),
            OpEnvelope(op="entity.create", entity="loc_lane", kind="location", canonical_name="Chalk Lane"),
        ],
        source_uid="s1",
        source_hash="hs1",
        ord_val=1.0,
        source_kind="manual",
    )
    reproject_targets(db, "c_vis", res["affected_targets"])

    cd = compile_visual_prompt(db, "c_vis", ["npc_dessa"])
    assert "nose: slightly crooked, as if once broken." in cd["positive"]
    assert ".." not in cd["positive"]

    ct = compile_visual_prompt(db, "c_vis", ["npc_garrick"])
    assert "1boy" in ct["positive"]
    assert "Garrick is a man." in ct["positive"]

    cl = compile_visual_prompt(db, "c_vis", ["loc_lane"])
    assert "1girl" not in cl["positive"]
    assert "woman" not in cl["positive"].lower()
    assert "Chalk Lane." in cl["positive"]
    db.close()
