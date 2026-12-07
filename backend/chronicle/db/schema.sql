-- Chronicle Memory System SQLite Schema (Phase 1)

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS chats (
    chat_id         TEXT PRIMARY KEY,
    st_chat_file    TEXT DEFAULT '',
    character_key   TEXT DEFAULT '',
    narrator_name   TEXT DEFAULT '',
    user_name       TEXT DEFAULT '{{user}}',
    calendar_config TEXT NOT NULL DEFAULT '{}',
    visual_rules    TEXT NOT NULL DEFAULT '[]',
    parent_chat_id  TEXT,
    fork_ord        REAL,
    world_id        TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    chat_id       TEXT NOT NULL,
    uid           TEXT NOT NULL,
    ord           REAL NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('user', 'char', 'system')),
    is_system     INTEGER NOT NULL DEFAULT 0,
    content_hash  TEXT NOT NULL,
    content       TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL CHECK (status IN ('live', 'settled', 'extracted', 'orphaned')),
    send_date     TEXT DEFAULT '',
    PRIMARY KEY (chat_id, uid),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_ord ON messages (chat_id, ord);
CREATE INDEX IF NOT EXISTS idx_messages_status ON messages (chat_id, status, ord);

CREATE TABLE IF NOT EXISTS ops (
    op_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id         TEXT NOT NULL,
    ord             REAL NOT NULL,
    source_uid      TEXT NOT NULL DEFAULT '',
    source_hash     TEXT NOT NULL DEFAULT '',
    source_kind     TEXT NOT NULL CHECK (source_kind IN ('extract', 'harvest', 'manual', 'import')),
    op_type         TEXT NOT NULL,
    target          TEXT NOT NULL,
    payload         TEXT NOT NULL,
    evidence_quote  TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL CHECK (status IN ('applied', 'pending_review', 'rejected', 'invalidated')),
    review_reason   TEXT NOT NULL DEFAULT '',
    extractor_model TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_ops_target ON ops (chat_id, target, status, ord);
CREATE INDEX IF NOT EXISTS idx_ops_source ON ops (chat_id, source_uid, source_hash);
CREATE INDEX IF NOT EXISTS idx_ops_review ON ops (chat_id, status, op_id);

CREATE TABLE IF NOT EXISTS entities (
    chat_id         TEXT NOT NULL,
    entity_id       TEXT NOT NULL,
    kind            TEXT NOT NULL DEFAULT 'npc',
    canonical_name  TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 1,
    active          INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (chat_id, entity_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entity_aliases (
    chat_id       TEXT NOT NULL,
    alias_key     TEXT NOT NULL,
    alias_display TEXT NOT NULL,
    entity_id     TEXT NOT NULL,
    source_op     INTEGER,
    PRIMARY KEY (chat_id, alias_key, entity_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_aliases_key ON entity_aliases (chat_id, alias_key);

CREATE TABLE IF NOT EXISTS entity_state (
    chat_id     TEXT NOT NULL,
    entity_id   TEXT NOT NULL,
    path        TEXT NOT NULL,
    value       TEXT NOT NULL,
    lock        TEXT NOT NULL DEFAULT 'none' CHECK (lock IN ('none', 'soft', 'hard')),
    layer       TEXT NOT NULL DEFAULT 'base' CHECK (layer IN ('base', 'persistent', 'transient')),
    expires_on  TEXT NOT NULL DEFAULT '',
    source_op   INTEGER,
    PRIMARY KEY (chat_id, entity_id, path, layer),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id   TEXT NOT NULL,
    chat_id      TEXT NOT NULL,
    ord_from     REAL NOT NULL,
    ord_to       REAL NOT NULL,
    source_uids  TEXT NOT NULL DEFAULT '[]',
    ig_time      TEXT NOT NULL DEFAULT '',
    location_id  TEXT NOT NULL DEFAULT '',
    summary_en   TEXT NOT NULL,
    keywords     TEXT NOT NULL DEFAULT '',
    quotes       TEXT NOT NULL DEFAULT '[]',
    entities     TEXT NOT NULL DEFAULT '[]',
    witnesses    TEXT NOT NULL DEFAULT '[]',
    visibility   TEXT NOT NULL DEFAULT 'public',
    importance   INTEGER NOT NULL DEFAULT 3,
    status       TEXT NOT NULL DEFAULT 'active',
    source_op    INTEGER,
    PRIMARY KEY (chat_id, episode_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_episodes_chat_ord ON episodes (chat_id, ord_from, ord_to);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    episode_id UNINDEXED,
    chat_id UNINDEXED,
    fts_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS names_fts USING fts5(
    entity_id UNINDEXED,
    chat_id UNINDEXED,
    alias,
    tokenize = 'trigram'
);

CREATE TABLE IF NOT EXISTS embeddings (
    item_id     TEXT PRIMARY KEY,
    chat_id     TEXT NOT NULL,
    item_type   TEXT NOT NULL CHECK (item_type IN ('episode', 'fact', 'entity')),
    ref_id      TEXT NOT NULL,
    dim         INTEGER NOT NULL DEFAULT 768,
    vector      BLOB NOT NULL,
    text_hash   TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_embeddings_chat ON embeddings (chat_id, item_type, ref_id);

CREATE TABLE IF NOT EXISTS facts (
    fact_id       TEXT NOT NULL,
    chat_id       TEXT NOT NULL,
    statement_en  TEXT NOT NULL,
    truth         TEXT NOT NULL DEFAULT 'true' CHECK (truth IN ('true', 'false', 'unknown')),
    secrecy       TEXT NOT NULL DEFAULT 'public' CHECK (secrecy IN ('public', 'restricted', 'secret')),
    subjects      TEXT NOT NULL DEFAULT '[]',
    knowers       TEXT NOT NULL DEFAULT '[]',
    unaware       TEXT NOT NULL DEFAULT '[]',
    status        TEXT NOT NULL DEFAULT 'active',
    source_op     INTEGER,
    PRIMARY KEY (chat_id, fact_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_facts_chat ON facts (chat_id, status);

CREATE TABLE IF NOT EXISTS knowledge (
    chat_id    TEXT NOT NULL,
    entity_id  TEXT NOT NULL,
    fact_id    TEXT NOT NULL,
    stance     TEXT NOT NULL CHECK (stance IN ('knows', 'suspects', 'believes_false', 'unaware')),
    via        TEXT NOT NULL DEFAULT 'inferred',
    source_op  INTEGER,
    ord        REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (chat_id, entity_id, fact_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_knowledge_fact ON knowledge (chat_id, fact_id, stance);

CREATE TABLE IF NOT EXISTS relations (
    chat_id      TEXT NOT NULL,
    a            TEXT NOT NULL,
    b            TEXT NOT NULL,
    metric       TEXT NOT NULL,
    value        REAL NOT NULL DEFAULT 0.0,
    last_reason  TEXT NOT NULL DEFAULT '',
    updated_ord  REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (chat_id, a, b, metric),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS trackers (
    chat_id    TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    source_op  INTEGER,
    PRIMARY KEY (chat_id, key),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS threads (
    thread_id    TEXT NOT NULL,
    chat_id      TEXT NOT NULL,
    text_en      TEXT NOT NULL,
    entities     TEXT NOT NULL DEFAULT '[]',
    due_ig_time  TEXT NOT NULL DEFAULT '',
    due_abs_min  INTEGER,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved', 'dropped')),
    source_op    INTEGER,
    PRIMARY KEY (chat_id, thread_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_threads_chat ON threads (chat_id, status);

CREATE TABLE IF NOT EXISTS jobs (
    job_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     TEXT NOT NULL,
    job_key     TEXT NOT NULL UNIQUE,
    kind        TEXT NOT NULL DEFAULT 'extract_chunk',
    payload     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'claimed', 'done', 'failed')),
    attempts    INTEGER NOT NULL DEFAULT 0,
    claimed_at  TEXT DEFAULT '',
    run_after   TEXT DEFAULT '',
    error       TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_jobs_poll ON jobs (status, run_after, job_id);

CREATE TABLE IF NOT EXISTS retrieval_cache (
    cache_key   TEXT PRIMARY KEY,
    chat_id     TEXT NOT NULL,
    response    TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_cache_chat ON retrieval_cache (chat_id);

-- Phase 4: Hierarchical Consolidation (Episode -> Arc -> Saga)
CREATE TABLE IF NOT EXISTS consolidations (
    consolidation_id TEXT NOT NULL,
    chat_id          TEXT NOT NULL,
    level            TEXT NOT NULL CHECK (level IN ('arc', 'saga')),
    title            TEXT NOT NULL,
    summary_en       TEXT NOT NULL,
    keywords         TEXT NOT NULL DEFAULT '',
    ord_from         REAL NOT NULL DEFAULT 0.0,
    ord_to           REAL NOT NULL DEFAULT 0.0,
    ig_time_from     TEXT NOT NULL DEFAULT '',
    ig_time_to       TEXT NOT NULL DEFAULT '',
    child_ids        TEXT NOT NULL DEFAULT '[]',
    entities         TEXT NOT NULL DEFAULT '[]',
    status           TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
    created_at       TEXT NOT NULL,
    PRIMARY KEY (chat_id, consolidation_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_consolidations_chat ON consolidations (chat_id, level, ord_from, status);

CREATE VIRTUAL TABLE IF NOT EXISTS consolidations_fts USING fts5(
    consolidation_id UNINDEXED,
    chat_id UNINDEXED,
    fts_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

-- Phase 4: Off-Screen World Simulation (Agendas + Budgeted Tick Log)
CREATE TABLE IF NOT EXISTS world_agendas (
    agenda_id     TEXT NOT NULL,
    chat_id       TEXT NOT NULL,
    entity_id     TEXT NOT NULL,
    goal          TEXT NOT NULL,
    current_step  TEXT NOT NULL DEFAULT '',
    progress      INTEGER NOT NULL DEFAULT 0,
    target_steps  INTEGER NOT NULL DEFAULT 3,
    cadence_days  INTEGER NOT NULL DEFAULT 1,
    last_tick_day INTEGER,
    active        INTEGER NOT NULL DEFAULT 1,
    auto_apply    INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (chat_id, agenda_id),
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_world_agendas_chat ON world_agendas (chat_id, active);

CREATE TABLE IF NOT EXISTS world_sim_log (
    sim_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id        TEXT NOT NULL,
    agenda_id      TEXT NOT NULL,
    entity_id      TEXT NOT NULL,
    day_index      INTEGER NOT NULL,
    ig_time        TEXT NOT NULL DEFAULT '',
    summary_en     TEXT NOT NULL,
    applied_op_ids TEXT NOT NULL DEFAULT '[]',
    status         TEXT NOT NULL DEFAULT 'proposed' CHECK (status IN ('proposed', 'applied', 'dismissed')),
    created_at     TEXT NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_world_sim_chat ON world_sim_log (chat_id, day_index, status);

-- Phase 4: Shared Worlds Cross-Chat Registry
CREATE TABLE IF NOT EXISTS worlds (
    world_id        TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    calendar_config TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS world_entities (
    world_id       TEXT NOT NULL,
    entity_id      TEXT NOT NULL,
    kind           TEXT NOT NULL DEFAULT 'npc',
    canonical_name TEXT NOT NULL,
    aliases        TEXT NOT NULL DEFAULT '[]',
    fields         TEXT NOT NULL DEFAULT '[]',
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (world_id, entity_id),
    FOREIGN KEY (world_id) REFERENCES worlds (world_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS world_facts (
    world_id     TEXT NOT NULL,
    fact_id      TEXT NOT NULL,
    statement_en TEXT NOT NULL,
    truth        TEXT NOT NULL DEFAULT 'true' CHECK (truth IN ('true', 'false', 'unknown')),
    secrecy      TEXT NOT NULL DEFAULT 'public' CHECK (secrecy IN ('public', 'restricted', 'secret')),
    subjects     TEXT NOT NULL DEFAULT '[]',
    updated_at   TEXT NOT NULL,
    PRIMARY KEY (world_id, fact_id),
    FOREIGN KEY (world_id) REFERENCES worlds (world_id) ON DELETE CASCADE
);

-- Chronicle LLM Token Usage Telemetry (Chronicle overhead only; excludes RP chat LLM)
CREATE TABLE IF NOT EXISTS token_usage (
    usage_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id           TEXT NOT NULL,
    source            TEXT NOT NULL CHECK (source IN ('extract_chunk', 'card_seed', 'agent_chat', 'vps_worker')),
    model             TEXT NOT NULL DEFAULT '',
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    llm_calls         INTEGER NOT NULL DEFAULT 1,
    estimated         INTEGER NOT NULL DEFAULT 0,
    ref_id            TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL,
    FOREIGN KEY (chat_id) REFERENCES chats (chat_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_token_usage_chat ON token_usage (chat_id, source, usage_id);
CREATE INDEX IF NOT EXISTS idx_token_usage_ref ON token_usage (chat_id, ref_id);
