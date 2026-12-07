/**
 * Chronicle Memory System — SillyTavern / TauriTavern Thin Client (Phase 1 MVP)
 *
 * Strictly uses SillyTavern.getContext() without modifying ST core files or writing chat files destructively.
 */

const MODULE_NAME = "chronicle_memory";
const PROMPT_KEY = "chronicle_memory_block";

const DEFAULT_SETTINGS = {
  enabled: true,
  apiUrl: "http://127.0.0.1:8787",
  apiToken: "",
  lmStudioUrl: "http://127.0.0.1:1234",
  lmModel: "google/gemma-3n-e4b",
  extractorApiKey: "",
  comfyUrl: "http://127.0.0.1:8188",
  budget: 1000,
  injectDepth: 3,
  minLiveWindow: 16,
  trimStride: 10,
  settledLag: 1,
  chunkSize: 8,
  gaplessTrim: true,
  relayEnabled: true,
  relayIdleSeconds: 20,
  extractorTimeoutSec: 90,
  retrieveTimeoutMs: 5000,
  linterEnabled: true,
  slimOutputHint: false,
  rewriteImageTags: false,
  extractorPromptOverride: "",
};

const runtime = {
  isGenerating: false,
  lastUserActivityAt: Date.now(),
  lastBlockByChat: {},
  lastInspect: null,
  lastLintWarnings: [],
  prefetchByChat: {},
  pendingReviewCount: 0,
  failedJobsCount: 0,
  pendingJobsCount: 0,
  activeJobs: [],
  lastNotifiedFailedCount: 0,
  relayRunning: false,
  activeJobId: null,
  relayAbort: null,
  syncInFlight: false,
  pendingSyncNeeded: false,
  pendingSyncForceFull: false,
  deleteSyncTimer: null,
  lastSyncError: "",
  lastSyncHashByChat: {},
  slashRegistered: false,
  relayIntervalStarted: false,
  uiPollStarted: false,
};

function getCtx() {
  return globalThis.SillyTavern?.getContext?.() || null;
}

function getSettings() {
  const ctx = getCtx();
  if (!ctx) return { ...DEFAULT_SETTINGS };
  ctx.extensionSettings = ctx.extensionSettings || {};
  if (!ctx.extensionSettings[MODULE_NAME] || typeof ctx.extensionSettings[MODULE_NAME] !== "object") {
    ctx.extensionSettings[MODULE_NAME] = { ...DEFAULT_SETTINGS };
  } else {
    const target = ctx.extensionSettings[MODULE_NAME];
    for (const [k, v] of Object.entries(DEFAULT_SETTINGS)) {
      if (target[k] === undefined) {
        target[k] = v;
      }
    }
    if (Number(target.retrieveTimeoutMs) === 1500 && !target._timeoutMigratedV2) {
      target.retrieveTimeoutMs = 5000;
      target._timeoutMigratedV2 = true;
      ctx.saveSettingsDebounced?.();
    }
  }
  return ctx.extensionSettings[MODULE_NAME];
}

function saveSettings() {
  getCtx()?.saveSettingsDebounced?.();
}

async function sha1Hex(text) {
  const data = new TextEncoder().encode(text);
  const hashBuf = await crypto.subtle.digest("SHA-1", data);
  return Array.from(new Uint8Array(hashBuf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function hashMessageText(text) {
  const norm = String(text || "").replace(/\r\n/g, "\n").trim();
  return sha1Hex(norm);
}

async function deriveHistoricalUid(chatFileName, index, sendDate) {
  const hex = await sha1Hex(`${chatFileName}|${index}|${sendDate || ""}`);
  return "m_" + hex.slice(0, 16);
}

function getExistingChatId(ctx) {
  const id = ctx?.chatMetadata?.chronicle_chat_id;
  return id && String(id).trim() ? String(id).trim() : null;
}

function getOrCreateChatId(ctx) {
  const existing = getExistingChatId(ctx);
  if (existing) return existing;
  const meta = (ctx.chatMetadata = ctx?.chatMetadata || {});
  meta.chronicle_chat_id = crypto.randomUUID();
  ctx?.saveMetadataDebounced?.();
  return meta.chronicle_chat_id;
}

function hasUserMessage(ctx) {
  return Array.isArray(ctx?.chat) && ctx.chat.some((m) => m && m.is_user && !m.is_system);
}

function getChatEnrollmentState(ctx) {
  if (!ctx || isSystemMenuChat(ctx)) return "no_chat";
  const meta = ctx.chatMetadata || {};
  if (meta.chronicle_enabled === true) return "enrolled";
  // Preserve legacy active chats that already have chronicle_chat_id from before opt-in gating
  if (meta.chronicle_enabled === undefined && Boolean(getExistingChatId(ctx))) return "enrolled";
  if (!hasUserMessage(ctx)) return "needs_first_msg";
  return "ready_to_enroll";
}

function isChatEnrolled(ctx) {
  return getChatEnrollmentState(ctx) === "enrolled";
}

function clearInjectedMemoryPrompt(ctx) {
  const c = ctx || getCtx();
  if (!c || typeof c.setExtensionPrompt !== "function") return;
  const s = getSettings();
  const promptTypes = c.extensionPromptTypes || globalThis.extension_prompt_types || { IN_CHAT: 1 };
  const promptRoles = c.extensionPromptRoles || globalThis.extension_prompt_roles || { SYSTEM: 0 };
  c.setExtensionPrompt(
    PROMPT_KEY,
    "",
    promptTypes.IN_CHAT ?? 1,
    Number(s.injectDepth ?? 3),
    false,
    promptRoles.SYSTEM ?? 0
  );
}

function buildUnenrolledGuidanceText(ctx) {
  const state = getChatEnrollmentState(ctx);
  if (state === "no_chat") {
    return (
      "No active chat room.\n\n" +
      "How Chronicle works:\n" +
      "1. Import or select a character card and open a chat.\n" +
      "2. Send at least 1 message (the card's greeting alone does not count).\n" +
      "3. Click the brain icon in the chat top bar or 'Enable for This Chat' under Extensions."
    );
  }
  const charName = String(ctx?.name2 || ctx?.getCurrentChatId?.() || "this chat").trim();
  if (state === "needs_first_msg") {
    return (
      `Chronicle is disabled for "${charName}".\n\n` +
      "Send at least 1 message first (the card's greeting alone does not count), " +
      "then click the brain icon in the top bar or the toggle in Extensions to enable memory for this room."
    );
  }
  const hasPrev = Boolean(getExistingChatId(ctx));
  return (
    `Chronicle is ready to be ${hasPrev ? "re-enabled" : "enabled"} for "${charName}".\n\n` +
    "Click 'Enable for This Chat' or the brain icon in the chat top bar to start syncing memory."
  );
}

async function enrollCurrentChat(ctx) {
  const c = ctx || getCtx();
  const state = getChatEnrollmentState(c);
  if (state === "no_chat") {
    globalThis.toastr?.info?.("Open a chat room before enabling Chronicle.");
    return { ok: false, state };
  }
  if (state === "needs_first_msg") {
    globalThis.toastr?.info?.("Send at least 1 message before enabling Chronicle.");
    return { ok: false, state };
  }
  const meta = (c.chatMetadata = c.chatMetadata || {});
  const chatId = getOrCreateChatId(c);
  meta.chronicle_enabled = true;
  if (typeof c.saveMetadata === "function") {
    await c.saveMetadata().catch(() => c.saveMetadataDebounced?.());
  } else {
    c.saveMetadataDebounced?.();
  }
  delete runtime.lastSyncHashByChat[chatId];
  updateTopBarBadge();
  updateChatEnrollmentUi();
  const syncRes = await syncChatWithServer(true);
  await refreshStatusBadge(chatId);
  updateChatEnrollmentUi();
  if (syncRes) {
    globalThis.toastr?.success?.("Chronicle enabled & synced for this chat.");
  } else if (runtime.lastSyncError) {
    globalThis.toastr?.warning?.(`Chronicle enabled, but sync failed: ${runtime.lastSyncError}`);
  } else {
    globalThis.toastr?.success?.("Chronicle enabled for this chat.");
  }
  return { ok: true, chatId, syncRes };
}

async function unenrollCurrentChat(ctx) {
  const c = ctx || getCtx();
  if (!c || isSystemMenuChat(c)) return { ok: false };
  const meta = (c.chatMetadata = c.chatMetadata || {});
  meta.chronicle_enabled = false;
  if (typeof c.saveMetadata === "function") {
    await c.saveMetadata().catch(() => c.saveMetadataDebounced?.());
  } else {
    c.saveMetadataDebounced?.();
  }
  clearInjectedMemoryPrompt(c);
  runtime.failedJobsCount = 0;
  runtime.pendingJobsCount = 0;
  runtime.pendingReviewCount = 0;
  runtime.activeJobs = [];
  runtime.lastInspect = null;
  runtime.lastLintWarnings = [];
  updateTopBarBadge();
  updateChatEnrollmentUi();
  globalThis.toastr?.info?.("Chronicle disabled for this chat.");
  return { ok: true };
}

function pickCardFields(raw) {
  if (!raw || typeof raw !== "object") return null;
  const d = raw.data && typeof raw.data === "object" ? raw.data : {};
  const payload = {
    name: String(raw.name || d.name || ""),
    description: String(raw.description || d.description || ""),
    personality: String(raw.personality || d.personality || ""),
    scenario: String(raw.scenario || d.scenario || ""),
    first_mes: String(raw.first_mes || d.first_mes || ""),
    creator_notes: String(raw.creator_notes || d.creator_notes || ""),
    spec: String(raw.spec || ""),
    data: {
      name: String(d.name || raw.name || ""),
      description: String(d.description || raw.description || ""),
      personality: String(d.personality || raw.personality || ""),
      scenario: String(d.scenario || raw.scenario || ""),
      first_mes: String(d.first_mes || raw.first_mes || ""),
      character_book: d.character_book || raw.character_book || null,
    },
  };
  if (!payload.name && !payload.description && !payload.scenario && !payload.data.character_book) {
    return null;
  }
  return payload;
}

function collectActiveCardPayload(ctx) {
  const c = ctx || getCtx();
  if (!c) return null;
  if (c.groupId && Array.isArray(c.groups)) {
    const grp = c.groups.find((g) => String(g?.id || "") === String(c.groupId));
    if (grp && Array.isArray(grp.members) && Array.isArray(c.characters)) {
      const memberSet = new Set(grp.members.map((m) => String(m)));
      const members = c.characters
        .filter((ch) => ch && (memberSet.has(String(ch.avatar || "")) || memberSet.has(String(ch.name || ""))))
        .map(pickCardFields)
        .filter(Boolean);
      if (members.length > 0) {
        return { name: String(grp.name || "Group Chat"), members };
      }
    }
  }
  if (c.characterId !== undefined && c.characterId !== null && Array.isArray(c.characters)) {
    return pickCardFields(c.characters[c.characterId]);
  }
  return null;
}

async function scanActiveCardToChronicle(ctx, onStatus) {
  const c = ctx || getCtx();
  if (!c || !isChatEnrolled(c)) {
    globalThis.toastr?.info?.("Enable Chronicle for this chat first before scanning a card.");
    return null;
  }
  const chatId = getExistingChatId(c);
  if (!chatId) return null;
  const cardPayload = collectActiveCardPayload(c);
  if (!cardPayload) {
    globalThis.toastr?.warning?.("No active character card data found to scan.");
    return null;
  }
  const s = getSettings();
  try {
    onStatus?.("Preparing card digest…");
    const prep = await apiFetch(`/v1/chats/${chatId}/seed/card/prepare`, {
      method: "POST",
      body: JSON.stringify({ card: cardPayload, model: s.lmModel || "" }),
    });
    onStatus?.("Extracting entities & relations…");
    const timeoutMs = Math.max(15, Math.min(300, Number(s.extractorTimeoutSec || 90))) * 1000;
    const { rawContent, usedMode, usage } = await callExtractorApi(
      s.lmStudioUrl,
      s.extractorApiKey,
      prep.lm_request,
      null,
      "",
      timeoutMs
    );
    onStatus?.("Saving seeded scaffold…");
    const commitRes = await apiFetch(`/v1/chats/${chatId}/seed/card/commit`, {
      method: "POST",
      body: JSON.stringify({
        raw_content: rawContent,
        extractor_model: `${s.lmModel} (${usedMode})`,
        usage,
        prompt_messages: prep?.lm_request?.messages || null,
      }),
    });
    await refreshStatusBadge(chatId);
    updateChatEnrollmentUi();
    globalThis.toastr?.success?.(
      `Card seeded: +${commitRes.entities_seeded ?? 0} entities, +${commitRes.relations_seeded ?? 0} relations, +${commitRes.fields_seeded ?? 0} fields.`
    );
    return commitRes;
  } catch (err) {
    globalThis.toastr?.error?.(`Card scan failed: ${err?.message || err}`);
    throw err;
  }
}

async function ensureMessageUids(ctx) {
  const chat = ctx?.chat;
  if (!Array.isArray(chat) || chat.length === 0) return false;
  const chatFileName = String(ctx.getCurrentChatId?.() || ctx.characterId || "chat");
  let dirty = false;
  for (let i = 0; i < chat.length; i++) {
    const m = chat[i];
    if (!m) continue;
    m.extra = m.extra || {};
    if (!m.extra.chronicle_uid) {
      // Deterministic UID for older imported messages if send_date exists; UUID for live messages without one
      if (m.send_date && i < chat.length - 1) {
        m.extra.chronicle_uid = await deriveHistoricalUid(chatFileName, i, m.send_date);
      } else {
        m.extra.chronicle_uid = "m_" + crypto.randomUUID().replace(/-/g, "").slice(0, 16);
      }
      dirty = true;
    }
  }
  if (dirty) {
    ctx.saveChatDebounced?.();
  }
  return dirty;
}

async function computeRollingHash(pairs) {
  let acc = "";
  for (const [uid, h] of pairs) {
    acc += `${uid}:${h}\n`;
  }
  return sha1Hex(acc);
}

async function apiFetch(path, options = {}) {
  const s = getSettings();
  const url = `${s.apiUrl.replace(/\/+$/, "")}${path}`;
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };
  if (s.apiToken && s.apiToken.trim()) {
    headers["Authorization"] = `Bearer ${s.apiToken.trim()}`;
  }
  const resp = await fetch(url, { ...options, headers });
  if (!resp.ok) {
    const errText = await resp.text().catch(() => String(resp.status));
    throw new Error(`HTTP ${resp.status}: ${errText}`);
  }
  return resp.json();
}

async function buildManifestItems(ctx, startIdx = 0) {
  const chat = ctx?.chat || [];
  const items = [];
  for (let i = Math.max(0, startIdx); i < chat.length; i++) {
    const m = chat[i];
    if (!m) continue;
    const uid = m.extra?.chronicle_uid || `idx_${i}`;
    const mes = String(m.mes || "");
    const h = await hashMessageText(mes);
    items.push({
      uid,
      ord: i + 1,
      role: m.is_user ? "user" : "char",
      is_system: Boolean(m.is_system),
      content_hash: h,
      content: mes,
      send_date: String(m.send_date || ""),
    });
  }
  return items;
}

function isSystemMenuChat(ctx) {
  if (!ctx) return true;
  const name2 = String(ctx.name2 || "").trim().toLowerCase();
  if (name2 === "sillytavern system") return true;
  const chatFile = String(ctx.getCurrentChatId?.() || "").trim();
  const hasChar =
    ctx.characterId !== undefined &&
    ctx.characterId !== null &&
    String(ctx.characterId).trim() !== "";
  const hasGroup = Boolean(ctx.groupId);
  if (!chatFile && !hasChar && !hasGroup) return true;
  return false;
}

async function syncChatWithServer(forceFull = false) {
  const s = getSettings();
  if (!s.enabled) return null;
  if (runtime.syncInFlight) {
    runtime.pendingSyncNeeded = true;
    runtime.pendingSyncForceFull = runtime.pendingSyncForceFull || Boolean(forceFull);
    return null;
  }
  const ctx = getCtx();
  if (!ctx || !isChatEnrolled(ctx) || !Array.isArray(ctx.chat) || ctx.chat.length === 0) return null;

  runtime.syncInFlight = true;
  runtime.lastSyncError = "";
  try {
    await ensureMessageUids(ctx);
    const chatId = getExistingChatId(ctx);
    if (!chatId) return null;
    const narratorName = String(ctx.name2 || "");
    const userName = String(ctx.name1 || "{{user}}");
    const chatFile = String(ctx.getCurrentChatId?.() || "");
    const settledLag = Math.max(0, Math.min(20, Number(s.settledLag ?? 1)));
    const chunkSize = Math.max(2, Math.min(24, Number(s.chunkSize ?? 8)));

    const allPairs = [];
    for (let i = 0; i < ctx.chat.length; i++) {
      const m = ctx.chat[i];
      allPairs.push([m.extra?.chronicle_uid || `idx_${i}`, await hashMessageText(m.mes)]);
    }
    const rollingHash = await computeRollingHash(allPairs);
    if (!forceFull && runtime.lastSyncHashByChat[chatId] === rollingHash) {
      void refreshStatusBadge(chatId);
      return { skipped: true };
    }

    const useTail = !forceFull && ctx.chat.length > 35 && Boolean(runtime.lastSyncHashByChat[chatId]);
    const tailStart = useTail ? Math.max(0, ctx.chat.length - 30) : 0;
    const items = await buildManifestItems(ctx, tailStart);

    let res = await apiFetch("/v1/sync", {
      method: "POST",
      body: JSON.stringify({
        chat_id: chatId,
        st_chat_file: chatFile,
        character_key: String(ctx.characterId || ""),
        narrator_name: narratorName,
        user_name: userName,
        mode: useTail ? "tail" : "full",
        total_count: ctx.chat.length,
        rolling_hash: rollingHash,
        settled_lag: settledLag,
        chunk_size: chunkSize,
        messages: items,
      }),
    });

    if (res?.need_full_manifest) {
      const fullItems = await buildManifestItems(ctx, 0);
      res = await apiFetch("/v1/sync", {
        method: "POST",
        body: JSON.stringify({
          chat_id: chatId,
          st_chat_file: chatFile,
          character_key: String(ctx.characterId || ""),
          narrator_name: narratorName,
          user_name: userName,
          mode: "full",
          total_count: ctx.chat.length,
          rolling_hash: rollingHash,
          settled_lag: settledLag,
          chunk_size: chunkSize,
          messages: fullItems,
        }),
      });
    }

    runtime.lastSyncHashByChat[chatId] = rollingHash;
    if (res?.branch_forked) {
      globalThis.toastr?.info?.(
        `Chronicle auto-forked memory at ord ${res.fork_info?.fork_ord ?? "?"} (${res.fork_info?.copied_ops ?? 0} ops).`
      );
    } else if (res?.branch_detected) {
      globalThis.toastr?.info?.("Chronicle detected a shared chat prefix.");
    }
    if (Array.isArray(res?.drift_warnings) && res.drift_warnings.length > 0) {
      const w = res.drift_warnings[0];
      console.warn(`[Chronicle] Calendar weekday drift detected: AI wrote ${w.reported}, canonical is ${w.expected}`);
    }
    runtime.lastSyncError = "";
    refreshStatusBadge(chatId);
    updateInspectorUi();
    return res;
  } catch (err) {
    runtime.lastSyncError = err?.message || String(err);
    console.warn("[Chronicle] Sync failed:", err);
    return null;
  } finally {
    runtime.syncInFlight = false;
    if (runtime.pendingSyncNeeded) {
      const nextForce = runtime.pendingSyncForceFull;
      runtime.pendingSyncNeeded = false;
      runtime.pendingSyncForceFull = false;
      setTimeout(() => void syncChatWithServer(nextForce), 180);
    }
  }
}

/**
 * Prompt interceptor registered in manifest.json.
 * Runs right before generation: calls /v1/retrieve (1500ms timeout), injects memory, and applies gapless trim.
 */
globalThis.chronicle_memory_intercept = async function (chat, _contextSize, _abort, _type) {
  const s = getSettings();
  const ctx = getCtx();
  if (!s.enabled || !ctx || !isChatEnrolled(ctx) || !Array.isArray(chat) || chat.length === 0) {
    clearInjectedMemoryPrompt(ctx);
    return;
  }

  runtime.isGenerating = true;
  runtime.lastUserActivityAt = Date.now();
  if (runtime.relayAbort && isLocalExtractorUrl(s.lmStudioUrl)) {
    try {
      runtime.relayAbort.abort("user_generating");
    } catch (_) {}
  }

  await ensureMessageUids(ctx);
  const chatId = getExistingChatId(ctx);
  if (!chatId) {
    clearInjectedMemoryPrompt(ctx);
    return;
  }

  let lastUserText = "";
  let lastAiTail = "";
  for (let i = chat.length - 1; i >= 0; i--) {
    const m = chat[i];
    if (!m || m.is_system) continue;
    if (!lastUserText && m.is_user) {
      lastUserText = String(m.mes || "");
    } else if (!lastAiTail && !m.is_user) {
      lastAiTail = String(m.mes || "").slice(-500);
    }
    if (lastUserText && lastAiTail) break;
  }

  // Approximate live window start ord based on minLiveWindow
  const minWin = Math.max(4, Number(s.minLiveWindow || 16));
  const nonSysIndices = [];
  for (let i = 0; i < chat.length; i++) {
    if (!chat[i]?.is_system) nonSysIndices.push(i);
  }
  const liveStartIdx =
    nonSysIndices.length > minWin
      ? nonSysIndices[nonSysIndices.length - minWin]
      : (nonSysIndices[0] ?? 0);
  const liveWindowFromOrd = liveStartIdx + 1;

  let result = null;
  const timeoutMs = Math.max(1000, Math.min(30000, Number(s.retrieveTimeoutMs || 5000)));
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort("retrieve_timeout"), timeoutMs);

  const pfId = runtime.prefetchByChat[chatId]?.prefetch_id || "";
  try {
    result = await apiFetch("/v1/retrieve", {
      method: "POST",
      signal: controller.signal,
      body: JSON.stringify({
        chat_id: chatId,
        user_text: lastUserText,
        last_ai_tail: lastAiTail,
        live_window_from_ord: liveWindowFromOrd,
        budget: Number(s.budget || 1000),
        min_live_window: minWin,
        trim_stride: Math.max(1, Number(s.trimStride || 10)),
        prefetch_id: pfId,
        slim_output_hint: Boolean(s.slimOutputHint),
        include_debug: true,
      }),
    });
    if (result) {
      runtime.lastBlockByChat[chatId] = {
        block: result.block || "",
        trim_before_ord: result.trim_before_ord ?? null,
        trimmed_count: result.trimmed_count ?? 0,
        raw_extractable_count: result.raw_extractable_count ?? 0,
      };
    }
    runtime.lastInspect = result;
  } catch (err) {
    console.warn("[Chronicle] Retrieve failed/timed out, using fallback cache:", err);
    const cached = runtime.lastBlockByChat[chatId];
    const cachedBlock = typeof cached === "string" ? cached : (cached?.block || "");
    if (cached && (cachedBlock || typeof cached?.trim_before_ord === "number")) {
      result = {
        block: cachedBlock,
        trim_before_ord: typeof cached === "object" ? (cached.trim_before_ord ?? null) : null,
        trimmed_count: typeof cached === "object" ? (cached.trimmed_count ?? 0) : 0,
        raw_extractable_count: typeof cached === "object" ? (cached.raw_extractable_count ?? 0) : 0,
        tokens: 0,
        cache_hit: true,
        fallback: true,
      };
      globalThis.toastr?.warning?.("Chronicle VPS timeout — using cached memory block.");
    }
  } finally {
    clearTimeout(timer);
  }

  const block = result?.block || "";
  const promptTypes = ctx.extensionPromptTypes || globalThis.extension_prompt_types || { IN_CHAT: 1 };
  const promptRoles = ctx.extensionPromptRoles || globalThis.extension_prompt_roles || { SYSTEM: 0 };

  if (typeof ctx.setExtensionPrompt === "function") {
    ctx.setExtensionPrompt(
      PROMPT_KEY,
      block,
      promptTypes.IN_CHAT ?? 1,
      Number(s.injectDepth ?? 3),
      false,
      promptRoles.SYSTEM ?? 0
    );
  }

  // Gapless trim: non-destructively hide already-extracted messages before trim_before_ord
  const IGNORE_SYMBOL = ctx.symbols?.ignore;
  const trimOrd = result?.trim_before_ord;
  if (s.gaplessTrim && IGNORE_SYMBOL && typeof trimOrd === "number" && trimOrd > 1) {
    const cutoffIdx = Math.min(chat.length, Math.floor(trimOrd) - 1);
    for (let i = 0; i < cutoffIdx; i++) {
      if (!chat[i] || chat[i].is_system) continue;
      // Shallow clone only — NEVER mutate original chat objects!
      chat[i] = {
        ...chat[i],
        extra: { ...(chat[i].extra || {}), [IGNORE_SYMBOL]: true },
        mes: "",
      };
    }
  }

  updateInspectorUi();
};

async function isComfyIdle(comfyUrl) {
  if (!comfyUrl || !comfyUrl.trim()) return true;
  try {
    const r = await fetch(`${comfyUrl.replace(/\/+$/, "")}/queue`, {
      signal: AbortSignal.timeout(1500),
    });
    if (!r.ok) return true;
    const q = await r.json();
    return !(q.queue_running?.length > 0) && !(q.queue_pending?.length > 0);
  } catch (_) {
    return true;
  }
}

function isLocalExtractorUrl(baseUrl) {
  try {
    const u = new URL(baseUrl);
    return ["127.0.0.1", "localhost", "::1"].includes(u.hostname.toLowerCase());
  } catch (_) {
    return true;
  }
}

function normalizeCompletionsUrl(baseUrl) {
  const clean = String(baseUrl || "").replace(/\/+$/, "");
  return clean.endsWith("/v1") ? `${clean}/chat/completions` : `${clean}/v1/chat/completions`;
}

async function callExtractorApi(
  baseUrl,
  apiKey,
  lmRequest,
  signal,
  customSystemPrompt = "",
  timeoutMs = 90000
) {
  const isLocal = isLocalExtractorUrl(baseUrl);
  const endpoint = normalizeCompletionsUrl(baseUrl);
  const headers = { "Content-Type": "application/json" };
  if (apiKey && apiKey.trim()) {
    headers["Authorization"] = `Bearer ${apiKey.trim()}`;
  }

  const overridePrompt = String(customSystemPrompt || "").trim();
  const modes = ["json_schema", "json_object", "plain"];
  let lastStatus = 0;

  for (let i = 0; i < modes.length; i++) {
    const mode = modes[i];
    const body = { ...lmRequest };
    if (overridePrompt && Array.isArray(body.messages)) {
      const msgs = body.messages.map((m) => ({ ...m }));
      const sysIdx = msgs.findIndex((m) => m.role === "system");
      if (sysIdx >= 0) {
        msgs[sysIdx].content = overridePrompt;
      } else {
        msgs.unshift({ role: "system", content: overridePrompt });
      }
      body.messages = msgs;
    }
    if (!isLocal) delete body.ttl;
    if (mode === "json_object") {
      body.response_format = { type: "json_object" };
    } else if (mode === "plain") {
      delete body.response_format;
    }

    const reqAbort = new AbortController();
    let timedOut = false;
    const onParentAbort = () => reqAbort.abort(signal?.reason || "parent_aborted");
    if (signal) {
      if (signal.aborted) {
        reqAbort.abort(signal.reason || "parent_aborted");
      } else {
        signal.addEventListener("abort", onParentAbort, { once: true });
      }
    }
    const timer = setTimeout(() => {
      timedOut = true;
      reqAbort.abort("extractor_timeout");
    }, timeoutMs);

    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers,
        signal: reqAbort.signal,
        body: JSON.stringify(body),
      });
      if ((resp.status === 400 || resp.status === 404 || resp.status === 422) && i < modes.length - 1) {
        lastStatus = resp.status;
        continue;
      }
      if (!resp.ok) {
        throw new Error(`Extractor HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const rawContent = String(data?.choices?.[0]?.message?.content || "");
      if (!rawContent.trim() && i < modes.length - 1) {
        lastStatus = resp.status || 200;
        continue;
      }
      const usage = data?.usage && typeof data.usage === "object" ? data.usage : null;
      return {
        rawContent,
        usedMode: mode,
        usage,
      };
    } catch (err) {
      if (timedOut) {
        throw new Error(`Extractor timeout after ${Math.round(timeoutMs / 1000)}s (${mode})`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onParentAbort);
    }
  }
  throw new Error(`Extractor failed across JSON modes (last HTTP ${lastStatus})`);
}

async function runRelayCycle(manual = false) {
  const s = getSettings();
  if (!s.enabled || (!s.relayEnabled && !manual)) return { processed: false };
  if (runtime.relayRunning) {
    if (manual) {
      globalThis.toastr?.info?.(
        runtime.activeJobId
          ? `Chronicle is already extracting Job #${runtime.activeJobId}…`
          : "Chronicle extraction is already running…"
      );
    }
    return { processed: false, busy: true };
  }
  if (!manual && !s.apiToken?.trim() && !isLocalExtractorUrl(s.apiUrl)) return { processed: false };
  const isLocal = isLocalExtractorUrl(s.lmStudioUrl);
  if (runtime.isGenerating && !manual && isLocal) return { processed: false };

  const idleMs = Date.now() - runtime.lastUserActivityAt;
  if (!manual && idleMs < Number(s.relayIdleSeconds || 20) * 1000) return { processed: false };

  if (isLocal) {
    const comfyOk = await isComfyIdle(s.comfyUrl);
    if (!comfyOk) {
      if (manual) globalThis.toastr?.info?.("ComfyUI is busy; yielding GPU.");
      return { processed: false };
    }
  }

  runtime.relayRunning = true;
  runtime.activeJobId = null;
  updateTopBarBadge();
  const abortCtrl = new AbortController();
  runtime.relayAbort = abortCtrl;
  let claimedJobId = null;
  let hadJobWork = false;
  let activeChatId = null;

  try {
    const ctx = getCtx();
    const enrolledChatId = ctx && isChatEnrolled(ctx) ? getExistingChatId(ctx) : null;
    if (manual && !enrolledChatId) {
      globalThis.toastr?.info?.(
        "Chronicle is not enabled for this chat. Open a chat, send 1 message, and enable Chronicle first."
      );
      return { processed: false };
    }
    activeChatId = enrolledChatId;
    const claimed = await apiFetch("/v1/jobs/claim", {
      method: "POST",
      body: JSON.stringify({
        chat_id: enrolledChatId,
        model_override: s.lmModel || undefined,
      }),
    });
    const job = claimed?.job;
    if (!job) {
      if (manual) globalThis.toastr?.info?.("Chronicle: no pending extraction jobs.");
      return { processed: false };
    }

    hadJobWork = true;
    claimedJobId = job.job_id;
    runtime.activeJobId = job.job_id;
    updateTopBarBadge();
    const timeoutMs = Math.max(15, Math.min(300, Number(s.extractorTimeoutSec || 90))) * 1000;
    const { rawContent, usedMode, usage } = await callExtractorApi(
      s.lmStudioUrl,
      s.extractorApiKey,
      job.lm_request,
      abortCtrl.signal,
      s.extractorPromptOverride,
      timeoutMs
    );

    const jobIdToSubmit = claimedJobId;
    claimedJobId = null;
    const submitted = await apiFetch(`/v1/jobs/${jobIdToSubmit}/result`, {
      method: "POST",
      body: JSON.stringify({
        raw_content: rawContent,
        extractor_model: `${s.lmModel} (${usedMode})`,
        usage,
      }),
    });
    if (manual) {
      globalThis.toastr?.success?.(
        `Chronicle extracted job #${job.job_id}: ${submitted.applied} applied, ${submitted.pending_review} review`
      );
    }
    updateInspectorUi();
    return { processed: true, submitted };
  } catch (err) {
    hadJobWork = true;
    if (claimedJobId !== null) {
      if (abortCtrl.signal.aborted) {
        await apiFetch(`/v1/jobs/${claimedJobId}/release`, { method: "POST" }).catch(() => {});
      } else {
        await apiFetch(`/v1/jobs/${claimedJobId}/result`, {
          method: "POST",
          body: JSON.stringify({ error: String(err) }),
        }).catch(() => {});
      }
    }
    if (manual && !abortCtrl.signal.aborted) {
      globalThis.toastr?.error?.(`Chronicle relay error: ${err.message || err}`);
    }
    return { processed: false, error: err };
  } finally {
    runtime.relayRunning = false;
    runtime.activeJobId = null;
    runtime.relayAbort = null;
    updateTopBarBadge();
    if (activeChatId && (hadJobWork || manual)) {
      void refreshStatusBadge(activeChatId);
    }
  }
}

async function fetchStatusAndRender() {
  const ctx = getCtx();
  const box = document.getElementById("chronicle_inspector_output");
  if (!box) return;
  if (!ctx || !isChatEnrolled(ctx)) {
    box.textContent = buildUnenrolledGuidanceText(ctx);
    return;
  }
  const chatId = getExistingChatId(ctx);
  if (!chatId) {
    box.textContent = buildUnenrolledGuidanceText(ctx);
    return;
  }
  try {
    const st = await apiFetch(`/v1/chats/${chatId}/status`);
    const ins = runtime.lastInspect;
    const lines = [
      `chat_id: ${chatId}`,
      `clock: ${st.clock?.formatted || "unset"}`,
      `entities: ${st.entities} | episodes: ${st.episodes} | pending_review: ${st.pending_review}`,
      `chronicle_tokens: ${formatUsageOneLiner(st.token_usage)}`,
      `messages: ${JSON.stringify(st.messages)}`,
      `jobs: ${JSON.stringify(st.jobs)}`,
    ];
    if (ins) {
      lines.push("--- LAST RETRIEVE ---");
      lines.push(
        `mode=${ins.mode} tokens=${ins.tokens}/${ins.budget} cache=${Boolean(ins.cache_hit)} trimmed_msgs=${ins.trimmed_count ?? 0}`
      );
      if (ins.debug?.section_tokens) {
        lines.push(`sections: ${JSON.stringify(ins.debug.section_tokens)}`);
      }
      lines.push(ins.block || "");
    }
    box.textContent = lines.join("\n");
  } catch (err) {
    if (String(err?.message || "").includes("HTTP 404")) {
      box.textContent = "Chat is enabled, but not yet synced to the server.\nClick 'Sync Manifest' to upload messages.";
    } else {
      box.textContent = `Status error: ${err.message || err}`;
    }
  }
}

function updateInspectorUi() {
  const box = document.getElementById("chronicle_inspector_output");
  if (!box) return;
  const ctx = getCtx();
  if (!ctx || !isChatEnrolled(ctx)) {
    box.textContent = buildUnenrolledGuidanceText(ctx);
    return;
  }
  if (runtime.lastInspect) {
    const ins = runtime.lastInspect;
    box.textContent =
      `mode=${ins.mode} | tokens=${ins.tokens}/${ins.budget} | cache=${Boolean(ins.cache_hit)} | trimmed=${ins.trimmed_count ?? 0}\n` +
      (ins.debug?.section_tokens ? `sections=${JSON.stringify(ins.debug.section_tokens)}\n` : "") +
      `---\n${ins.block || ""}`;
  }
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatTokenCount(n) {
  return Number(n || 0).toLocaleString("en-US");
}

function formatCompactTokens(n) {
  const num = Number(n || 0);
  if (num >= 1000000) return `${(num / 1000000).toFixed(2)}M`;
  if (num >= 10000) return `${(num / 1000).toFixed(1)}k`;
  if (num >= 1000) return `${(num / 1000).toFixed(2)}k`;
  return String(Math.round(num));
}

function formatUsageOneLiner(tu) {
  const t = tu?.total;
  if (!t || Number(t.total_tokens || 0) === 0) {
    return "0 (no Chronicle LLM calls recorded yet)";
  }
  const avg = t.avg_tokens_per_message ? ` · ~${formatTokenCount(Math.round(t.avg_tokens_per_message))}/msg` : "";
  const modeTag =
    t.estimated_calls > 0 && t.measured_calls > 0
      ? ` · measured:${t.measured_calls} / est:${t.estimated_calls}`
      : t.estimated_calls > 0
        ? ` · estimated:${t.estimated_calls}`
        : ` · measured:${t.measured_calls}`;
  return `${formatTokenCount(t.total_tokens)} total (in ${formatTokenCount(t.prompt_tokens)} / out ${formatTokenCount(t.completion_tokens)} · ${formatTokenCount(t.llm_calls)} calls${avg}${modeTag})`;
}

function createUsageSummaryElement(tu) {
  const t = tu?.total || {};
  const totalTok = Number(t.total_tokens || 0);
  const promptTok = Number(t.prompt_tokens || 0);
  const compTok = Number(t.completion_tokens || 0);
  const calls = Number(t.llm_calls || 0);
  const measuredCalls = Number(t.measured_calls || 0);
  const estCalls = Number(t.estimated_calls || 0);
  const avgPerMsg = Number(t.avg_tokens_per_message || 0);
  const activeMsgs = Number(tu?.active_messages || 0);

  let badgeText = "No Calls";
  let badgeCls = "off";
  if (measuredCalls > 0 && estCalls > 0) {
    badgeText = "Mixed";
    badgeCls = "mixed";
  } else if (measuredCalls > 0) {
    badgeText = "Measured";
    badgeCls = "measured";
  } else if (estCalls > 0) {
    badgeText = "Estimated";
    badgeCls = "estimated";
  }

  const bySrc = Array.isArray(tu?.by_source) ? tu.by_source : [];
  const srcParts = bySrc.map(
    (s) => `${escapeHtml(s.label || s.source)}: <b>${escapeHtml(formatCompactTokens(s.total_tokens))}</b> (${escapeHtml(s.llm_calls)})`
  );

  const el = document.createElement("div");
  el.className = "chronicle-card-item chronicle-usage-card";
  el.innerHTML = `
    <div class="chronicle-usage-head">
      <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <b>Chronicle Token Usage</b>
        <span class="chronicle-usage-badge ${badgeCls}">${badgeText}</span>
      </div>
      <span class="chronicle-card-meta">Chronicle overhead only (excludes RP chat)</span>
    </div>
    <div class="chronicle-usage-grid">
      <div class="chronicle-usage-stat">
        <div class="chronicle-usage-lbl">Total</div>
        <div class="chronicle-usage-val">${escapeHtml(formatTokenCount(totalTok))}</div>
        <div class="chronicle-card-meta">${activeMsgs > 0 ? `~${escapeHtml(formatTokenCount(Math.round(avgPerMsg)))}/msg (${activeMsgs} msgs)` : "No messages yet"}</div>
      </div>
      <div class="chronicle-usage-stat">
        <div class="chronicle-usage-lbl">Input</div>
        <div class="chronicle-usage-val">${escapeHtml(formatTokenCount(promptTok))}</div>
        <div class="chronicle-card-meta">${totalTok > 0 ? `${Math.round((promptTok / totalTok) * 100)}%` : "0%"}</div>
      </div>
      <div class="chronicle-usage-stat">
        <div class="chronicle-usage-lbl">Output</div>
        <div class="chronicle-usage-val">${escapeHtml(formatTokenCount(compTok))}</div>
        <div class="chronicle-card-meta">${totalTok > 0 ? `${Math.round((compTok / totalTok) * 100)}%` : "0%"}</div>
      </div>
      <div class="chronicle-usage-stat">
        <div class="chronicle-usage-lbl">LLM Calls</div>
        <div class="chronicle-usage-val">${escapeHtml(formatTokenCount(calls))}</div>
        <div class="chronicle-card-meta">${measuredCalls} exact · ${estCalls} est</div>
      </div>
    </div>
    <div class="chronicle-card-meta">${srcParts.length ? `Breakdown: ${srcParts.join(" · ")}` : "No Chronicle LLM calls recorded for this chat yet."}</div>
    ${estCalls > 0 ? `<div class="chronicle-card-meta" style="font-size:0.78em; opacity:0.72;">Pre-tracking completed jobs are estimated via cl100k_base (excluding historical retries). New calls log exact provider tokens.</div>` : ""}
  `;
  return el;
}

function updateTopBarBadge(count) {
  if (typeof count === "number") {
    runtime.pendingReviewCount = count;
  }
  const btn = document.getElementById("chronicleTopBarBtn");
  const badge = document.getElementById("chronicleTopBarBadge");
  if (!btn || !badge) return;

  btn.classList.remove(
    "chronicle-topbar-failed",
    "chronicle-topbar-active",
    "chronicle-topbar-review",
    "chronicle-topbar-off",
    "chronicle-topbar-ready"
  );
  badge.classList.remove(
    "chronicle-badge-failed",
    "chronicle-badge-active",
    "chronicle-badge-review",
    "chronicle-badge-off"
  );

  const enrollState = getChatEnrollmentState(getCtx());
  if (enrollState === "no_chat") {
    btn.classList.add("chronicle-topbar-off");
    badge.style.display = "none";
    btn.title = "Chronicle Memory — Open a chat room and send 1 message to get started";
    return;
  }
  if (enrollState === "needs_first_msg") {
    btn.classList.add("chronicle-topbar-off");
    badge.classList.add("chronicle-badge-off");
    badge.textContent = "OFF";
    badge.style.display = "inline-block";
    btn.title = "Chronicle Memory (Off) — Send at least 1 message first, then click to enable";
    return;
  }
  if (enrollState === "ready_to_enroll") {
    btn.classList.add("chronicle-topbar-ready");
    badge.classList.add("chronicle-badge-off");
    badge.textContent = "OFF";
    badge.style.display = "inline-block";
    btn.title = "Chronicle Memory (Off) — Click to enable memory for this chat";
    return;
  }

  const failed = Number(runtime.failedJobsCount || 0);
  const pending = Number(runtime.pendingJobsCount || 0);
  const review = Number(runtime.pendingReviewCount || 0);

  if (failed > 0) {
    btn.classList.add("chronicle-topbar-failed");
    badge.classList.add("chronicle-badge-failed");
    badge.textContent = `!${failed}`;
    badge.style.display = "inline-block";
    btn.title = `Chronicle Memory — ${failed} failed extraction job(s) blocking Gapless Trim! Click to retry.`;
  } else if (pending > 0 || runtime.relayRunning) {
    btn.classList.add("chronicle-topbar-active");
    badge.classList.add("chronicle-badge-active");
    badge.textContent = pending > 0 ? String(pending) : "…";
    badge.style.display = "inline-block";
    btn.title =
      runtime.relayRunning && runtime.activeJobId
        ? `Chronicle Memory — extracting Job #${runtime.activeJobId} (${pending} queued)`
        : `Chronicle Memory — extracting (${pending} job(s) queued)`;
  } else if (review > 0) {
    btn.classList.add("chronicle-topbar-review");
    badge.classList.add("chronicle-badge-review");
    badge.textContent = String(review);
    badge.style.display = "inline-block";
    btn.title = `Chronicle Memory — ${review} pending review item(s)`;
  } else {
    badge.style.display = "none";
    btn.title = "Chronicle Memory (Active — Jobs, Review & Inspector)";
  }
}

async function refreshStatusBadge(chatId) {
  const s = getSettings();
  const ctx = getCtx();
  if (!s.enabled || !chatId || !ctx || !isChatEnrolled(ctx)) {
    updateTopBarBadge();
    return null;
  }
  try {
    const st = await apiFetch(`/v1/chats/${chatId}/status`);
    runtime.pendingReviewCount = Number(st?.pending_review || 0);
    runtime.failedJobsCount = Number(st?.failed_jobs_count ?? st?.jobs?.failed ?? 0);
    runtime.pendingJobsCount = Number(
      st?.pending_jobs_count ?? ((st?.jobs?.pending || 0) + (st?.jobs?.claimed || 0))
    );
    runtime.activeJobs = Array.isArray(st?.active_jobs) ? st.active_jobs : [];
    updateTopBarBadge();
    if (runtime.failedJobsCount > runtime.lastNotifiedFailedCount) {
      globalThis.toastr?.warning?.(
        `Chronicle: ${runtime.failedJobsCount} failed extraction job(s) blocking trim — click the red Brain icon in the chat top bar to retry.`
      );
    }
    runtime.lastNotifiedFailedCount = runtime.failedJobsCount;
    return st;
  } catch (_) {
    return null;
  }
}

async function drainPendingJobs(chatId, maxRuns = 8) {
  let processed = 0;
  for (let i = 0; i < maxRuns; i++) {
    const res = await runRelayCycle(true);
    if (!res?.processed) break;
    processed += 1;
    const st = await refreshStatusBadge(chatId);
    if (st && Number(st.pending_jobs_count || 0) === 0) break;
  }
  await refreshStatusBadge(chatId);
  return processed;
}

function defaultPopupTab() {
  if (Number(runtime.failedJobsCount || 0) > 0) return "jobs";
  if (Number(runtime.pendingReviewCount || 0) > 0) return "review";
  if (Number(runtime.pendingJobsCount || 0) > 0) return "jobs";
  return "inspect";
}

async function triggerPrefetch(ctx) {
  const s = getSettings();
  if (!s.enabled || !ctx || !isChatEnrolled(ctx) || !Array.isArray(ctx.chat)) return;
  const chatId = getExistingChatId(ctx);
  if (!chatId) return;
  let lastAiTail = "";
  for (let i = ctx.chat.length - 1; i >= 0; i--) {
    const m = ctx.chat[i];
    if (m && !m.is_system && !m.is_user) {
      lastAiTail = String(m.mes || "").slice(-500);
      break;
    }
  }
  try {
    const pf = await apiFetch("/v1/prefetch", {
      method: "POST",
      body: JSON.stringify({ chat_id: chatId, last_ai_tail: lastAiTail }),
    });
    runtime.prefetchByChat[chatId] = pf;
  } catch (_) {}
}

async function runContinuityLinter(ctx) {
  const s = getSettings();
  if (!s.enabled || !s.linterEnabled || !ctx || !isChatEnrolled(ctx) || !Array.isArray(ctx.chat)) return;
  const chatId = getExistingChatId(ctx);
  if (!chatId) return;
  let lastReply = "";
  for (let i = ctx.chat.length - 1; i >= 0; i--) {
    const m = ctx.chat[i];
    if (m && !m.is_system && !m.is_user) {
      lastReply = String(m.mes || "");
      break;
    }
  }
  if (!lastReply) return;
  try {
    const res = await apiFetch("/v1/lint", {
      method: "POST",
      body: JSON.stringify({ chat_id: chatId, reply_text: lastReply }),
    });
    const warnings = res?.warnings || [];
    runtime.lastLintWarnings = warnings;
    if (warnings.length > 0) {
      for (const w of warnings.slice(0, 2)) {
        globalThis.toastr?.warning?.(`Chronicle Linter: ${w.message}`);
      }
    }
  } catch (_) {}
}

async function rewriteLastReplyImageTags(ctx) {
  const s = getSettings();
  if (!s.enabled || !s.rewriteImageTags || !ctx || !isChatEnrolled(ctx) || !Array.isArray(ctx.chat) || ctx.chat.length === 0) return;
  const msg = ctx.chat[ctx.chat.length - 1];
  if (!msg || msg.is_user || !msg.mes) return;

  const tagRegex = /<pic\s+prompt="([^"]+)"\s*\/?>|<image>([\s\S]*?)<\/image>/gi;
  if (!tagRegex.test(msg.mes)) return;
  tagRegex.lastIndex = 0;

  const chatId = getExistingChatId(ctx);
  if (!chatId) return;
  let updated = msg.mes;
  let changed = false;
  const matches = [...msg.mes.matchAll(tagRegex)];

  for (const m of matches) {
    const rawPrompt = m[1] !== undefined ? m[1] : m[2];
    if (!rawPrompt) continue;
    try {
      const res = await apiFetch(`/v1/chats/${chatId}/visual/rewrite`, {
        method: "POST",
        signal: AbortSignal.timeout(1000),
        body: JSON.stringify({ raw_prompt: rawPrompt }),
      });
      if (res?.changed && res?.rewritten) {
        const safePrompt = res.rewritten.replace(/"/g, "'");
        const replacement = m[1] !== undefined ? `<pic prompt="${safePrompt}">` : `<image>${res.rewritten}</image>`;
        updated = updated.replace(m[0], replacement);
        changed = true;
      }
    } catch (_) {}
  }

  if (changed) {
    msg.mes = updated;
    if (Array.isArray(msg.swipes) && typeof msg.swipe_id === "number" && msg.swipes[msg.swipe_id] !== undefined) {
      msg.swipes[msg.swipe_id] = updated;
    }
    ctx.saveChatDebounced?.();
  }
}

function openGraphStudio() {
  const s = getSettings();
  const ctx = getCtx();
  const chatId = ctx && isChatEnrolled(ctx) ? getExistingChatId(ctx) : "";
  const base = s.apiUrl.replace(/\/+$/, "");
  const hash = chatId ? `#chat=${encodeURIComponent(chatId)}` : "";
  window.open(`${base}/ui/${hash}`, "_blank", "noopener");
}

function openDocsPage() {
  const s = getSettings();
  const base = String(s.apiUrl || DEFAULT_SETTINGS.apiUrl).replace(/\/+$/, "");
  window.open(`${base}/ui/docs.html`, "_blank", "noopener");
}

function ensureFloatingTooltipEl() {
  let el = document.getElementById("chronicle_floating_tip");
  if (!el) {
    el = document.createElement("div");
    el.id = "chronicle_floating_tip";
    el.setAttribute("role", "tooltip");
    el.style.display = "none";
    document.body.appendChild(el);
  }
  return el;
}

function hideFloatingTooltip() {
  const el = document.getElementById("chronicle_floating_tip");
  if (el) el.style.display = "none";
}

function showFloatingTooltip(anchor) {
  const text = anchor?.getAttribute?.("data-tip") || "";
  if (!text) return;
  const tip = ensureFloatingTooltipEl();
  tip.textContent = text;
  tip.style.display = "block";
  const rect = anchor.getBoundingClientRect();
  const margin = 10;
  const tipW = tip.offsetWidth || 260;
  const tipH = tip.offsetHeight || 60;
  let left = rect.left + rect.width / 2 - tipW / 2;
  left = Math.max(margin, Math.min(left, window.innerWidth - tipW - margin));
  let top = rect.top - tipH - 8;
  if (top < margin) {
    top = Math.min(window.innerHeight - tipH - margin, rect.bottom + 8);
  }
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

function wireHelpTooltips(container) {
  if (!container || container.dataset.chronicleTipsWired) return;
  container.dataset.chronicleTipsWired = "1";
  let activeAnchor = null;

  container.addEventListener("pointerenter", (e) => {
    const badge = e.target?.closest?.(".chronicle-help");
    if (!badge) return;
    activeAnchor = badge;
    showFloatingTooltip(badge);
  }, true);

  container.addEventListener("pointerleave", (e) => {
    const badge = e.target?.closest?.(".chronicle-help");
    if (!badge) return;
    if (activeAnchor === badge) activeAnchor = null;
    hideFloatingTooltip();
  }, true);

  container.addEventListener("focusin", (e) => {
    const badge = e.target?.closest?.(".chronicle-help");
    if (!badge) return;
    activeAnchor = badge;
    showFloatingTooltip(badge);
  });

  container.addEventListener("focusout", (e) => {
    const badge = e.target?.closest?.(".chronicle-help");
    if (!badge) return;
    if (activeAnchor === badge) activeAnchor = null;
    hideFloatingTooltip();
  });

  container.addEventListener("click", (e) => {
    const badge = e.target?.closest?.(".chronicle-help");
    if (!badge) return;
    e.preventDefault();
    e.stopPropagation();
    if (activeAnchor === badge && document.getElementById("chronicle_floating_tip")?.style.display === "block") {
      activeAnchor = null;
      hideFloatingTooltip();
    } else {
      activeAnchor = badge;
      showFloatingTooltip(badge);
    }
  });

  window.addEventListener("scroll", hideFloatingTooltip, true);
  window.addEventListener("resize", hideFloatingTooltip);
}

async function openChroniclePopup(initialTab = defaultPopupTab()) {
  const ctx = getCtx();
  if (!ctx) return;

  const root = document.createElement("div");
  root.className = "chronicle-popup-root";

  function syncJobsTabTag() {
    const jobsTagEl = root.querySelector('[data-role="jobs-tag"]');
    if (!jobsTagEl) return;
    const f = Number(runtime.failedJobsCount || 0);
    const p = Number(runtime.pendingJobsCount || 0);
    jobsTagEl.classList.remove("failed", "pending");
    if (f > 0) {
      jobsTagEl.textContent = `!${f}`;
      jobsTagEl.classList.add("failed");
    } else if (p > 0) {
      jobsTagEl.textContent = String(p);
      jobsTagEl.classList.add("pending");
    } else {
      jobsTagEl.textContent = "";
    }
  }

  function renderOnboardingView() {
    const cNow = getCtx() || ctx;
    const state = getChatEnrollmentState(cNow);
    const charName = String(cNow?.name2 || cNow?.getCurrentChatId?.() || "").trim();
    const userMsgCount = Array.isArray(cNow?.chat)
      ? cNow.chat.filter((m) => m && m.is_user && !m.is_system).length
      : 0;
    const hasPrev = Boolean(getExistingChatId(cNow));
    const hasCard = Boolean(collectActiveCardPayload(cNow));

    const step1Done = state !== "no_chat";
    const step2Done = state === "ready_to_enroll";
    const pillCls = step2Done ? "ready" : "off";
    const pillText =
      state === "no_chat"
        ? "No Active Chat"
        : state === "needs_first_msg"
          ? "Waiting for First Message"
          : "Ready to Enable";

    const headline =
      state === "no_chat"
        ? "No Active Chat Room"
        : state === "needs_first_msg"
          ? `Chronicle Off — ${escapeHtml(charName || "New Card")}`
          : `Ready to ${hasPrev ? "Re-enable" : "Enable"} — ${escapeHtml(charName || "This Chat")}`;

    const btnLabel = hasPrev
      ? (hasCard ? "▶ Re-enable Only" : "▶ Re-enable Chronicle for This Chat")
      : (hasCard ? "+ Enable Only" : "+ Enable Chronicle for This Chat");
    const scanBtnLabel = hasPrev ? "▶ Re-enable & Scan Card" : "+ Enable & Scan Card";

    root.innerHTML = `
      <div class="chronicle-popup-tabs">
        <span class="chronicle-state-pill ${pillCls}"><span class="chronicle-state-dot"></span>${pillText}</span>
        <button class="menu_button chronicle-open-studio" style="margin-left:auto" title="Open Obsidian-style Graph & Editor">Graph Studio ↗</button>
      </div>
      <div class="chronicle-popup-list">
        <div class="chronicle-card-item chronicle-onboard-card">
          <div><b>${headline}</b></div>
          <div class="chronicle-card-meta">Chronicle uses <b>manual per-chat opt-in</b> so utility cards (such as card generators or setup tools) never get tracked automatically.</div>
          <ul class="chronicle-onboard-steps">
            <li class="${step1Done ? "done" : ""}">
              <span class="chronicle-step-num ${step1Done ? "done" : "active"}">${step1Done ? "✓" : "1"}</span>
              <span>Import or select a character card and open a chat${step1Done && charName ? ` (<b>${escapeHtml(charName)}</b>)` : ""}.</span>
            </li>
            <li class="${step2Done ? "done" : ""}">
              <span class="chronicle-step-num ${step2Done ? "done" : step1Done ? "active" : ""}">${step2Done ? "✓" : "2"}</span>
              <span>${step2Done ? `Sent ${userMsgCount} user message(s).` : "Send at least 1 message (the card's greeting alone does not count)."}</span>
            </li>
            <li>
              <span class="chronicle-step-num ${step2Done ? "active" : ""}">3</span>
              <span>Click an enable button below (or use <b>Extensions → Chronicle Memory</b>).</span>
            </li>
          </ul>
          ${
            state !== "no_chat"
              ? `<div class="chronicle-card-actions" style="flex-wrap:wrap;">
                  ${
                    hasCard
                      ? `<button class="menu_button chronicle-enroll-scan-btn ${step2Done ? "chronicle-btn-primary" : ""}" ${step2Done ? "" : "disabled"} title="Enable Chronicle and seed NPCs, locations, visuals & starting relations from the card">${scanBtnLabel}</button>`
                      : ""
                  }
                  <button class="menu_button chronicle-enroll-btn ${!hasCard && step2Done ? "chronicle-btn-primary" : ""}" ${step2Done ? "" : "disabled"}>${btnLabel}</button>
                  ${!step2Done ? `<span class="chronicle-card-meta" style="align-self:center;">Send 1 message to unlock</span>` : ""}
                </div>`
              : `<div class="chronicle-card-meta">Open any character chat, send 1 message, then click the brain icon in the chat top bar.</div>`
          }
        </div>
      </div>
    `;
    root.querySelector(".chronicle-open-studio")?.addEventListener("click", openGraphStudio);
    const enrollBtn = root.querySelector(".chronicle-enroll-btn");
    const enrollScanBtn = root.querySelector(".chronicle-enroll-scan-btn");
    const setBusy = (disabled) => {
      if (enrollBtn) enrollBtn.disabled = disabled;
      if (enrollScanBtn) enrollScanBtn.disabled = disabled;
    };
    if (enrollBtn && step2Done) {
      enrollBtn.addEventListener("click", async () => {
        setBusy(true);
        enrollBtn.textContent = "Enabling & Syncing…";
        const res = await enrollCurrentChat(getCtx() || cNow);
        if (res?.ok) {
          renderPopupView("jobs");
        } else {
          renderOnboardingView();
        }
      });
    }
    if (enrollScanBtn && step2Done) {
      enrollScanBtn.addEventListener("click", async () => {
        setBusy(true);
        enrollScanBtn.textContent = "Enabling…";
        const res = await enrollCurrentChat(getCtx() || cNow);
        if (!res?.ok) {
          renderOnboardingView();
          return;
        }
        try {
          await scanActiveCardToChronicle(getCtx() || cNow, (msg) => {
            enrollScanBtn.textContent = msg;
          });
        } catch (_) {}
        renderPopupView("entities");
      });
    }
  }

  function renderPopupView(tabChoice = initialTab) {
    const cNow = getCtx() || ctx;
    if (!isChatEnrolled(cNow)) {
      renderOnboardingView();
      return;
    }
    const chatId = getExistingChatId(cNow);
    if (!chatId) {
      renderOnboardingView();
      return;
    }

    root.innerHTML = `
      <div class="chronicle-popup-tabs">
        <button class="menu_button chronicle-popup-tab" data-tab="jobs">Jobs <span class="chronicle-tab-tag" data-role="jobs-tag"></span></button>
        <button class="menu_button chronicle-popup-tab" data-tab="review">Review Queue</button>
        <button class="menu_button chronicle-popup-tab" data-tab="inspect">Inspector & Linter</button>
        <button class="menu_button chronicle-popup-tab" data-tab="entities">Entities & Locks</button>
        <button class="menu_button chronicle-open-studio" style="margin-left:auto" title="Open Obsidian-style Graph & Editor">Graph Studio ↗</button>
      </div>
      <div id="chronicle_popup_body" class="chronicle-popup-list">Loading...</div>
    `;
    root.querySelector(".chronicle-open-studio").addEventListener("click", openGraphStudio);

    const bodyEl = root.querySelector("#chronicle_popup_body");
    let activeTab = tabChoice;
    syncJobsTabTag();

    function showTabError(err, label) {
      if (String(err?.message || "").includes("HTTP 404")) {
        bodyEl.innerHTML = `
          <div class="chronicle-card-item">
            <div><b>Chat enabled, not yet synced</b></div>
            <div class="chronicle-card-meta">This chat room has not uploaded a message manifest to Chronicle yet.</div>
            <div class="chronicle-card-actions">
              <button class="menu_button chronicle-sync-missing-btn">Sync Manifest Now</button>
              <button class="menu_button chronicle-unenroll-btn">Disable for This Chat</button>
            </div>
          </div>
        `;
        bodyEl.querySelector(".chronicle-sync-missing-btn").addEventListener("click", async (ev) => {
          ev.currentTarget.disabled = true;
          ev.currentTarget.textContent = "Syncing…";
          await syncChatWithServer(true);
          void renderTab(activeTab);
        });
        bodyEl.querySelector(".chronicle-unenroll-btn").addEventListener("click", async () => {
          await unenrollCurrentChat(getCtx() || cNow);
          renderPopupView();
        });
      } else {
        bodyEl.textContent = `Error loading ${label}: ${err?.message || err}`;
      }
    }

    async function renderTab(tab) {
      activeTab = tab;
      root.querySelectorAll(".chronicle-popup-tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.tab === tab);
      });
      bodyEl.innerHTML = "Loading...";

      if (tab === "jobs") {
        try {
          const st = await apiFetch(`/v1/chats/${chatId}/status`);
          runtime.pendingReviewCount = Number(st?.pending_review || 0);
          runtime.failedJobsCount = Number(st?.failed_jobs_count ?? st?.jobs?.failed ?? 0);
          runtime.pendingJobsCount = Number(
            st?.pending_jobs_count ?? ((st?.jobs?.pending || 0) + (st?.jobs?.claimed || 0))
          );
          runtime.activeJobs = Array.isArray(st?.active_jobs) ? st.active_jobs : [];
          runtime.lastNotifiedFailedCount = runtime.failedJobsCount;
          updateTopBarBadge();
          syncJobsTabTag();

          const failedCnt = runtime.failedJobsCount;
          const pendingCnt = runtime.pendingJobsCount;
          const doneCnt = Number(st?.jobs?.done || 0);
          const jobsList = runtime.activeJobs;
          const activeLine = runtime.relayRunning
            ? `<div class="chronicle-card-meta" style="color:#60a5fa;"><b>Running:</b> Extracting Job #${escapeHtml(runtime.activeJobId || "…")} in progress…</div>`
            : "";

          bodyEl.innerHTML = "";
          const banner = document.createElement("div");
          const unenrollHtml = `<button class="menu_button chronicle-unenroll-btn" style="margin-left:auto" title="Stop Chronicle in this chat without deleting server data">Disable for This Chat</button>`;
          if (failedCnt > 0) {
            banner.className = "chronicle-card-item chronicle-job-banner-err";
            banner.innerHTML = `
              <div><b>⚠ ${failedCnt} Extraction Job Failed — Gapless Trim Blocked</b></div>
              <div class="chronicle-card-meta">Chronicle holds Gapless Trim before any unextracted gap so story history stays contiguous, which keeps older messages in your prompt and increases token usage.</div>
              ${activeLine}
              <div class="chronicle-card-actions">
                <button class="menu_button chronicle-retry-all-btn">Retry All Failed & Extract</button>
                <button class="menu_button chronicle-refresh-jobs-btn">Refresh</button>
                ${unenrollHtml}
              </div>
            `;
            banner.querySelector(".chronicle-retry-all-btn").addEventListener("click", async (ev) => {
              const btn = ev.currentTarget;
              btn.disabled = true;
              btn.textContent = "Retrying…";
              try {
                await apiFetch(`/v1/chats/${chatId}/jobs/retry-failed`, { method: "POST" });
                await drainPendingJobs(chatId);
              } catch (err) {
                globalThis.toastr?.error?.(`Retry failed: ${err.message || err}`);
              }
              void renderTab("jobs");
            });
            banner.querySelector(".chronicle-refresh-jobs-btn").addEventListener("click", () => renderTab("jobs"));
          } else if (pendingCnt > 0) {
            banner.className = "chronicle-card-item";
            banner.innerHTML = `
              <div><b>⏳ ${pendingCnt} Extraction Job(s) Queued</b> <span class="chronicle-card-meta">(${doneCnt} done)</span></div>
              ${activeLine}
              <div class="chronicle-card-actions">
                <button class="menu_button chronicle-extract-next-btn">Extract Pending Now</button>
                <button class="menu_button chronicle-refresh-jobs-btn">Refresh</button>
                ${unenrollHtml}
              </div>
            `;
            banner.querySelector(".chronicle-extract-next-btn").addEventListener("click", async (ev) => {
              const btn = ev.currentTarget;
              btn.disabled = true;
              btn.textContent = "Extracting…";
              await drainPendingJobs(chatId);
              void renderTab("jobs");
            });
            banner.querySelector(".chronicle-refresh-jobs-btn").addEventListener("click", () => renderTab("jobs"));
          } else {
            banner.className = "chronicle-card-item";
            banner.innerHTML = `
              <div><b>✓ All caught up</b> — <span class="chronicle-card-meta">${doneCnt} job(s) done, Gapless Trim unobstructed.</span></div>
              <div class="chronicle-card-actions">
                <button class="menu_button chronicle-sync-now-btn">Sync Manifest</button>
                <button class="menu_button chronicle-refresh-jobs-btn">Refresh</button>
                ${unenrollHtml}
              </div>
            `;
            banner.querySelector(".chronicle-sync-now-btn").addEventListener("click", async () => {
              await syncChatWithServer(true);
              void renderTab("jobs");
            });
            banner.querySelector(".chronicle-refresh-jobs-btn").addEventListener("click", () => renderTab("jobs"));
          }
          banner.querySelector(".chronicle-unenroll-btn")?.addEventListener("click", async () => {
            if (!window.confirm("Disable Chronicle Memory for this chat? (Server data will be preserved.)")) return;
            await unenrollCurrentChat(getCtx() || cNow);
            renderPopupView();
          });
          bodyEl.appendChild(banner);
          bodyEl.appendChild(createUsageSummaryElement(st?.token_usage));

          for (const j of jobsList) {
            const card = document.createElement("div");
            card.className = "chronicle-card-item";
            const ordFrom = j.ord_from ?? "?";
            const ordTo = j.ord_to ?? j.max_ord ?? "?";
            const errHtml = j.error
              ? `<pre class="chronicle-inspector-box" style="margin:4px 0 0;max-height:90px;">${escapeHtml(j.error)}</pre>`
              : "";
            card.innerHTML = `
              <div>
                <b>Job #${j.job_id}</b>
                <span class="chronicle-job-status-pill ${escapeHtml(j.status)}">${escapeHtml(j.status)}</span>
                <span class="chronicle-card-meta">ord ${escapeHtml(ordFrom)} → ${escapeHtml(ordTo)} (${escapeHtml(j.chunk_size || "?")} msgs) · attempts: ${escapeHtml(j.attempts)}</span>
              </div>
              ${errHtml}
              <div class="chronicle-card-actions">
                ${j.status === "failed" || j.status === "claimed" ? `<button class="menu_button chronicle-job-retry">Retry & Run</button>` : ""}
                <button class="menu_button chronicle-job-skip">Skip Chunk</button>
              </div>
            `;
            const retryBtn = card.querySelector(".chronicle-job-retry");
            if (retryBtn) {
              retryBtn.addEventListener("click", async () => {
                retryBtn.disabled = true;
                retryBtn.textContent = "Running…";
                try {
                  await apiFetch(`/v1/chats/${chatId}/jobs/${j.job_id}/retry`, { method: "POST" });
                  await runRelayCycle(true);
                } catch (err) {
                  globalThis.toastr?.error?.(`Job retry failed: ${err.message || err}`);
                }
                await refreshStatusBadge(chatId);
                void renderTab("jobs");
              });
            }
            card.querySelector(".chronicle-job-skip").addEventListener("click", async () => {
              const ok = window.confirm(
                `Mark Job #${j.job_id} (ord ${ordFrom} → ${ordTo}) as extracted without LLM ops so Gapless Trim can advance past it?`
              );
              if (!ok) return;
              try {
                const res = await apiFetch(`/v1/chats/${chatId}/jobs/${j.job_id}/skip`, { method: "POST" });
                globalThis.toastr?.info?.(`Skipped Job #${j.job_id} (${res.marked_extracted ?? 0} msg(s) marked extracted).`);
              } catch (err) {
                globalThis.toastr?.error?.(`Skip failed: ${err.message || err}`);
              }
              await refreshStatusBadge(chatId);
              void renderTab("jobs");
            });
            bodyEl.appendChild(card);
          }
        } catch (err) {
          showTabError(err, "jobs");
        }
        return;
      }

      if (tab === "review") {
        try {
          const data = await apiFetch(`/v1/chats/${chatId}/review`);
          const items = data?.items || [];
          updateTopBarBadge(items.length);
          if (items.length === 0) {
            bodyEl.innerHTML = `<div class="chronicle-card-item">No pending reviews. All locked fields and facts are clean.</div>`;
            return;
          }
          bodyEl.innerHTML = "";
          for (const item of items) {
            const card = document.createElement("div");
            card.className = "chronicle-card-item";
            const curTxt = item.current_value ? JSON.stringify(item.current_value) : "(none)";
            const propTxt = JSON.stringify(item.payload);
            card.innerHTML = `
              <div><b>#${item.op_id} ${escapeHtml(item.op_type)}</b> — <span>${escapeHtml(item.review_reason)}</span></div>
              <div class="chronicle-card-meta">Target: ${escapeHtml(item.target)}</div>
              <div class="chronicle-card-meta">Current: ${escapeHtml(curTxt)}</div>
              <div class="chronicle-card-meta">Proposed: ${escapeHtml(propTxt)}</div>
              <div class="chronicle-card-meta">Evidence: "${escapeHtml(item.evidence_quote)}"</div>
              <div class="chronicle-card-actions">
                <button class="menu_button chronicle-approve">Approve</button>
                <button class="menu_button chronicle-reject">Reject</button>
              </div>
            `;
            card.querySelector(".chronicle-approve").addEventListener("click", async () => {
              await apiFetch(`/v1/chats/${chatId}/review/${item.op_id}/approve`, { method: "POST" });
              globalThis.toastr?.success?.(`Approved op #${item.op_id}`);
              renderTab("review");
            });
            card.querySelector(".chronicle-reject").addEventListener("click", async () => {
              await apiFetch(`/v1/chats/${chatId}/review/${item.op_id}/reject`, { method: "POST" });
              globalThis.toastr?.info?.(`Rejected op #${item.op_id}`);
              renderTab("review");
            });
            bodyEl.appendChild(card);
          }
        } catch (err) {
          showTabError(err, "review queue");
        }
        return;
      }

      if (tab === "inspect") {
        try {
          const st = await apiFetch(`/v1/chats/${chatId}/status`);
          const ins = runtime.lastInspect;
          const lints = runtime.lastLintWarnings || [];
          const lines = [
            `chat_id: ${chatId}`,
            `clock: ${st.clock?.formatted || "unset"} | entities: ${st.entities} | episodes: ${st.episodes}`,
            `chronicle_tokens: ${formatUsageOneLiner(st.token_usage)}`,
            `pending_review: ${st.pending_review} | messages: ${JSON.stringify(st.messages)}`,
            `jobs: ${JSON.stringify(st.jobs)}`,
            `linter_warnings: ${lints.length ? JSON.stringify(lints, null, 2) : "none"}`,
          ];
          if (ins) {
            lines.push("--- LAST RETRIEVE ---");
            lines.push(
              `mode=${ins.mode} tokens=${ins.tokens}/${ins.budget} cache=${Boolean(ins.cache_hit)} prefetch=${Boolean(ins.prefetch_hit)} trimmed=${ins.trimmed_count ?? 0} (raw=${ins.raw_extractable_count ?? 0})`
            );
            if (ins.debug?.section_tokens) lines.push(`sections: ${JSON.stringify(ins.debug.section_tokens)}`);
            lines.push(ins.block || "");
          }
          bodyEl.innerHTML = `<pre class="chronicle-inspector-box">${escapeHtml(lines.join("\n"))}</pre>`;
        } catch (err) {
          showTabError(err, "inspector");
        }
        return;
      }

      if (tab === "entities") {
        try {
          const data = await apiFetch(`/v1/chats/${chatId}/entities`);
          const ents = data?.entities || [];
          const hasCard = Boolean(collectActiveCardPayload(getCtx() || cNow));
          bodyEl.innerHTML = "";
          if (hasCard) {
            const scanBar = document.createElement("div");
            scanBar.className = "chronicle-card-item chronicle-entities-bar";
            scanBar.innerHTML = `
              <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
                <span class="chronicle-card-meta">Seed cast, locations, visuals &amp; starting relations from the active character card.</span>
                <button class="menu_button chronicle-scan-card-btn">Scan Active Card</button>
              </div>
            `;
            scanBar.querySelector(".chronicle-scan-card-btn").addEventListener("click", async (ev) => {
              const btn = ev.currentTarget;
              btn.disabled = true;
              try {
                await scanActiveCardToChronicle(getCtx() || cNow, (msg) => {
                  btn.textContent = msg;
                });
              } catch (_) {}
              void renderTab("entities");
            });
            bodyEl.appendChild(scanBar);
          }
          if (ents.length === 0) {
            const empty = document.createElement("div");
            empty.className = "chronicle-card-item";
            empty.textContent = "No entities registered yet.";
            bodyEl.appendChild(empty);
            return;
          }
          for (const ent of ents) {
            const card = document.createElement("div");
            card.className = "chronicle-card-item";
            const isChar = ent.kind === "npc" || ent.kind === "user";
            const visFields = (ent.fields || []).filter((f) => String(f.path || "").startsWith("visual."));
            const primaryVis = visFields.find((f) => f.path === "visual.summary") || visFields[0] || null;
            const visText =
              visFields
                .map((f) => (f.path === "visual.summary" ? f.value : `${f.path.replace(/^visual\./, "")}: ${f.value}`))
                .join(" · ") || "(unset)";
            const lockVal = primaryVis?.lock || "none";
            card.innerHTML = `
              <div><b>${escapeHtml(ent.canonical_name)}</b> <span class="chronicle-card-meta">[${escapeHtml(ent.kind)} · ${escapeHtml(ent.entity_id)}] v${ent.version}</span></div>
              <div class="chronicle-card-meta">${isChar ? `Visual (${escapeHtml(lockVal)}): ${escapeHtml(visText)}` : `Bio/Note: ${escapeHtml((ent.fields || [])[0]?.value || "(location/world node)")}`}</div>
              ${
                isChar
                  ? `<div class="chronicle-card-actions">
                      <button class="menu_button chronicle-lock-toggle">${lockVal === "hard" ? "Set Soft Lock" : "Set Hard Lock"}</button>
                      <button class="menu_button chronicle-copy-vis">Copy Visual Prompt</button>
                    </div>`
                  : ""
              }
            `;
            if (isChar) {
              card.querySelector(".chronicle-lock-toggle").addEventListener("click", async () => {
                if (!primaryVis) {
                  globalThis.toastr?.info?.("No visual.* field to lock yet.");
                  return;
                }
                const nextLock = lockVal === "hard" ? "soft" : "hard";
                await apiFetch(`/v1/chats/${chatId}/entities/${ent.entity_id}`, {
                  method: "PATCH",
                  body: JSON.stringify({
                    fields: {
                      [primaryVis.path]: {
                        value: primaryVis.value,
                        lock: nextLock,
                        layer: primaryVis.layer || "base",
                      },
                    },
                  }),
                });
                renderTab("entities");
              });
              card.querySelector(".chronicle-copy-vis").addEventListener("click", async () => {
                const res = await apiFetch(`/v1/chats/${chatId}/visual/compile?entities=${encodeURIComponent(ent.entity_id)}`);
                await navigator.clipboard?.writeText?.(res.positive || "");
                globalThis.toastr?.success?.("Visual prompt copied.");
              });
            }
            bodyEl.appendChild(card);
          }
        } catch (err) {
          showTabError(err, "entities");
        }
      }
    }

    root.querySelectorAll(".chronicle-popup-tab").forEach((btn) => {
      btn.addEventListener("click", () => renderTab(btn.dataset.tab));
    });
    void renderTab(activeTab);
  }

  renderPopupView(initialTab);

  const PopupCls = ctx.Popup || globalThis.Popup;
  const POPUP_TYPE = ctx.POPUP_TYPE || globalThis.POPUP_TYPE || { TEXT: 1 };
  if (PopupCls) {
    const popup = new PopupCls(root, POPUP_TYPE.TEXT ?? 1, "Chronicle Memory", {
      wide: true,
      large: true,
    });
    await popup.show();
  } else if (typeof ctx.callGenericPopup === "function") {
    await ctx.callGenericPopup(root, POPUP_TYPE.TEXT ?? 1);
  }
}

function mountTopBarButton() {
  if (document.getElementById("chronicleTopBarBtn")) return true;

  const topBar = document.getElementById("extensionTopBar");
  if (!topBar) return false;

  const btn = document.createElement("i");
  btn.id = "chronicleTopBarBtn";
  btn.className = "fa-fw fa-solid fa-brain right_menu_button";
  btn.title = "Chronicle Memory (Review Queue & Inspector)";
  btn.tabIndex = 0;

  const badge = document.createElement("span");
  badge.id = "chronicleTopBarBadge";
  btn.appendChild(badge);

  btn.addEventListener("click", () => openChroniclePopup(defaultPopupTab()));
  const searchInput = document.getElementById("extensionTopBarSearchInput");
  if (searchInput && searchInput.parentElement === topBar) {
    topBar.insertBefore(btn, searchInput);
  } else {
    topBar.appendChild(btn);
  }
  updateTopBarBadge();
  return true;
}

function mountWandButton() {
  if (document.getElementById("chronicle_wand_btn")) return true;
  const menu = document.getElementById("extensionsMenu");
  if (!menu) return false;
  const item = document.createElement("div");
  item.id = "chronicle_wand_btn";
  item.className = "list-group-item flex-container flexGap5 interactable";
  item.tabIndex = 0;
  item.innerHTML = `<i class="fa-fw fa-solid fa-brain"></i><span>Chronicle Memory</span>`;
  item.addEventListener("click", () => openChroniclePopup(defaultPopupTab()));
  menu.appendChild(item);
  return true;
}

function updateChatEnrollmentUi() {
  const pill = document.getElementById("chronicle_chat_state_pill");
  const nameLbl = document.getElementById("chronicle_chat_name_lbl");
  const toggleBtn = document.getElementById("chronicle_btn_toggle_chat");
  if (!pill || !toggleBtn) return;

  const ctx = getCtx();
  const state = getChatEnrollmentState(ctx);
  const charName = String(ctx?.name2 || ctx?.getCurrentChatId?.() || "").trim();
  pill.classList.remove("off", "ready", "on");
  toggleBtn.classList.remove("chronicle-btn-primary");
  const setPill = (lbl, cls) => {
    pill.innerHTML = `<span class="chronicle-state-dot"></span>${escapeHtml(lbl)}`;
    pill.classList.add(cls);
  };

  if (state === "no_chat") {
    setPill("No Active Chat", "off");
    if (nameLbl) nameLbl.textContent = "";
    toggleBtn.textContent = "+ Enable for This Chat";
    toggleBtn.disabled = true;
    toggleBtn.title = "Open a chat room and send 1 message first";
  } else if (state === "needs_first_msg") {
    setPill("Off · Send 1 Message First", "off");
    if (nameLbl) nameLbl.textContent = charName ? `(${charName})` : "";
    toggleBtn.textContent = "+ Enable for This Chat";
    toggleBtn.disabled = true;
    toggleBtn.title = "Send at least 1 message first (greeting alone does not count)";
  } else if (state === "ready_to_enroll") {
    const hasPrev = Boolean(getExistingChatId(ctx));
    setPill("Off · Ready to Enable", "ready");
    if (nameLbl) nameLbl.textContent = charName ? `(${charName})` : "";
    toggleBtn.textContent = hasPrev ? "▶ Re-enable" : "+ Enable for This Chat";
    toggleBtn.classList.add("chronicle-btn-primary");
    toggleBtn.disabled = false;
    toggleBtn.title = "Click to link this chat room to Chronicle Memory";
  } else {
    setPill("Active in This Chat", "on");
    if (nameLbl) nameLbl.textContent = charName ? `(${charName})` : "";
    toggleBtn.textContent = "Disable for This Chat";
    toggleBtn.disabled = false;
    toggleBtn.title = "Stop Chronicle in this chat (server data is preserved)";
  }
  updateInspectorUi();
}

function mountSettingsPanel() {
  const target = document.getElementById("extensions_settings2") || document.getElementById("extensions_settings");
  if (!target || document.getElementById("chronicle_settings_panel")) return;

  const s = getSettings();
  const wrapper = document.createElement("div");
  wrapper.id = "chronicle_settings_panel";
  wrapper.className = "chronicle-drawer inline-drawer";
  const escTip = (str) =>
    String(str)
      .replace(/&/g, "&amp;")
      .replace(/"/g, "&quot;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  const helpTip = (tip) =>
    `<span class="chronicle-help" tabindex="0" data-tip="${escTip(tip)}" aria-label="Help">?</span>`;

  wrapper.innerHTML = `
    <div class="inline-drawer-toggle inline-drawer-header">
      <b>Chronicle Memory</b>
      <div class="inline-drawer-icon fa-solid fa-circle-chevron-down down"></div>
    </div>
    <div class="inline-drawer-content">
      <div id="chronicle_chat_status_bar" class="chronicle-chat-banner">
        <div class="chronicle-chat-banner-info">
          <span id="chronicle_chat_state_pill" class="chronicle-state-pill off"><span class="chronicle-state-dot"></span>No Active Chat</span>
          <span id="chronicle_chat_name_lbl" class="chronicle-card-meta"></span>
        </div>
        <button id="chronicle_btn_toggle_chat" class="menu_button" type="button">+ Enable for This Chat</button>
      </div>
      <div class="chronicle-row">
        <span class="chronicle-check-item"><label class="checkbox_label"><input type="checkbox" id="chronicle_enabled"><span>Enable</span></label>${helpTip("Master switch for Chronicle across SillyTavern. Individual chats still stay inactive until you click Enable for This Chat.")}</span>
        <span class="chronicle-check-item"><label class="checkbox_label"><input type="checkbox" id="chronicle_gapless"><span>Gapless Trim</span></label>${helpTip("Hides older messages already extracted into Chronicle from the live prompt while keeping unextracted messages untouched so no memory gap occurs.")}</span>
        <span class="chronicle-check-item"><label class="checkbox_label"><input type="checkbox" id="chronicle_relay"><span>Extractor Relay</span></label>${helpTip("Runs memory extraction from this browser session against your Extractor URL (ideal for local LM Studio / Ollama even when the server runs remotely).")}</span>
        <span class="chronicle-check-item"><label class="checkbox_label"><input type="checkbox" id="chronicle_linter"><span>Linter</span></label>${helpTip("Audits recent character replies for continuity drift, off-scene secret leaks, and locked visual attribute mismatches.")}</span>
        <span class="chronicle-check-item"><label class="checkbox_label"><input type="checkbox" id="chronicle_slim_hint"><span>Slim Output</span></label>${helpTip("Appends an instruction telling the roleplay model not to echo Chronicle's memory or header block back into its story text.")}</span>
        <span class="chronicle-check-item"><label class="checkbox_label"><input type="checkbox" id="chronicle_rewrite_img"><span>Rewrite Image Tags</span></label>${helpTip("When generating image prompts via ComfyUI/OOC image tags, prefers Chronicle's locked appearance tags over drifted descriptions.")}</span>
      </div>
      <div class="chronicle-row"><label class="chronicle-lbl">Chronicle Server URL ${helpTip("Base URL of your Chronicle backend. Works 100% locally on your PC (http://127.0.0.1:8787) or remotely on a self-hosted VPS/HTTPS tunnel.")}</label><input type="text" id="chronicle_api_url" class="text_pole" placeholder="http://127.0.0.1:8787 or https://your-chronicle.example.com"></div>
      <div class="chronicle-row"><label class="chronicle-lbl">Bearer Token ${helpTip("Auth token matching CHRONICLE_API_TOKEN on your Chronicle server. Leave empty for unsecured local runs, or enter your token when auth is enabled.")}</label><input type="password" id="chronicle_api_token" class="text_pole" placeholder="(optional when auth is disabled)"></div>
      <div class="chronicle-row"><label class="chronicle-lbl">Extractor URL ${helpTip("OpenAI-compatible base URL (/v1 added automatically) for the extraction LLM (e.g. local LM Studio http://127.0.0.1:1234, Ollama, or OpenRouter).")}</label><input type="text" id="chronicle_lms_url" class="text_pole" placeholder="http://127.0.0.1:1234"></div>
      <div class="chronicle-row"><label class="chronicle-lbl">Extractor Model ${helpTip("Model ID sent to your Extractor URL when converting settled turns into structured entities, episodes, facts, and relations.")}</label><input type="text" id="chronicle_lms_model" class="text_pole"></div>
      <div class="chronicle-row"><label class="chronicle-lbl">Extractor API Key ${helpTip("Optional API key for your Extractor URL. Leave blank for local LM Studio or Ollama; paste a key for hosted OpenAI-compatible gateways.")}</label><input type="password" id="chronicle_ext_key" class="text_pole" placeholder="(optional for local LM Studio / Ollama)"></div>
      <div id="chronicle_comfy_row" class="chronicle-row"><label class="chronicle-lbl">ComfyUI URL ${helpTip("Optional local ComfyUI endpoint for OOC image helpers (automatically shown when Extractor URL points to localhost).")}</label><input type="text" id="chronicle_comfy_url" class="text_pole" placeholder="http://127.0.0.1:8188"></div>
      <div class="chronicle-row">
        <label class="chronicle-lbl">Token Budget ${helpTip("Maximum tokens allocated to the injected [CHRONICLE MEMORY] block per turn (typical range: 600 to 1400).")}</label><input type="number" id="chronicle_budget" min="400" max="1800" class="text_pole">
        <label class="chronicle-lbl">Min Live Msgs ${helpTip("Minimum recent messages always kept verbatim in context even when Gapless Trim hides older extracted messages.")}</label><input type="number" id="chronicle_min_live" min="4" max="80" class="text_pole">
        <label class="chronicle-lbl">Trim Stride ${helpTip("Batch size (in messages) when advancing the trim boundary so prompt KV caches stay warm across turns.")}</label><input type="number" id="chronicle_trim_stride" min="1" max="50" class="text_pole">
      </div>
      <div class="chronicle-row">
        <label class="chronicle-lbl">Settled Lag (turns) ${helpTip("Number of newest messages held back before queueing extraction so you can edit or swipe replies first.")}</label><input type="number" id="chronicle_settled_lag" min="0" max="20" class="text_pole">
        <label class="chronicle-lbl">Chunk Size (msgs) ${helpTip("How many settled messages are grouped per extraction job. Larger chunks save tokens; smaller chunks extract sooner.")}</label><input type="number" id="chronicle_chunk_size" min="2" max="24" class="text_pole">
        <label class="chronicle-lbl">Retrieve Timeout (ms) ${helpTip("Maximum wait time for /v1/retrieve before falling back to the cached memory block so generation never stalls.")}</label><input type="number" id="chronicle_retrieve_timeout" min="1000" max="30000" step="500" class="text_pole">
      </div>
      <details class="chronicle-prompt-details">
        <summary>Extractor Prompt Preset ${helpTip("Override the server's built-in extraction system prompt for custom schemas or lore styles. Leave empty to use the server default.")} <span id="chronicle_prompt_badge" class="chronicle-prompt-badge">Built-in Default</span></summary>
        <textarea id="chronicle_ext_prompt" class="text_pole chronicle-prompt-area" rows="6" placeholder="Empty = use server built-in prompt. Click 'Load Default' to inspect &amp; edit, or paste your custom prompt..."></textarea>
        <div class="chronicle-row">
          <button id="chronicle_btn_load_prompt" class="menu_button" type="button">Load Default</button>
          <button id="chronicle_btn_restore_prompt" class="menu_button" type="button">Restore Default</button>
        </div>
      </details>
      <div class="chronicle-row">
        <button id="chronicle_btn_sync" class="menu_button">Sync Manifest</button>
        <button id="chronicle_btn_scan_card" class="menu_button" title="Seed entities, visuals & relations from the active card">Scan Card</button>
        <button id="chronicle_btn_extract" class="menu_button">Extract Now</button>
        <button id="chronicle_btn_retry_failed" class="menu_button">Retry Failed</button>
        <button id="chronicle_btn_status" class="menu_button">Inspect</button>
        <button id="chronicle_btn_popup" class="menu_button">Review / Entities</button>
        <button id="chronicle_btn_studio" class="menu_button">Graph Studio ↗</button>
        <button id="chronicle_btn_docs" class="menu_button" title="Open full Chronicle documentation">Docs ↗</button>
      </div>
      <div id="chronicle_inspector_output" class="chronicle-inspector-box">Chronicle ready.</div>
    </div>
  `;
  target.appendChild(wrapper);
  wireHelpTooltips(wrapper);

  const bindCheck = (id, key) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.checked = Boolean(getSettings()[key]);
    el.addEventListener("change", () => {
      getSettings()[key] = el.checked;
      saveSettings();
    });
  };
  const bindVal = (id, key, num = false) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.value = String(getSettings()[key] ?? "");
    const apply = () => {
      getSettings()[key] = num ? Number(el.value) : el.value.trim();
      saveSettings();
    };
    el.addEventListener("input", apply);
    el.addEventListener("change", apply);
  };

  bindCheck("chronicle_enabled", "enabled");
  bindCheck("chronicle_gapless", "gaplessTrim");
  bindCheck("chronicle_relay", "relayEnabled");
  bindCheck("chronicle_linter", "linterEnabled");
  bindCheck("chronicle_slim_hint", "slimOutputHint");
  bindCheck("chronicle_rewrite_img", "rewriteImageTags");
  bindVal("chronicle_api_url", "apiUrl");
  bindVal("chronicle_api_token", "apiToken");
  bindVal("chronicle_lms_url", "lmStudioUrl");
  bindVal("chronicle_lms_model", "lmModel");
  bindVal("chronicle_ext_key", "extractorApiKey");
  bindVal("chronicle_comfy_url", "comfyUrl");
  bindVal("chronicle_budget", "budget", true);
  bindVal("chronicle_min_live", "minLiveWindow", true);
  bindVal("chronicle_trim_stride", "trimStride", true);
  bindVal("chronicle_settled_lag", "settledLag", true);
  bindVal("chronicle_chunk_size", "chunkSize", true);
  bindVal("chronicle_retrieve_timeout", "retrieveTimeoutMs", true);

  const updateComfyVisibility = () => {
    const row = document.getElementById("chronicle_comfy_row");
    const lmsVal = document.getElementById("chronicle_lms_url")?.value || s.lmStudioUrl;
    if (row) row.style.display = isLocalExtractorUrl(lmsVal) ? "" : "none";
  };
  updateComfyVisibility();
  document.getElementById("chronicle_lms_url").addEventListener("input", updateComfyVisibility);
  document.getElementById("chronicle_lms_url").addEventListener("change", updateComfyVisibility);

  const promptEl = document.getElementById("chronicle_ext_prompt");
  const promptBadge = document.getElementById("chronicle_prompt_badge");
  const syncPromptUi = () => {
    const cur = String(getSettings().extractorPromptOverride || "");
    const hasCustom = Boolean(cur.trim());
    if (promptBadge) {
      promptBadge.textContent = hasCustom ? "Custom Active" : "Built-in Default";
      promptBadge.classList.toggle("custom", hasCustom);
    }
  };
  if (promptEl) {
    promptEl.value = String(getSettings().extractorPromptOverride || "");
    syncPromptUi();
    const applyPrompt = () => {
      getSettings().extractorPromptOverride = promptEl.value.trim() ? promptEl.value : "";
      saveSettings();
      syncPromptUi();
    };
    promptEl.addEventListener("input", applyPrompt);
    promptEl.addEventListener("change", applyPrompt);
  }

  document.getElementById("chronicle_btn_load_prompt").addEventListener("click", async () => {
    try {
      const res = await apiFetch("/v1/extractor/prompt-default");
      const txt = String(res?.system_prompt || "");
      if (promptEl) promptEl.value = txt;
      getSettings().extractorPromptOverride = txt;
      saveSettings();
      syncPromptUi();
      globalThis.toastr?.info?.("Loaded server default extractor prompt into editor.");
    } catch (err) {
      globalThis.toastr?.error?.(`Failed to load default prompt: ${err.message || err}`);
    }
  });

  document.getElementById("chronicle_btn_restore_prompt").addEventListener("click", () => {
    if (promptEl) promptEl.value = "";
    getSettings().extractorPromptOverride = "";
    saveSettings();
    syncPromptUi();
    globalThis.toastr?.success?.("Restored built-in default extractor prompt.");
  });

  document.getElementById("chronicle_btn_toggle_chat").addEventListener("click", async () => {
    const cNow = getCtx();
    const state = getChatEnrollmentState(cNow);
    if (state === "enrolled") {
      if (!window.confirm("Disable Chronicle Memory for this chat? (Server data will remain intact.)")) return;
      await unenrollCurrentChat(cNow);
    } else if (state === "ready_to_enroll") {
      await enrollCurrentChat(cNow);
      await fetchStatusAndRender();
    } else {
      globalThis.toastr?.info?.(buildUnenrolledGuidanceText(cNow));
    }
  });

  document.getElementById("chronicle_btn_sync").addEventListener("click", async () => {
    const box = document.getElementById("chronicle_inspector_output");
    const cNow = getCtx();
    if (!cNow || !isChatEnrolled(cNow)) {
      const msg = buildUnenrolledGuidanceText(cNow);
      if (box) box.textContent = msg;
      globalThis.toastr?.info?.("Enable Chronicle for this chat before syncing.");
      return;
    }
    if (box) box.textContent = "Syncing manifest...";
    const res = await syncChatWithServer(true);
    if (!res) {
      if (runtime.lastSyncError) {
        if (box) box.textContent = `Sync error: ${runtime.lastSyncError}`;
        globalThis.toastr?.error?.(`Chronicle sync failed: ${runtime.lastSyncError}`);
      } else {
        const msg = !cNow?.chat?.length
          ? "Sync skipped: active chat has no messages yet."
          : "Sync skipped (extension disabled or sync in progress).";
        if (box) box.textContent = msg;
      }
      return;
    }
    const summary = `Sync OK: newly_settled=${res.newly_settled ?? 0} | harvested=${res.harvested_ops ?? 0} | jobs_queued=${res.jobs_queued ?? 0}`;
    if (box) box.textContent = summary;
    await fetchStatusAndRender();
    if (box && !box.textContent.startsWith("Status error")) {
      box.textContent = `${summary}\n${box.textContent}`;
    }
  });
  document.getElementById("chronicle_btn_scan_card").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    const box = document.getElementById("chronicle_inspector_output");
    const cNow = getCtx();
    if (!cNow || !isChatEnrolled(cNow)) {
      const msg = buildUnenrolledGuidanceText(cNow);
      if (box) box.textContent = msg;
      globalThis.toastr?.info?.("Enable Chronicle for this chat before scanning a card.");
      return;
    }
    btn.disabled = true;
    const origLabel = btn.textContent;
    try {
      const res = await scanActiveCardToChronicle(cNow, (m) => {
        btn.textContent = m;
        if (box) box.textContent = m;
      });
      if (res && box) {
        await fetchStatusAndRender();
        box.textContent = `Card seeded: +${res.entities_seeded ?? 0} entities | +${res.relations_seeded ?? 0} relations | +${res.fields_seeded ?? 0} fields\n${box.textContent}`;
      }
    } catch (_) {
    } finally {
      btn.disabled = false;
      btn.textContent = origLabel;
    }
  });
  document.getElementById("chronicle_btn_extract").addEventListener("click", () => runRelayCycle(true));
  document.getElementById("chronicle_btn_retry_failed").addEventListener("click", async () => {
    const ctx = getCtx();
    if (!ctx || !isChatEnrolled(ctx)) {
      const box = document.getElementById("chronicle_inspector_output");
      if (box) box.textContent = buildUnenrolledGuidanceText(ctx);
      globalThis.toastr?.info?.("Enable Chronicle for this chat first.");
      return;
    }
    const chatId = getExistingChatId(ctx);
    if (!chatId) return;
    try {
      const res = await apiFetch(`/v1/chats/${chatId}/jobs/retry-failed`, { method: "POST" });
      const n = Number(res?.retried || 0);
      globalThis.toastr?.info?.(`Chronicle: ${n} failed job(s) reset to pending.`);
      if (n > 0) {
        await drainPendingJobs(chatId);
      }
      await fetchStatusAndRender();
    } catch (err) {
      globalThis.toastr?.error?.(`Retry failed: ${err.message || err}`);
    }
  });
  document.getElementById("chronicle_btn_status").addEventListener("click", () => fetchStatusAndRender());
  document.getElementById("chronicle_btn_popup").addEventListener("click", () => openChroniclePopup(defaultPopupTab()));
  document.getElementById("chronicle_btn_studio").addEventListener("click", openGraphStudio);
  document.getElementById("chronicle_btn_docs").addEventListener("click", openDocsPage);
  updateChatEnrollmentUi();
}

function registerSlashCommands(ctx) {
  if (runtime.slashRegistered) return;
  const Parser = ctx?.SlashCommandParser;
  const Cmd = ctx?.SlashCommand;
  if (!Parser || !Cmd) return;
  runtime.slashRegistered = true;

  Parser.addCommandObject(
    Cmd.fromProps({
      name: "mem",
      helpString:
        "Chronicle Memory commands: /mem enable | /mem disable | /mem status | /mem inspect | /mem sync | /mem extract | /mem visual <name> | /mem time <YYYY-MM-DD HH:MM>",
      callback: async (_args, value) => {
        const cNow = getCtx() || ctx;
        const parts = String(value || "").trim().split(/\s+/);
        const sub = (parts[0] || "status").toLowerCase();
        const rest = parts.slice(1).join(" ");

        if (sub === "enable") {
          const r = await enrollCurrentChat(cNow);
          return r.ok ? `Chronicle active (${r.chatId}).` : buildUnenrolledGuidanceText(cNow);
        }
        if (sub === "disable") {
          await unenrollCurrentChat(cNow);
          return "Chronicle disabled for this chat.";
        }
        if (!isChatEnrolled(cNow)) {
          return buildUnenrolledGuidanceText(cNow);
        }
        const chatId = getExistingChatId(cNow);
        if (!chatId) return buildUnenrolledGuidanceText(cNow);

        if (sub === "sync") {
          const res = await syncChatWithServer(true);
          return JSON.stringify(res);
        }
        if (sub === "extract") {
          await runRelayCycle(true);
          return "Relay triggered.";
        }
        if (sub === "inspect") {
          return runtime.lastInspect ? runtime.lastInspect.block : "No retrieve run yet.";
        }
        if (sub === "status") {
          const st = await apiFetch(`/v1/chats/${chatId}/status`);
          return JSON.stringify(st, null, 2);
        }
        if (sub === "visual" && rest) {
          const res = await apiFetch(
            `/v1/chats/${chatId}/visual/compile?entities=${encodeURIComponent(rest)}`
          );
          return res.positive || "";
        }
        if (sub === "time" && rest) {
          const res = await apiFetch(`/v1/chats/${chatId}/ops/manual`, {
            method: "POST",
            body: JSON.stringify({ ops: [{ op: "time.set", ig_time: rest }] }),
          });
          return JSON.stringify(res);
        }
        return "Usage: /mem [enable|disable|status|inspect|sync|extract|visual <entity_id>|time <YYYY-MM-DD HH:MM>]";
      },
    })
  );
}

function bootstrapUi(ctx) {
  const c = ctx || getCtx();
  mountSettingsPanel();
  if (c) registerSlashCommands(c);

  // Mount in BOTH Chat Top Bar and Wand menu; retry briefly if Top Bar loads later
  const topOk = mountTopBarButton();
  const wandOk = mountWandButton();
  updateTopBarBadge();
  updateChatEnrollmentUi();
  if (topOk && c && isChatEnrolled(c)) {
    const cid = getExistingChatId(c);
    if (cid) void refreshStatusBadge(cid);
  }
  if ((!topOk || !wandOk) && !runtime.uiPollStarted) {
    runtime.uiPollStarted = true;
    let tries = 0;
    const poll = setInterval(() => {
      tries++;
      mountSettingsPanel();
      const t = mountTopBarButton();
      const w = mountWandButton();
      updateTopBarBadge();
      updateChatEnrollmentUi();
      if ((t && w) || tries >= 15) {
        clearInterval(poll);
        runtime.uiPollStarted = false;
        const cNow = getCtx();
        if (t && cNow && isChatEnrolled(cNow)) {
          const cid = getExistingChatId(cNow);
          if (cid) void refreshStatusBadge(cid);
        }
      }
    }, 500);
  }

  if (!runtime.relayIntervalStarted) {
    runtime.relayIntervalStarted = true;
    setInterval(() => {
      runRelayCycle(false);
    }, 10000);
  }
}

function initExtension() {
  const ctx = getCtx();
  if (!ctx || !ctx.eventSource || !ctx.event_types) return;
  const { eventSource, event_types } = ctx;

  eventSource.on(event_types.APP_READY, () => bootstrapUi(ctx));
  if (typeof globalThis.jQuery === "function") {
    globalThis.jQuery(() => bootstrapUi(getCtx()));
  }
  setTimeout(() => bootstrapUi(getCtx()), 800);

  eventSource.on(event_types.CHAT_CHANGED, () => {
    runtime.lastNotifiedFailedCount = 0;
    runtime.failedJobsCount = 0;
    runtime.pendingJobsCount = 0;
    runtime.pendingReviewCount = 0;
    runtime.activeJobs = [];
    runtime.lastInspect = null;
    runtime.lastLintWarnings = [];
    const cNow = getCtx();
    if (cNow && isChatEnrolled(cNow)) {
      const cid = getExistingChatId(cNow);
      void syncChatWithServer(true);
      if (cid) void refreshStatusBadge(cid);
    } else {
      clearInjectedMemoryPrompt(cNow);
    }
    updateTopBarBadge();
    updateChatEnrollmentUi();
  });
  eventSource.on(event_types.MESSAGE_SENT, () => {
    runtime.lastUserActivityAt = Date.now();
    updateTopBarBadge();
    updateChatEnrollmentUi();
    setTimeout(() => {
      updateTopBarBadge();
      updateChatEnrollmentUi();
    }, 150);
  });
  eventSource.on(event_types.MESSAGE_RECEIVED, async () => {
    runtime.isGenerating = false;
    runtime.lastUserActivityAt = Date.now();
    const cNow = getCtx();
    updateTopBarBadge();
    updateChatEnrollmentUi();
    if (!cNow || !isChatEnrolled(cNow)) return;
    await rewriteLastReplyImageTags(cNow);
    syncChatWithServer(false);
    triggerPrefetch(cNow);
    runContinuityLinter(cNow);
  });
  eventSource.on(event_types.GENERATION_ENDED, () => {
    runtime.isGenerating = false;
  });
  if (event_types.GENERATION_STOPPED) {
    eventSource.on(event_types.GENERATION_STOPPED, () => {
      runtime.isGenerating = false;
    });
  }
  eventSource.on(event_types.MESSAGE_EDITED, () => {
    updateTopBarBadge();
    updateChatEnrollmentUi();
    if (isChatEnrolled(getCtx())) syncChatWithServer(false);
  });
  eventSource.on(event_types.MESSAGE_DELETED, () => {
    if (runtime.deleteSyncTimer) clearTimeout(runtime.deleteSyncTimer);
    runtime.deleteSyncTimer = setTimeout(() => {
      runtime.deleteSyncTimer = null;
      updateTopBarBadge();
      updateChatEnrollmentUi();
      if (isChatEnrolled(getCtx())) void syncChatWithServer(true);
    }, 250);
  });
  eventSource.on(event_types.MESSAGE_SWIPED, () => {
    updateTopBarBadge();
    updateChatEnrollmentUi();
    if (isChatEnrolled(getCtx())) syncChatWithServer(false);
  });
}

initExtension();
