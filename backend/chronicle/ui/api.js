/** Chronicle Studio API Client (vanilla ES module). */

const LS_BASE = "chronicle_studio_url";
const LS_TOKEN = "chronicle_studio_token";

let authCallback = null;

export function onAuthRequired(cb) {
  authCallback = cb;
}

export function getAuthConfig() {
  const origin =
    typeof window !== "undefined" && window.location?.origin
      ? window.location.origin
      : "http://127.0.0.1:8787";
  return {
    baseUrl: (localStorage.getItem(LS_BASE) || origin).replace(/\/+$/, ""),
    token: localStorage.getItem(LS_TOKEN) || "",
  };
}

export function setAuthConfig(baseUrl, token) {
  const cleanUrl = String(baseUrl || "").trim().replace(/\/+$/, "");
  if (cleanUrl) {
    localStorage.setItem(LS_BASE, cleanUrl);
  } else {
    localStorage.removeItem(LS_BASE);
  }
  const cleanTok = String(token || "").trim();
  if (cleanTok) {
    localStorage.setItem(LS_TOKEN, cleanTok);
  } else {
    localStorage.removeItem(LS_TOKEN);
  }
}

export function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function req(path, options = {}) {
  const { baseUrl, token } = getAuthConfig();
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const resp = await fetch(`${baseUrl}${path}`, { ...options, headers });
  if (resp.status === 401 || resp.status === 403) {
    if (authCallback) authCallback(`HTTP ${resp.status}: Bearer token required or invalid`);
    const text = await resp.text().catch(() => String(resp.status));
    throw new Error(text);
  }
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    const rawText = await resp.text().catch(() => "");
    if (rawText) {
      try {
        const errJson = JSON.parse(rawText);
        if (errJson?.detail) {
          detail = String(errJson.detail);
        } else {
          detail = `HTTP ${resp.status}: ${rawText.slice(0, 220)}`;
        }
      } catch (_) {
        const cleanText = rawText.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
        if (cleanText) detail = `HTTP ${resp.status}: ${cleanText.slice(0, 220)}`;
      }
    }
    throw new Error(detail);
  }
  return resp.json();
}

const enc = encodeURIComponent;

export const api = {
  listChats: () => req("/v1/chats"),
  getRevision: (chatId = "") =>
    req(`/v1/studio/revision${chatId ? `?chat_id=${enc(chatId)}` : ""}`),
  deleteChat: (chatId) =>
    req(`/v1/chats/${enc(chatId)}`, { method: "DELETE" }),
  getGraph: (chatId) => req(`/v1/chats/${enc(chatId)}/graph`),
  getOps: (chatId, params = {}) => {
    const qs = new URLSearchParams();
    if (params.target) qs.set("target", params.target);
    if (params.entity_id) qs.set("entity_id", params.entity_id);
    if (params.limit) qs.set("limit", String(params.limit));
    const qStr = qs.toString();
    return req(`/v1/chats/${enc(chatId)}/ops${qStr ? `?${qStr}` : ""}`);
  },

  createEntity: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/entities`, { method: "POST", body: JSON.stringify(body) }),
  patchEntity: (chatId, entityId, body) =>
    req(`/v1/chats/${enc(chatId)}/entities/${enc(entityId)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteEntity: (chatId, entityId) =>
    req(`/v1/chats/${enc(chatId)}/entities/${enc(entityId)}`, { method: "DELETE" }),
  mergeEntities: (chatId, source_entity_id, target_entity_id) =>
    req(`/v1/chats/${enc(chatId)}/entities/merge`, {
      method: "POST",
      body: JSON.stringify({ source_entity_id, target_entity_id }),
    }),
  compileVisual: (chatId, entityId) =>
    req(`/v1/chats/${enc(chatId)}/visual/compile?entities=${enc(entityId)}`),

  listEpisodes: (chatId, q = "", order = "desc") =>
    req(`/v1/chats/${enc(chatId)}/episodes?q=${enc(q)}&order=${enc(order)}`),
  createEpisode: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/episodes`, { method: "POST", body: JSON.stringify(body) }),
  patchEpisode: (chatId, episodeId, body) =>
    req(`/v1/chats/${enc(chatId)}/episodes/${enc(episodeId)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteEpisode: (chatId, episodeId) =>
    req(`/v1/chats/${enc(chatId)}/episodes/${enc(episodeId)}`, { method: "DELETE" }),

  createFact: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/facts`, { method: "POST", body: JSON.stringify(body) }),
  patchFact: (chatId, factId, body) =>
    req(`/v1/chats/${enc(chatId)}/facts/${enc(factId)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteFact: (chatId, factId) =>
    req(`/v1/chats/${enc(chatId)}/facts/${enc(factId)}`, { method: "DELETE" }),
  upsertKnowledge: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/knowledge`, { method: "PUT", body: JSON.stringify(body) }),

  upsertRelation: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/relations`, { method: "PUT", body: JSON.stringify(body) }),
  deleteRelation: (chatId, a, b, metric) =>
    req(
      `/v1/chats/${enc(chatId)}/relations?a=${enc(a)}&b=${enc(b)}&metric=${enc(metric)}`,
      { method: "DELETE" }
    ),

  createThread: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/threads`, { method: "POST", body: JSON.stringify(body) }),
  patchThread: (chatId, threadId, body) =>
    req(`/v1/chats/${enc(chatId)}/threads/${enc(threadId)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteThread: (chatId, threadId) =>
    req(`/v1/chats/${enc(chatId)}/threads/${enc(threadId)}`, { method: "DELETE" }),

  getTrackers: (chatId) => req(`/v1/chats/${enc(chatId)}/trackers`),
  upsertTracker: (chatId, key, body) =>
    req(`/v1/chats/${enc(chatId)}/trackers/${enc(key)}`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),
  deleteTracker: (chatId, key) =>
    req(`/v1/chats/${enc(chatId)}/trackers/${enc(key)}`, { method: "DELETE" }),

  getReview: (chatId) => req(`/v1/chats/${enc(chatId)}/review`),
  approveReview: (chatId, opId) =>
    req(`/v1/chats/${enc(chatId)}/review/${opId}/approve`, { method: "POST" }),
  rejectReview: (chatId, opId) =>
    req(`/v1/chats/${enc(chatId)}/review/${opId}/reject`, { method: "POST" }),

  getCalendar: (chatId) => req(`/v1/chats/${enc(chatId)}/calendar`),
  updateCalendar: (chatId, config) =>
    req(`/v1/chats/${enc(chatId)}/calendar`, { method: "PUT", body: JSON.stringify(config) }),

  // Phase 4: Consolidation, Time-Travel, World Sim, Shared Worlds
  getConsolidations: (chatId) => req(`/v1/chats/${enc(chatId)}/consolidations`),
  runConsolidation: (chatId, body = {}) =>
    req(`/v1/chats/${enc(chatId)}/consolidations/run`, { method: "POST", body: JSON.stringify(body) }),
  deleteConsolidation: (chatId, cid) =>
    req(`/v1/chats/${enc(chatId)}/consolidations/${enc(cid)}`, { method: "DELETE" }),

  getTimelineBounds: (chatId) => req(`/v1/chats/${enc(chatId)}/timetravel/bounds`),
  getTimeSnapshot: (chatId, ord) =>
    req(`/v1/chats/${enc(chatId)}/timetravel/snapshot?ord=${enc(ord)}`),
  getTimeDiff: (chatId, fromOrd, toOrd) =>
    req(`/v1/chats/${enc(chatId)}/timetravel/diff?from_ord=${enc(fromOrd)}&to_ord=${enc(toOrd)}`),

  getWorldSim: (chatId) => req(`/v1/chats/${enc(chatId)}/worldsim`),
  createAgenda: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/worldsim/agendas`, { method: "POST", body: JSON.stringify(body) }),
  deleteAgenda: (chatId, agendaId) =>
    req(`/v1/chats/${enc(chatId)}/worldsim/agendas/${enc(agendaId)}`, { method: "DELETE" }),
  tickWorldSim: (chatId, body = {}) =>
    req(`/v1/chats/${enc(chatId)}/worldsim/tick`, { method: "POST", body: JSON.stringify(body) }),
  applySimEvent: (chatId, simId) =>
    req(`/v1/chats/${enc(chatId)}/worldsim/log/${simId}/apply`, { method: "POST" }),
  dismissSimEvent: (chatId, simId) =>
    req(`/v1/chats/${enc(chatId)}/worldsim/log/${simId}/dismiss`, { method: "POST" }),

  listWorlds: () => req("/v1/worlds"),
  createWorld: (body) =>
    req("/v1/worlds", { method: "POST", body: JSON.stringify(body) }),
  deleteWorld: (worldId) => req(`/v1/worlds/${enc(worldId)}`, { method: "DELETE" }),
  attachWorld: (chatId, world_id, sync_overlay = true) =>
    req(`/v1/chats/${enc(chatId)}/world/attach`, {
      method: "POST",
      body: JSON.stringify({ world_id, sync_overlay }),
    }),
  promoteWorld: (chatId, world_id) =>
    req(`/v1/chats/${enc(chatId)}/world/promote`, {
      method: "POST",
      body: JSON.stringify({ world_id }),
    }),

  // Phase 5: On-Demand Archivist AI Agent
  getAgentMeta: () => req("/v1/agent/meta"),
  agentChat: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/agent/chat`, { method: "POST", body: JSON.stringify(body) }),
  agentTool: (chatId, tool_name, args = {}) =>
    req(`/v1/chats/${enc(chatId)}/agent/tool`, {
      method: "POST",
      body: JSON.stringify({ tool_name, arguments: args }),
    }),
  agentApply: (chatId, proposals) =>
    req(`/v1/chats/${enc(chatId)}/agent/apply`, {
      method: "POST",
      body: JSON.stringify({ proposals }),
    }),

  // Chronicle Token Usage Telemetry
  getUsage: (chatId) => req(`/v1/chats/${enc(chatId)}/usage`),
  recordUsage: (chatId, body) =>
    req(`/v1/chats/${enc(chatId)}/usage`, { method: "POST", body: JSON.stringify(body) }),
  backfillUsage: (chatId) =>
    req(`/v1/chats/${enc(chatId)}/usage/backfill`, { method: "POST" }),
};
