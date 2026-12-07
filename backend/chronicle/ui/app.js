/** Chronicle Studio Main Application Controller (Archival Ink & Vermilion). */

import { initAgentController } from "./agent.js?v=0.5.11";
import { api, escapeHtml, getAuthConfig, onAuthRequired, setAuthConfig } from "./api.js?v=0.5.11";
import { ForceGraph, GROUP_COLORS } from "./graph.js?v=0.5.11";

const NODE_FILTER_META = [
  { key: "npc", label: "NPC", color: GROUP_COLORS.npc },
  { key: "user", label: "User", color: GROUP_COLORS.user },
  { key: "location", label: "Location", color: GROUP_COLORS.location },
  { key: "faction", label: "Faction", color: GROUP_COLORS.faction },
  { key: "item", label: "Item", color: GROUP_COLORS.item },
  { key: "episode", label: "Episode", color: GROUP_COLORS.episode },
  { key: "fact", label: "Fact", color: GROUP_COLORS.fact },
  { key: "thread", label: "Thread", color: GROUP_COLORS.thread },
];

const EDGE_FILTER_META = [
  { key: "relation", label: "Relations", color: "#5B8C6E" },
  { key: "knowledge", label: "Knowledge", color: "#C8963E" },
  { key: "co_occurrence", label: "Co-occur", color: "#524B43" },
  { key: "episode_entity", label: "Event Links", color: "#686259" },
  { key: "episode_location", label: "Event Loc", color: "#466B55" },
  { key: "entity_location", label: "NPC Loc", color: "#5B8C6E" },
  { key: "fact_subject", label: "Subjects", color: "#8A4A56" },
  { key: "thread_entity", label: "Quests", color: "#5D6C6B" },
];

const MATRIX_STATUS_META = [
  { key: "knows", label: "Knows", color: "#5B8C6E" },
  { key: "suspects", label: "Suspects", color: "#C8963E" },
  { key: "believes_false", label: "Believes False", color: "#D94E2A" },
  { key: "unaware", label: "Unaware", color: "#686259" },
];

const PRESETS = {
  social: {
    groups: ["npc", "user", "faction"],
    edges: ["relation", "co_occurrence"],
  },
  world: {
    groups: ["npc", "user", "location", "faction", "item", "fact", "thread"],
    edges: ["relation", "knowledge", "co_occurrence", "entity_location", "fact_subject", "thread_entity"],
  },
  secrets: {
    groups: ["npc", "user", "fact"],
    edges: ["knowledge", "fact_subject", "relation"],
  },
  all: {
    groups: NODE_FILTER_META.map((m) => m.key),
    edges: EDGE_FILTER_META.map((m) => m.key),
  },
};

const state = {
  chats: [],
  chatId: "",
  graphData: null,
  reviewItems: [],
  trackersData: null,
  consolidationsData: null,
  worldSimData: null,
  usageData: null,
  worldsList: [],
  activeView: "graph",
  presetAppliedForChat: null,
  activePreset: "all",
  selection: null,
  mergeSourceId: "",
  cursor: { x: "000", y: "000" },
  matrixFilters: new Set(["knows", "suspects", "believes_false", "unaware"]),
  tt: { active: false, bounds: null, currentOrd: 0, timer: null },
  consUi: { query: "", mode: "tree", sort: "desc", expandedIds: new Set() },
  live: {
    enabled: localStorage.getItem("chronicle_studio_live") !== "0",
    timer: null,
    inFlight: false,
    lastChatsSig: "",
    lastChatRev: "",
    pendingUpdate: false,
  },
};

const $ = (id) => document.getElementById(id);

function toast(msg, kind = "ok") {
  const box = $("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

function showModal(id) {
  $(id)?.classList.remove("hidden");
}
function hideModal(id) {
  $(id)?.classList.add("hidden");
}

function getEntityNodes() {
  return (state.graphData?.nodes || []).filter((n) =>
    ["npc", "user", "location", "faction", "item"].includes(n.group)
  );
}

function entityLabel(eid) {
  const n = (state.graphData?.nodes || []).find((x) => x.id === `entity:${eid}`);
  return n ? n.label : eid;
}

function getNodeById(nid) {
  return (state.graphData?.nodes || []).find((n) => n.id === nid) || null;
}

function getEdgeById(eid) {
  return (state.graphData?.edges || []).find((e) => e.id === eid) || null;
}

function formatCompactTokens(n) {
  const num = Number(n || 0);
  if (num >= 1000000) return `${(num / 1000000).toFixed(2)}M`;
  if (num >= 10000) return `${(num / 1000).toFixed(1)}k`;
  if (num >= 1000) return `${(num / 1000).toFixed(2)}k`;
  return String(Math.round(num));
}

function updateUsagePill() {
  const btn = $("usagePillBtn");
  const txt = $("usagePillText");
  if (!btn || !txt) return;
  const t = state.usageData?.total;
  const totalTok = Number(t?.total_tokens || 0);
  txt.textContent = `${formatCompactTokens(totalTok)} tok`;
  if (!t || totalTok === 0) {
    btn.title = "Chronicle LLM Token Usage (excludes RP chat) — 0 tokens recorded yet";
    return;
  }
  const avg = Number(t.avg_tokens_per_message || 0);
  btn.title =
    `Chronicle Overhead Only: ${totalTok.toLocaleString("en-US")} total ` +
    `(in ${Number(t.prompt_tokens || 0).toLocaleString("en-US")} / out ${Number(t.completion_tokens || 0).toLocaleString("en-US")}` +
    ` · ${t.llm_calls || 0} calls` +
    `${avg ? ` · ~${Math.round(avg).toLocaleString("en-US")}/msg` : ""}) — click for breakdown`;
}

function updateStatusMetrics() {
  const el = $("statusMetrics");
  if (!el) return;
  const nCnt = graph.visibleNodes.length;
  const eCnt = graph.visibleEdges.length;
  el.textContent = `${nCnt} NODES · ${eCnt} EDGES · X:${state.cursor.x} Y:${state.cursor.y}`;
}

// ---------- ForceGraph Setup ----------
const graph = new ForceGraph($("graphCanvas"), {
  onSelectNode: (node) => openNodeDrawer(node),
  onSelectEdge: (edge) => openEdgeDrawer(edge),
  onClearSelection: () => closeDrawer(),
  onHover: (node, edge, sx, sy) => updateTooltip(node, edge, sx, sy),
  onCursorMove: (sx, sy) => {
    state.cursor.x = String(Math.max(0, Math.round(sx))).padStart(3, "0");
    state.cursor.y = String(Math.max(0, Math.round(sy))).padStart(3, "0");
    updateStatusMetrics();
  },
});

function updateTooltip(node, edge, sx, sy) {
  const tt = $("graphTooltip");
  if (!node && !edge) {
    tt.classList.add("hidden");
    return;
  }
  if (node) {
    let sub = node.ref_id;
    if (node.group === "npc" && node.aliases?.length) sub = `Aliases: ${node.aliases.slice(0, 4).join(", ")}`;
    else if (node.group === "episode") sub = `${node.ig_time || "No time"} · ${node.location_id || "No loc"}`;
    else if (node.group === "fact") sub = `${node.secrecy} (${node.truth})`;
    else if (node.group === "thread") sub = `${node.status}${node.due_ig_time ? ` · due ${node.due_ig_time}` : ""}`;
    tt.innerHTML = `
      <div class="tt-type">${escapeHtml(node.group)}</div>
      <div class="tt-title">${escapeHtml(node.label)}</div>
      <div class="tt-sub">${escapeHtml(sub)}</div>
    `;
  } else if (edge) {
    tt.innerHTML = `
      <div class="tt-type">${escapeHtml(edge.type)}</div>
      <div class="tt-title">${escapeHtml(edge.label || edge.id)}</div>
      <div class="tt-sub">${escapeHtml(edge.reason || edge.via || "Click to inspect or edit")}</div>
    `;
  }
  const rect = $("draftingStage").getBoundingClientRect();
  const x = Math.min(rect.width - 290, sx + 14);
  const y = Math.min(rect.height - 90, sy + 14);
  tt.style.left = `${Math.max(10, x)}px`;
  tt.style.top = `${Math.max(10, y)}px`;
  tt.classList.remove("hidden");
}

function applyPreset(name, soft = false) {
  const p = PRESETS[name] || PRESETS.all;
  state.activePreset = name;
  graph.filters.groups = new Set(p.groups);
  graph.filters.edgeTypes = new Set(p.edges);
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === name);
  });
  renderFilterPills();
  const res = graph.applyFilters(soft);
  $("graphEmptyHint").classList.toggle("hidden", res.visibleNodeCount > 0);
  updateStatusMetrics();
}

function renderFilterPills() {
  const nodes = state.graphData?.nodes || [];
  const edges = state.graphData?.edges || [];
  const nodeCounts = {};
  const edgeCounts = {};
  for (const n of nodes) nodeCounts[n.group] = (nodeCounts[n.group] || 0) + 1;
  for (const e of edges) edgeCounts[e.type] = (edgeCounts[e.type] || 0) + 1;

  const nf = $("nodeFilters");
  nf.innerHTML = "";
  for (const m of NODE_FILTER_META) {
    const active = graph.filters.groups.has(m.key);
    const btn = document.createElement("button");
    btn.className = `layer-item ${active ? "" : "muted"}`;
    btn.innerHTML = `
      <span class="layer-left"><i class="layer-sq" style="background:${m.color}"></i><span>${escapeHtml(m.label)}</span></span>
      <span class="layer-count">${nodeCounts[m.key] || 0}</span>
    `;
    btn.addEventListener("click", () => {
      if (graph.filters.groups.has(m.key)) graph.filters.groups.delete(m.key);
      else graph.filters.groups.add(m.key);
      state.activePreset = "";
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      renderFilterPills();
      const res = graph.applyFilters(true);
      $("graphEmptyHint").classList.toggle("hidden", res.visibleNodeCount > 0);
      updateStatusMetrics();
    });
    nf.appendChild(btn);
  }

  const ef = $("edgeFilters");
  ef.innerHTML = "";
  for (const m of EDGE_FILTER_META) {
    const active = graph.filters.edgeTypes.has(m.key);
    const btn = document.createElement("button");
    btn.className = `layer-item ${active ? "" : "muted"}`;
    btn.innerHTML = `
      <span class="layer-left"><i class="layer-sq" style="background:${m.color}"></i><span>${escapeHtml(m.label)}</span></span>
      <span class="layer-count">${edgeCounts[m.key] || 0}</span>
    `;
    btn.addEventListener("click", () => {
      if (graph.filters.edgeTypes.has(m.key)) graph.filters.edgeTypes.delete(m.key);
      else graph.filters.edgeTypes.add(m.key);
      state.activePreset = "";
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      renderFilterPills();
      graph.applyFilters(true);
      updateStatusMetrics();
    });
    ef.appendChild(btn);
  }
}

// ---------- Data Loading ----------
async function refreshChatList() {
  const res = await api.listChats();
  state.chats = res.chats || [];
  const sel = $("chatSelect");
  sel.innerHTML = "";

  if (state.chats.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No chats in database yet";
    sel.appendChild(opt);
    state.chatId = "";
    if ($("btnDeleteChat")) $("btnDeleteChat").disabled = true;
    return;
  }

  for (const c of state.chats) {
    const opt = document.createElement("option");
    opt.value = c.chat_id;
    const title = c.st_chat_file || c.narrator_name || c.chat_id;
    opt.textContent = `${title} (${c.counts.entities} ent · ${c.counts.episodes} ep)`;
    sel.appendChild(opt);
  }

  const hashMatch = (window.location.hash || "").match(/chat=([^&]+)/);
  const hashChatId = hashMatch ? decodeURIComponent(hashMatch[1]) : "";
  const hasActiveState = Boolean(state.chatId) && state.chats.some((c) => c.chat_id === state.chatId);
  if (!hasActiveState) {
    if (hashChatId && state.chats.some((c) => c.chat_id === hashChatId)) {
      state.chatId = hashChatId;
    } else {
      state.chatId = state.chats[0].chat_id;
    }
  }
  sel.value = state.chatId;
  if ($("btnDeleteChat")) $("btnDeleteChat").disabled = !state.chatId;
}

async function loadChatData(keepPositions = true, fromLivePoll = false) {
  if (!state.chatId) {
    state.graphData = null;
    state.reviewItems = [];
    state.trackersData = null;
    state.consolidationsData = null;
    state.worldSimData = null;
    state.usageData = null;
    graph.setData([], [], false);
    $("graphEmptyHint").classList.remove("hidden");
    $("clockPillText").textContent = "Clock unset";
    $("clockPillBtn").title = "Edit In-Game Clock & Calendar";
    $("clockSq").className = "status-sq unset";
    updateUsagePill();
    $("tabCountGraph").textContent = "0";
    $("tabCountTimeline").textContent = "0";
    $("tabCountMatrix").textContent = "0";
    if ($("tabCountPower")) $("tabCountPower").textContent = "0";
    $("tabCountReview")?.classList.add("hidden");
    renderFilterPills();
    updateStatusMetrics();
    renderTimeline();
    renderMatrix();
    renderReviewAndTrackers();
    renderPowerView();
    if (!fromLivePoll) void syncRevisionBaseline();
    return;
  }
  const [graphRes, revRes, trkRes, consRes, simRes, wRes, usageRes] = await Promise.all([
    api.getGraph(state.chatId),
    api.getReview(state.chatId),
    api.getTrackers(state.chatId),
    api.getConsolidations(state.chatId).catch(() => ({ arcs: [], sagas: [], uncovered_episodes: 0, uncovered_arcs: 0 })),
    api.getWorldSim(state.chatId).catch(() => ({ current_day: 1, agendas: [], log: [] })),
    api.listWorlds().catch(() => ({ worlds: [] })),
    api.getUsage(state.chatId).catch(() => null),
  ]);
  state.graphData = graphRes;
  state.reviewItems = revRes.items || [];
  state.trackersData = trkRes;
  state.consolidationsData = consRes;
  state.worldSimData = simRes;
  state.worldsList = wRes.worlds || [];
  state.usageData = usageRes;
  updateUsagePill();

  if (state.tt.active) {
    exitTimeTravel(true);
  }

  const hasClock = Boolean(graphRes.clock?.formatted);
  $("clockPillText").textContent = hasClock ? graphRes.clock.formatted : "Clock unset";
  $("clockPillBtn").title = hasClock
    ? `${graphRes.clock.formatted} — Click to edit Clock & Calendar`
    : "Edit In-Game Clock & Calendar";
  $("clockSq").className = `status-sq ${hasClock ? "active" : "unset"}`;

  $("tabCountGraph").textContent = String(graphRes.nodes?.length || 0);
  $("tabCountTimeline").textContent = String(graphRes.stats?.episodes || 0);
  $("tabCountMatrix").textContent = String(graphRes.stats?.facts || 0);
  if ($("tabCountPower")) {
    const pCount = (consRes.arcs?.length || 0) + (consRes.sagas?.length || 0) + state.worldsList.length;
    $("tabCountPower").textContent = String(pCount);
  }

  const revBadge = $("tabCountReview");
  revBadge.textContent = String(state.reviewItems.length);
  revBadge.classList.toggle("hidden", state.reviewItems.length === 0);
  if ($("reviewColCount")) $("reviewColCount").textContent = String(state.reviewItems.length);

  const firstLoadForChat = state.presetAppliedForChat !== state.chatId;
  graph.setData(graphRes.nodes || [], graphRes.edges || [], keepPositions && !firstLoadForChat);

  if (firstLoadForChat) {
    state.presetAppliedForChat = state.chatId;
    const defaultPreset = (graphRes.nodes?.length || 0) <= 90 ? "all" : "world";
    applyPreset(defaultPreset, false);
    setTimeout(() => graph.fitToScreen(), 280);
  } else {
    renderFilterPills();
    const res = graph.applyFilters(true);
    $("graphEmptyHint").classList.toggle("hidden", res.visibleNodeCount > 0);
    updateStatusMetrics();
  }

  if (state.selection?.kind === "node") {
    const updated = getNodeById(state.selection.id);
    if (updated) openNodeDrawer(updated, true);
    else closeDrawer();
  } else if (state.selection?.kind === "edge") {
    const updated = getEdgeById(state.selection.id);
    if (updated) openEdgeDrawer(updated);
    else closeDrawer();
  }

  renderTimeline();
  renderMatrixFilters();
  renderMatrix();
  renderReviewAndTrackers();
  renderPowerView();
  if (!fromLivePoll) void syncRevisionBaseline();
}

async function boot() {
  updateLiveUi();
  try {
    await refreshChatList();
    await loadChatData(false);
    await syncRevisionBaseline();
  } catch (err) {
    console.warn("Boot load issue:", err);
  }
  startLivePolling();
}

// ---------- Drawer: Close & Helper Pickers ----------
function closeDrawer() {
  state.selection = null;
  graph.setSelected(null, null);
  $("inspectorDrawer").classList.add("hidden");
  setTimeout(() => graph.resize(), 10);
}

function renderEntityMultiPicker(containerId, selectedIds) {
  const ents = getEntityNodes();
  const selSet = new Set(selectedIds || []);
  const extraIds = [...selSet].filter((id) => !ents.some((e) => e.ref_id === id));

  let html = `<div class="tag-row" id="${containerId}">`;
  for (const e of ents) {
    const checked = selSet.has(e.ref_id) ? "checked" : "";
    const color = GROUP_COLORS[e.group] || "#9C9488";
    html += `<label class="entity-chip clickable"><input type="checkbox" value="${escapeHtml(e.ref_id)}" ${checked} /><i class="layer-sq" style="background:${color}"></i><span>${escapeHtml(e.label)}</span></label>`;
  }
  for (const ex of extraIds) {
    html += `<label class="entity-chip clickable"><input type="checkbox" value="${escapeHtml(ex)}" checked /><span>${escapeHtml(ex)}</span></label>`;
  }
  html += `</div>`;
  return html;
}

function readCheckedPicker(containerId) {
  const el = $(containerId);
  if (!el) return [];
  return [...el.querySelectorAll('input[type="checkbox"]:checked')].map((i) => i.value);
}

async function loadProvenanceInto(container, targetQuery, entityIdQuery = "") {
  try {
    const res = await api.getOps(state.chatId, {
      target: targetQuery || "",
      entity_id: entityIdQuery || "",
      limit: 25,
    });
    const ops = res.ops || [];
    if (ops.length === 0) {
      container.innerHTML = `<div class="muted">No ops recorded.</div>`;
      return;
    }
    container.innerHTML = ops
      .map(
        (o) => `
      <div class="kv-box">
        <div class="inline-row" style="justify-content:space-between">
          <b class="mono">#${o.op_id} ${escapeHtml(o.op_type)}</b>
          <span class="entity-chip mono">${escapeHtml(o.source_kind)} · ord ${o.ord}</span>
        </div>
        <div class="muted mono">${escapeHtml(o.target)} [${escapeHtml(o.status)}]</div>
        ${o.evidence_quote ? `<div class="quote-line">"${escapeHtml(o.evidence_quote)}"</div>` : ""}
      </div>`
      )
      .join("");
  } catch (err) {
    container.textContent = `Audit load error: ${err.message}`;
  }
}

function jumpToNode(nodeId) {
  const n = getNodeById(nodeId);
  if (!n) return;
  if (!graph.filters.groups.has(n.group)) {
    graph.filters.groups.add(n.group);
    renderFilterPills();
    graph.applyFilters(true);
    updateStatusMetrics();
  }
  switchView("graph");
  graph.focusNode(nodeId);
  openNodeDrawer(n);
}

// ---------- Drawer: Node Editors ----------
function openNodeDrawer(node, silentFocus = false) {
  state.selection = { kind: "node", id: node.id };
  graph.setSelected(node.id, null);
  if (!silentFocus && state.activeView === "graph") {
    graph.requestDraw();
  }

  $("inspectorDrawer").classList.remove("hidden");
  $("btnFocusNode").classList.remove("hidden");
  const color = GROUP_COLORS[node.group] || "#D94E2A";
  $("drawerBadge").innerHTML = `<span class="layer-sq" style="background:${color};"></span>${escapeHtml(node.group)}`;
  $("drawerTitle").textContent = node.label;

  const body = $("drawerBody");
  if (["npc", "user", "location", "faction", "item"].includes(node.group)) {
    renderEntityEditor(body, node);
  } else if (node.group === "episode") {
    renderEpisodeEditor(body, node);
  } else if (node.group === "fact") {
    renderFactEditor(body, node);
  } else if (node.group === "thread") {
    renderThreadEditor(body, node);
  }
  setTimeout(() => graph.resize(), 10);
}

function renderEntityEditor(body, node) {
  const eid = node.ref_id;
  const allEdges = (state.graphData?.edges || []).filter(
    (e) => e.source === node.id || e.target === node.id
  );
  const relEdges = allEdges.filter((e) => e.type === "relation");
  const connectedEps = allEdges.filter((e) => e.type === "episode_entity" || e.type === "episode_location");
  const connectedFacts = allEdges.filter((e) => e.type === "knowledge" || e.type === "fact_subject");
  const otherEnts = getEntityNodes().filter((e) => e.ref_id !== eid);

  body.innerHTML = `
    <div class="inspector-section">
      <div class="inspector-block-label">
        <span>Identity</span>
        <span class="mono muted">${escapeHtml(eid)} · v${node.version || 1}</span>
      </div>
      <div class="form-stack">
        <div>
          <label class="form-label">Canonical Name</label>
          <input id="edEntName" type="text" class="field-input" value="${escapeHtml(node.canonical_name)}" />
        </div>
        <div class="field-grid">
          <div>
            <label class="form-label">Kind</label>
            <select id="edEntKind" class="field-select">
              ${["npc", "user", "location", "faction", "item"]
                .map((k) => `<option value="${k}" ${node.kind === k ? "selected" : ""}>${k}</option>`)
                .join("")}
            </select>
          </div>
          <div>
            <label class="form-label">Status</label>
            <select id="edEntActive" class="field-select">
              <option value="1" ${node.active !== false ? "selected" : ""}>Active</option>
              <option value="0" ${node.active === false ? "selected" : ""}>Archived</option>
            </select>
          </div>
        </div>
        <div class="action-row">
          <button id="btnSaveEntity" class="btn btn-primary btn-sm">Save Identity</button>
          <button id="btnCopyVis" class="btn btn-sm">Copy Visual</button>
          <button id="btnMergeEnt" class="btn btn-sm">Merge…</button>
          <button id="btnDelEnt" class="btn btn-danger btn-sm">Delete</button>
        </div>
      </div>
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Aliases (${(node.aliases || []).length})</div>
      <div class="tag-row" id="edAliasTags">
        ${(node.aliases || [])
          .map(
            (al) => `
          <span class="entity-chip">
            <span>${escapeHtml(al)}</span>
            <button class="chip-del" data-rem-alias="${escapeHtml(al)}" title="Remove alias">✕</button>
          </span>`
          )
          .join("")}
      </div>
      <div class="inline-row">
        <input id="edNewAlias" type="text" class="field-input" placeholder="Add alias or nickname…" />
        <button id="btnAddAlias" class="btn btn-sm">+ Add</button>
      </div>
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Attributes &amp; Locks (${(node.fields || []).length})</div>
      <div class="form-stack" id="edFieldsList">
        ${(node.fields || []).length === 0 ? `<div class="muted">No stored attributes yet.</div>` : ""}
        ${(node.fields || [])
          .map((f, idx) => {
            const valStr = typeof f.value === "string" ? f.value : JSON.stringify(f.value);
            const boxClass = f.lock === "hard" ? "hard-lock-box" : "kv-box";
            const badgeHtml =
              f.lock === "hard"
                ? `<span class="hard-lock-badge">LOCKED · HARD</span>`
                : f.lock === "soft"
                ? `<span class="soft-lock-badge">LOCKED · SOFT</span>`
                : `<span class="mono muted">${escapeHtml(f.layer)}</span>`;
            return `
            <div class="${boxClass}" data-field-idx="${idx}" style="${f.lock === "soft" ? "border-left:2px solid var(--c-faction);" : ""}">
              <div class="inline-row" style="justify-content:space-between">
                <b class="mono" style="color:var(--text-primary)">${escapeHtml(f.path)}</b>
                ${badgeHtml}
              </div>
              <textarea class="field-input ed-fld-val" rows="2">${escapeHtml(valStr)}</textarea>
              <div class="inline-row">
                <select class="field-select ed-fld-lock">
                  ${["none", "soft", "hard"]
                    .map((l) => `<option value="${l}" ${f.lock === l ? "selected" : ""}>lock: ${l}</option>`)
                    .join("")}
                </select>
                <button class="btn btn-sm btn-primary ed-fld-save" data-path="${escapeHtml(f.path)}" data-layer="${escapeHtml(f.layer)}">Save</button>
                <button class="btn btn-sm btn-danger ed-fld-del" data-path="${escapeHtml(f.path)}" data-layer="${escapeHtml(f.layer)}">Del</button>
              </div>
            </div>`;
          })
          .join("")}
      </div>
      <details>
        <summary class="form-label clickable" style="margin-top:4px;">+ Add / Set Attribute</summary>
        <div class="form-stack" style="margin-top:8px">
          <input id="newFldPath" type="text" class="field-input mono" placeholder="e.g. visual.summary, bio.role, attire.default" />
          <input id="newFldVal" type="text" class="field-input" placeholder="Value" />
          <div class="field-grid">
            <select id="newFldLock" class="field-select">
              <option value="none">lock: none</option>
              <option value="soft">lock: soft</option>
              <option value="hard">lock: hard</option>
            </select>
            <select id="newFldLayer" class="field-select">
              <option value="base">layer: base</option>
              <option value="persistent">layer: persistent</option>
              <option value="transient">layer: transient</option>
            </select>
          </div>
          <button id="btnAddField" class="btn btn-sm btn-primary">Set Attribute</button>
        </div>
      </details>
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Relations (${relEdges.length})</div>
      <div class="conn-list">
        ${relEdges.length === 0 ? `<div class="conn-item muted" style="cursor:default;">No explicit relations yet</div>` : ""}
        ${relEdges
          .map(
            (e) => `
          <div class="conn-item" data-edge-id="${escapeHtml(e.id)}">
            <span>${escapeHtml(entityLabel(e.a))} → ${escapeHtml(entityLabel(e.b))} <span class="muted">(${escapeHtml(e.metric)})</span></span>
            <span class="conn-rel" style="color:${e.value >= 0 ? "#8FC0A2" : "#E06C53"}">${e.value >= 0 ? "+" : ""}${e.value}</span>
          </div>`
          )
          .join("")}
      </div>
      <details>
        <summary class="form-label clickable" style="margin-top:4px;">+ Add / Set Relation</summary>
        <div class="form-stack" style="margin-top:8px">
          <select id="newRelTarget" class="field-select">
            ${otherEnts.map((o) => `<option value="${escapeHtml(o.ref_id)}">${escapeHtml(o.label)} (${escapeHtml(o.ref_id)})</option>`).join("")}
            ${!otherEnts.some((o) => o.group === "user" || o.ref_id === "player" || o.ref_id === "user") && node.group !== "user" && eid !== "player" && eid !== "user" ? `<option value="player">player</option>` : ""}
          </select>
          <div class="field-grid">
            <input id="newRelMetric" type="text" class="field-input" value="trust" placeholder="trust / affection" />
            <input id="newRelVal" type="number" min="-100" max="100" step="5" class="field-input mono" value="20" />
          </div>
          <input id="newRelReason" type="text" class="field-input" placeholder="Reason…" />
          <button id="btnAddRel" class="btn btn-sm btn-primary">Save Relation</button>
        </div>
      </details>
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Connected Edges (${connectedEps.length} events · ${connectedFacts.length} facts)</div>
      <div class="conn-list">
        ${connectedEps.length + connectedFacts.length === 0 ? `<div class="conn-item muted" style="cursor:default;">No linked events or facts</div>` : ""}
        ${connectedEps
          .slice(0, 8)
          .map((e) => {
            const epId = e.source === node.id ? e.target : e.source;
            const ep = getNodeById(epId);
            return `<div class="conn-item" data-jump-node="${escapeHtml(epId)}"><span>${escapeHtml(ep?.label || epId)}</span><span class="conn-rel">${escapeHtml(e.role || e.type)}</span></div>`;
          })
          .join("")}
        ${connectedFacts
          .slice(0, 8)
          .map((e) => {
            const fId = e.source === node.id ? e.target : e.source;
            const fn = getNodeById(fId);
            return `<div class="conn-item" data-jump-node="${escapeHtml(fId)}"><span>${escapeHtml(fn?.label || fId)}</span><span class="conn-rel">${escapeHtml(e.stance || "subject")}</span></div>`;
          })
          .join("")}
      </div>
    </div>

    <details class="inspector-section" id="auditDetails">
      <summary class="inspector-block-label clickable">Provenance / Audit Log</summary>
      <div id="auditLogBody" class="form-stack" style="margin-top:8px">Click to load history…</div>
    </details>
  `;

  $("btnSaveEntity").addEventListener("click", async () => {
    try {
      await api.patchEntity(state.chatId, eid, {
        canonical_name: $("edEntName").value.trim(),
        kind: $("edEntKind").value,
        active: $("edEntActive").value === "1",
      });
      toast("Entity updated");
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnCopyVis").addEventListener("click", async () => {
    try {
      const r = await api.compileVisual(state.chatId, eid);
      await navigator.clipboard?.writeText?.(r.positive || "");
      toast("Visual prompt copied to clipboard");
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnMergeEnt").addEventListener("click", () => openMergeModal(eid, node.canonical_name));

  $("btnDelEnt").addEventListener("click", async () => {
    if (!confirm(`Delete entity "${node.canonical_name}" (${eid})?`)) return;
    try {
      await api.deleteEntity(state.chatId, eid);
      toast(`Deleted ${node.canonical_name}`);
      closeDrawer();
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnAddAlias").addEventListener("click", async () => {
    const al = $("edNewAlias").value.trim();
    if (!al) return;
    try {
      await api.patchEntity(state.chatId, eid, { aliases_add: [al] });
      toast(`Added alias "${al}"`);
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  body.querySelectorAll("[data-rem-alias]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const al = btn.dataset.remAlias;
      try {
        await api.patchEntity(state.chatId, eid, { aliases_remove: [al] });
        toast(`Removed alias "${al}"`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  body.querySelectorAll(".ed-fld-save").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const row = btn.closest("[data-field-idx]");
      const rawVal = row.querySelector(".ed-fld-val").value;
      const lock = row.querySelector(".ed-fld-lock").value;
      const path = btn.dataset.path;
      const layer = btn.dataset.layer;
      let val = rawVal;
      try {
        if ((rawVal.startsWith("{") && rawVal.endsWith("}")) || (rawVal.startsWith("[") && rawVal.endsWith("]"))) {
          val = JSON.parse(rawVal);
        }
      } catch (_) {}
      try {
        await api.patchEntity(state.chatId, eid, { fields: { [path]: { value: val, lock, layer } } });
        toast(`Saved ${path}`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  body.querySelectorAll(".ed-fld-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api.patchEntity(state.chatId, eid, {
          fields_delete: [{ path: btn.dataset.path, layer: btn.dataset.layer }],
        });
        toast(`Deleted ${btn.dataset.path}`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  $("btnAddField").addEventListener("click", async () => {
    const path = $("newFldPath").value.trim();
    const val = $("newFldVal").value.trim();
    if (!path) return;
    try {
      await api.patchEntity(state.chatId, eid, {
        fields: {
          [path]: {
            value: val,
            lock: $("newFldLock").value,
            layer: $("newFldLayer").value,
          },
        },
      });
      toast(`Set ${path}`);
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnAddRel").addEventListener("click", async () => {
    const tgt = $("newRelTarget")?.value;
    if (!tgt) return;
    try {
      await api.upsertRelation(state.chatId, {
        a: eid,
        b: tgt,
        metric: $("newRelMetric").value.trim() || "trust",
        value: Number($("newRelVal").value || 0),
        reason: $("newRelReason").value.trim(),
      });
      toast("Relation saved");
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  body.querySelectorAll("[data-edge-id]").forEach((el) => {
    el.addEventListener("click", () => {
      const edge = getEdgeById(el.dataset.edgeId);
      if (edge) openEdgeDrawer(edge);
    });
  });
  body.querySelectorAll("[data-jump-node]").forEach((el) => {
    el.addEventListener("click", () => jumpToNode(el.dataset.jumpNode));
  });

  const auditEl = $("auditDetails");
  let auditLoaded = false;
  auditEl.addEventListener("toggle", () => {
    if (auditEl.open && !auditLoaded) {
      auditLoaded = true;
      loadProvenanceInto($("auditLogBody"), "", eid);
    }
  });
}

function renderEpisodeEditor(body, node) {
  const epId = node.ref_id;
  body.innerHTML = `
    <div class="inspector-section">
      <div class="inspector-block-label">
        <span>Edit Episode</span>
        <span class="mono muted">${escapeHtml(epId)} · ord ${node.ord_from}</span>
      </div>
      <div class="form-stack">
        <div>
          <label class="form-label">Summary (EN / Canonical)</label>
          <textarea id="edEpSummary" class="field-input" rows="4">${escapeHtml(node.summary_en)}</textarea>
        </div>
        <div class="field-grid">
          <div>
            <label class="form-label">In-Game Date / Time</label>
            <input id="edEpTime" type="text" class="field-input mono" value="${escapeHtml(node.ig_time)}" placeholder="e.g. Nov 18, 742 08:06" />
          </div>
          <div>
            <label class="form-label">Location</label>
            <input id="edEpLoc" type="text" class="field-input" value="${escapeHtml(node.location_id)}" />
          </div>
        </div>
        <div class="field-grid">
          <div>
            <label class="form-label">Importance (1–5)</label>
            <input id="edEpImp" type="number" min="1" max="5" class="field-input mono" value="${node.importance || 3}" />
          </div>
          <div>
            <label class="form-label">Visibility</label>
            <select id="edEpVis" class="field-select">
              <option value="public" ${node.visibility === "public" ? "selected" : ""}>public</option>
              <option value="private" ${node.visibility === "private" ? "selected" : ""}>private</option>
            </select>
          </div>
        </div>
        <div>
          <label class="form-label">Keywords (comma-separated)</label>
          <input id="edEpKw" type="text" class="field-input" value="${escapeHtml(node.keywords)}" />
        </div>
        <div>
          <label class="form-label">Verbatim Quotes (one per line)</label>
          <textarea id="edEpQuotes" class="field-input" rows="2">${escapeHtml((node.quotes || []).join("\n"))}</textarea>
        </div>
        <div>
          <label class="form-label">Involved Entities</label>
          ${renderEntityMultiPicker("edEpEntities", node.entities)}
        </div>
        <div>
          <label class="form-label">Witnesses (physically saw/heard)</label>
          ${renderEntityMultiPicker("edEpWitnesses", node.witnesses)}
        </div>
        <div class="action-row">
          <button id="btnSaveEp" class="btn btn-primary btn-sm">Save Episode</button>
          <button id="btnDelEp" class="btn btn-danger btn-sm">Delete Episode</button>
        </div>
      </div>
    </div>

    <details class="inspector-section" id="auditDetails">
      <summary class="inspector-block-label clickable">Provenance / Audit Log</summary>
      <div id="auditLogBody" class="form-stack" style="margin-top:8px">Click to load history…</div>
    </details>
  `;

  $("btnSaveEp").addEventListener("click", async () => {
    try {
      const quotes = $("edEpQuotes")
        .value.split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
      await api.patchEpisode(state.chatId, epId, {
        summary_en: $("edEpSummary").value.trim(),
        ig_time: $("edEpTime").value.trim(),
        location_id: $("edEpLoc").value.trim(),
        importance: Number($("edEpImp").value || 3),
        visibility: $("edEpVis").value,
        keywords: $("edEpKw").value.trim(),
        quotes,
        entities: readCheckedPicker("edEpEntities"),
        witnesses: readCheckedPicker("edEpWitnesses"),
      });
      toast("Episode saved & re-indexed");
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnDelEp").addEventListener("click", async () => {
    if (!confirm(`Delete episode "${epId}"?`)) return;
    try {
      await api.deleteEpisode(state.chatId, epId);
      toast("Episode deleted");
      closeDrawer();
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  const auditEl = $("auditDetails");
  let loaded = false;
  auditEl.addEventListener("toggle", () => {
    if (auditEl.open && !loaded) {
      loaded = true;
      loadProvenanceInto($("auditLogBody"), `episode:${epId}`);
    }
  });
}

function renderFactEditor(body, node) {
  const fid = node.ref_id;
  const ents = getEntityNodes().filter((e) => e.group === "npc" || e.group === "user");
  const stances = node.stances || {};

  body.innerHTML = `
    <div class="inspector-section">
      <div class="inspector-block-label">
        <span>Edit Fact / Secret</span>
        <span class="mono muted">${escapeHtml(fid)}</span>
      </div>
      <div class="form-stack">
        <div>
          <label class="form-label">Statement</label>
          <textarea id="edFactStmt" class="field-input" rows="3">${escapeHtml(node.statement_en)}</textarea>
        </div>
        <div class="field-grid">
          <div>
            <label class="form-label">Truth</label>
            <select id="edFactTruth" class="field-select">
              ${["true", "false", "unknown"]
                .map((v) => `<option value="${v}" ${node.truth === v ? "selected" : ""}>${v}</option>`)
                .join("")}
            </select>
          </div>
          <div>
            <label class="form-label">Secrecy</label>
            <select id="edFactSecrecy" class="field-select">
              ${["public", "restricted", "secret"]
                .map((v) => `<option value="${v}" ${node.secrecy === v ? "selected" : ""}>${v}</option>`)
                .join("")}
            </select>
          </div>
        </div>
        <div>
          <label class="form-label">Subjects</label>
          ${renderEntityMultiPicker("edFactSubjects", node.subjects)}
        </div>
        <div class="action-row">
          <button id="btnSaveFact" class="btn btn-primary btn-sm">Save Fact</button>
          <button id="btnDelFact" class="btn btn-danger btn-sm">Delete Fact</button>
        </div>
      </div>
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Knowledge Stances (Anti-Omniscience)</div>
      <div class="form-stack">
        ${ents
          .map((e) => {
            const cur = stances[e.ref_id]?.stance || "";
            return `
            <div class="inline-row" style="justify-content:space-between">
              <span>${escapeHtml(e.label)}</span>
              <select class="stance-select val-${escapeHtml(cur)}" data-know-eid="${escapeHtml(e.ref_id)}">
                <option value="" disabled ${cur === "" ? "selected" : ""}>— unset —</option>
                ${["knows", "suspects", "believes_false", "unaware"]
                  .map((st) => `<option value="${st}" ${cur === st ? "selected" : ""}>${st}</option>`)
                  .join("")}
              </select>
            </div>`;
          })
          .join("")}
      </div>
    </div>

    <details class="inspector-section" id="auditDetails">
      <summary class="inspector-block-label clickable">Provenance / Audit Log</summary>
      <div id="auditLogBody" class="form-stack" style="margin-top:8px">Click to load history…</div>
    </details>
  `;

  $("btnSaveFact").addEventListener("click", async () => {
    try {
      await api.patchFact(state.chatId, fid, {
        statement_en: $("edFactStmt").value.trim(),
        truth: $("edFactTruth").value,
        secrecy: $("edFactSecrecy").value,
        subjects: readCheckedPicker("edFactSubjects"),
      });
      toast("Fact saved");
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnDelFact").addEventListener("click", async () => {
    if (!confirm(`Delete fact "${fid}"?`)) return;
    try {
      await api.deleteFact(state.chatId, fid);
      toast("Fact deleted");
      closeDrawer();
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  body.querySelectorAll("[data-know-eid]").forEach((sel) => {
    sel.addEventListener("change", async () => {
      try {
        await api.upsertKnowledge(state.chatId, {
          entity_id: sel.dataset.knowEid,
          fact_id: fid,
          stance: sel.value,
          via: "studio_manual",
        });
        toast(`Updated knowledge stance -> ${sel.value}`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  const auditEl = $("auditDetails");
  let loaded = false;
  auditEl.addEventListener("toggle", () => {
    if (auditEl.open && !loaded) {
      loaded = true;
      loadProvenanceInto($("auditLogBody"), `fact:${fid}`);
    }
  });
}

function renderThreadEditor(body, node) {
  const tid = node.ref_id;
  body.innerHTML = `
    <div class="inspector-section">
      <div class="inspector-block-label">
        <span>Edit Thread / Quest</span>
        <span class="mono muted">${escapeHtml(tid)}</span>
      </div>
      <div class="form-stack">
        <div>
          <label class="form-label">Description</label>
          <textarea id="edThrText" class="field-input" rows="3">${escapeHtml(node.text_en)}</textarea>
        </div>
        <div class="field-grid">
          <div>
            <label class="form-label">Due Date / Time</label>
            <input id="edThrDue" type="text" class="field-input mono" value="${escapeHtml(node.due_ig_time)}" placeholder="+3d or YYYY-MM-DD HH:MM" />
          </div>
          <div>
            <label class="form-label">Status</label>
            <select id="edThrStatus" class="field-select">
              ${["open", "resolved", "dropped"]
                .map((s) => `<option value="${s}" ${node.status === s ? "selected" : ""}>${s}</option>`)
                .join("")}
            </select>
          </div>
        </div>
        <div>
          <label class="form-label">Entities</label>
          ${renderEntityMultiPicker("edThrEntities", node.entities)}
        </div>
        <div class="action-row">
          <button id="btnSaveThr" class="btn btn-primary btn-sm">Save Thread</button>
          <button id="btnDelThr" class="btn btn-danger btn-sm">Delete Thread</button>
        </div>
      </div>
    </div>
  `;

  $("btnSaveThr").addEventListener("click", async () => {
    try {
      await api.patchThread(state.chatId, tid, {
        text_en: $("edThrText").value.trim(),
        due_ig_time: $("edThrDue").value.trim(),
        status: $("edThrStatus").value,
        entities: readCheckedPicker("edThrEntities"),
      });
      toast("Thread updated");
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnDelThr").addEventListener("click", async () => {
    if (!confirm(`Delete thread "${tid}"?`)) return;
    try {
      await api.deleteThread(state.chatId, tid);
      toast("Thread deleted");
      closeDrawer();
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });
}

// ---------- Drawer: Edge Editor ----------
function openEdgeDrawer(edge) {
  state.selection = { kind: "edge", id: edge.id };
  graph.setSelected(null, edge.id);
  $("inspectorDrawer").classList.remove("hidden");
  $("btnFocusNode").classList.add("hidden");
  $("drawerBadge").innerHTML = `<span class="layer-sq" style="background:var(--accent);"></span>${escapeHtml(edge.type)}`;
  $("drawerTitle").textContent = edge.label || edge.id;

  const body = $("drawerBody");
  const srcNode = getNodeById(edge.source);
  const tgtNode = getNodeById(edge.target);

  if (edge.type === "relation") {
    body.innerHTML = `
      <div class="inspector-section">
        <div class="inspector-block-label">Edit Directed Relation</div>
        <div class="muted">${escapeHtml(srcNode?.label || edge.a)} → ${escapeHtml(tgtNode?.label || edge.b)}</div>
        <div class="form-stack">
          <div class="field-grid">
            <div>
              <label class="form-label">Metric</label>
              <input id="edRelMetric" type="text" class="field-input mono" value="${escapeHtml(edge.metric)}" readonly />
            </div>
            <div>
              <label class="form-label">Score (-100..100)</label>
              <input id="edRelVal" type="number" min="-100" max="100" step="1" class="field-input mono" value="${edge.value}" />
            </div>
          </div>
          <div>
            <label class="form-label">Last Reason / Note</label>
            <input id="edRelReason" type="text" class="field-input" value="${escapeHtml(edge.reason || "")}" />
          </div>
          <div class="action-row">
            <button id="btnSaveRelEdge" class="btn btn-primary btn-sm">Save Relation</button>
            <button id="btnDelRelEdge" class="btn btn-danger btn-sm">Delete Relation</button>
          </div>
        </div>
      </div>
      <div class="inspector-section">
        <div class="inspector-block-label">Endpoints</div>
        <div class="conn-list">
          <div class="conn-item" data-jump-node="${escapeHtml(edge.source)}"><span>From: ${escapeHtml(srcNode?.label || edge.source)}</span><span class="conn-rel">→</span></div>
          <div class="conn-item" data-jump-node="${escapeHtml(edge.target)}"><span>To: ${escapeHtml(tgtNode?.label || edge.target)}</span><span class="conn-rel">→</span></div>
        </div>
      </div>
    `;
    $("btnSaveRelEdge").addEventListener("click", async () => {
      try {
        await api.upsertRelation(state.chatId, {
          a: edge.a,
          b: edge.b,
          metric: edge.metric,
          value: Number($("edRelVal").value || 0),
          reason: $("edRelReason").value.trim(),
        });
        toast("Relation score updated");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
    $("btnDelRelEdge").addEventListener("click", async () => {
      try {
        await api.deleteRelation(state.chatId, edge.a, edge.b, edge.metric);
        toast("Relation deleted");
        closeDrawer();
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  } else if (edge.type === "knowledge") {
    body.innerHTML = `
      <div class="inspector-section">
        <div class="inspector-block-label">Edit Knowledge Edge</div>
        <div><b>${escapeHtml(srcNode?.label || edge.entity_id)}</b> about <b>${escapeHtml(tgtNode?.label || edge.fact_id)}</b></div>
        <div class="form-stack">
          <div>
            <label class="form-label">Stance</label>
            <select id="edKnStance" class="field-select">
              ${["knows", "suspects", "believes_false", "unaware"]
                .map((s) => `<option value="${s}" ${edge.stance === s ? "selected" : ""}>${s}</option>`)
                .join("")}
            </select>
          </div>
          <div>
            <label class="form-label">Source / Via</label>
            <input id="edKnVia" type="text" class="field-input mono" value="${escapeHtml(edge.via || "manual")}" />
          </div>
          <button id="btnSaveKnEdge" class="btn btn-primary btn-sm">Save Stance</button>
        </div>
      </div>
      <div class="inspector-section">
        <div class="inspector-block-label">Endpoints</div>
        <div class="conn-list">
          <div class="conn-item" data-jump-node="${escapeHtml(edge.source)}"><span>Entity: ${escapeHtml(srcNode?.label || edge.source)}</span><span class="conn-rel">→</span></div>
          <div class="conn-item" data-jump-node="${escapeHtml(edge.target)}"><span>Fact: ${escapeHtml(tgtNode?.label || edge.target)}</span><span class="conn-rel">→</span></div>
        </div>
      </div>
    `;
    $("btnSaveKnEdge").addEventListener("click", async () => {
      try {
        await api.upsertKnowledge(state.chatId, {
          entity_id: edge.entity_id,
          fact_id: edge.fact_id,
          stance: $("edKnStance").value,
          via: $("edKnVia").value.trim() || "studio_manual",
        });
        toast("Knowledge edge updated");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  } else {
    body.innerHTML = `
      <div class="inspector-section">
        <div class="inspector-block-label">Connection</div>
        <div>Type: <b class="mono">${escapeHtml(edge.type)}</b></div>
        ${edge.label ? `<div class="muted">Detail: ${escapeHtml(edge.label)}</div>` : ""}
        <div class="conn-list" style="margin-top:6px">
          <div class="conn-item" data-jump-node="${escapeHtml(edge.source)}"><span>Source: ${escapeHtml(srcNode?.label || edge.source)}</span><span class="conn-rel">→</span></div>
          <div class="conn-item" data-jump-node="${escapeHtml(edge.target)}"><span>Target: ${escapeHtml(tgtNode?.label || edge.target)}</span><span class="conn-rel">→</span></div>
        </div>
      </div>
    `;
  }

  body.querySelectorAll("[data-jump-node]").forEach((el) => {
    el.addEventListener("click", () => jumpToNode(el.dataset.jumpNode));
  });
  setTimeout(() => graph.resize(), 10);
}

// ---------- View 2: Timeline (Editorial Spine) ----------
function renderTimeline() {
  const listEl = $("timelineList");
  if (!state.graphData) {
    listEl.innerHTML = `<div class="empty-card inline"><h2 class="empty-heading">The chronicle is blank</h2><p class="empty-desc">Select or load a chat to inspect recorded episodes.</p></div>`;
    return;
  }
  const q = ($("timelineSearch")?.value || "").trim().toLowerCase();
  const order = $("timelineOrder")?.value || "desc";

  let eps = (state.graphData.nodes || []).filter((n) => n.group === "episode");
  if (q) {
    eps = eps.filter((ep) => {
      const hay = [
        ep.summary_en,
        ep.keywords,
        ep.ig_time,
        ep.location_id,
        ...(ep.quotes || []),
        ...(ep.entities || []).map(entityLabel),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }
  eps.sort((a, b) => (order === "asc" ? a.ord_from - b.ord_from : b.ord_from - a.ord_from));

  if (eps.length === 0) {
    listEl.innerHTML = `
      <div class="empty-card inline">
        <svg class="empty-diagram" width="48" height="40" viewBox="0 0 48 40" fill="none" stroke="currentColor" stroke-width="1.2">
          <path d="M10 4v32"/><rect x="6" y="8" width="8" height="8" fill="#181614"/><rect x="6" y="24" width="8" height="8" fill="#181614"/>
          <path d="M20 12h22M20 28h16"/>
        </svg>
        <h2 class="empty-heading">${q ? "No matching episodes" : "The chronicle is blank"}</h2>
        <p class="empty-desc">${q ? "No recorded scenes match your search query." : "Log key scenes, turning points, and in-world dates to build a searchable narrative timeline."}</p>
        <div class="empty-actions"><button class="btn btn-primary" id="btnTlEmptyAdd">+ Log Episode</button></div>
      </div>`;
    $("btnTlEmptyAdd")?.addEventListener("click", () => {
      $("createKindSelect").value = "episode";
      renderCreateForm("episode");
      showModal("createModal");
    });
    return;
  }

  listEl.innerHTML = `<div class="timeline-list">${eps
    .map(
      (ep) => `
    <article class="timeline-row">
      <div class="timeline-spine">
        <span class="timeline-chapter">ORD ${ep.ord_from} · ★${ep.importance}</span>
        <div>${escapeHtml(ep.ig_time || "Date unset")}</div>
        ${ep.location_id ? `<div style="margin-top:4px; color:var(--text-secondary);">${escapeHtml(ep.location_id)}</div>` : ""}
        <div style="margin-top:4px; text-transform:uppercase; font-size:10px;">${escapeHtml(ep.visibility)}</div>
      </div>
      <div>
        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px;">
          <h3 class="timeline-headline">${escapeHtml(ep.label)}</h3>
          <div class="action-row" style="flex-shrink:0;">
            <button class="btn btn-sm" data-tl-graph="${escapeHtml(ep.id)}">Graph</button>
            <button class="btn btn-sm btn-primary" data-tl-edit="${escapeHtml(ep.id)}">Edit</button>
            <button class="btn btn-sm btn-danger" data-tl-del="${escapeHtml(ep.ref_id)}">Del</button>
          </div>
        </div>
        <p class="timeline-summary">${escapeHtml(ep.summary_en)}</p>
        ${ep.keywords ? `<div class="muted mono" style="margin-bottom:8px;">KEYWORDS: ${escapeHtml(ep.keywords)}</div>` : ""}
        ${(ep.quotes || []).slice(0, 2).map((qt) => `<div class="quote-line">"${escapeHtml(qt)}"</div>`).join("")}
        <div class="tag-row">
          ${(ep.entities || [])
            .map((eid) => {
              const entNode = getNodeById(`entity:${eid}`);
              const color = GROUP_COLORS[entNode?.group] || "#9C9488";
              return `<button class="entity-chip clickable" data-tl-ent="${escapeHtml(eid)}"><span class="layer-sq" style="background:${color};"></span>${escapeHtml(entityLabel(eid))}${(ep.witnesses || []).includes(eid) ? " 👁" : ""}</button>`;
            })
            .join("")}
        </div>
      </div>
    </article>`
    )
    .join("")}</div>`;

  listEl.querySelectorAll("[data-tl-graph]").forEach((btn) => {
    btn.addEventListener("click", () => jumpToNode(btn.dataset.tlGraph));
  });
  listEl.querySelectorAll("[data-tl-edit]").forEach((btn) => {
    btn.addEventListener("click", () => jumpToNode(btn.dataset.tlEdit));
  });
  listEl.querySelectorAll("[data-tl-ent]").forEach((btn) => {
    btn.addEventListener("click", () => jumpToNode(`entity:${btn.dataset.tlEnt}`));
  });
  listEl.querySelectorAll("[data-tl-del]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete episode ${btn.dataset.tlDel}?`)) return;
      try {
        await api.deleteEpisode(state.chatId, btn.dataset.tlDel);
        toast("Episode deleted");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
}

// ---------- View 3: Knowledge Matrix ----------
function renderMatrixFilters() {
  const wrap = $("matrixFilterGroup");
  if (!wrap) return;
  wrap.innerHTML = MATRIX_STATUS_META.map((m) => {
    const active = state.matrixFilters.has(m.key);
    return `<button class="status-toggle ${active ? "active" : "dimmed"}" data-mx-filter="${m.key}">
      <span class="layer-sq" style="background:${m.color};"></span>${escapeHtml(m.label)}
    </button>`;
  }).join("");

  wrap.querySelectorAll("[data-mx-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.mxFilter;
      if (state.matrixFilters.has(k)) state.matrixFilters.delete(k);
      else state.matrixFilters.add(k);
      renderMatrixFilters();
      renderMatrix();
    });
  });
}

function renderMatrix() {
  const wrap = $("matrixTableWrap");
  if (!state.graphData) {
    wrap.innerHTML = `<div class="empty-card inline"><p class="empty-desc">No chat loaded.</p></div>`;
    return;
  }
  const q = ($("matrixSearch")?.value || "").trim().toLowerCase();
  const actors = getEntityNodes().filter((e) => e.group === "npc" || e.group === "user");
  let facts = (state.graphData.nodes || []).filter((n) => n.group === "fact");
  if (q) {
    facts = facts.filter((f) => f.statement_en.toLowerCase().includes(q));
  }

  if (facts.length === 0) {
    wrap.innerHTML = `
      <div class="empty-card inline">
        <svg class="empty-diagram" width="48" height="40" viewBox="0 0 48 40" fill="none" stroke="currentColor" stroke-width="1.2">
          <rect x="4" y="4" width="40" height="32"/><path d="M4 15h40M4 26h40M18 4v32M31 4v32"/>
        </svg>
        <h2 class="empty-heading">No secrets tracked yet</h2>
        <p class="empty-desc">Use the Knowledge Matrix to track dramatic irony — who knows a secret, who suspects it, and who believes a lie.</p>
        <div class="empty-actions"><button class="btn btn-primary" id="btnMxEmptyAdd">+ Add Fact / Secret</button></div>
      </div>`;
    $("btnMxEmptyAdd")?.addEventListener("click", () => {
      $("createKindSelect").value = "fact";
      renderCreateForm("fact");
      showModal("createModal");
    });
    return;
  }

  const headCols = actors
    .map((a) => `<th style="text-align:center;"><span class="clickable" data-mx-ent="entity:${escapeHtml(a.ref_id)}">${escapeHtml(a.label)}</span></th>`)
    .join("");

  const rowsHtml = facts
    .map((f) => {
      const cells = actors
        .map((a) => {
          const cur = f.stances?.[a.ref_id]?.stance || "";
          const dimmed = cur && !state.matrixFilters.has(cur) ? "opacity:0.25;" : "";
          return `
          <td style="text-align:center;">
            <select class="stance-select val-${escapeHtml(cur)}" style="${dimmed}" data-mx-fid="${escapeHtml(f.ref_id)}" data-mx-eid="${escapeHtml(a.ref_id)}">
              <option value="" disabled ${cur === "" ? "selected" : ""}>— unset —</option>
              ${["knows", "suspects", "believes_false", "unaware"]
                .map((st) => `<option value="${st}" ${cur === st ? "selected" : ""}>${st}</option>`)
                .join("")}
            </select>
          </td>`;
        })
        .join("");

      return `
      <tr>
        <td style="min-width:290px;">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
            <div>
              <div class="fact-title">${escapeHtml(f.statement_en)}</div>
              <span class="sensitivity-tag ${f.secrecy === "secret" ? "secret" : ""}">${escapeHtml(f.secrecy)} · ${escapeHtml(f.truth)}</span>
            </div>
            <button class="btn btn-sm" data-mx-edit="${escapeHtml(f.id)}">Edit</button>
          </div>
        </td>
        ${cells}
      </tr>`;
    })
    .join("");

  wrap.innerHTML = `
    <div class="matrix-wrap">
      <table class="matrix-table">
        <thead><tr><th style="min-width:290px;">Fact / Secret</th>${headCols}</tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
    <div style="margin-top:10px; font-family:var(--font-mono); font-size:11px; color:var(--text-muted); display:flex; justify-content:space-between;">
      <span>Select any cell to update character knowledge state directly.</span>
      <span>${facts.length} RECORDS</span>
    </div>
  `;

  wrap.querySelectorAll("[data-mx-edit]").forEach((b) => {
    b.addEventListener("click", () => jumpToNode(b.dataset.mxEdit));
  });
  wrap.querySelectorAll("[data-mx-ent]").forEach((s) => {
    s.addEventListener("click", () => jumpToNode(s.dataset.mxEnt));
  });
  wrap.querySelectorAll("[data-mx-fid]").forEach((sel) => {
    sel.addEventListener("change", async () => {
      try {
        await api.upsertKnowledge(state.chatId, {
          entity_id: sel.dataset.mxEid,
          fact_id: sel.dataset.mxFid,
          stance: sel.value,
          via: "matrix",
        });
        toast(`${entityLabel(sel.dataset.mxEid)} → ${sel.value}`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
}

// ---------- View 4: Review & Trackers ----------
function renderReviewAndTrackers() {
  const revEl = $("reviewQueueList");
  const trkEl = $("trackersSection");

  if (!state.reviewItems || state.reviewItems.length === 0) {
    revEl.innerHTML = `
      <div class="empty-card inline" style="margin:auto;">
        <h3 class="empty-heading">All clear — no contradictions detected</h3>
        <p class="empty-desc">Visual hard locks, character knowledge, and timeline continuity are currently in sync.</p>
      </div>`;
  } else {
    revEl.innerHTML = state.reviewItems
      .map((item) => {
        const isConflict = String(item.review_reason || "").includes("contradiction");
        const curStr = item.current_value ? JSON.stringify(item.current_value) : "(none)";
        const propStr = JSON.stringify(item.payload);
        return `
      <div class="review-card">
        <div class="review-meta">
          <span class="review-type ${isConflict ? "conflict" : ""}">${escapeHtml(item.review_reason || item.op_type)}</span>
          <span class="mono muted">#${item.op_id} · ord ${item.ord}</span>
        </div>
        <h4 class="review-title">${escapeHtml(item.op_type)} — <span class="mono" style="font-size:13px">${escapeHtml(item.target)}</span></h4>
        <div class="diff-box">
          <div class="diff-old">− ${escapeHtml(curStr)}</div>
          <div class="diff-new">+ ${escapeHtml(propStr)}</div>
        </div>
        ${item.evidence_quote ? `<div class="quote-line">"${escapeHtml(item.evidence_quote)}"</div>` : ""}
        <div class="action-row">
          <button class="btn btn-primary btn-sm" data-rev-app="${item.op_id}">Approve</button>
          <button class="btn btn-sm" data-rev-rej="${item.op_id}">Reject</button>
        </div>
      </div>`;
      })
      .join("");

    revEl.querySelectorAll("[data-rev-app]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api.approveReview(state.chatId, Number(b.dataset.revApp));
          toast(`Approved op #${b.dataset.revApp}`);
          await loadChatData(true);
        } catch (err) {
          toast(err.message, "err");
        }
      });
    });
    revEl.querySelectorAll("[data-rev-rej]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api.rejectReview(state.chatId, Number(b.dataset.revRej));
          toast(`Rejected op #${b.dataset.revRej}`);
          await loadChatData(true);
        } catch (err) {
          toast(err.message, "err");
        }
      });
    });
  }

  const snap = state.trackersData;
  if (!snap) {
    trkEl.innerHTML = `<div class="empty-card inline" style="margin:auto;"><p class="empty-desc">No trackers loaded.</p></div>`;
    return;
  }

  const derivedHtml = (snap.derived || [])
    .map(
      (d) => `
      <div class="tracker-card">
        <div class="tracker-head">
          <span class="tracker-name">${escapeHtml(d.key)}</span>
          <span class="entity-chip mono">${escapeHtml(d.label)}</span>
        </div>
      </div>`
    )
    .join("");

  const rawRows = (snap.trackers || [])
    .filter((t) => t.key !== "clock")
    .map(
      (t) => `
    <div class="tracker-card">
      <div class="tracker-head"><span class="tracker-name">${escapeHtml(t.key)}</span></div>
      <textarea class="field-input mono trk-val" rows="2">${escapeHtml(typeof t.value === "string" ? t.value : JSON.stringify(t.value))}</textarea>
      <div class="action-row">
        <button class="btn btn-sm btn-primary trk-save" data-trk-key="${escapeHtml(t.key)}">Save</button>
        <button class="btn btn-sm btn-danger trk-del" data-trk-key="${escapeHtml(t.key)}">Delete</button>
      </div>
    </div>`
    )
    .join("");

  trkEl.innerHTML = `
    <div class="clock-widget">
      <div>
        <div class="inspector-block-label" style="margin-bottom:4px;">In-World Calendar</div>
        <div class="clock-readout">${escapeHtml(snap.clock?.formatted || "Clock unset")}</div>
        <div class="clock-sub mono">ISO: ${escapeHtml(snap.clock?.iso_ig || "unset")}</div>
      </div>
      <button id="btnInlineClockEdit" class="btn btn-sm">Override Clock</button>
    </div>
    ${derivedHtml}
    ${rawRows || `<div class="tracker-card muted">No extra trackers (loc.*, preg.*, cycle.*, scene) yet.</div>`}
    <div class="tracker-card">
      <div class="tracker-head">
        <span class="tracker-name">Chronicle Token Usage</span>
        <button id="btnOpenUsageFromTrackers" class="btn btn-sm">View Breakdown</button>
      </div>
      ${(() => {
        const u = state.usageData;
        const t = u?.total || {};
        const tot = Number(t.total_tokens || 0);
        if (!tot) {
          return `<div class="muted">No Chronicle LLM calls recorded for this chat yet (excludes main RP chat).</div>`;
        }
        return `<div class="mono" style="font-size:12px;">${tot.toLocaleString("en-US")} total tokens · in ${Number(t.prompt_tokens || 0).toLocaleString("en-US")} / out ${Number(t.completion_tokens || 0).toLocaleString("en-US")} · ${t.llm_calls || 0} calls (~${Math.round(Number(t.avg_tokens_per_message || 0)).toLocaleString("en-US")}/msg)</div>`;
      })()}
    </div>
    <div class="tracker-card">
      <div class="inspector-block-label">+ Add / Update Tracker</div>
      <div class="form-stack">
        <input id="newTrkKey" type="text" class="field-input mono" placeholder="e.g. loc.npc_elena, preg.npc_clara, weather" />
        <input id="newTrkVal" type="text" class="field-input mono" placeholder='String or JSON e.g. {"conception":"742-10-25 00:00"}' />
        <button id="btnAddTrk" class="btn btn-sm btn-primary">Save Tracker</button>
      </div>
    </div>
  `;

  $("btnInlineClockEdit")?.addEventListener("click", openClockModal);
  $("btnOpenUsageFromTrackers")?.addEventListener("click", () => void openUsageModal());

  trkEl.querySelectorAll(".trk-save").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const raw = btn.closest(".tracker-card").querySelector(".trk-val").value.trim();
      let val = raw;
      try {
        if ((raw.startsWith("{") && raw.endsWith("}")) || (raw.startsWith("[") && raw.endsWith("]"))) {
          val = JSON.parse(raw);
        }
      } catch (_) {}
      try {
        await api.upsertTracker(state.chatId, btn.dataset.trkKey, { value: val });
        toast(`Saved tracker ${btn.dataset.trkKey}`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  trkEl.querySelectorAll(".trk-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api.deleteTracker(state.chatId, btn.dataset.trkKey);
        toast(`Deleted tracker ${btn.dataset.trkKey}`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  $("btnAddTrk")?.addEventListener("click", async () => {
    const key = $("newTrkKey").value.trim();
    const raw = $("newTrkVal").value.trim();
    if (!key) return;
    let val = raw;
    try {
      if ((raw.startsWith("{") && raw.endsWith("}")) || (raw.startsWith("[") && raw.endsWith("]"))) {
        val = JSON.parse(raw);
      }
    } catch (_) {}
    try {
      await api.upsertTracker(state.chatId, key, { value: val });
      toast(`Saved tracker ${key}`);
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });
}

// ---------- Modals ----------
function openAuthModal(errMsg = "") {
  const { baseUrl, token } = getAuthConfig();
  $("authBaseUrl").value = baseUrl;
  $("authToken").value = token;
  const errEl = $("authError");
  if (errMsg) {
    errEl.textContent = errMsg;
    errEl.classList.remove("hidden");
  } else {
    errEl.classList.add("hidden");
  }
  showModal("authModal");
}

function renderCreateForm(type) {
  const wrap = $("createFormFields");
  if (type === "entity") {
    wrap.innerHTML = `
      <div><label class="form-label">Name</label><input id="crName" type="text" class="field-input" placeholder="e.g. Elena Vance" /></div>
      <div><label class="form-label">Kind</label>
        <select id="crKind" class="field-select">
          <option value="npc">npc</option><option value="location">location</option>
          <option value="faction">faction</option><option value="item">item</option><option value="user">user</option>
        </select>
      </div>
      <div><label class="form-label">Aliases (comma-separated)</label><input id="crAliases" type="text" class="field-input" placeholder="Elena, Lady Elena" /></div>
      <div><label class="form-label">Visual Summary (optional, hard lock)</label><input id="crVis" type="text" class="field-input" placeholder="dark brown eyes, black hair..." /></div>
    `;
  } else if (type === "episode") {
    wrap.innerHTML = `
      <div><label class="form-label">Summary (EN)</label><textarea id="crEpSum" class="field-input" rows="3"></textarea></div>
      <div class="field-grid">
        <div><label class="form-label">In-Game Time</label><input id="crEpTime" type="text" class="field-input mono" placeholder="YYYY-MM-DD HH:MM" /></div>
        <div><label class="form-label">Location</label><input id="crEpLoc" type="text" class="field-input" /></div>
      </div>
      <div><label class="form-label">Keywords (comma-separated)</label><input id="crEpKw" type="text" class="field-input" /></div>
      <div><label class="form-label">Entities</label>${renderEntityMultiPicker("crEpEnts", [])}</div>
    `;
  } else if (type === "fact") {
    wrap.innerHTML = `
      <div><label class="form-label">Statement</label><textarea id="crFactStmt" class="field-input" rows="3"></textarea></div>
      <div class="field-grid">
        <div><label class="form-label">Truth</label><select id="crFactTruth" class="field-select"><option value="true">true</option><option value="false">false</option><option value="unknown">unknown</option></select></div>
        <div><label class="form-label">Secrecy</label><select id="crFactSec" class="field-select"><option value="secret">secret</option><option value="restricted">restricted</option><option value="public">public</option></select></div>
      </div>
      <div><label class="form-label">Who Knows Initially</label>${renderEntityMultiPicker("crFactKnowers", [])}</div>
    `;
  } else if (type === "thread") {
    wrap.innerHTML = `
      <div><label class="form-label">Thread / Quest</label><textarea id="crThrText" class="field-input" rows="2"></textarea></div>
      <div><label class="form-label">Due Time (e.g. +3d or YYYY-MM-DD HH:MM)</label><input id="crThrDue" type="text" class="field-input mono" /></div>
      <div><label class="form-label">Entities</label>${renderEntityMultiPicker("crThrEnts", [])}</div>
    `;
  }
}

async function submitCreateModal() {
  if (!state.chatId) return toast("Select a chat first", "err");
  const type = $("createKindSelect").value;
  try {
    if (type === "entity") {
      const name = $("crName").value.trim();
      if (!name) return;
      const vis = $("crVis").value.trim();
      const fields = vis ? { "visual.summary": { value: vis, lock: "hard", layer: "base" } } : {};
      await api.createEntity(state.chatId, {
        canonical_name: name,
        kind: $("crKind").value,
        aliases: $("crAliases").value.split(",").map((s) => s.trim()).filter(Boolean),
        fields,
      });
    } else if (type === "episode") {
      const sum = $("crEpSum").value.trim();
      if (!sum) return;
      const ents = readCheckedPicker("crEpEnts");
      await api.createEpisode(state.chatId, {
        summary_en: sum,
        ig_time: $("crEpTime").value.trim(),
        location_id: $("crEpLoc").value.trim(),
        keywords: $("crEpKw").value.trim(),
        entities: ents,
        witnesses: ents,
      });
    } else if (type === "fact") {
      const stmt = $("crFactStmt").value.trim();
      if (!stmt) return;
      await api.createFact(state.chatId, {
        statement_en: stmt,
        truth: $("crFactTruth").value,
        secrecy: $("crFactSec").value,
        knowers: readCheckedPicker("crFactKnowers"),
      });
    } else if (type === "thread") {
      const txt = $("crThrText").value.trim();
      if (!txt) return;
      await api.createThread(state.chatId, {
        text_en: txt,
        due_ig_time: $("crThrDue").value.trim(),
        entities: readCheckedPicker("crThrEnts"),
      });
    }
    hideModal("createModal");
    toast(`Created ${type}`);
    await loadChatData(true);
  } catch (err) {
    toast(err.message, "err");
  }
}

async function openClockModal() {
  if (!state.chatId) return;
  try {
    const cal = await api.getCalendar(state.chatId);
    const snap = await api.getTrackers(state.chatId);
    const iso = snap.clock?.iso_ig || "";
    $("clockModalBody").innerHTML = `
      <div class="inspector-section">
        <div class="inspector-block-label">Manual Clock Override (Allowed Even Backwards)</div>
        <div class="muted">Current: <b class="mono" style="color:var(--text-primary)">${escapeHtml(snap.clock?.formatted || "Unset")}</b></div>
        <label class="form-label">New In-Game Date &amp; Time (YYYY-MM-DD HH:MM or Month D, YYYY HH:MM)</label>
        <div class="inline-row">
          <input id="mcIgTime" type="text" class="field-input mono" value="${escapeHtml(iso)}" placeholder="YYYY-MM-DD HH:MM" />
          <button id="btnMcSaveClock" class="btn btn-primary btn-sm">Set Clock</button>
        </div>
      </div>

      <div class="inspector-section">
        <div class="inspector-block-label">Per-Chat Calendar Configuration</div>
        <div class="field-grid">
          <div><label class="form-label">Calendar Name</label><input id="mcCalName" type="text" class="field-input" value="${escapeHtml(cal.name)}" /></div>
          <div><label class="form-label">Era Suffix</label><input id="mcCalEra" type="text" class="field-input" value="${escapeHtml(cal.era_suffix)}" /></div>
          <div><label class="form-label">Anchor Year</label><input id="mcAnchorY" type="number" class="field-input mono" value="${cal.anchor.year}" /></div>
          <div><label class="form-label">Anchor Month (1-${cal.months.length})</label><input id="mcAnchorM" type="number" min="1" max="${cal.months.length}" class="field-input mono" value="${cal.anchor.month}" /></div>
          <div><label class="form-label">Anchor Day</label><input id="mcAnchorD" type="number" min="1" class="field-input mono" value="${cal.anchor.day}" /></div>
          <div><label class="form-label">Anchor Day Index (Day N)</label><input id="mcAnchorIdx" type="number" class="field-input mono" value="${cal.anchor.day_index}" /></div>
        </div>
        <div class="field-grid">
          <div>
            <label class="form-label">Anchor Weekday</label>
            <select id="mcAnchorWd" class="field-select">
              ${(cal.weekdays || []).map((w) => `<option value="${escapeHtml(w)}" ${w === cal.anchor.weekday ? "selected" : ""}>${escapeHtml(w)}</option>`).join("")}
            </select>
          </div>
          <div>
            <label class="form-label">Leap Rule</label>
            <select id="mcLeap" class="field-select">
              <option value="none" ${cal.leap_rule === "none" ? "selected" : ""}>none</option>
              <option value="gregorian" ${cal.leap_rule === "gregorian" ? "selected" : ""}>gregorian</option>
            </select>
          </div>
        </div>
        <div>
          <button id="btnMcSaveCal" class="btn btn-primary btn-sm">Save Calendar Config</button>
        </div>
      </div>
    `;

    $("btnMcSaveClock").addEventListener("click", async () => {
      try {
        await api.upsertTracker(state.chatId, "clock", { ig_time: $("mcIgTime").value.trim() });
        toast("World clock updated");
        hideModal("clockModal");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    $("btnMcSaveCal").addEventListener("click", async () => {
      try {
        const updated = {
          ...cal,
          name: $("mcCalName").value.trim() || cal.name,
          era_suffix: $("mcCalEra").value.trim(),
          leap_rule: $("mcLeap").value,
          anchor: {
            year: Number($("mcAnchorY").value),
            month: Number($("mcAnchorM").value),
            day: Number($("mcAnchorD").value),
            weekday: $("mcAnchorWd").value,
            day_index: Number($("mcAnchorIdx").value),
          },
        };
        await api.updateCalendar(state.chatId, updated);
        toast("Calendar config saved");
        hideModal("clockModal");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });

    showModal("clockModal");
  } catch (err) {
    toast(err.message, "err");
  }
}

function renderUsageModalBody(u) {
  const body = $("usageModalBody");
  if (!body) return;
  const t = u?.total || {};
  const totalTok = Number(t.total_tokens || 0);
  const promptTok = Number(t.prompt_tokens || 0);
  const compTok = Number(t.completion_tokens || 0);
  const calls = Number(t.llm_calls || 0);
  const measuredCalls = Number(t.measured_calls || 0);
  const estCalls = Number(t.estimated_calls || 0);
  const avgMsg = Number(t.avg_tokens_per_message || 0);
  const activeMsgs = Number(u?.active_messages || 0);
  const untracked = Number(u?.untracked_done_jobs || 0);

  let modeLabel = "NO CALLS";
  let modeCls = "est";
  if (measuredCalls > 0 && estCalls > 0) {
    modeLabel = "MIXED (MEASURED + EST)";
    modeCls = "exact";
  } else if (measuredCalls > 0) {
    modeLabel = "EXACT MEASURED";
    modeCls = "exact";
  } else if (estCalls > 0) {
    modeLabel = "HISTORICAL ESTIMATE";
    modeCls = "est";
  }

  const fmt = (n) => Number(n || 0).toLocaleString("en-US");
  const bySource = Array.isArray(u?.by_source) ? u.by_source : [];
  const byModel = Array.isArray(u?.by_model) ? u.by_model : [];
  const recent = Array.isArray(u?.recent) ? u.recent : [];

  body.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
      <div class="muted">Tracks <b>Chronicle LLM overhead only</b> (background extraction, card seeding, Archivist Agent). Main SillyTavern RP chat tokens are excluded.</div>
      <span class="usage-tag ${modeCls}">${modeLabel}</span>
    </div>

    ${
      untracked > 0
        ? `<div class="kv-box" style="display:flex; justify-content:space-between; align-items:center; gap:10px;">
            <span>Found <b>${untracked}</b> completed extraction job(s) created before token tracking.</span>
            <button id="btnBackfillUsageNow" class="btn btn-primary btn-sm">Estimate Historical Jobs</button>
          </div>`
        : ""
    }

    <div class="usage-kpi-grid">
      <div class="usage-kpi">
        <div class="usage-kpi-lbl">Total Tokens</div>
        <div class="usage-kpi-val">${fmt(totalTok)}</div>
        <div class="muted">${fmt(t.measured_tokens)} exact · ${fmt(t.estimated_tokens)} est</div>
      </div>
      <div class="usage-kpi">
        <div class="usage-kpi-lbl">Input (Prompt)</div>
        <div class="usage-kpi-val">${fmt(promptTok)}</div>
        <div class="muted">${totalTok > 0 ? `${Math.round((promptTok / totalTok) * 100)}%` : "0%"}</div>
      </div>
      <div class="usage-kpi">
        <div class="usage-kpi-lbl">Output (Completion)</div>
        <div class="usage-kpi-val">${fmt(compTok)}</div>
        <div class="muted">${totalTok > 0 ? `${Math.round((compTok / totalTok) * 100)}%` : "0%"}</div>
      </div>
      <div class="usage-kpi">
        <div class="usage-kpi-lbl">LLM Calls</div>
        <div class="usage-kpi-val">${fmt(calls)}</div>
        <div class="muted">${measuredCalls} exact · ${estCalls} est</div>
      </div>
      <div class="usage-kpi">
        <div class="usage-kpi-lbl">Avg / Message</div>
        <div class="usage-kpi-val">${activeMsgs > 0 ? fmt(Math.round(avgMsg)) : "—"}</div>
        <div class="muted">${fmt(activeMsgs)} active msgs</div>
      </div>
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Breakdown by Source</div>
      ${
        bySource.length
          ? `<table class="usage-table">
              <thead><tr><th>Source</th><th>Calls</th><th>Input</th><th>Output</th><th>Total</th></tr></thead>
              <tbody>${bySource
                .map(
                  (s) =>
                    `<tr><td>${escapeHtml(s.label || s.source)}</td><td class="mono">${fmt(s.llm_calls)}</td><td class="mono">${fmt(s.prompt_tokens)}</td><td class="mono">${fmt(s.completion_tokens)}</td><td class="mono"><b>${fmt(s.total_tokens)}</b></td></tr>`
                )
                .join("")}</tbody>
            </table>`
          : `<div class="muted">No Chronicle LLM calls recorded yet.</div>`
      }
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Breakdown by Model</div>
      ${
        byModel.length
          ? `<table class="usage-table">
              <thead><tr><th>Model</th><th>Calls</th><th>Input</th><th>Output</th><th>Total</th></tr></thead>
              <tbody>${byModel
                .map(
                  (m) =>
                    `<tr><td class="mono">${escapeHtml(m.model)}</td><td class="mono">${fmt(m.llm_calls)}</td><td class="mono">${fmt(m.prompt_tokens)}</td><td class="mono">${fmt(m.completion_tokens)}</td><td class="mono"><b>${fmt(m.total_tokens)}</b></td></tr>`
                )
                .join("")}</tbody>
            </table>`
          : `<div class="muted">No model telemetry yet.</div>`
      }
    </div>

    <div class="inspector-section">
      <div class="inspector-block-label">Recent Chronicle Calls (${recent.length})</div>
      ${
        recent.length
          ? `<table class="usage-table">
              <thead><tr><th>Time (UTC)</th><th>Source</th><th>Model</th><th>In / Out</th><th>Total</th><th>Type</th></tr></thead>
              <tbody>${recent
                .map(
                  (r) =>
                    `<tr><td class="mono">${escapeHtml(String(r.created_at || "").replace("T", " ").slice(0, 19))}</td><td>${escapeHtml(r.label || r.source)}</td><td class="mono">${escapeHtml(r.model || "—")}</td><td class="mono">${fmt(r.prompt_tokens)} / ${fmt(r.completion_tokens)}</td><td class="mono"><b>${fmt(r.total_tokens)}</b></td><td><span class="usage-tag ${r.estimated ? "est" : "exact"}">${r.estimated ? "est" : "exact"}</span></td></tr>`
                )
                .join("")}</tbody>
            </table>`
          : `<div class="muted">No calls recorded yet.</div>`
      }
    </div>
  `;

  $("btnBackfillUsageNow")?.addEventListener("click", async (ev) => {
    const b = ev.currentTarget;
    b.disabled = true;
    b.textContent = "Estimating…";
    try {
      const res = await api.backfillUsage(state.chatId);
      state.usageData = res.usage;
      updateUsagePill();
      renderUsageModalBody(state.usageData);
      renderReviewAndTrackers();
      toast(`Estimated ${res.backfilled_jobs ?? 0} historical job(s)`);
    } catch (err) {
      toast(err.message, "err");
      b.disabled = false;
      b.textContent = "Estimate Historical Jobs";
    }
  });
}

async function openUsageModal() {
  if (!state.chatId) {
    return toast("Select a chat first", "err");
  }
  try {
    const data = await api.getUsage(state.chatId);
    state.usageData = data;
    updateUsagePill();
    renderUsageModalBody(data);
    showModal("usageModal");
  } catch (err) {
    toast(err.message, "err");
  }
}

function openMergeModal(sourceEid, sourceName) {
  state.mergeSourceId = sourceEid;
  const targets = getEntityNodes().filter((e) => e.ref_id !== sourceEid);
  if (targets.length === 0) {
    return toast("Need at least one other entity to merge into", "err");
  }
  $("mergeModalBody").innerHTML = `
    <div>Merging duplicate <b>${escapeHtml(sourceName)}</b> (<span class="mono">${escapeHtml(sourceEid)}</span>) into canonical entity:</div>
    <select id="mergeTargetSelect" class="field-select">
      ${targets.map((t) => `<option value="${escapeHtml(t.ref_id)}">${escapeHtml(t.label)} (${escapeHtml(t.ref_id)})</option>`).join("")}
    </select>
    <div class="muted">All aliases, non-conflicting fields, episodes, facts, knowledge stances, relations, and threads will transfer to the target, and the duplicate entity will be deleted (event-sourced).</div>
  `;
  showModal("mergeModal");
}

function openDeleteChatModal() {
  if (!state.chatId) return;
  const chatObj = state.chats.find((c) => c.chat_id === state.chatId);
  const title = chatObj?.st_chat_file || chatObj?.narrator_name || state.chatId;
  const entCount = chatObj?.counts?.entities ?? state.graphData?.stats?.entities ?? 0;
  const epCount = chatObj?.counts?.episodes ?? state.graphData?.stats?.episodes ?? 0;
  $("deleteChatModalBody").innerHTML = `
    <div>Permanently delete Chronicle memory database for:</div>
    <div class="kv-box">
      <div><b>${escapeHtml(title)}</b></div>
      <div class="mono muted">chat_id: ${escapeHtml(state.chatId)} · ${entCount} entities · ${epCount} episodes</div>
    </div>
    <div class="error-box">This only removes Chronicle memory data on the server (your local SillyTavern/TauriTavern chat files remain untouched). This action cannot be undone.</div>
  `;
  showModal("deleteChatModal");
}

// ---------- Smart Live Auto-Refresh ----------
function isUserEditing() {
  if (document.querySelector(".modal-scrim:not(.hidden)")) return true;
  if (graph.pointer?.down) return true;
  const el = document.activeElement;
  if (!el) return false;
  const tag = el.tagName;
  if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") return false;
  return Boolean(
    el.closest("#inspectorDrawer") ||
      el.closest("#agentDrawer") ||
      el.closest("#view-review") ||
      el.closest("#view-power")
  );
}

function updateLiveUi() {
  const btn = $("btnLiveToggle");
  const lbl = $("liveLabel");
  if (!btn || !lbl) return;
  btn.classList.toggle("active", state.live.enabled);
  btn.classList.toggle("has-update", state.live.pendingUpdate);
  if (state.live.pendingUpdate) {
    lbl.textContent = "Update ↻";
    btn.title = "New Chronicle data available — click to reload now";
  } else if (state.live.enabled) {
    lbl.textContent = "Live";
    btn.title = "Auto-refresh active (checks every 4s) — click to pause";
  } else {
    lbl.textContent = "Paused";
    btn.title = "Auto-refresh paused — click to resume";
  }
}

async function syncRevisionBaseline() {
  try {
    const rev = await api.getRevision(state.chatId || "");
    state.live.lastChatsSig = rev.chats_sig || "";
    state.live.lastChatRev = rev.chat_rev || "";
    state.live.pendingUpdate = false;
    updateLiveUi();
  } catch (_) {}
}

async function applyLiveRefreshNow(prevChatsSig = state.live.lastChatsSig, nextRev = null) {
  const prevCount = state.graphData?.nodes?.length || 0;
  const rev = nextRev || (await api.getRevision(state.chatId || ""));
  if (rev.chats_sig !== prevChatsSig || !state.chatId) {
    await refreshChatList();
  }
  await loadChatData(true, true);
  state.live.lastChatsSig = rev.chats_sig || "";
  state.live.lastChatRev = rev.chat_rev || "";
  state.live.pendingUpdate = false;
  updateLiveUi();
  const nextCount = state.graphData?.nodes?.length || 0;
  const diff = nextCount - prevCount;
  toast(diff > 0 ? `Live sync updated (+${diff} nodes)` : "Live sync updated");
}

async function pollLiveRevision() {
  if (!state.live.enabled || document.hidden || state.tt.active || state.live.inFlight) return;
  state.live.inFlight = true;
  try {
    const rev = await api.getRevision(state.chatId || "");
    if (!state.live.lastChatsSig) {
      state.live.lastChatsSig = rev.chats_sig || "";
      state.live.lastChatRev = rev.chat_rev || "";
      return;
    }
    const changed =
      rev.chats_sig !== state.live.lastChatsSig || rev.chat_rev !== state.live.lastChatRev;
    if (!changed) return;

    if (isUserEditing()) {
      state.live.pendingUpdate = true;
      updateLiveUi();
      return;
    }
    await applyLiveRefreshNow(state.live.lastChatsSig, rev);
  } catch (_) {
    // Silent during transient offline or 401 before Auth modal is filled
  } finally {
    state.live.inFlight = false;
  }
}

function startLivePolling() {
  if (state.live.timer) clearInterval(state.live.timer);
  state.live.timer = setInterval(() => {
    void pollLiveRevision();
  }, 4000);
}

function formatConsolidationProse(raw) {
  const txt = String(raw || "").trim();
  if (!txt) return "";
  if (txt.includes(" | ")) {
    return txt
      .split(/\s*\|\s*/)
      .filter(Boolean)
      .map((s) => `• ${s}`)
      .join("\n");
  }
  return txt;
}

function renderConsolidationNodeHtml(c, badge, { arcById, parentSagaTitle = "", forceOpen = false } = {}) {
  const cid = String(c.consolidation_id);
  const isOpen = forceOpen || state.consUi.expandedIds.has(cid);
  const childIds = Array.isArray(c.child_ids) ? c.child_ids : [];
  const rangeStr = `ord ${c.ord_from}–${c.ord_to}`;
  const countLbl =
    badge === "SAGA"
      ? `${childIds.length} arc${childIds.length === 1 ? "" : "s"} · ${rangeStr}`
      : `${childIds.length} ep · ${rangeStr}`;
  const timeRange =
    c.ig_time_from || c.ig_time_to
      ? `${c.ig_time_from || "?"} → ${c.ig_time_to || "?"}`
      : rangeStr;

  const entChips = (c.entities || [])
    .slice(0, 8)
    .map(
      (eid) =>
        `<button type="button" class="cons-ent-chip" data-cons-jump="entity:${escapeHtml(eid)}" title="Focus in Graph">${escapeHtml(entityLabel(eid))}</button>`
    )
    .join("");
  const kwPills = String(c.keywords || "")
    .split(",")
    .map((k) => k.trim())
    .filter(Boolean)
    .slice(0, 8)
    .map((k) => `<span class="cons-kw-pill">${escapeHtml(k)}</span>`)
    .join("");

  let childrenHtml = "";
  if (badge === "SAGA" && arcById) {
    const childArcs = childIds.map((aid) => arcById.get(aid)).filter(Boolean);
    if (childArcs.length > 0) {
      childrenHtml = `<div class="cons-children">${childArcs
        .map((a) => renderConsolidationNodeHtml(a, "ARC", { forceOpen }))
        .join("")}</div>`;
    }
  }

  return `
    <details class="cons-node ${badge === "SAGA" ? "cons-saga" : "cons-arc"}" data-cons-id="${escapeHtml(cid)}" ${isOpen ? "open" : ""}>
      <summary class="cons-summary" title="${escapeHtml(c.title)} (${escapeHtml(timeRange)})">
        <span class="cons-caret">▶</span>
        <span class="cons-badge ${badge === "SAGA" ? "cons-badge-saga" : "cons-badge-arc"}">${badge}</span>
        <span class="cons-title">${escapeHtml(c.title)}</span>
        ${parentSagaTitle ? `<span class="cons-kw-pill">${escapeHtml(parentSagaTitle)}</span>` : ""}
        <span class="cons-meta">${escapeHtml(countLbl)}</span>
        <button type="button" class="btn btn-danger cons-del-btn" data-del-cons="${escapeHtml(cid)}" title="Delete ${badge}">Del</button>
      </summary>
      <div class="cons-body">
        <div class="cons-prose">${escapeHtml(formatConsolidationProse(c.summary_en))}</div>
        ${entChips || kwPills ? `<div class="cons-chip-row">${entChips}${kwPills}</div>` : ""}
      </div>
      ${childrenHtml}
    </details>
  `;
}

function renderConsolidationList() {
  const listEl = $("consTreeScroll");
  if (!listEl) return;
  const cd = state.consolidationsData || { arcs: [], sagas: [], uncovered_episodes: 0, uncovered_arcs: 0 };
  const sagas = [...(cd.sagas || [])];
  const arcs = [...(cd.arcs || [])];
  const sortFn =
    state.consUi.sort === "asc"
      ? (a, b) => Number(a.ord_from || 0) - Number(b.ord_from || 0)
      : (a, b) => Number(b.ord_from || 0) - Number(a.ord_from || 0);
  sagas.sort(sortFn);
  arcs.sort(sortFn);

  const arcById = new Map(arcs.map((a) => [a.consolidation_id, a]));
  const coveredArcIds = new Set();
  const arcToSagaTitle = new Map();
  for (const s of sagas) {
    const shortTitle = String(s.title || "Saga").split(":")[0];
    for (const aid of s.child_ids || []) {
      coveredArcIds.add(aid);
      arcToSagaTitle.set(aid, shortTitle);
    }
  }

  const q = state.consUi.query.trim().toLowerCase();
  const hasSearch = Boolean(q);
  const itemMatches = (c) => {
    if (!q) return true;
    const entTxt = (c.entities || []).map((eid) => `${eid} ${entityLabel(eid)}`).join(" ");
    return `${c.title || ""} ${c.summary_en || ""} ${c.keywords || ""} ${entTxt}`
      .toLowerCase()
      .includes(q);
  };

  let html = "";
  const mode = state.consUi.mode || "tree";
  if (sagas.length === 0 && arcs.length === 0) {
    html = `<div class="muted" style="padding:8px 2px;">No Arcs or Sagas yet. Click "Consolidate Now" once enough episodes exist.</div>`;
  } else if (mode === "tree") {
    const matchedSagas = sagas.filter(
      (s) => itemMatches(s) || (s.child_ids || []).some((aid) => arcById.get(aid) && itemMatches(arcById.get(aid)))
    );
    const uncoveredArcs = arcs.filter((a) => !coveredArcIds.has(a.consolidation_id) && itemMatches(a));
    if (matchedSagas.length > 0) {
      html += `<div class="cons-group-label">Sagas &amp; Nested Arcs (${matchedSagas.length})</div>`;
      html += matchedSagas
        .map((s) => renderConsolidationNodeHtml(s, "SAGA", { arcById, forceOpen: hasSearch }))
        .join("");
    }
    if (uncoveredArcs.length > 0) {
      html += `<div class="cons-group-label">Unconsolidated Arcs (${uncoveredArcs.length})</div>`;
      html += uncoveredArcs
        .map((a) => renderConsolidationNodeHtml(a, "ARC", { forceOpen: hasSearch }))
        .join("");
    }
    if (!matchedSagas.length && !uncoveredArcs.length) {
      html = `<div class="muted" style="padding:8px 2px;">No Sagas or Arcs match "${escapeHtml(state.consUi.query)}".</div>`;
    }
  } else if (mode === "sagas") {
    const matchedSagas = sagas.filter((s) => itemMatches(s));
    html = matchedSagas.length
      ? matchedSagas.map((s) => renderConsolidationNodeHtml(s, "SAGA", { arcById, forceOpen: hasSearch })).join("")
      : `<div class="muted" style="padding:8px 2px;">No Sagas match current filter.</div>`;
  } else {
    const matchedArcs = arcs.filter((a) => itemMatches(a));
    html = matchedArcs.length
      ? matchedArcs
          .map((a) =>
            renderConsolidationNodeHtml(a, "ARC", {
              parentSagaTitle: arcToSagaTitle.get(a.consolidation_id) || "Unconsolidated",
              forceOpen: hasSearch,
            })
          )
          .join("")
      : `<div class="muted" style="padding:8px 2px;">No Arcs match current filter.</div>`;
  }

  listEl.innerHTML = html;

  const updateExpandLabel = () => {
    const toggleBtn = $("btnConsExpandToggle");
    if (!toggleBtn) return;
    const allNodes = [...listEl.querySelectorAll("details.cons-node")];
    const anyClosed = allNodes.some((d) => !d.open);
    toggleBtn.textContent = anyClosed || allNodes.length === 0 ? "Expand All" : "Collapse All";
  };

  listEl.querySelectorAll("details.cons-node").forEach((det) => {
    det.addEventListener("toggle", () => {
      if (!hasSearch) {
        const cid = det.dataset.consId;
        if (det.open) state.consUi.expandedIds.add(cid);
        else state.consUi.expandedIds.delete(cid);
      }
      updateExpandLabel();
    });
  });

  listEl.querySelectorAll("[data-del-cons]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      try {
        await api.deleteConsolidation(state.chatId, btn.dataset.delCons);
        state.consUi.expandedIds.delete(btn.dataset.delCons);
        toast("Consolidation deleted");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  listEl.querySelectorAll("[data-cons-jump]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      jumpToNode(btn.dataset.consJump);
    });
  });

  updateExpandLabel();
}

function renderConsolidationSection() {
  const consBody = $("powerConsolidationsBody");
  if (!consBody) return;
  const cd = state.consolidationsData || { arcs: [], sagas: [], uncovered_episodes: 0, uncovered_arcs: 0 };
  const sagaCnt = (cd.sagas || []).length;
  const arcCnt = (cd.arcs || []).length;
  const uncovEp = Number(cd.uncovered_episodes || 0);
  const uncovArc = Number(cd.uncovered_arcs || 0);
  const canRollupEp = uncovEp >= 4;
  const canRollupArc = uncovArc >= 2;

  consBody.innerHTML = `
    <div class="cons-stats-bar">
      <span class="cons-stat">SAGAS <b>${sagaCnt}</b></span>
      <span class="cons-stat">ARCS <b>${arcCnt}</b></span>
      <span class="cons-stat ${canRollupEp ? "ready" : ""}">UNCOVERED EPISODES <b>${uncovEp}</b></span>
      <span class="cons-stat ${canRollupArc ? "ready" : ""}">UNCOVERED ARCS <b>${uncovArc}</b></span>
    </div>
    <div class="cons-toolbar">
      <input id="consSearchInput" type="search" class="field-input cons-search" value="${escapeHtml(state.consUi.query)}" placeholder="Search Sagas, Arcs, characters, or keywords…" />
      <div class="cons-seg" role="group" aria-label="Consolidation view mode">
        <button type="button" class="cons-seg-btn ${state.consUi.mode === "tree" ? "active" : ""}" data-cons-mode="tree">Tree</button>
        <button type="button" class="cons-seg-btn ${state.consUi.mode === "sagas" ? "active" : ""}" data-cons-mode="sagas">Sagas</button>
        <button type="button" class="cons-seg-btn ${state.consUi.mode === "arcs" ? "active" : ""}" data-cons-mode="arcs">Arcs</button>
      </div>
      <select id="consSortSelect" class="field-select" style="width:140px;">
        <option value="desc" ${state.consUi.sort === "desc" ? "selected" : ""}>Newest First</option>
        <option value="asc" ${state.consUi.sort === "asc" ? "selected" : ""}>Oldest First</option>
      </select>
      <button id="btnConsExpandToggle" type="button" class="btn btn-sm">Expand All</button>
    </div>
    <div id="consTreeScroll" class="cons-tree-scroll"></div>
  `;

  $("consSearchInput")?.addEventListener("input", (e) => {
    state.consUi.query = e.target.value;
    renderConsolidationList();
  });

  consBody.querySelectorAll("[data-cons-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.consUi.mode = btn.dataset.consMode;
      consBody.querySelectorAll("[data-cons-mode]").forEach((b) => {
        b.classList.toggle("active", b.dataset.consMode === state.consUi.mode);
      });
      renderConsolidationList();
    });
  });

  $("consSortSelect")?.addEventListener("change", (e) => {
    state.consUi.sort = e.target.value;
    renderConsolidationList();
  });

  $("btnConsExpandToggle")?.addEventListener("click", () => {
    const listEl = $("consTreeScroll");
    if (!listEl) return;
    const allNodes = [...listEl.querySelectorAll("details.cons-node")];
    const shouldExpand = allNodes.some((d) => !d.open);
    allNodes.forEach((d) => {
      d.open = shouldExpand;
      const cid = d.dataset.consId;
      if (cid) {
        if (shouldExpand) state.consUi.expandedIds.add(cid);
        else state.consUi.expandedIds.delete(cid);
      }
    });
    $("btnConsExpandToggle").textContent = shouldExpand ? "Collapse All" : "Expand All";
  });

  renderConsolidationList();
}

// ---------- View 5: Worlds & Lab (Phase 4) ----------
function renderPowerView() {
  const consBody = $("powerConsolidationsBody");
  const worldsBody = $("powerWorldsBody");
  const simBody = $("powerWorldSimBody");
  if (!consBody || !worldsBody || !simBody) return;

  // 1. Hierarchical Consolidation
  renderConsolidationSection();

  // 2. Shared Worlds
  const curWorldId = state.graphData?.chat?.world_id || "";
  const curWorldObj = state.worldsList.find((w) => w.world_id === curWorldId);
  if ($("powerWorldBadge")) {
    $("powerWorldBadge").textContent = curWorldObj ? `WORLD: ${curWorldObj.name}` : curWorldId ? curWorldId : "Unlinked";
  }
  worldsBody.innerHTML = `
    <div class="inline-row">
      <input id="newWorldName" type="text" class="field-input" placeholder="New shared world name…" />
      <button id="btnCreateWorld" class="btn btn-primary btn-sm">+ Create</button>
    </div>
    ${state.worldsList.length === 0 ? `<div class="muted">No shared worlds created yet.</div>` : ""}
    <div class="worlds-grid">
      ${state.worldsList
        .map(
          (w) => `
        <div class="kv-box">
          <div class="inline-row" style="justify-content:space-between">
            <b>${escapeHtml(w.name)}</b>
            <span class="mono muted">${w.entity_count} ent · ${w.fact_count} facts · ${w.chat_count} chats</span>
          </div>
          <div class="action-row">
            <button class="btn btn-sm" data-promote-w="${escapeHtml(w.world_id)}">Promote Chat → World</button>
            <button class="btn btn-sm btn-primary" data-attach-w="${escapeHtml(w.world_id)}">Attach &amp; Overlay</button>
            <button class="btn btn-sm btn-danger" data-del-w="${escapeHtml(w.world_id)}">Del</button>
          </div>
        </div>`
        )
        .join("")}
    </div>
  `;
  $("btnCreateWorld")?.addEventListener("click", async () => {
    const name = $("newWorldName").value.trim();
    if (!name) return;
    try {
      await api.createWorld({ name });
      toast(`Created shared world "${name}"`);
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });
  worldsBody.querySelectorAll("[data-promote-w]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await api.promoteWorld(state.chatId, btn.dataset.promoteW);
        toast(`Promoted ${res.entities_promoted} entities & ${res.facts_promoted} facts`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
  worldsBody.querySelectorAll("[data-attach-w]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await api.attachWorld(state.chatId, btn.dataset.attachW, true);
        toast(`Overlay synced: +${res.entities_added} entities, +${res.facts_added} facts`);
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
  worldsBody.querySelectorAll("[data-del-w]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("Delete shared world?")) return;
      try {
        await api.deleteWorld(btn.dataset.delW);
        toast("Shared world deleted");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });

  // 3. Off-Screen World Simulation
  const sim = state.worldSimData || { current_day: 1, agendas: [], log: [] };
  const actorOpts = getEntityNodes()
    .map((e) => `<option value="${escapeHtml(e.ref_id)}">${escapeHtml(e.label)} (${escapeHtml(e.group)})</option>`)
    .join("");
  simBody.innerHTML = `
    <div class="form-stack">
      <div class="inspector-block-label">Active Agendas (Current Day ${sim.current_day})</div>
      ${(sim.agendas || []).length === 0 ? `<div class="muted">No agendas yet. Add an NPC or faction goal below.</div>` : ""}
      ${(sim.agendas || [])
        .map(
          (ag) => `
        <div class="kv-box">
          <div class="inline-row" style="justify-content:space-between">
            <b>${escapeHtml(ag.entity_name)}</b>
            <span class="entity-chip mono">${ag.progress}/${ag.target_steps} · every ${ag.cadence_days}d</span>
          </div>
          <div>${escapeHtml(ag.goal)}</div>
          ${ag.current_step ? `<div class="muted">${escapeHtml(ag.current_step)}</div>` : ""}
          <div class="action-row">
            <button class="btn btn-sm btn-danger" data-del-ag="${escapeHtml(ag.agenda_id)}">Delete</button>
          </div>
        </div>`
        )
        .join("")}
      <div class="kv-box">
        <div class="inspector-block-label">+ New Off-Screen Agenda</div>
        <select id="newAgEntity" class="field-select">${actorOpts || `<option value="npc_world">npc_world</option>`}</select>
        <input id="newAgGoal" type="text" class="field-input" placeholder="Goal (e.g. Gather evidence against the chancellor)" />
        <div class="field-grid">
          <input id="newAgSteps" type="number" min="1" max="20" class="field-input mono" value="3" title="Target steps" />
          <input id="newAgCadence" type="number" min="1" max="30" class="field-input mono" value="1" title="Cadence days" />
        </div>
        <label class="sim-toggle-lbl"><span>Auto-apply as private off-screen memory</span><input id="newAgAuto" type="checkbox" /></label>
        <button id="btnAddAgenda" class="btn btn-sm btn-primary">+ Create Agenda</button>
      </div>
    </div>

    <div class="form-stack">
      <div class="inspector-block-label">Simulation Log (${(sim.log || []).length})</div>
      ${(sim.log || []).length === 0 ? `<div class="muted">No simulation ticks logged yet.</div>` : ""}
      ${(sim.log || [])
        .map(
          (ev) => `
        <div class="kv-box">
          <div class="inline-row" style="justify-content:space-between">
            <span class="entity-chip mono">DAY ${ev.day_index} · ${escapeHtml(ev.status.toUpperCase())}</span>
            <span class="muted">${escapeHtml(ev.entity_name)}</span>
          </div>
          <div>${escapeHtml(ev.summary_en)}</div>
          ${
            ev.status === "proposed"
              ? `<div class="action-row">
                  <button class="btn btn-sm btn-primary" data-apply-sim="${ev.sim_id}">Apply</button>
                  <button class="btn btn-sm" data-dismiss-sim="${ev.sim_id}">Dismiss</button>
                </div>`
              : ""
          }
        </div>`
        )
        .join("")}
    </div>
  `;

  $("btnAddAgenda")?.addEventListener("click", async () => {
    const goal = $("newAgGoal").value.trim();
    if (!goal) return;
    try {
      await api.createAgenda(state.chatId, {
        entity_id: $("newAgEntity").value,
        goal,
        target_steps: Number($("newAgSteps").value || 3),
        cadence_days: Number($("newAgCadence").value || 1),
        auto_apply: $("newAgAuto").checked,
      });
      toast("Agenda created");
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });
  simBody.querySelectorAll("[data-del-ag]").forEach((b) => {
    b.addEventListener("click", async () => {
      try {
        await api.deleteAgenda(state.chatId, b.dataset.delAg);
        toast("Agenda deleted");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
  simBody.querySelectorAll("[data-apply-sim]").forEach((b) => {
    b.addEventListener("click", async () => {
      try {
        await api.applySimEvent(state.chatId, Number(b.dataset.applySim));
        toast("Off-screen event applied (private memory)");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
  simBody.querySelectorAll("[data-dismiss-sim]").forEach((b) => {
    b.addEventListener("click", async () => {
      try {
        await api.dismissSimEvent(state.chatId, Number(b.dataset.dismissSim));
        toast("Simulation proposal dismissed");
        await loadChatData(true);
      } catch (err) {
        toast(err.message, "err");
      }
    });
  });
}

// ---------- Time-Travel Mode ----------
async function toggleTimeTravel() {
  if (state.tt.active) {
    exitTimeTravel(false);
    return;
  }
  if (!state.chatId) return;
  try {
    const bounds = await api.getTimelineBounds(state.chatId);
    state.tt.bounds = bounds;
    state.tt.active = true;
    state.tt.currentOrd = bounds.max_ord;

    const sl = $("ttSlider");
    sl.min = String(bounds.min_ord);
    sl.max = String(Math.max(bounds.min_ord + 0.01, bounds.max_ord));
    sl.value = String(bounds.max_ord);
    $("timetravelBar").classList.remove("hidden");
    $("ttReadout").textContent = `ORD ${bounds.max_ord} / ${bounds.max_ord} (Present)`;
    graph.resize();
  } catch (err) {
    toast(err.message, "err");
  }
}

function exitTimeTravel(silent = false) {
  state.tt.active = false;
  clearTimeout(state.tt.timer);
  $("timetravelBar")?.classList.add("hidden");
  if (!silent && state.graphData) {
    graph.setData(state.graphData.nodes || [], state.graphData.edges || [], true);
    renderFilterPills();
    updateStatusMetrics();
    graph.resize();
  }
}

async function fetchTimeSnapshot(ordVal) {
  if (!state.chatId || !state.tt.active) return;
  state.tt.currentOrd = ordVal;
  try {
    const snap = await api.getTimeSnapshot(state.chatId, ordVal);
    graph.setData(snap.nodes || [], snap.edges || [], true);
    const maxOrd = state.tt.bounds?.max_ord ?? ordVal;
    const clk = snap.clock?.formatted ? ` · ${snap.clock.formatted}` : "";
    $("ttReadout").textContent = `ORD ${Number(ordVal).toFixed(2).replace(/\.00$/, "")} / ${maxOrd}${clk}`;
    updateStatusMetrics();
  } catch (err) {
    toast(err.message, "err");
  }
}

function stepTimeMilestone(dir) {
  const ms = state.tt.bounds?.milestones || [];
  if (ms.length === 0) return;
  const cur = Number(state.tt.currentOrd || 0);
  let target = cur;
  if (dir < 0) {
    const prev = [...ms].reverse().find((m) => m.ord < cur - 1e-6);
    target = prev ? prev.ord : ms[0].ord;
  } else {
    const nxt = ms.find((m) => m.ord > cur + 1e-6);
    target = nxt ? nxt.ord : state.tt.bounds.max_ord;
  }
  $("ttSlider").value = String(target);
  fetchTimeSnapshot(target);
}

async function openDiffModal() {
  if (!state.chatId || !state.tt.bounds) return;
  const fromOrd = Number(state.tt.currentOrd);
  const toOrd = Number(state.tt.bounds.max_ord);
  try {
    const d = await api.getTimeDiff(state.chatId, fromOrd, toOrd);
    const body = $("diffModalBody");
    body.innerHTML = `
      <div class="muted mono">Comparing ORD ${d.from_ord} (${escapeHtml(d.clock_from || "unset")}) → ORD ${d.to_ord} (${escapeHtml(d.clock_to || "unset")})</div>
      <div class="inspector-section">
        <div class="inspector-block-label">Entities Added (${d.entities_added.length}) / Removed (${d.entities_removed.length})</div>
        <div class="diff-box">
          ${d.entities_added.map((e) => `<div class="diff-new">+ ${escapeHtml(e.canonical_name)} (${escapeHtml(e.kind)})</div>`).join("")}
          ${d.entities_removed.map((e) => `<div class="diff-old">− ${escapeHtml(e.canonical_name)} (${escapeHtml(e.kind)})</div>`).join("")}
          ${d.entities_added.length + d.entities_removed.length === 0 ? `<div class="muted">No entity additions/removals.</div>` : ""}
        </div>
      </div>
      <div class="inspector-section">
        <div class="inspector-block-label">Relations Changed (${d.relations_changed.length})</div>
        <div class="diff-box">
          ${d.relations_changed.map((r) => `<div>${escapeHtml(r.a)} → ${escapeHtml(r.b)} (${escapeHtml(r.metric)}): ${r.from ?? "none"} → <b>${r.to ?? "deleted"}</b></div>`).join("") || `<div class="muted">None.</div>`}
        </div>
      </div>
      <div class="inspector-section">
        <div class="inspector-block-label">Episodes Added Since Snapshot (${d.episodes_added.length})</div>
        <div class="diff-box">
          ${d.episodes_added.slice(0, 12).map((ep) => `<div class="diff-new">+ ${escapeHtml(ep.summary_en)}</div>`).join("") || `<div class="muted">None.</div>`}
        </div>
      </div>
      <div class="inspector-section">
        <div class="inspector-block-label">Knowledge Changes (${d.knowledge_changed.length})</div>
        <div class="diff-box">
          ${d.knowledge_changed.slice(0, 12).map((k) => `<div>${escapeHtml(k.entity_id)} / ${escapeHtml(k.fact_id)}: ${escapeHtml(k.from ?? "unset")} → <b>${escapeHtml(k.to ?? "deleted")}</b></div>`).join("") || `<div class="muted">None.</div>`}
        </div>
      </div>
    `;
    showModal("diffModal");
  } catch (err) {
    toast(err.message, "err");
  }
}

// ---------- Navigation & Global Event Bindings ----------
function switchView(name) {
  state.activeView = name;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view-pane").forEach((p) => p.classList.toggle("active", p.id === `view-${name}`));
  if (name === "graph") {
    graph.resize();
  }
}

let agentCtl = null;

function wireEvents() {
  onAuthRequired((msg) => openAuthModal(msg));

  $("brandHomeBtn")?.addEventListener("click", () => switchView("graph"));
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  $("chatSelect").addEventListener("change", async (e) => {
    state.chatId = e.target.value;
    state.selection = null;
    closeDrawer();
    if (state.chatId) {
      history.replaceState(null, "", `#chat=${encodeURIComponent(state.chatId)}`);
    } else {
      history.replaceState(null, "", window.location.pathname + window.location.search);
    }
    await loadChatData(false);
    agentCtl?.onChatChanged();
  });

  $("btnRefresh").addEventListener("click", async () => {
    await refreshChatList();
    await loadChatData(true);
    await syncRevisionBaseline();
    toast("Synced with Chronicle Server");
  });

  $("btnLiveToggle")?.addEventListener("click", async () => {
    if (state.live.pendingUpdate) {
      try {
        await applyLiveRefreshNow();
      } catch (err) {
        toast(err.message, "err");
      }
      return;
    }
    state.live.enabled = !state.live.enabled;
    localStorage.setItem("chronicle_studio_live", state.live.enabled ? "1" : "0");
    updateLiveUi();
    if (state.live.enabled) {
      void pollLiveRevision();
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && state.live.enabled) {
      void pollLiveRevision();
    }
  });

  $("btnDeleteChat")?.addEventListener("click", openDeleteChatModal);
  $("btnDeleteChatConfirm")?.addEventListener("click", async () => {
    const targetId = state.chatId;
    if (!targetId) return;
    try {
      const res = await api.deleteChat(targetId);
      hideModal("deleteChatModal");
      closeDrawer();
      if (window.location.hash && decodeURIComponent(window.location.hash).includes(targetId)) {
        history.replaceState(null, "", window.location.pathname + window.location.search);
      }
      state.chatId = "";
      state.presetAppliedForChat = null;
      await refreshChatList();
      await loadChatData(false);
      await syncRevisionBaseline();
      agentCtl?.onChatChanged();
      toast(`Deleted chat ${res.label || targetId}`);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnAuth").addEventListener("click", () => openAuthModal());
  $("btnAuthSave").addEventListener("click", async () => {
    setAuthConfig($("authBaseUrl").value, $("authToken").value);
    hideModal("authModal");
    try {
      await refreshChatList();
      await loadChatData(false);
      agentCtl?.onChatChanged();
      toast("Connected to Chronicle Server");
    } catch (err) {
      openAuthModal(`Connection failed: ${err.message}`);
    }
  });

  $("btnOpenCreate").addEventListener("click", () => {
    renderCreateForm($("createKindSelect").value);
    showModal("createModal");
  });
  $("btnEmptyCreate")?.addEventListener("click", () => {
    $("createKindSelect").value = "entity";
    renderCreateForm("entity");
    showModal("createModal");
  });
  $("btnEmptyShowAll")?.addEventListener("click", () => applyPreset("all", false));

  $("btnTimelineAdd").addEventListener("click", () => {
    $("createKindSelect").value = "episode";
    renderCreateForm("episode");
    showModal("createModal");
  });
  $("btnMatrixAddFact").addEventListener("click", () => {
    $("createKindSelect").value = "fact";
    renderCreateForm("fact");
    showModal("createModal");
  });
  $("createKindSelect").addEventListener("change", (e) => renderCreateForm(e.target.value));
  $("btnCreateSubmit").addEventListener("click", submitCreateModal);

  $("clockPillBtn").addEventListener("click", openClockModal);
  $("usagePillBtn")?.addEventListener("click", () => void openUsageModal());
  $("btnUsageRefresh")?.addEventListener("click", async () => {
    if (!state.chatId) return;
    try {
      state.usageData = await api.getUsage(state.chatId);
      updateUsagePill();
      renderUsageModalBody(state.usageData);
      renderReviewAndTrackers();
    } catch (err) {
      toast(err.message, "err");
    }
  });
  $("btnOpenClockModal2").addEventListener("click", openClockModal);

  const topNav = document.querySelector(".chrome-center");
  if (topNav) {
    topNav.addEventListener(
      "wheel",
      (e) => {
        if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && topNav.scrollWidth > topNav.clientWidth) {
          topNav.scrollLeft += e.deltaY;
          e.preventDefault();
        }
      },
      { passive: false }
    );
  }

  $("btnMergeConfirm").addEventListener("click", async () => {
    const tgt = $("mergeTargetSelect")?.value;
    if (!tgt || !state.mergeSourceId) return;
    try {
      const res = await api.mergeEntities(state.chatId, state.mergeSourceId, tgt);
      hideModal("mergeModal");
      toast(`Merged into ${tgt} (${res.episodes_updated} ep, ${res.relations_updated} rel)`);
      state.selection = { kind: "node", id: `entity:${tgt}` };
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  document.querySelectorAll(".modal-close").forEach((b) => {
    b.addEventListener("click", () => hideModal(b.dataset.close));
  });
  document.querySelectorAll(".modal-scrim").forEach((scrim) => {
    scrim.addEventListener("click", (e) => {
      if (e.target === scrim) hideModal(scrim.id);
    });
  });

  $("btnToggleControls").addEventListener("click", () => {
    $("graphControls").classList.toggle("collapsed");
    setTimeout(() => graph.resize(), 200);
  });

  $("btnToggleSim").addEventListener("click", () => {
    const pan = $("simPanel");
    const open = pan.style.display === "none";
    pan.style.display = open ? "block" : "none";
    $("simToggleGlyph").textContent = open ? "−" : "+";
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset, true));
  });

  $("graphSearch").addEventListener("input", (e) => {
    graph.filters.searchQuery = e.target.value;
    graph.applyFilters(true);
  });
  $("graphSearch").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && graph.searchMatches.size > 0) {
      const firstId = [...graph.searchMatches][0];
      const n = getNodeById(firstId);
      if (n) {
        graph.focusNode(firstId);
        openNodeDrawer(n);
      }
    }
  });

  $("sliderRepel").addEventListener("input", (e) => {
    graph.physics.repel = Number(e.target.value);
    $("valRepel").textContent = e.target.value;
    graph.reheat(0.6);
  });
  $("sliderLinkDist").addEventListener("input", (e) => {
    graph.physics.linkDist = Number(e.target.value);
    $("valLinkDist").textContent = e.target.value;
    graph.reheat(0.6);
  });
  $("sliderCenter").addEventListener("input", (e) => {
    graph.physics.centerForce = Number(e.target.value);
    $("valCenter").textContent = e.target.value;
    graph.reheat(0.6);
  });
  $("sliderScale").addEventListener("input", (e) => {
    graph.physics.nodeScale = Number(e.target.value);
    $("valScale").textContent = e.target.value;
    graph.requestDraw();
  });
  $("chkLabels").addEventListener("change", (e) => {
    graph.physics.showLabels = e.target.checked;
    graph.requestDraw();
  });
  $("chkArrows").addEventListener("change", (e) => {
    graph.physics.showArrows = e.target.checked;
    graph.requestDraw();
  });
  $("chkHideUnaware").addEventListener("change", (e) => {
    graph.filters.hideUnaware = e.target.checked;
    graph.applyFilters(true);
    updateStatusMetrics();
  });

  $("btnZoomIn").addEventListener("click", () => graph.zoomBy(1.16));
  $("btnZoomOut").addEventListener("click", () => graph.zoomBy(0.86));
  $("btnZoomReset").addEventListener("click", () => graph.fitToScreen());

  $("btnGraphFit").addEventListener("click", () => graph.fitToScreen());
  $("btnGraphReheat").addEventListener("click", () => graph.reheat(1.0));
  $("btnGraphUnpin").addEventListener("click", () => graph.unpinAll());

  $("btnCloseDrawer").addEventListener("click", closeDrawer);
  $("btnFocusNode").addEventListener("click", () => {
    if (state.selection?.kind === "node") graph.focusNode(state.selection.id);
  });

  $("timelineSearch").addEventListener("input", renderTimeline);
  $("timelineOrder").addEventListener("change", renderTimeline);
  $("matrixSearch").addEventListener("input", renderMatrix);

  $("btnRunConsolidation")?.addEventListener("click", async () => {
    if (!state.chatId) return;
    try {
      const res = await api.runConsolidation(state.chatId, {});
      toast(`Consolidated +${res.arcs_created} arcs, +${res.sagas_created} sagas`);
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });
  $("btnTickWorldSim")?.addEventListener("click", async () => {
    if (!state.chatId) return;
    try {
      const res = await api.tickWorldSim(state.chatId, {});
      toast(`World tick day ${res.current_day}: ${res.generated.length} new event(s)`);
      await loadChatData(true);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("btnToggleTimeTravel")?.addEventListener("click", toggleTimeTravel);
  $("btnTtExit")?.addEventListener("click", () => exitTimeTravel(false));
  $("btnTtPrev")?.addEventListener("click", () => stepTimeMilestone(-1));
  $("btnTtNext")?.addEventListener("click", () => stepTimeMilestone(1));
  $("btnTtDiff")?.addEventListener("click", openDiffModal);
  $("ttSlider")?.addEventListener("input", (e) => {
    const val = Number(e.target.value);
    $("ttReadout").textContent = `ORD ${val.toFixed(2).replace(/\.00$/, "")}…`;
    clearTimeout(state.tt.timer);
    state.tt.timer = setTimeout(() => fetchTimeSnapshot(val), 110);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      ["authModal", "createModal", "clockModal", "mergeModal", "diffModal", "deleteChatModal", "agentSettingsModal", "usageModal"].forEach(hideModal);
    } else if (
      e.key === "/" &&
      !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName || "")
    ) {
      e.preventDefault();
      if (state.activeView === "graph") $("graphSearch").focus();
    }
  });
}

wireEvents();
agentCtl = initAgentController({
  getChatId: () => state.chatId,
  getChatLabel: () => {
    const c = state.chats.find((x) => x.chat_id === state.chatId);
    return c?.st_chat_file || c?.narrator_name || state.chatId;
  },
  onJumpToNode: (nodeId) => jumpToNode(nodeId),
  onApplied: async () => {
    await refreshChatList();
    await loadChatData(true);
  },
  onUsageUpdated: async () => {
    if (!state.chatId) return;
    state.usageData = await api.getUsage(state.chatId).catch(() => state.usageData);
    updateUsagePill();
    renderReviewAndTrackers();
  },
  onToggleDrawer: () => {
    setTimeout(() => graph.resize(), 20);
  },
  showModal,
  hideModal,
  toast,
});
boot().then(() => agentCtl?.onChatChanged());
