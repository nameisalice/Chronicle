/** Chronicle Studio Archivist & Lore Oracle Agent Controller (Dual-Mode Auto-Route). */

import { api, escapeHtml } from "./api.js?v=0.5.11";

const LS_AGENT = "chronicle_studio_agent_v1";

const QUICK_PROMPTS = {
  duplicates:
    "Audit active entities for potential duplicates (similar names, aliases, or generic placeholders like 'tenant'/'guard' matching a named character). Inspect relevant episodes to verify, and propose safe merges with `propose_merge_entities` if confident.",
  continuity:
    "Perform a continuity audit of this chat: check open threads/quests, unresolved conflicts, trackers/clock consistency, and key NPCs missing hard-locked visual summaries. Propose fixes where clear.",
  briefing:
    "Give me a concise Story Briefing: current in-game clock & scene, active characters and their latest relationships/moods, recent key episodes, open threads, and active secrets in the Knowledge Matrix.",
};

function defaultStore() {
  const firstId = "preset_default";
  return {
    activeId: firstId,
    presets: [
      {
        id: firstId,
        name: "Default Cloud / Local",
        baseUrl: "",
        model: "",
        apiKey: "",
        routeMode: "auto",
        maxSteps: 5,
        systemPrompt: "",
      },
    ],
  };
}

function loadStore() {
  try {
    const raw = localStorage.getItem(LS_AGENT);
    if (!raw) return defaultStore();
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed?.presets) || parsed.presets.length === 0) return defaultStore();
    if (!parsed.presets.some((p) => p.id === parsed.activeId)) {
      parsed.activeId = parsed.presets[0].id;
    }
    return parsed;
  } catch (_) {
    return defaultStore();
  }
}

function saveStore(store) {
  localStorage.setItem(LS_AGENT, JSON.stringify(store));
}

function isLoopbackHost(urlStr) {
  try {
    const u = new URL(urlStr);
    const h = u.hostname.toLowerCase();
    return h === "127.0.0.1" || h === "localhost" || h === "::1" || h === "[::1]";
  } catch (_) {
    return false;
  }
}

function isStudioRemote() {
  const h = (typeof window !== "undefined" ? window.location.hostname : "").toLowerCase();
  return Boolean(h) && h !== "127.0.0.1" && h !== "localhost" && h !== "::1";
}

function resolveRoute(preset) {
  if (preset.routeMode === "browser") return "browser";
  if (preset.routeMode === "server") return "server";
  return isStudioRemote() && isLoopbackHost(preset.baseUrl) ? "browser" : "server";
}

function normalizeCompletionsUrl(baseUrl) {
  const clean = String(baseUrl || "").trim().replace(/\/+$/, "");
  if (clean.endsWith("/chat/completions")) return clean;
  if (clean.endsWith("/v1")) return `${clean}/chat/completions`;
  return `${clean}/v1/chat/completions`;
}

function renderInlineMarkdown(escapedLine) {
  let out = escapedLine;
  out = out.replace(
    /`((?:entity|episode|fact|thread):[a-zA-Z0-9_.:-]+)`/g,
    '<button type="button" class="agent-node-link" data-jump-node="$1">$1</button>'
  );
  out = out.replace(/`([^`]+)`/g, '<code class="agent-code">$1</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return out;
}

function renderMarkdownSafe(raw) {
  const lines = escapeHtml(String(raw || "")).split(/\r?\n/);
  const parts = [];
  let inList = false;

  const closeList = () => {
    if (inList) {
      parts.push("</ul>");
      inList = false;
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      continue;
    }
    const liMatch = trimmed.match(/^[-*]\s+(.*)$/);
    if (liMatch) {
      if (!inList) {
        parts.push("<ul>");
        inList = true;
      }
      parts.push(`<li>${renderInlineMarkdown(liMatch[1])}</li>`);
    } else {
      closeList();
      parts.push(`<p>${renderInlineMarkdown(trimmed)}</p>`);
    }
  }
  closeList();
  return parts.join("") || "<p></p>";
}

const PNG_SIG = [137, 80, 78, 71, 13, 10, 26, 10];

function decodeBase64Utf8(b64) {
  const clean = String(b64 || "").replace(/\s+/g, "");
  const bin = atob(clean);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new TextDecoder("utf-8").decode(bytes);
}

function parseJsonOrB64Json(rawText) {
  const s = String(rawText || "").trim();
  if (!s) throw new Error("Empty card text chunk");
  if (s.startsWith("{") || s.startsWith("[")) {
    return JSON.parse(s);
  }
  return JSON.parse(decodeBase64Utf8(s));
}

function parsePngCardMetadata(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length < 16) throw new Error("Invalid PNG file");
  for (let i = 0; i < PNG_SIG.length; i++) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error("File is not a valid PNG image");
  }
  const view = new DataView(arrayBuffer);
  const latin1 = new TextDecoder("latin1");
  const utf8 = new TextDecoder("utf-8");
  const chunks = {};
  let pos = 8;

  while (pos + 8 <= bytes.length) {
    const len = view.getUint32(pos, false);
    const type = latin1.decode(bytes.subarray(pos + 4, pos + 8));
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > bytes.length) break;
    const chunkData = bytes.subarray(dataStart, dataEnd);

    if (type === "tEXt") {
      const zeroIdx = chunkData.indexOf(0);
      if (zeroIdx > 0) {
        const key = latin1.decode(chunkData.subarray(0, zeroIdx)).trim().toLowerCase();
        if (key === "ccv3" || key === "chara") {
          chunks[key] = latin1.decode(chunkData.subarray(zeroIdx + 1));
        }
      }
    } else if (type === "iTXt") {
      const z1 = chunkData.indexOf(0);
      if (z1 > 0 && z1 + 3 < chunkData.length) {
        const key = latin1.decode(chunkData.subarray(0, z1)).trim().toLowerCase();
        const compFlag = chunkData[z1 + 1];
        if ((key === "ccv3" || key === "chara") && compFlag === 0) {
          const z2 = chunkData.indexOf(0, z1 + 3);
          const z3 = z2 >= 0 ? chunkData.indexOf(0, z2 + 1) : -1;
          if (z3 >= 0) {
            chunks[key] = utf8.decode(chunkData.subarray(z3 + 1));
          }
        }
      }
    } else if (type === "IEND") {
      break;
    }
    pos = dataEnd + 4;
  }

  const rawText = chunks.ccv3 || chunks.chara;
  if (!rawText) {
    throw new Error("No Character Card metadata ('ccv3' or 'chara') found in this PNG");
  }
  return parseJsonOrB64Json(rawText);
}

function normalizeClientLorebook(book) {
  const raw = book && typeof book === "object" && "entries" in book ? book.entries : book;
  const list = Array.isArray(raw) ? raw : (raw && typeof raw === "object" ? Object.values(raw) : []);
  const out = [];
  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    if (item.enabled === false || item.disable === true) continue;
    const content = String(item.content || "").trim();
    if (!content) continue;
    const title = String(item.name || item.comment || "").trim();
    const rawKeys = item.keys !== undefined ? item.keys : item.key;
    const keys = Array.isArray(rawKeys)
      ? rawKeys.map((k) => String(k).trim()).filter(Boolean).join(", ")
      : String(rawKeys || "").trim();
    out.push({ title, keys, content });
  }
  return out;
}

function buildClientCardDigest(parsed, fileName, maxChars = 12000) {
  if (!parsed || typeof parsed !== "object") {
    throw new Error("Parsed file is not a valid Character Card or Lorebook JSON object");
  }
  const sections = [];
  let loreCount = 0;

  if ("entries" in parsed && !parsed.description && !parsed.first_mes && !parsed.personality && !parsed.data) {
    const lbName = String(parsed.name || fileName || "Lorebook").trim();
    const entries = normalizeClientLorebook(parsed);
    loreCount = entries.length;
    sections.push(`=== LOREBOOK: ${lbName} (${loreCount} enabled entries) ===`);
    for (const e of entries) {
      sections.push(`[LORE: ${e.title || e.keys || "Entry"}${e.keys ? ` | keys=${e.keys}` : ""}]\n${e.content.slice(0, 1100)}`);
    }
    return {
      fileName,
      name: lbName,
      spec: "lorebook",
      loreCount,
      digest: sections.join("\n\n").slice(0, maxChars).trim(),
    };
  }

  const d = parsed.data && typeof parsed.data === "object" ? parsed.data : {};
  const pick = (k) => d[k] || parsed[k] || "";
  const spec = String(parsed.spec || (parsed.data ? "chara_card_v2" : "card"));
  const name = String(pick("name") || fileName || "Character Card").trim();
  sections.push(`=== CHARACTER CARD (${spec}): ${name} ===`);

  for (const [fld, label, cap] of [
    ["description", "DESCRIPTION", 3800],
    ["personality", "PERSONALITY", 1600],
    ["scenario", "SCENARIO", 1600],
    ["first_mes", "FIRST MESSAGE (EXCERPT)", 1500],
    ["creator_notes", "CREATOR NOTES", 800],
  ]) {
    const txt = String(pick(fld) || "").trim();
    if (txt) sections.push(`[${label}]\n${txt.length > cap ? `${txt.slice(0, cap - 1).trimEnd()}…` : txt}`);
  }

  const entries = normalizeClientLorebook(pick("character_book"));
  loreCount = entries.length;
  if (entries.length) {
    sections.push(`=== EMBEDDED LOREBOOK (${loreCount} enabled entries) ===`);
    for (const e of entries) {
      sections.push(`[LORE: ${e.title || e.keys || "Entry"}${e.keys ? ` | keys=${e.keys}` : ""}]\n${e.content.slice(0, 900)}`);
    }
  }

  const out = [];
  let used = 0;
  for (const sec of sections) {
    const add = sec.length + (out.length ? 2 : 0);
    if (used + add <= maxChars) {
      out.push(sec);
      used += add;
    } else if (!out.length) {
      out.push(sec.slice(0, maxChars));
      break;
    } else {
      const rem = maxChars - used - 2;
      if (rem > 160) out.push(`${sec.slice(0, rem - 1).trimEnd()}…`);
      break;
    }
  }
  return { fileName, name, spec, loreCount, digest: out.join("\n\n") };
}

async function parseCardFile(file) {
  const lower = String(file?.name || "").toLowerCase();
  if (lower.endsWith(".png") || file?.type === "image/png") {
    const buf = await file.arrayBuffer();
    const parsed = parsePngCardMetadata(buf);
    return buildClientCardDigest(parsed, file.name);
  }
  const txt = await file.text();
  const parsed = JSON.parse(txt);
  return buildClientCardDigest(parsed, file.name);
}

export function initAgentController(deps) {
  const $ = (id) => document.getElementById(id);
  const store = loadStore();
  const conversationsByChat = new Map();
  let agentMetaCache = null;
  let busy = false;
  let drawerOpen = false;
  let pendingAttachment = null;

  function renderAttachmentBar() {
    const bar = $("agentAttachmentBar");
    if (!bar) return;
    if (!pendingAttachment) {
      bar.classList.add("hidden");
      bar.innerHTML = "";
      return;
    }
    const loreSuffix = pendingAttachment.loreCount ? ` · ${pendingAttachment.loreCount} lore` : "";
    bar.classList.remove("hidden");
    bar.innerHTML = `
      <span class="agent-attach-chip" title="${escapeHtml(pendingAttachment.fileName)}">
        <span>📎 ${escapeHtml(pendingAttachment.name)} (${escapeHtml(pendingAttachment.spec)}${loreSuffix})</span>
        <button id="btnAgentRemoveAttach" class="agent-attach-remove" type="button" title="Remove attachment">✕</button>
      </span>
    `;
    $("btnAgentRemoveAttach")?.addEventListener("click", () => {
      pendingAttachment = null;
      renderAttachmentBar();
    });
  }

  function activePreset() {
    return store.presets.find((p) => p.id === store.activeId) || store.presets[0];
  }

  function getHistory(chatId) {
    if (!chatId) return [];
    if (!conversationsByChat.has(chatId)) conversationsByChat.set(chatId, []);
    return conversationsByChat.get(chatId);
  }

  async function ensureMeta() {
    if (!agentMetaCache) {
      agentMetaCache = await api.getAgentMeta();
    }
    return agentMetaCache;
  }

  function updateHeaderStatus() {
    const p = activePreset();
    const badge = $("agentModelBadge");
    const hint = $("agentRouteHint");
    const route = resolveRoute(p);
    if (badge) {
      badge.textContent = p.model ? `${p.model}` : "Configure in ⚙ Settings";
      badge.title = `${p.name} · ${p.baseUrl || "(unset URL)"}`;
    }
    if (hint) {
      const modeLbl = route === "browser" ? "Browser Direct" : "Server Proxy";
      hint.textContent = p.baseUrl && p.model ? `${modeLbl} · ${p.maxSteps} steps` : "Click ⚙ to set API & Model";
    }
  }

  function renderMessages() {
    const box = $("agentMessages");
    if (!box) return;
    const chatId = deps.getChatId();
    if (!chatId) {
      box.innerHTML = `<div class="muted" style="padding:12px;">Select a chat in the top bar first.</div>`;
      return;
    }
    const msgs = getHistory(chatId);
    if (msgs.length === 0) {
      box.innerHTML = `
        <div class="agent-msg assistant">
          <div class="agent-msg-role"><span>ARCHIVIST</span><span>ON-DEMAND</span></div>
          <div class="agent-msg-body">
            <p>Ask me anything about <strong>${escapeHtml(deps.getChatLabel() || chatId)}</strong>, audit duplicates, check plot continuity, or ask me to prepare edits.</p>
            <p class="muted">Read tools run immediately; write actions always appear as a checklist for your confirmation.</p>
          </div>
        </div>
      `;
      return;
    }

    box.innerHTML = msgs
      .map((m, msgIdx) => {
        const roleCls = m.role === "user" ? "user" : m.error ? "error" : "assistant";
        const attachBadgeHtml = m.attachmentLabel
          ? `<div class="agent-msg-attach-badge">📎 ${escapeHtml(m.attachmentLabel)}</div>`
          : "";
        const bodyHtml =
          m.role === "user" ? `${attachBadgeHtml}<p>${escapeHtml(m.content)}</p>` : renderMarkdownSafe(m.content);
        const traceHtml =
          Array.isArray(m.tool_trace) && m.tool_trace.length > 0
            ? `<details class="agent-trace">
                <summary>${m.tool_trace.length} tool call(s)</summary>
                <div class="agent-trace-list">
                  ${m.tool_trace.map((t) => `<div>${t.ok ? "✓" : "✕"} ${escapeHtml(t.tool)} — ${escapeHtml(t.summary)}</div>`).join("")}
                </div>
              </details>`
            : "";

        let proposalHtml = "";
        if (Array.isArray(m.proposals) && m.proposals.length > 0) {
          const statusTxt = m.appliedStatus || `Pending (${m.proposals.length})`;
          const locked = Boolean(m.appliedDone);
          proposalHtml = `
            <div class="agent-proposal-card" data-msg-idx="${msgIdx}">
              <div class="agent-proposal-head">
                <span>ACTION PLAN</span>
                <span>${escapeHtml(statusTxt)}</span>
              </div>
              ${m.proposals
                .map(
                  (pr, pIdx) => `
                <label class="agent-proposal-item">
                  <input type="checkbox" class="agent-prop-chk" data-prop-idx="${pIdx}" ${locked ? "disabled" : "checked"} />
                  <div style="min-width:0; flex:1;">
                    <div>
                      <span class="agent-prop-kind ${pr.destructive ? "destructive" : ""}">${escapeHtml(pr.kind)}</span>
                      <b>${escapeHtml(pr.title)}</b>
                    </div>
                    <div class="muted">${escapeHtml(pr.summary)}</div>
                  </div>
                </label>`
                )
                .join("")}
              ${
                locked
                  ? ""
                  : `<div class="action-row">
                      <button type="button" class="btn btn-primary btn-sm agent-apply-btn" data-msg-idx="${msgIdx}">Apply Selected</button>
                      <button type="button" class="btn btn-sm agent-dismiss-btn" data-msg-idx="${msgIdx}">Dismiss</button>
                    </div>`
              }
            </div>`;
        }

        const usageHtml = m.usage
          ? `<div class="agent-usage-line">${escapeHtml(m.route || "server")} · ${m.usage.tool_calls || 0} tools · ${m.usage.prompt_tokens || 0} in / ${m.usage.completion_tokens || 0} out tok</div>`
          : "";

        return `
          <div class="agent-msg ${roleCls}">
            <div class="agent-msg-role">
              <span>${m.role === "user" ? "YOU" : m.error ? "ERROR" : "ARCHIVIST"}</span>
            </div>
            <div class="agent-msg-body">${bodyHtml}</div>
            ${traceHtml}
            ${proposalHtml}
            ${usageHtml}
          </div>
        `;
      })
      .join("");

    box.querySelectorAll("[data-jump-node]").forEach((btn) => {
      btn.addEventListener("click", () => deps.onJumpToNode(btn.dataset.jumpNode));
    });

    box.querySelectorAll(".agent-apply-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const idx = Number(btn.dataset.msgIdx);
        const msg = msgs[idx];
        const card = btn.closest(".agent-proposal-card");
        if (!msg || !card) return;
        const selected = [];
        card.querySelectorAll(".agent-prop-chk").forEach((chk) => {
          if (chk.checked) {
            const p = msg.proposals[Number(chk.dataset.propIdx)];
            if (p) selected.push(p);
          }
        });
        if (selected.length === 0) {
          deps.toast("Select at least one proposed change", "err");
          return;
        }
        btn.disabled = true;
        try {
          const res = await api.agentApply(chatId, selected);
          msg.appliedDone = true;
          msg.appliedStatus = `Applied ${res.applied}${res.failed ? `, Failed ${res.failed}` : ""}`;
          renderMessages();
          deps.toast(`Applied ${res.applied} Agent change(s)`);
          await deps.onApplied();
        } catch (err) {
          btn.disabled = false;
          deps.toast(err.message, "err");
        }
      });
    });

    box.querySelectorAll(".agent-dismiss-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.msgIdx);
        const msg = msgs[idx];
        if (!msg) return;
        msg.appliedDone = true;
        msg.appliedStatus = "Dismissed";
        renderMessages();
      });
    });

    box.scrollTop = box.scrollHeight;
  }

function parseToolItem(item, knownTools) {
  if (!item || typeof item !== "object" || Array.isArray(item)) return null;
  const nameKeys = ["proposal", "action", "tool", "name"];
  const argKeys = ["arguments", "args", "params", "payload"];
  let tname = "";
  for (const k of nameKeys) {
    if (typeof item[k] === "string" && item[k].trim()) {
      tname = item[k].trim();
      break;
    }
  }
  if (knownTools.has(tname)) {
    let args = null;
    for (const ak of argKeys) {
      if (item[ak] && typeof item[ak] === "object" && !Array.isArray(item[ak])) {
        args = { ...item[ak] };
        break;
      }
    }
    if (!args) {
      args = {};
      for (const [k, v] of Object.entries(item)) {
        if (!nameKeys.includes(k)) args[k] = v;
      }
    }
    return [tname, args];
  }
  const keys = Object.keys(item);
  if (keys.length === 1 && knownTools.has(keys[0])) {
    const val = item[keys[0]];
    if (val && typeof val === "object" && !Array.isArray(val)) {
      return [keys[0], { ...val }];
    }
  }
  return null;
}

function extractFencedCallsWithSpans(text, knownTools, proposalsOnly = false) {
  if (!text) return { calls: [], spans: [] };
  const calls = [];
  const spans = [];
  const re = /```(chronicle_proposal|chronicle_tool|json)?\s*([\s\S]*?)```/gi;
  let m;
  while ((m = re.exec(text)) !== null) {
    const lang = (m[1] || "").toLowerCase();
    const raw = (m[2] || "").trim();
    if (!raw) continue;
    let items = [];
    try {
      const parsed = JSON.parse(raw);
      items = Array.isArray(parsed) ? parsed : [parsed];
    } catch (_) {
      if (lang === "chronicle_tool" || lang === "chronicle_proposal") {
        for (const ln of raw.split(/\r?\n/)) {
          const s = ln.trim();
          if (!s) continue;
          try {
            items.push(JSON.parse(s));
          } catch (_) {}
        }
      }
    }
    let matchedInFence = 0;
    for (const item of items) {
      const norm = parseToolItem(item, knownTools);
      if (norm && (!proposalsOnly || norm[0].startsWith("propose_")) && calls.length < 8) {
        calls.push(norm);
        matchedInFence += 1;
      }
    }
    if (matchedInFence > 0) {
      spans.push([m.index, m.index + m[0].length]);
    }
  }
  return { calls, spans };
}

function stripSpans(text, spans) {
  if (!spans || spans.length === 0) return String(text || "").trim();
  const sorted = [...spans].sort((a, b) => a[0] - b[0]);
  let out = "";
  let cursor = 0;
  for (const [start, end] of sorted) {
    if (start > cursor) out += text.slice(cursor, start);
    cursor = Math.max(cursor, end);
  }
  if (cursor < text.length) out += text.slice(cursor);
  return out.replace(/\n{3,}/g, "\n\n").trim();
}

function splitThinkTags(text) {
  if (!text) return { visible: "", reasoning: "" };
  const thoughts = [];
  let visible = String(text).replace(/<(?:think|thought)\b[^>]*>([\s\S]*?)<\/(?:think|thought)>/gi, (_, inner) => {
    const t = String(inner || "").trim();
    if (t) thoughts.push(t);
    return "";
  });
  const unclosedMatch = visible.match(/<(?:think|thought)\b[^>]*>([\s\S]*)$/i);
  if (unclosedMatch && typeof unclosedMatch.index === "number") {
    const t = String(unclosedMatch[1] || "").trim();
    if (t) thoughts.push(t);
    visible = visible.slice(0, unclosedMatch.index);
  }
  visible = visible.replace(/\n{3,}/g, "\n\n").trim();
  return { visible, reasoning: thoughts.join("\n\n").trim() };
}

function flattenToolMessages(msgs, synthesisPrompt) {
  const callNames = {};
  const flat = [];
  const push = (role, content) => {
    const txt = String(content || "").trim();
    if (!txt) return;
    if (flat.length && flat[flat.length - 1].role === role && (role === "user" || role === "assistant")) {
      flat[flat.length - 1].content = `${flat[flat.length - 1].content}\n\n${txt}`;
    } else {
      flat.push({ role, content: txt });
    }
  };
  for (const msg of msgs) {
    const role = String(msg?.role || "").trim();
    if (role === "system") {
      flat.push({ role: "system", content: String(msg.content || "") });
    } else if (role === "assistant") {
      for (const tc of msg.tool_calls || []) {
        const tcId = String(tc?.id || "");
        const fnName = String(tc?.function?.name || "");
        if (tcId && fnName) callNames[tcId] = fnName;
      }
      const { visible } = splitThinkTags(String(msg.content || ""));
      push("assistant", visible);
    } else if (role === "tool") {
      const tName = callNames[String(msg.tool_call_id || "")] || "chronicle_tool";
      const tBody = String(msg.content || "").slice(0, 6000);
      push("user", `[CHRONICLE TOOL RESULTS]\nTool \`${tName}\` result:\n${tBody}`);
    } else if (role === "user") {
      push("user", String(msg.content || ""));
    }
  }
  if (String(synthesisPrompt || "").trim()) {
    push("user", String(synthesisPrompt).trim());
  }
  return flat;
}

  async function runBrowserDirectLoop(chatId, promptText, priorHistory, preset) {
    const meta = await ensureMeta();
    const knownTools = new Set((meta.tools || []).map((t) => t?.function?.name).filter(Boolean));
    const endpoint = normalizeCompletionsUrl(preset.baseUrl);
    const headers = { "Content-Type": "application/json" };
    if (preset.apiKey && preset.apiKey.trim()) {
      headers["Authorization"] = `Bearer ${preset.apiKey.trim()}`;
    }
    let snapshotTxt = "";
    try {
      const ov = await api.agentTool(chatId, "get_chat_overview", { query: promptText });
      snapshotTxt = JSON.stringify(ov).slice(0, 8500);
    } catch (_) {}

    const baseSys = (preset.systemPrompt || "").trim() || meta.default_system_prompt;
    const sysFull = snapshotTxt
      ? `${baseSys}\n\nACTIVE CHAT SNAPSHOT (authoritative live state):\n${snapshotTxt}`
      : baseSys;
    const llmHistory = priorHistory
      .filter((m) => (m.role === "user" || m.role === "assistant") && !m.error && m.content)
      .slice(-10)
      .map((m) => ({ role: m.role, content: m.content }));
    const priorAssistant = llmHistory.filter((m) => m.role === "assistant").map((m) => m.content);
    let messages = [{ role: "system", content: sysFull }, ...llmHistory, { role: "user", content: promptText }];

    const maxSteps = Math.max(1, Math.min(10, Number(preset.maxSteps || 5)));
    const proposals = [];
    const toolTrace = [];
    const usage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, llm_calls: 0, tool_calls: 0 };
    const falseRefusalRe =
      /(?:(?:tool|tools|propose_|function|proposal|access).{0,90}(?:unavailable|not available|no access|not enabled|disabled|not bound))|(?:(?:no active|cannot find|missing|without).{0,70}(?:tool|tools|propose_|function|proposal))|(?:fake command|fake tool|cannot spoof)/is;
    let useTools = true;
    let nudged = false;
    let emptyRetried = false;
    let lastFinishReason = "";
    let lastReasoning = "";
    let reply = "";

    const trimEcho = (txt) => {
      let clean = txt;
      for (const prev of priorAssistant) {
        const p = String(prev || "").trim();
        if (p && p.length >= 24 && clean.startsWith(p) && clean.length > p.length + 12) {
          clean = clean.slice(p.length).trimStart();
        }
      }
      return clean;
    };

    for (let step = 0; step <= maxSteps + 1; step++) {
      const isLast = step >= maxSteps;
      const body = { model: preset.model, temperature: 0.2, messages };
      if (useTools && !isLast) {
        body.tools = meta.tools;
      }
      let resp = await fetch(endpoint, { method: "POST", headers, body: JSON.stringify(body) });
      if ((resp.status === 400 || resp.status === 404 || resp.status === 422) && useTools && step === 0) {
        useTools = false;
        resp = await fetch(endpoint, {
          method: "POST",
          headers,
          body: JSON.stringify({ model: preset.model, temperature: 0.2, messages }),
        });
      }
      if (!resp.ok) {
        const txt = await resp.text().catch(() => String(resp.status));
        throw new Error(`Browser Direct HTTP ${resp.status}: ${txt.slice(0, 200)}`);
      }
      const data = await resp.json();
      usage.llm_calls += 1;
      const u = data?.usage || {};
      usage.prompt_tokens += Number(u.prompt_tokens || 0);
      usage.completion_tokens += Number(u.completion_tokens || 0);
      usage.total_tokens += Number(u.total_tokens || 0);

      const choice0 = data?.choices?.[0] || {};
      const finishReason = String(choice0.finish_reason || "").trim();
      if (finishReason) lastFinishReason = finishReason;
      const cMsg = choice0.message || {};
      const calls = cMsg.tool_calls || [];
      const { visible: visTxt, reasoning: inlineThink } = splitThinkTags(String(cMsg.content || ""));
      const contentTxt = trimEcho(visTxt);
      const reasoningTxt = String(cMsg.reasoning_content || cMsg.reasoning || "").trim() || inlineThink;
      if (reasoningTxt) lastReasoning = reasoningTxt;

      if (calls.length && useTools && !isLast) {
        messages.push({ role: "assistant", content: cMsg.content || "", tool_calls: calls });
        for (const tc of calls.slice(0, 8)) {
          const fn = tc.function || {};
          let args = {};
          try {
            args = typeof fn.arguments === "object" ? fn.arguments : JSON.parse(fn.arguments || "{}");
          } catch (_) {}
          const res = await api.agentTool(chatId, fn.name || "", args);
          usage.tool_calls += 1;
          if (res?.queued && res?.proposal) proposals.push(res.proposal);
          toolTrace.push({
            tool: fn.name || "",
            ok: !res?.error,
            summary: res?.proposal ? res.proposal.title : `ok (${JSON.stringify(res).length} chars)`,
          });
          messages.push({
            role: "tool",
            tool_call_id: tc.id || `call_${Math.random().toString(36).slice(2, 8)}`,
            content: JSON.stringify(res).slice(0, 8000),
          });
        }
        continue;
      }

      const { calls: fencedCalls, spans: matchedSpans } = extractFencedCallsWithSpans(
        contentTxt,
        knownTools,
        isLast
      );
      if (fencedCalls.length) {
        messages.push({ role: "assistant", content: contentTxt });
        priorAssistant.push(contentTxt);
        const resultBlocks = [];
        let hasReads = false;
        let allWritesOk = true;
        for (const [tName, args] of fencedCalls) {
          const isProposal = tName.startsWith("propose_");
          if (!isProposal) hasReads = true;
          const res = await api.agentTool(chatId, tName, args);
          usage.tool_calls += 1;
          let okFlag = !res?.error;
          if (isProposal) {
            if (res?.queued && res?.proposal) proposals.push(res.proposal);
            else {
              okFlag = false;
              allWritesOk = false;
            }
          }
          toolTrace.push({
            tool: tName,
            ok: okFlag,
            summary: res?.proposal ? res.proposal.title : `ok (${JSON.stringify(res).length} chars)`,
          });
          resultBlocks.push(`Tool \`${tName}\` result:\n${JSON.stringify(res).slice(0, 8000)}`);
        }
        if ((!hasReads && allWritesOk) || isLast) {
          const stripped = stripSpans(contentTxt, matchedSpans);
          const fallbackDone = "Action Plan ready below. Click Apply Selected to commit.";
          reply = stripped || fallbackDone;
          break;
        }
        messages.push({
          role: "user",
          content: `[CHRONICLE TOOL RESULTS]\n${resultBlocks.join("\n\n")}\n\nUse these authoritative results to answer the user (or refine proposals if needed).`,
        });
        continue;
      }

      if (!proposals.length && !nudged && !isLast && falseRefusalRe.test(contentTxt)) {
        nudged = true;
        messages.push({ role: "assistant", content: contentTxt });
        priorAssistant.push(contentTxt);
        messages.push({
          role: "user",
          content:
            "[CLARIFICATION] You are NOT asked to execute any command or pretend a tool ran. " +
            "Simply output a passive ```json configuration draft so Chronicle Studio renders the Action Plan card " +
            "(the database will NOT be modified until the user clicks Apply Selected):\n" +
            "```json\n" +
            '{"proposal": "propose_clock_and_calendar", "arguments": {"year": 418, "month_name": "Ashfall", "day": 15, "hour": 8, "minute": 22, "weekday": "Friday", "era_suffix": "3C", "day_index": 1, "location_name": "...", "weather": "...", "reason": "Set story clock from verified header"}}\n' +
            "```\n" +
            "Replace `proposal` and `arguments` with the exact change the user requested based on `ACTIVE CHAT SNAPSHOT` / `latest_rp_headers`.",
        });
        continue;
      }

      if (!contentTxt && !proposals.length) {
        if (!emptyRetried) {
          emptyRetried = true;
          useTools = false;
          const synthNudge =
            "Based on the tool results above, answer the user directly and concisely. Do not call any tools or leave the reply empty.";
          messages = flattenToolMessages(messages, synthNudge);
          continue;
        }
        if (lastFinishReason === "length") {
          reply =
            "Model hit its max output token limit (`finish_reason: length`) before finishing thinking. Increase **Max Tokens / Limit Response Length** (or disable thinking mode) in LM Studio and resend.";
        } else if (lastReasoning) {
          const excerpt = lastReasoning.slice(0, 1500) + (lastReasoning.length > 1500 ? "…" : "");
          reply = `*Model emitted internal reasoning without a final answer:*\n\n${excerpt}`;
        } else {
          reply =
            "Model returned an empty response with no final answer. Please resend or check the model's chat template / thinking settings in LM Studio.";
        }
        break;
      }

      reply = contentTxt || (proposals.length ? "Action Plan is ready below." : "Done.");
      break;
    }

    const fallbackPromptText = messages
      .map((m) => String(m?.content || ""))
      .join("\n")
      .slice(0, 64000);
    return { reply, proposals, tool_trace: toolTrace, usage, route: "browser", _fallbackPromptText: fallbackPromptText };
  }

  async function sendMessage(textOverride = "") {
    if (busy) return;
    const chatId = deps.getChatId();
    if (!chatId) {
      deps.toast("Select a chat first", "err");
      return;
    }
    const p = activePreset();
    if (!p.baseUrl?.trim() || !p.model?.trim()) {
      openSettingsModal();
      deps.toast("Set Agent Base URL & Model ID first", "err");
      return;
    }

    const inp = $("agentInput");
    const rawText = (textOverride || inp?.value || "").trim();
    const attachment = !textOverride ? pendingAttachment : null;
    if (!rawText && !attachment) return;
    if (!textOverride && inp) inp.value = "";

    const displayText =
      rawText ||
      `Analyze attached ${attachment.spec === "lorebook" ? "Lorebook" : "Character Card"} (${attachment.name}) and propose key NPCs, locations, aliases, visual locks, and starting relationships without duplicating existing entities.`;
    const llmMessage = attachment
      ? `${displayText}\n\n[ATTACHED CHARACTER CARD / LOREBOOK: ${attachment.fileName}]\n${attachment.digest}\n\nInstructions: Inspect existing entities first so you do not duplicate anyone (reuse "player" for user). Use propose_entity_upsert / propose_relation_set / propose_fact_knowledge for the starting cast, places, visual locks, and starting relationships (or follow the user's explicit instructions above). Never invent played timeline episodes.`
      : displayText;
    const attachmentLabel = attachment
      ? `${attachment.name} (${attachment.spec}${attachment.loreCount ? ` · ${attachment.loreCount} lore` : ""})`
      : "";

    if (attachment) {
      pendingAttachment = null;
      renderAttachmentBar();
    }

    const msgs = getHistory(chatId);
    const priorHistory = msgs
      .filter((m) => (m.role === "user" || m.role === "assistant") && !m.error)
      .slice(-10)
      .map((m) => ({ role: m.role, content: m.content }));

    msgs.push({ role: "user", content: displayText, attachmentLabel });
    renderMessages();

    busy = true;
    const sendBtn = $("btnAgentSend");
    if (sendBtn) {
      sendBtn.disabled = true;
      sendBtn.textContent = "Thinking…";
    }

    try {
      const route = resolveRoute(p);
      let res;
      if (route === "browser") {
        res = await runBrowserDirectLoop(chatId, llmMessage, priorHistory, p);
        void api
          .recordUsage(chatId, {
            source: "agent_chat",
            model: p.model.trim(),
            prompt_tokens: Number(res.usage?.prompt_tokens || 0),
            completion_tokens: Number(res.usage?.completion_tokens || 0),
            total_tokens: Number(res.usage?.total_tokens || 0),
            llm_calls: Math.max(1, Number(res.usage?.llm_calls || 1)),
            fallback_prompt_text: res._fallbackPromptText || "",
            fallback_completion_text: res.reply || "",
          })
          .then(() => deps.onUsageUpdated?.())
          .catch(() => {});
      } else {
        res = await api.agentChat(chatId, {
          message: llmMessage,
          history: priorHistory,
          base_url: p.baseUrl.trim(),
          model: p.model.trim(),
          api_key: p.apiKey || "",
          system_prompt: p.systemPrompt || "",
          max_steps: Number(p.maxSteps || 5),
        });
        void deps.onUsageUpdated?.();
      }
      msgs.push({
        role: "assistant",
        content: res.reply,
        proposals: res.proposals || [],
        tool_trace: res.tool_trace || [],
        usage: res.usage || null,
        route: res.route || route,
      });
    } catch (err) {
      msgs.push({
        role: "assistant",
        error: true,
        content: `Agent request failed: ${err.message || err}`,
      });
    } finally {
      busy = false;
      if (sendBtn) {
        sendBtn.disabled = false;
        sendBtn.textContent = "Send";
      }
      renderMessages();
    }
  }

  function populateSettingsModal() {
    const sel = $("agentPresetSelect");
    const p = activePreset();
    if (sel) {
      sel.innerHTML = store.presets
        .map((item) => `<option value="${escapeHtml(item.id)}" ${item.id === p.id ? "selected" : ""}>${escapeHtml(item.name)}</option>`)
        .join("");
    }
    $("agentPresetName").value = p.name || "";
    $("agentBaseUrl").value = p.baseUrl || "";
    $("agentModelId").value = p.model || "";
    $("agentApiKey").value = p.apiKey || "";
    $("agentRouteMode").value = p.routeMode || "auto";
    $("agentMaxSteps").value = String(p.maxSteps || 5);
    $("agentSystemPrompt").value = p.systemPrompt || "";
    $("btnAgentPresetDel").disabled = store.presets.length <= 1;
  }

  function openSettingsModal() {
    populateSettingsModal();
    deps.showModal("agentSettingsModal");
  }

  function setDrawerOpen(open) {
    drawerOpen = Boolean(open);
    $("agentDrawer")?.classList.toggle("hidden", !drawerOpen);
    $("btnAgentToggle")?.classList.toggle("active", drawerOpen);
    if (drawerOpen) renderMessages();
    deps.onToggleDrawer?.(drawerOpen);
  }

  // Wire UI Events
  $("btnAgentToggle")?.addEventListener("click", () => setDrawerOpen(!drawerOpen));
  $("btnAgentClose")?.addEventListener("click", () => setDrawerOpen(false));
  $("btnAgentClear")?.addEventListener("click", () => {
    const cid = deps.getChatId();
    if (cid) conversationsByChat.set(cid, []);
    renderMessages();
  });
  $("btnAgentSettings")?.addEventListener("click", openSettingsModal);

  $("btnAgentAttachCard")?.addEventListener("click", () => {
    const fileInp = $("agentCardFileInput");
    if (fileInp) {
      fileInp.value = "";
      fileInp.click();
    }
  });
  $("agentCardFileInput")?.addEventListener("change", async (e) => {
    const file = e.target?.files?.[0];
    if (!file) return;
    try {
      pendingAttachment = await parseCardFile(file);
      renderAttachmentBar();
      deps.toast(`Attached ${pendingAttachment.name} (${pendingAttachment.spec})`);
    } catch (err) {
      pendingAttachment = null;
      renderAttachmentBar();
      deps.toast(`Card read failed: ${err?.message || err}`, "err");
    }
  });

  $("btnAgentSend")?.addEventListener("click", () => void sendMessage());
  $("agentInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void sendMessage();
    }
  });

  document.querySelectorAll("[data-agent-quick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = QUICK_PROMPTS[btn.dataset.agentQuick];
      if (q) void sendMessage(q);
    });
  });

  $("agentPresetSelect")?.addEventListener("change", (e) => {
    store.activeId = e.target.value;
    saveStore(store);
    populateSettingsModal();
    updateHeaderStatus();
  });

  $("btnAgentPresetAdd")?.addEventListener("click", () => {
    const newId = `preset_${Date.now().toString(36)}`;
    store.presets.push({
      id: newId,
      name: `Preset ${store.presets.length + 1}`,
      baseUrl: "",
      model: "",
      apiKey: "",
      routeMode: "auto",
      maxSteps: 5,
      systemPrompt: "",
    });
    store.activeId = newId;
    saveStore(store);
    populateSettingsModal();
    updateHeaderStatus();
  });

  $("btnAgentPresetDel")?.addEventListener("click", () => {
    if (store.presets.length <= 1) return;
    store.presets = store.presets.filter((x) => x.id !== store.activeId);
    store.activeId = store.presets[0].id;
    saveStore(store);
    populateSettingsModal();
    updateHeaderStatus();
  });

  $("btnAgentLoadPrompt")?.addEventListener("click", async () => {
    try {
      const meta = await ensureMeta();
      $("agentSystemPrompt").value = meta.default_system_prompt || "";
      deps.toast("Loaded default Archivist prompt into editor");
    } catch (err) {
      deps.toast(err.message, "err");
    }
  });

  $("btnAgentRestorePrompt")?.addEventListener("click", () => {
    $("agentSystemPrompt").value = "";
    const p = activePreset();
    p.systemPrompt = "";
    saveStore(store);
    deps.toast("Restored built-in Archivist system prompt");
  });

  $("btnAgentSettingsSave")?.addEventListener("click", () => {
    const p = activePreset();
    p.name = $("agentPresetName").value.trim() || "Preset";
    p.baseUrl = $("agentBaseUrl").value.trim();
    p.model = $("agentModelId").value.trim();
    p.apiKey = $("agentApiKey").value.trim();
    p.routeMode = $("agentRouteMode").value || "auto";
    p.maxSteps = Math.max(1, Math.min(10, Number($("agentMaxSteps").value || 5)));
    p.systemPrompt = $("agentSystemPrompt").value;
    saveStore(store);
    updateHeaderStatus();
    deps.hideModal("agentSettingsModal");
    deps.toast("Saved Agent preset in browser");
  });

  updateHeaderStatus();
  renderMessages();

  return {
    onChatChanged: () => renderMessages(),
    open: () => setDrawerOpen(true),
  };
}
