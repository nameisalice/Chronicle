/** Archival Ink & Vermilion HTML5 Canvas 2D Force-Directed Knowledge Graph Engine. */

export const GROUP_COLORS = {
  npc: "#D94E2A",
  user: "#5D8AA8",
  location: "#5B8C6E",
  faction: "#C8963E",
  item: "#8D7B9B",
  episode: "#B57B52",
  fact: "#C45B6E",
  thread: "#7B8E8D",
};

const EDGE_COLORS = {
  relationPos: "#5B8C6E",
  relationNeg: "#D94E2A",
  knows: "#5B8C6E",
  suspects: "#C8963E",
  believes_false: "#D94E2A",
  unaware: "#686259",
  fact_subject: "#8A4A56",
  episode_entity: "#4A453E",
  episode_location: "#466B55",
  entity_location: "#5B8C6E",
  co_occurrence: "#524B43",
  thread_entity: "#5D6C6B",
};

function distToQuadBezier(px, py, x0, y0, cx, cy, x1, y1) {
  let minD2 = Infinity;
  const steps = 10;
  let prevX = x0;
  let prevY = y0;
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const bx = mt * mt * x0 + 2 * mt * t * cx + t * t * x1;
    const by = mt * mt * y0 + 2 * mt * t * cy + t * t * y1;
    const dx = bx - prevX;
    const dy = by - prevY;
    const lenSq = dx * dx + dy * dy;
    let u = lenSq > 1e-6 ? ((px - prevX) * dx + (py - prevY) * dy) / lenSq : 0;
    u = Math.max(0, Math.min(1, u));
    const qx = prevX + u * dx;
    const qy = prevY + u * dy;
    const d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
    if (d2 < minD2) minD2 = d2;
    prevX = bx;
    prevY = by;
  }
  return Math.sqrt(minD2);
}

export class ForceGraph {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.callbacks = callbacks;

    this.allNodes = [];
    this.allEdges = [];
    this.nodeMap = new Map();
    this.visibleNodes = [];
    this.visibleEdges = [];

    this.cam = { x: 0, y: 0, zoom: 1 };
    this.alpha = 0;
    this.rafId = null;

    this.filters = {
      groups: new Set(["npc", "user", "location", "faction", "item", "episode", "fact", "thread"]),
      edgeTypes: new Set([
        "relation",
        "knowledge",
        "co_occurrence",
        "episode_entity",
        "episode_location",
        "entity_location",
        "fact_subject",
        "thread_entity",
      ]),
      hideUnaware: false,
      searchQuery: "",
    };

    this.physics = {
      repel: 260,
      linkDist: 125,
      centerForce: 0.03,
      nodeScale: 1.0,
      showLabels: true,
      showArrows: true,
    };

    this.hoverNode = null;
    this.hoverEdge = null;
    this.selectedNodeId = null;
    this.selectedEdgeId = null;
    this.searchMatches = new Set();

    this.pointer = {
      down: false,
      mode: null, // 'pan' | 'drag'
      dragNode: null,
      startX: 0,
      startY: 0,
      lastX: 0,
      lastY: 0,
      movedSq: 0,
    };

    this._initEvents();
    this.resize();
  }

  _initEvents() {
    this._ro = new ResizeObserver(() => this.resize());
    if (this.canvas.parentElement) {
      this._ro.observe(this.canvas.parentElement);
    }

    this.canvas.addEventListener("pointerdown", (e) => this._onDown(e));
    window.addEventListener("pointermove", (e) => this._onMove(e));
    window.addEventListener("pointerup", (e) => this._onUp(e));
    this.canvas.addEventListener("wheel", (e) => this._onWheel(e), { passive: false });
    this.canvas.addEventListener("dblclick", (e) => this._onDblClick(e));
    this.canvas.addEventListener("pointerleave", () => {
      if (!this.pointer.down) {
        this.hoverNode = null;
        this.hoverEdge = null;
        this.callbacks.onHover?.(null, null, 0, 0);
        this.requestDraw();
      }
    });
  }

  resize() {
    const rect = this.canvas.parentElement?.getBoundingClientRect() || this.canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.canvas.width = Math.floor(w * dpr);
    this.canvas.height = Math.floor(h * dpr);
    this.requestDraw();
  }

  screenToWorld(sx, sy) {
    return {
      x: (sx - this.width / 2) / this.cam.zoom + this.cam.x,
      y: (sy - this.height / 2) / this.cam.zoom + this.cam.y,
    };
  }

  setData(nodes, edges, keepPositions = true) {
    const prevPos = new Map();
    if (keepPositions) {
      for (const n of this.allNodes) {
        prevPos.set(n.id, {
          x: n.x,
          y: n.y,
          vx: n.vx,
          vy: n.vy,
          pinned: n.pinned,
        });
      }
    }

    const total = Math.max(1, nodes.length);
    const prepared = nodes.map((raw, idx) => {
      const old = prevPos.get(raw.id);
      const angle = (idx / total) * Math.PI * 2;
      const ring = 90 + Math.sqrt(idx) * 28;
      return {
        ...raw,
        x: old ? old.x : Math.cos(angle) * ring + (Math.random() - 0.5) * 24,
        y: old ? old.y : Math.sin(angle) * ring + (Math.random() - 0.5) * 24,
        vx: old ? old.vx : 0,
        vy: old ? old.vy : 0,
        pinned: old ? old.pinned : false,
        radius: 6.5 + Math.log2((raw.degree || 0) + 1) * 3.1,
      };
    });

    this.allNodes = prepared;
    this.nodeMap = new Map(prepared.map((n) => [n.id, n]));
    this.allEdges = edges.map((e) => ({ ...e }));

    // Place brand new connected nodes near their neighbor centroid for smooth updates
    if (keepPositions && prevPos.size > 0) {
      for (const n of this.allNodes) {
        if (prevPos.has(n.id)) continue;
        let sx = 0;
        let sy = 0;
        let cnt = 0;
        for (const e of this.allEdges) {
          const otherId = e.source === n.id ? e.target : e.target === n.id ? e.source : null;
          if (!otherId || !prevPos.has(otherId)) continue;
          const p = prevPos.get(otherId);
          sx += p.x;
          sy += p.y;
          cnt++;
        }
        if (cnt > 0) {
          n.x = sx / cnt + (Math.random() - 0.5) * 35;
          n.y = sy / cnt + (Math.random() - 0.5) * 35;
        }
      }
    }

    this.applyFilters(keepPositions && prevPos.size > 0);
  }

  applyFilters(softHeat = true) {
    const q = this.filters.searchQuery.trim().toLowerCase();
    this.searchMatches.clear();

    const visNodes = [];
    const visIds = new Set();
    for (const n of this.allNodes) {
      if (!this.filters.groups.has(n.group)) continue;
      visNodes.push(n);
      visIds.add(n.id);
      if (q) {
        const hay = [
          n.label,
          n.canonical_name,
          n.ref_id,
          n.summary_en,
          n.statement_en,
          n.text_en,
          n.keywords,
          n.location_id,
          ...(n.aliases || []),
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        if (hay.includes(q)) {
          this.searchMatches.add(n.id);
        }
      }
    }

    const visEdges = [];
    const pairBuckets = new Map();
    for (const e of this.allEdges) {
      if (!this.filters.edgeTypes.has(e.type)) continue;
      if (this.filters.hideUnaware && e.type === "knowledge" && e.stance === "unaware") continue;
      if (!visIds.has(e.source) || !visIds.has(e.target)) continue;
      const src = this.nodeMap.get(e.source);
      const tgt = this.nodeMap.get(e.target);
      if (!src || !tgt) continue;
      const pairKey = e.source < e.target ? `${e.source}|${e.target}` : `${e.target}|${e.source}`;
      const bucket = pairBuckets.get(pairKey) || [];
      const edgeObj = { ...e, srcNode: src, tgtNode: tgt, curveOffset: 0 };
      bucket.push(edgeObj);
      pairBuckets.set(pairKey, bucket);
      visEdges.push(edgeObj);
    }

    // Assign symmetric curve offsets for multi-edges between same two nodes
    for (const bucket of pairBuckets.values()) {
      const k = bucket.length;
      if (k <= 1) continue;
      const mid = (k - 1) / 2;
      for (let i = 0; i < k; i++) {
        const signFlip = bucket[i].source < bucket[i].target ? 1 : -1;
        bucket[i].curveOffset = (i - mid) * 26 * signFlip;
      }
    }

    this.visibleNodes = visNodes;
    this.visibleEdges = visEdges;
    this.reheat(softHeat ? 0.45 : 1.0);
    return {
      visibleNodeCount: visNodes.length,
      visibleEdgeCount: visEdges.length,
      matches: [...this.searchMatches],
    };
  }

  reheat(alpha = 0.85) {
    this.alpha = Math.max(this.alpha, alpha);
    this._startLoop();
  }

  unpinAll() {
    for (const n of this.allNodes) n.pinned = false;
    this.reheat(0.6);
  }

  setSelected(nodeId = null, edgeId = null) {
    this.selectedNodeId = nodeId;
    this.selectedEdgeId = edgeId;
    this.requestDraw();
  }

  focusNode(nodeId) {
    const n = this.nodeMap.get(nodeId);
    if (!n) return false;
    this.cam.x = n.x;
    this.cam.y = n.y;
    if (this.cam.zoom < 1.1) this.cam.zoom = 1.25;
    this.selectedNodeId = nodeId;
    this.selectedEdgeId = null;
    this.requestDraw();
    return true;
  }

  zoomBy(factor) {
    this.cam.zoom = Math.max(0.16, Math.min(3.8, this.cam.zoom * factor));
    this.requestDraw();
  }

  fitToScreen() {
    if (this.visibleNodes.length === 0) {
      this.cam = { x: 0, y: 0, zoom: 1 };
      this.requestDraw();
      return;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of this.visibleNodes) {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    }
    const spanX = Math.max(120, maxX - minX + 120);
    const spanY = Math.max(120, maxY - minY + 120);
    const padW = Math.max(200, this.width - 140);
    const padH = Math.max(200, this.height - 100);
    this.cam.x = (minX + maxX) / 2;
    this.cam.y = (minY + maxY) / 2;
    this.cam.zoom = Math.max(0.2, Math.min(1.6, Math.min(padW / spanX, padH / spanY)));
    this.requestDraw();
  }

  _nodeRadius(n) {
    return n.radius * this.physics.nodeScale;
  }

  _hitTestNode(wx, wy) {
    for (let i = this.visibleNodes.length - 1; i >= 0; i--) {
      const n = this.visibleNodes[i];
      const r = this._nodeRadius(n) + 4 / this.cam.zoom;
      const dx = wx - n.x;
      const dy = wy - n.y;
      if (dx * dx + dy * dy <= r * r) return n;
    }
    return null;
  }

  _edgeControlPoint(e) {
    const x0 = e.srcNode.x;
    const y0 = e.srcNode.y;
    const x1 = e.tgtNode.x;
    const y1 = e.tgtNode.y;
    const mx = (x0 + x1) / 2;
    const my = (y0 + y1) / 2;
    if (!e.curveOffset) return { cx: mx, cy: my };
    const dx = x1 - x0;
    const dy = y1 - y0;
    const len = Math.hypot(dx, dy) || 1;
    return {
      cx: mx - (dy / len) * e.curveOffset,
      cy: my + (dx / len) * e.curveOffset,
    };
  }

  _hitTestEdge(wx, wy) {
    const threshold = 7 / this.cam.zoom;
    let best = null;
    let bestDist = threshold;
    for (const e of this.visibleEdges) {
      const { cx, cy } = this._edgeControlPoint(e);
      const d = distToQuadBezier(wx, wy, e.srcNode.x, e.srcNode.y, cx, cy, e.tgtNode.x, e.tgtNode.y);
      if (d < bestDist) {
        bestDist = d;
        best = e;
      }
    }
    return best;
  }

  _localCoords(e) {
    const rect = this.canvas.getBoundingClientRect();
    return { sx: e.clientX - rect.left, sy: e.clientY - rect.top };
  }

  _onDown(e) {
    if (e.button !== 0) return;
    const { sx, sy } = this._localCoords(e);
    const { x: wx, y: wy } = this.screenToWorld(sx, sy);
    const hitN = this._hitTestNode(wx, wy);

    this.pointer.down = true;
    this.pointer.startX = sx;
    this.pointer.startY = sy;
    this.pointer.lastX = sx;
    this.pointer.lastY = sy;
    this.pointer.movedSq = 0;

    if (hitN) {
      this.pointer.mode = "drag";
      this.pointer.dragNode = hitN;
      hitN.vx = 0;
      hitN.vy = 0;
      this.reheat(0.35);
    } else {
      this.pointer.mode = "pan";
      this.pointer.dragNode = null;
    }
  }

  _onMove(e) {
    const { sx, sy } = this._localCoords(e);
    const dx = sx - this.pointer.lastX;
    const dy = sy - this.pointer.lastY;
    this.pointer.lastX = sx;
    this.pointer.lastY = sy;

    if (this.pointer.down) {
      const totalDx = sx - this.pointer.startX;
      const totalDy = sy - this.pointer.startY;
      this.pointer.movedSq = totalDx * totalDx + totalDy * totalDy;

      if (this.pointer.mode === "drag" && this.pointer.dragNode) {
        const w = this.screenToWorld(sx, sy);
        this.pointer.dragNode.x = w.x;
        this.pointer.dragNode.y = w.y;
        this.pointer.dragNode.vx = 0;
        this.pointer.dragNode.vy = 0;
        if (e.shiftKey) this.pointer.dragNode.pinned = true;
        this.alpha = Math.max(this.alpha, 0.25);
        this._startLoop();
      } else if (this.pointer.mode === "pan") {
        this.cam.x -= dx / this.cam.zoom;
        this.cam.y -= dy / this.cam.zoom;
        this.requestDraw();
      }
      return;
    }

    // Hover test only when pointer is inside canvas bounds
    if (sx < 0 || sy < 0 || sx > this.width || sy > this.height) return;
    this.callbacks.onCursorMove?.(sx, sy);
    const { x: wx, y: wy } = this.screenToWorld(sx, sy);
    const hitN = this._hitTestNode(wx, wy);
    const hitE = hitN ? null : this._hitTestEdge(wx, wy);

    if (hitN !== this.hoverNode || hitE !== this.hoverEdge) {
      this.hoverNode = hitN;
      this.hoverEdge = hitE;
      this.canvas.style.cursor = hitN || hitE ? "pointer" : "grab";
      this.requestDraw();
    }
    this.callbacks.onHover?.(hitN, hitE, sx, sy);
  }

  _onUp(e) {
    if (!this.pointer.down) return;
    const wasClick = this.pointer.movedSq <= 25;
    const { sx, sy } = this._localCoords(e);
    this.pointer.down = false;
    this.pointer.mode = null;
    this.pointer.dragNode = null;

    if (wasClick) {
      const { x: wx, y: wy } = this.screenToWorld(sx, sy);
      const hitN = this._hitTestNode(wx, wy);
      if (hitN) {
        this.selectedNodeId = hitN.id;
        this.selectedEdgeId = null;
        this.callbacks.onSelectNode?.(hitN);
        this.requestDraw();
        return;
      }
      const hitE = this._hitTestEdge(wx, wy);
      if (hitE) {
        this.selectedEdgeId = hitE.id;
        this.selectedNodeId = null;
        this.callbacks.onSelectEdge?.(hitE);
        this.requestDraw();
        return;
      }
      this.selectedNodeId = null;
      this.selectedEdgeId = null;
      this.callbacks.onClearSelection?.();
      this.requestDraw();
    }
  }

  _onDblClick(e) {
    const { sx, sy } = this._localCoords(e);
    const { x: wx, y: wy } = this.screenToWorld(sx, sy);
    const hitN = this._hitTestNode(wx, wy);
    if (hitN) {
      hitN.pinned = !hitN.pinned;
      this.requestDraw();
    }
  }

  _onWheel(e) {
    e.preventDefault();
    const { sx, sy } = this._localCoords(e);
    const before = this.screenToWorld(sx, sy);
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    this.cam.zoom = Math.max(0.16, Math.min(3.8, this.cam.zoom * factor));
    const after = this.screenToWorld(sx, sy);
    this.cam.x += before.x - after.x;
    this.cam.y += before.y - after.y;
    this.requestDraw();
  }

  requestDraw() {
    if (this.rafId === null) {
      this.rafId = requestAnimationFrame(() => {
        this.rafId = null;
        this._tick();
      });
    }
  }

  _startLoop() {
    this.requestDraw();
  }

  _stepPhysics() {
    const nodes = this.visibleNodes;
    const edges = this.visibleEdges;
    const nLen = nodes.length;
    if (nLen === 0 || this.alpha < 0.002) {
      this.alpha = 0;
      return;
    }

    const alpha = this.alpha;
    const repelK = this.physics.repel * 4.2;
    const centerK = this.physics.centerForce;
    const linkDist = this.physics.linkDist;

    // 1. Repulsion between visible nodes
    for (let i = 0; i < nLen; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nLen; j++) {
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 9) {
          dx = (Math.random() - 0.5) * 4;
          dy = (Math.random() - 0.5) * 4;
          d2 = 9;
        }
        const maxRange = 220000;
        if (d2 > maxRange) continue;
        const f = (repelK * alpha) / d2;
        const fx = dx * f;
        const fy = dy * f;
        if (!a.pinned && a !== this.pointer.dragNode) {
          a.vx -= fx;
          a.vy -= fy;
        }
        if (!b.pinned && b !== this.pointer.dragNode) {
          b.vx += fx;
          b.vy += fy;
        }
      }
    }

    // 2. Edge springs
    for (const e of edges) {
      const a = e.srcNode;
      const b = e.tgtNode;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.hypot(dx, dy) || 1;
      const targetMult =
        e.type === "relation" ? 0.92 : e.type === "co_occurrence" ? 1.2 : 1.0;
      const targetLen = linkDist * targetMult;
      const strength = e.type === "relation" ? 0.095 : e.type === "co_occurrence" ? 0.035 : 0.065;
      const force = ((dist - targetLen) / dist) * strength * alpha;
      const fx = dx * force;
      const fy = dy * force;
      if (!a.pinned && a !== this.pointer.dragNode) {
        a.vx += fx;
        a.vy += fy;
      }
      if (!b.pinned && b !== this.pointer.dragNode) {
        b.vx -= fx;
        b.vy -= fy;
      }
    }

    // 3. Center gravity + integration with damping
    for (const n of nodes) {
      if (n.pinned || n === this.pointer.dragNode) continue;
      n.vx = (n.vx - n.x * centerK * alpha) * 0.78;
      n.vy = (n.vy - n.y * centerK * alpha) * 0.78;
      const vMag = Math.hypot(n.vx, n.vy);
      if (vMag > 22) {
        n.vx = (n.vx / vMag) * 22;
        n.vy = (n.vy / vMag) * 22;
      }
      n.x += n.vx;
      n.y += n.vy;
    }

    this.alpha *= 0.965;
  }

  _tick() {
    this._stepPhysics();
    this._draw();
    if (this.alpha >= 0.002 || this.pointer.mode === "drag") {
      this.requestDraw();
    }
  }

  _edgeStyle(e) {
    if (e.type === "relation") {
      const color = e.value >= 0 ? EDGE_COLORS.relationPos : EDGE_COLORS.relationNeg;
      const w = 1.4 + Math.min(3.5, Math.abs(e.value || 0) / 28);
      return { color, width: w, dash: [] };
    }
    if (e.type === "knowledge") {
      if (e.stance === "knows") return { color: EDGE_COLORS.knows, width: 1.5, dash: [] };
      if (e.stance === "suspects") return { color: EDGE_COLORS.suspects, width: 1.4, dash: [5, 4] };
      if (e.stance === "believes_false")
        return { color: EDGE_COLORS.believes_false, width: 1.6, dash: [5, 3] };
      return { color: EDGE_COLORS.unaware, width: 1.0, dash: [2, 4] };
    }
    if (e.type === "co_occurrence") {
      return {
        color: EDGE_COLORS.co_occurrence,
        width: 0.9 + Math.min(2.2, Math.log2((e.weight || 1) + 1) * 0.8),
        dash: [],
      };
    }
    if (e.type === "entity_location" || e.type === "episode_location") {
      return { color: EDGE_COLORS.entity_location, width: 1.1, dash: [4, 4] };
    }
    if (e.type === "fact_subject") {
      return { color: EDGE_COLORS.fact_subject, width: 1.0, dash: [3, 4] };
    }
    if (e.type === "thread_entity") {
      return { color: EDGE_COLORS.thread_entity, width: 1.1, dash: [4, 3] };
    }
    return { color: EDGE_COLORS.episode_entity, width: 1.0, dash: [] };
  }

  _drawShape(ctx, group, x, y, r) {
    ctx.beginPath();
    if (group === "fact" || group === "location") {
      const k = group === "fact" ? r * 1.14 : r * 1.08;
      ctx.moveTo(x, y - k);
      ctx.lineTo(x + k, y);
      ctx.lineTo(x, y + k);
      ctx.lineTo(x - k, y);
      ctx.closePath();
    } else if (group === "faction" || group === "thread") {
      const sides = 6;
      const hr = r * 1.08;
      for (let i = 0; i < sides; i++) {
        const ang = (i / sides) * Math.PI * 2 - Math.PI / 6;
        const px = x + Math.cos(ang) * hr;
        const py = y + Math.sin(ang) * hr;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
    } else if (group === "item") {
      ctx.arc(x, y, r, 0, Math.PI * 2);
    } else {
      // Drafting-table square frame (2px architectural corner) for npc, user, episode
      const s = r * 0.96;
      ctx.roundRect(x - s, y - s, s * 2, s * 2, 2);
    }
  }

  _draw() {
    const ctx = this.ctx;
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);

    ctx.translate(this.width / 2, this.height / 2);
    ctx.scale(this.cam.zoom, this.cam.zoom);
    ctx.translate(-this.cam.x, -this.cam.y);

    const focusNodeId = this.hoverNode?.id || this.selectedNodeId;
    const focusEdge = this.hoverEdge || (this.selectedEdgeId ? this.visibleEdges.find((e) => e.id === this.selectedEdgeId) : null);

    const litNodes = new Set();
    const litEdges = new Set();
    const hasSearch = this.searchMatches.size > 0 || Boolean(this.filters.searchQuery.trim());

    if (focusNodeId) {
      litNodes.add(focusNodeId);
      for (const e of this.visibleEdges) {
        if (e.source === focusNodeId || e.target === focusNodeId) {
          litEdges.add(e.id);
          litNodes.add(e.source);
          litNodes.add(e.target);
        }
      }
    } else if (focusEdge) {
      litEdges.add(focusEdge.id);
      litNodes.add(focusEdge.source);
      litNodes.add(focusEdge.target);
    }

    const spotlightActive = Boolean(focusNodeId || focusEdge);

    // 1. Draw Edges
    for (const e of this.visibleEdges) {
      const st = this._edgeStyle(e);
      const isLit = spotlightActive ? litEdges.has(e.id) : true;
      const strokeColor = spotlightActive && isLit && (e.type === "episode_entity" || e.type === "co_occurrence") ? "#D94E2A" : st.color;
      ctx.save();
      ctx.globalAlpha = spotlightActive ? (isLit ? 0.94 : 0.1) : hasSearch ? 0.24 : 0.58;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = (isLit && spotlightActive ? st.width * 1.3 : st.width) / Math.max(0.7, Math.sqrt(this.cam.zoom));
      ctx.setLineDash(st.dash);

      const x0 = e.srcNode.x;
      const y0 = e.srcNode.y;
      const x1 = e.tgtNode.x;
      const y1 = e.tgtNode.y;
      const { cx, cy } = this._edgeControlPoint(e);

      ctx.beginPath();
      ctx.moveTo(x0, y0);
      if (e.curveOffset) {
        ctx.quadraticCurveTo(cx, cy, x1, y1);
      } else {
        ctx.lineTo(x1, y1);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Arrowhead for directed edges
      if (this.physics.showArrows && e.directed) {
        const tangX = e.curveOffset ? x1 - cx : x1 - x0;
        const tangY = e.curveOffset ? y1 - cy : y1 - y0;
        const ang = Math.atan2(tangY, tangX);
        const tgtR = this._nodeRadius(e.tgtNode) + 2;
        const tipX = x1 - Math.cos(ang) * tgtR;
        const tipY = y1 - Math.sin(ang) * tgtR;
        const head = Math.max(5, 7 / Math.sqrt(this.cam.zoom));
        ctx.fillStyle = strokeColor;
        ctx.beginPath();
        ctx.moveTo(tipX, tipY);
        ctx.lineTo(tipX - Math.cos(ang - 0.42) * head, tipY - Math.sin(ang - 0.42) * head);
        ctx.lineTo(tipX - Math.cos(ang + 0.42) * head, tipY - Math.sin(ang + 0.42) * head);
        ctx.closePath();
        ctx.fill();
      }

      // Edge label when lit by hover/selection
      if (spotlightActive && isLit && e.label && (this.cam.zoom > 0.45 || focusEdge?.id === e.id)) {
        const lx = e.curveOffset ? 0.25 * x0 + 0.5 * cx + 0.25 * x1 : (x0 + x1) / 2;
        const ly = e.curveOffset ? 0.25 * y0 + 0.5 * cy + 0.25 * y1 : (y0 + y1) / 2;
        ctx.font = `${Math.max(8.5, 9.5 / Math.sqrt(this.cam.zoom))}px 'IBM Plex Mono', monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const tw = ctx.measureText(e.label).width;
        ctx.fillStyle = "#11100E";
        ctx.fillRect(lx - tw / 2 - 5, ly - 7.5, tw + 10, 15);
        ctx.strokeStyle = "#D94E2A";
        ctx.lineWidth = 0.9 / Math.max(0.7, Math.sqrt(this.cam.zoom));
        ctx.strokeRect(lx - tw / 2 - 5, ly - 7.5, tw + 10, 15);
        ctx.fillStyle = "#EDE8DF";
        ctx.fillText(e.label, lx, ly);
      }

      ctx.restore();
    }

    // 2. Draw Nodes (Archival Drafting Table Square/Diamond Tokens)
    for (const n of this.visibleNodes) {
      const r = this._nodeRadius(n);
      const color = GROUP_COLORS[n.group] || "#D94E2A";
      const isFocused = n.id === focusNodeId;
      const isLit = spotlightActive ? litNodes.has(n.id) : true;
      const isMatch = this.searchMatches.has(n.id);

      let alpha = 1.0;
      if (spotlightActive && !isLit) alpha = 0.16;
      else if (!spotlightActive && hasSearch && !isMatch) alpha = 0.2;

      ctx.save();
      ctx.globalAlpha = alpha;

      // Dashed architectural selection/match frame
      if (isFocused || isMatch) {
        ctx.save();
        ctx.setLineDash([3, 2]);
        this._drawShape(ctx, n.group, n.x, n.y, r + 4.5);
        ctx.strokeStyle = isFocused ? color : "#C8963E";
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.restore();
      }

      // Outer ink card frame
      this._drawShape(ctx, n.group, n.x, n.y, r);
      ctx.fillStyle = n.active === false ? "#24211D" : "#181614";
      ctx.fill();

      ctx.lineWidth = isFocused ? 1.9 : n.pinned ? 1.8 : 1.35;
      ctx.strokeStyle = isFocused ? "#EDE8DF" : n.pinned ? "#C8963E" : color;
      ctx.stroke();

      // Centered semantic ink swatch inside node
      const coreR = Math.max(2.6, r * 0.36);
      ctx.fillStyle = n.active === false ? "#686259" : color;
      ctx.beginPath();
      ctx.roundRect(n.x - coreR, n.y - coreR, coreR * 2, coreR * 2, 1);
      ctx.fill();

      // Subtle pin indicator dot
      if (n.pinned) {
        ctx.beginPath();
        ctx.arc(n.x + r * 0.72, n.y - r * 0.72, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = "#C8963E";
        ctx.fill();
      }

      const showLabel =
        this.physics.showLabels &&
        (isFocused ||
          isMatch ||
          (spotlightActive && isLit) ||
          this.cam.zoom >= 0.72 ||
          (n.degree || 0) >= 3);

      if (showLabel && n.label) {
        const fontSize = Math.max(9.5, Math.min(12.5, 11.2 / Math.pow(this.cam.zoom, 0.25)));
        ctx.font = `${isFocused ? "600 " : "500 "}${fontSize}px 'DM Sans', system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const ty = n.y + r + 5;
        ctx.fillStyle = "rgba(17, 16, 14, 0.85)";
        const m = ctx.measureText(n.label);
        ctx.fillRect(n.x - m.width / 2 - 4, ty - 1, m.width + 8, fontSize + 3);
        ctx.fillStyle = isFocused ? "#EDE8DF" : "#C8C0B4";
        ctx.fillText(n.label, n.x, ty);
      }

      ctx.restore();
    }

    ctx.restore();
  }
}
