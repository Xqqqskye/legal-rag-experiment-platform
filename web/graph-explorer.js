/**
 * Editorial Knowledge Graph Explorer (`图谱可视化`)
 * Clean, calm, clutter-free interactive viewer for:
 *  1) ACL 2026 LegalGraphRAG 3-Layer HierarGraph (15,196 nodes / 73,349 edges / 61 communities)
 *  2) Platform Unified LegalKnowledgeGraph (29,854 statutes + 723 SPC cases + 6 active edge families)
 *
 * Visual Craft:
 *  - Crisp rounded pill-card nodes (zero text collision, 2-line typographic hierarchy, subtle elevation)
 *  - Sugiyama barycenter ordering in Layered Architecture mode (minimizes edge crossings)
 *  - Smooth port-to-port cubic Bézier curves; same-column arcs routed cleanly to outer margins
 *  - Progressive edge-label disclosure (quiet at rest; crisp Chinese pills on 1-hop hover/selection or toggle)
 *  - Drag cards, pan stage, wheel/button zoom, fit-to-view, and 1-click re-centering
 */
(function () {
  "use strict";

  const NODE_STYLES = {
    Cluster:        { color: "#5b5bd6", tint: "#f5f4ff", border: "#d8d5fc", label: "社区层",     lane: 0 },
    Cases:          { color: "#0d9488", tint: "#f0fdfa", border: "#b9ebe4", label: "案例层",     lane: 1 },
    Case:           { color: "#0d9488", tint: "#f0fdfa", border: "#b9ebe4", label: "最高法案例", lane: 0 },
    JudicialInterp: { color: "#5b5bd6", tint: "#f5f4ff", border: "#d8d5fc", label: "司法解释",   lane: 1 },
    Laws:           { color: "#2563eb", tint: "#eff6ff", border: "#c7ddfd", label: "刑法条文",   lane: 2 },
    Statute:        { color: "#2563eb", tint: "#eff6ff", border: "#c7ddfd", label: "现行法条",   lane: 2 },
    Crimes:         { color: "#b45309", tint: "#fffbeb", border: "#f5ddb0", label: "罪名层",     lane: 3 },
    LegacyStatute:  { color: "#b45309", tint: "#fffbeb", border: "#f5ddb0", label: "旧法 / 罚则", lane: 3 },
  };

  const EDGE_STYLES = {
    BELONGS_TO:           { color: "#6366f1", label: "归属社区",   dash: "" },
    SIMILAR_TO:           { color: "#14b8a6", label: "语义相似",   dash: "4 3" },
    RELATES_TO_LAW:       { color: "#3b82f6", label: "适用法条",   dash: "" },
    RELATED_CRIME:        { color: "#d97706", label: "规定罪名",   dash: "" },
    CASE_APPLIES_STATUTE: { color: "#14b8a6", label: "案例适用",   dash: "" },
    INTERPRETS:           { color: "#6366f1", label: "司法解释",   dash: "" },
    SUPERSEDES:           { color: "#d97706", label: "替代旧法",   dash: "" },
    REFERENCES:           { color: "#3b82f6", label: "法条引用",   dash: "5 3" },
    REVERSE_LIABILITY:    { color: "#dc2626", label: "反向罚则",   dash: "4 3" },
  };

  const CARD_W = 158;
  const CARD_H = 50;
  const CENTER_W = 172;
  const CENTER_H = 56;

  const state = {
    graphId: "hierar",     // "hierar" | "unified"
    layout: "layered",     // "layered" | "force"
    leftTab: "clusters",   // "clusters" | "laws"
    showAllLabels: false,
    overview: null,
    subgraph: null,
    hiddenEdges: new Set(),
    selectedNodeId: null,
    hoveredNodeId: null,
    positions: new Map(),  // id -> {x, y, w, h}
    stageBounds: { w: 1080, h: 640 },
    viewBox: { x: 0, y: 0, w: 1080, h: 640 },
    draggingNode: null,
    panning: null,
    initialized: false,
  };

  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function edgeStyle(rel) {
    return EDGE_STYLES[rel] || { color: "#64748b", label: rel, dash: "" };
  }
  function nodeStyle(type) {
    return NODE_STYLES[type] || { color: "#475569", tint: "#f8fafc", border: "#cbd5e1", label: type, lane: 1 };
  }

  function cleanStatuteText(raw) {
    return String(raw || "")
      .replace(/\r\n/g, "\n")
      .replace(/([^\n。；：！？…])\n(?=[^\n])/g, "$1")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function compactLegalName(raw) {
    let s = String(raw || "").trim();
    // Condense verbose SPC judicial interpretation prefixes while preserving exact subject & article
    s = s
      .replace(/^《?最高人民法院关于适用[〈《]?(?:中华人民共和国)?/, "")
      .replace(/^《?最高人民法院关于审理/, "")
      .replace(/^《?最高人民法院关于/, "")
      .replace(/[〉》]有关/g, "")
      .replace(/[〉》]/g, "")
      .replace(/^《/, "")
      .replace(/的若干规定》?/g, "规定")
      .replace(/的解释》?/g, "解释")
      .replace(/若干问题的解释（?([一二三四五])）?》?/g, "解释$1")
      .replace(/若干问题的规定》?/g, "规定")
      .replace(/》/g, "");
    return s.trim() || String(raw || "").trim();
  }

  function cardMeta(n) {
    const artSuffix = n.article_number ? ` · 第 ${n.article_number} 条` : "";
    const eyebrow =
      n.type === "Laws" ? `刑法 · 第 ${n.entry} 条`
      : n.type === "Cluster" ? `主题社区 · #${n.id}`
      : n.type === "Cases" ? `刑事案例 · #${n.caseId}`
      : n.type === "Statute" ? `现行法${artSuffix}`
      : n.type === "LegacyStatute" ? `旧法 / 罚则${artSuffix}`
      : n.type === "JudicialInterp" ? `司法解释${artSuffix}`
      : n.type === "Case" ? (n.case_type || "最高法案例")
      : "刑法罪名";

    let title = String(n.label || n.id || "").trim();
    if (n.type === "Laws" && (n.crimes || []).length) {
      title = n.crimes.slice(0, 2).join(" / ");
    } else if (n.type === "Cluster") {
      title = ((n.top_crimes || [])[0] ? `${n.top_crimes[0]}等` : title.replace(/^社区\s*#\d+\s*[·:]?\s*/, ""));
    } else if (n.type === "Cases") {
      title = ((n.crime || []).slice(0, 2).join("·")) || title;
    } else if (n.type === "JudicialInterp" || n.type === "Statute" || n.type === "LegacyStatute") {
      // Strip trailing article suffix since eyebrow already displays 第 X 条
      const baseLaw = n.law_key || title.replace(/第[零〇一二两三四五六七八九十百千0-9]+条.*$/, "");
      title = compactLegalName(baseLaw);
    }
    if (title.length > 11) title = title.slice(0, 10) + "…";
    return { eyebrow, title };
  }

  /* ==================== Data Loading ==================== */
  async function loadGraphExplorer(graphId) {
    if (graphId) state.graphId = graphId;
    document.querySelectorAll("[data-graph-switch]").forEach((b) => {
      b.classList.toggle("active", b.dataset.graphSwitch === state.graphId);
    });
    const status = document.getElementById("graphSubTitle");
    if (status) status.textContent = "正在加载图谱结构…";
    try {
      const res = await window.apiFetch(`/api/graph/overview?graph=${encodeURIComponent(state.graphId)}`);
      const ov = await res.json();
      if (!res.ok || !ov.available) throw new Error(ov.error || ov.detail || "图谱未就绪");
      state.overview = ov;
      renderMacroSchema(ov);
      renderLeftBrowser(ov);

      if (state.graphId === "hierar") {
        if (state.leftTab === "laws" && (ov.top_laws || []).length) {
          await loadSubgraph({ mode: "node", id: ov.top_laws[0].id });
        } else if ((ov.clusters || []).length) {
          await loadSubgraph({ mode: "cluster", id: ov.clusters[0].id });
        }
      } else {
        const firstHub = (ov.hubs || [])[0]?.id || "statute:民法典:686";
        await loadSubgraph({ mode: "node", id: firstHub });
      }
    } catch (err) {
      if (status) status.textContent = `加载失败：${err.message}`;
    }
  }

  async function loadSubgraph({ mode = "cluster", id = "", q = "" } = {}) {
    const status = document.getElementById("graphSubTitle");
    if (status) status.textContent = "正在展开关联子图…";
    try {
      // Keep subgraph crisp and airy (limit=8 cases -> ~16-24 readable cards total)
      const qs = new URLSearchParams({ graph: state.graphId, mode, id: String(id || ""), q: String(q || ""), limit: "8" });
      const res = await window.apiFetch(`/api/graph/subgraph?${qs.toString()}`);
      const sub = await res.json();
      if (!res.ok) throw new Error(sub.detail || "子图查询失败");

      // Filter out any Auditor-specific edges if present so view remains ultra clean
      sub.edges = (sub.edges || []).filter((e) => !String(e.relation || "").startsWith("AUDITOR_") && e.relation !== "GOLD_MISSED");
      const cleanCounts = {};
      for (const e of sub.edges) cleanCounts[e.relation] = (cleanCounts[e.relation] || 0) + 1;
      sub.edge_type_counts = cleanCounts;
      delete sub.repro_detail;

      state.subgraph = sub;
      state.hiddenEdges.clear();
      state.selectedNodeId = sub.center_id || (sub.nodes?.[0]?.id ?? null);
      state.hoveredNodeId = null;

      document.getElementById("graphCanvasTitle").textContent = sub.title || "知识图谱子图";
      if (status) {
        status.textContent = `${(sub.nodes || []).length} 个节点 · ${sub.edges.length} 条关系边${sub.subtitle ? ` · ${sub.subtitle}` : ""}`;
      }

      document.querySelectorAll(".gx-list-item").forEach((el) => {
        const match =
          (el.dataset.clusterId && el.dataset.clusterId === String(id)) ||
          (el.dataset.lawId && el.dataset.lawId === String(id)) ||
          (el.dataset.hubId && el.dataset.hubId === String(id));
        el.classList.toggle("active", Boolean(match));
      });

      computeLayout();
      fitViewBox();
      renderEdgeLegend();
      renderSvgGraph();
      renderInspector();
    } catch (err) {
      if (status) status.textContent = `子图查询失败：${err.message}`;
    }
  }

  /* ==================== Compact Single-Row Architecture Flow Strip ==================== */
  function renderMacroSchema(ov) {
    const strip = document.getElementById("gxMacroSchema");
    if (!strip) return;
    const layers = ov.layers || [];
    const stats = ov.stats || {};
    const totalEdges = Number(
      stats.total_edges ??
      Object.values(stats.edge_counts || {}).reduce((acc, v) => acc + Number(v || 0), 0)
    );

    const pills = layers
      .map((ly, i) => {
        const arrow = i < layers.length - 1 ? `<span class="gx-flow-arrow" aria-hidden="true">→</span>` : "";
        return `<div class="gx-flow-pill" title="${esc(ly.desc || "")}">
          <span class="gx-layer-dot" style="background:${esc(ly.color)}"></span>
          <span class="gx-flow-name">${esc(ly.name)}</span>
          <strong>${Number(ly.count || 0).toLocaleString()}</strong>
        </div>${arrow}`;
      })
      .join("");

    strip.innerHTML = `
      <div class="gx-flow-strip">
        <div class="gx-flow-chain">${pills}</div>
        <div class="gx-flow-meta">
          <span>关系边总计 <strong>${totalEdges.toLocaleString()}</strong></span>
        </div>
      </div>
    `;
  }

  /* ==================== Left Navigator (Clean: Communities + High-Freq Laws / Unified Hubs) ==================== */
  function renderLeftBrowser(ov) {
    const tabBar = document.getElementById("gxLeftTabs");
    const listBox = document.getElementById("gxLeftList");
    const quickBar = document.getElementById("gxQuickChips");
    if (!listBox) return;

    if (state.graphId === "hierar") {
      if (tabBar) {
        tabBar.classList.remove("hidden");
        tabBar.innerHTML = `
          <button type="button" class="dock-tab ${state.leftTab === "clusters" ? "active" : ""}" data-gx-left="clusters">主题社区 (${(ov.clusters || []).length})</button>
          <button type="button" class="dock-tab ${state.leftTab === "laws" ? "active" : ""}" data-gx-left="laws">高频刑法 (${(ov.top_laws || []).length})</button>
        `;
        tabBar.querySelectorAll("[data-gx-left]").forEach((btn) => {
          btn.addEventListener("click", () => {
            state.leftTab = btn.dataset.gxLeft;
            renderLeftBrowser(ov);
            if (state.leftTab === "laws" && (ov.top_laws || []).length) {
              loadSubgraph({ mode: "node", id: ov.top_laws[0].id });
            } else if ((ov.clusters || []).length) {
              loadSubgraph({ mode: "cluster", id: ov.clusters[0].id });
            }
          });
        });
      }
      if (quickBar) {
        quickBar.innerHTML = ["诈骗罪", "第264条", "第269条", "故意伤害罪", "走私"].map((kw) =>
          `<button type="button" class="example-chip" data-gx-q="${esc(kw)}">${esc(kw)}</button>`
        ).join("");
      }

      if (state.leftTab === "clusters") {
        listBox.innerHTML = (ov.clusters || []).map((c) => `
          <button type="button" class="gx-list-item" data-cluster-id="${esc(c.id)}">
            <div class="gx-list-top">
              <strong>#${esc(c.id)} ${esc((c.top_crimes || [])[0] || "综合社区")}</strong>
              <span class="mini-badge">${Number(c.case_count)} 案</span>
            </div>
            <small>${esc((c.summary || "").slice(0, 42))}</small>
          </button>`).join("");
        listBox.querySelectorAll("[data-cluster-id]").forEach((btn) => {
          btn.addEventListener("click", () => loadSubgraph({ mode: "cluster", id: btn.dataset.clusterId }));
        });
      } else {
        listBox.innerHTML = (ov.top_laws || []).map((lw) => `
          <button type="button" class="gx-list-item" data-law-id="${esc(lw.id)}">
            <div class="gx-list-top">
              <strong>${esc(lw.label)}</strong>
              <span class="mini-badge teal">${Number(lw.case_count)} 案</span>
            </div>
            <small>${esc((lw.crimes || []).join(" · ") || "刑法分则条文")}</small>
          </button>`).join("");
        listBox.querySelectorAll("[data-law-id]").forEach((btn) => {
          btn.addEventListener("click", () => loadSubgraph({ mode: "node", id: btn.dataset.lawId }));
        });
      }
    } else {
      if (tabBar) tabBar.classList.add("hidden");
      if (quickBar) {
        quickBar.innerHTML = ["民法典第686条", "公司法第47条", "民法典第1087条", "公司法第88条"].map((kw) =>
          `<button type="button" class="example-chip" data-gx-q="${esc(kw)}">${esc(kw)}</button>`
        ).join("");
      }
      listBox.innerHTML = (ov.hubs || []).map((h) => `
        <button type="button" class="gx-list-item" data-hub-id="${esc(h.id)}">
          <div class="gx-list-top"><strong>${esc(h.label)}</strong></div>
          <small>${esc(h.note)}</small>
        </button>`).join("");
      listBox.querySelectorAll("[data-hub-id]").forEach((btn) => {
        btn.addEventListener("click", () => loadSubgraph({ mode: "node", id: btn.dataset.hubId }));
      });
    }

    quickBar?.querySelectorAll("[data-gx-q]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const inp = document.getElementById("gxSearchInput");
        if (inp) inp.value = chip.dataset.gxQ;
        loadSubgraph({ mode: "search", q: chip.dataset.gxQ });
      });
    });
  }

  /* ==================== Layout Engines (Barycenter Layered Flow & Non-Overlapping Force) ==================== */
  function computeLayout() {
    const sub = state.subgraph;
    state.positions.clear();
    if (!sub || !(sub.nodes || []).length) return;
    const nodes = sub.nodes;
    const edges = sub.edges || [];

    // Adjacency map for barycenter crossing minimization
    const adj = new Map();
    for (const n of nodes) adj.set(n.id, new Set());
    for (const e of edges) {
      adj.get(e.source)?.add(e.target);
      adj.get(e.target)?.add(e.source);
    }

    if (state.layout === "layered") {
      const lanes = new Map();
      for (const n of nodes) {
        const lane = nodeStyle(n.type).lane;
        if (!lanes.has(lane)) lanes.set(lane, []);
        lanes.get(lane).push(n);
      }
      const laneKeys = [...lanes.keys()].sort((a, b) => a - b);
      const maxColCount = Math.max(...laneKeys.map((k) => lanes.get(k).length), 1);

      const W = Math.max(1080, laneKeys.length * 270);
      const rowGap = 76;
      const topPad = 86;
      const botPad = 56;
      const H = Math.max(620, topPad + botPad + (maxColCount - 1) * rowGap + CENTER_H);
      state.stageBounds = { w: W, h: H };

      const leftMargin = 128;
      const rightMargin = 128;
      const colSpan = laneKeys.length > 1 ? (W - leftMargin - rightMargin) / (laneKeys.length - 1) : 0;

      // Pass 1: Initial placement + Barycenter ordering from left to right
      const yById = new Map();
      laneKeys.forEach((lk, colIdx) => {
        const arr = lanes.get(lk);
        if (colIdx === 0) {
          arr.sort((a, b) => (b.is_center ? 1 : 0) - (a.is_center ? 1 : 0));
        } else {
          // Sort by average Y of connected nodes in earlier columns (minimizes crossings!)
          arr.sort((a, b) => {
            const avgY = (node) => {
              const ys = [];
              for (const nb of adj.get(node.id) || []) {
                if (yById.has(nb)) ys.push(yById.get(nb));
              }
              return ys.length ? ys.reduce((s, v) => s + v, 0) / ys.length : H / 2;
            };
            const diff = avgY(a) - avgY(b);
            if (Math.abs(diff) > 1) return diff;
            return (b.is_center ? 1 : 0) - (a.is_center ? 1 : 0);
          });
        }

        const x = laneKeys.length === 1 ? W / 2 : leftMargin + colIdx * colSpan;
        const colTotalH = (arr.length - 1) * rowGap;
        const startY = Math.max(topPad, (H - colTotalH) / 2);

        arr.forEach((n, rowIdx) => {
          const y = startY + rowIdx * rowGap;
          const w = n.is_center ? CENTER_W : CARD_W;
          const h = n.is_center ? CENTER_H : CARD_H;
          yById.set(n.id, y);
          state.positions.set(n.id, { x, y, w, h });
        });
      });
      return;
    }

    // Force-directed layout with generous card-box collision avoidance
    const W = 1280;
    const H = 780;
    state.stageBounds = { w: W, h: H };
    const cx = W / 2, cy = H / 2;
    const pos = new Map();
    const vel = new Map();
    nodes.forEach((n, idx) => {
      const w = n.is_center ? CENTER_W : CARD_W;
      const h = n.is_center ? CENTER_H : CARD_H;
      if (n.is_center) {
        pos.set(n.id, { x: cx, y: cy, w, h });
      } else {
        const angle = (2 * Math.PI * idx) / Math.max(1, nodes.length);
        const r = 240 + nodeStyle(n.type).lane * 48;
        pos.set(n.id, { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle), w, h });
      }
      vel.set(n.id, { vx: 0, vy: 0 });
    });

    const nodeIds = nodes.map((n) => n.id);
    for (let iter = 0; iter < 180; iter += 1) {
      for (let i = 0; i < nodeIds.length; i += 1) {
        for (let j = i + 1; j < nodeIds.length; j += 1) {
          const a = pos.get(nodeIds[i]), b = pos.get(nodeIds[j]);
          let dx = a.x - b.x, dy = a.y - b.y;
          let dist = Math.hypot(dx, dy) || 0.1;
          const force = 22000 / (dist * dist);
          dx /= dist; dy /= dist;
          vel.get(nodeIds[i]).vx += dx * force;
          vel.get(nodeIds[i]).vy += dy * force;
          vel.get(nodeIds[j]).vx -= dx * force;
          vel.get(nodeIds[j]).vy -= dy * force;

          // Generous card bounding-box separation so cards always breathe cleanly
          const minDx = (a.w + b.w) / 2 + 34;
          const minDy = (a.h + b.h) / 2 + 26;
          const ox = minDx - Math.abs(a.x - b.x);
          const oy = minDy - Math.abs(a.y - b.y);
          if (ox > 0 && oy > 0) {
            if (oy < ox) {
              const push = (a.y >= b.y ? 1 : -1) * oy * 0.45;
              vel.get(nodeIds[i]).vy += push;
              vel.get(nodeIds[j]).vy -= push;
            } else {
              const push = (a.x >= b.x ? 1 : -1) * ox * 0.45;
              vel.get(nodeIds[i]).vx += push;
              vel.get(nodeIds[j]).vx -= push;
            }
          }
        }
      }
      for (const e of edges) {
        const a = pos.get(e.source), b = pos.get(e.target);
        if (!a || !b) continue;
        const dx = b.x - a.x, dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 0.1;
        const ideal = e.relation === "SIMILAR_TO" ? 235 : 270;
        const k = (dist - ideal) * 0.028;
        const fx = (dx / dist) * k, fy = (dy / dist) * k;
        vel.get(e.source).vx += fx;
        vel.get(e.source).vy += fy;
        vel.get(e.target).vx -= fx;
        vel.get(e.target).vy -= fy;
      }
      for (const n of nodes) {
        const p = pos.get(n.id), v = vel.get(n.id);
        v.vx = (v.vx + (cx - p.x) * 0.008) * 0.74;
        v.vy = (v.vy + (cy - p.y) * 0.008) * 0.74;
        if (!n.is_center) {
          p.x = Math.max(p.w / 2 + 28, Math.min(W - p.w / 2 - 28, p.x + Math.max(-24, Math.min(24, v.vx))));
          p.y = Math.max(p.h / 2 + 28, Math.min(H - p.h / 2 - 28, p.y + Math.max(-24, Math.min(24, v.vy))));
        }
      }
    }
    // Deterministic post-pass: guarantee zero border-to-border touching cards
    for (let pass = 0; pass < 30; pass += 1) {
      let moved = false;
      for (let i = 0; i < nodeIds.length; i += 1) {
        for (let j = i + 1; j < nodeIds.length; j += 1) {
          const ni = nodes[i], nj = nodes[j];
          const a = pos.get(nodeIds[i]), b = pos.get(nodeIds[j]);
          const minDx = (a.w + b.w) / 2 + 28;
          const minDy = (a.h + b.h) / 2 + 22;
          const ox = minDx - Math.abs(a.x - b.x);
          const oy = minDy - Math.abs(a.y - b.y);
          if (ox > 0 && oy > 0) {
            moved = true;
            if (oy < ox) {
              const s = a.y >= b.y ? 1 : -1;
              if (!ni.is_center) a.y += s * oy * 0.55;
              if (!nj.is_center) b.y -= s * oy * 0.55;
            } else {
              const s = a.x >= b.x ? 1 : -1;
              if (!ni.is_center) a.x += s * ox * 0.55;
              if (!nj.is_center) b.x -= s * ox * 0.55;
            }
          }
        }
      }
      if (!moved) break;
    }
    for (const [id, p] of pos.entries()) state.positions.set(id, p);
  }

  function fitViewBox() {
    if (!state.positions.size) {
      state.viewBox = { x: 0, y: 0, w: state.stageBounds.w, h: state.stageBounds.h };
      return;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of state.positions.values()) {
      minX = Math.min(minX, p.x - p.w / 2);
      maxX = Math.max(maxX, p.x + p.w / 2);
      minY = Math.min(minY, p.y - p.h / 2);
      maxY = Math.max(maxY, p.y + p.h / 2);
    }
    const padX = 58;
    const padTop = state.layout === "layered" ? 74 : 44;
    const padBot = 42;
    const contentW = Math.max(680, maxX - minX + padX * 2);
    const contentH = Math.max(460, maxY - minY + padTop + padBot);
    state.viewBox = {
      x: minX - padX,
      y: minY - padTop,
      w: contentW,
      h: contentH,
    };
  }

  /* ==================== Interactive SVG Renderer ==================== */
  function renderEdgeLegend() {
    const bar = document.getElementById("gxEdgeLegend");
    if (!bar || !state.subgraph) return;
    const counts = state.subgraph.edge_type_counts || {};
    const entries = Object.entries(counts);
    if (!entries.length) { bar.innerHTML = ""; return; }
    bar.innerHTML = `<span class="note" style="margin:0 4px 0 0">关系筛选：</span>` + entries.map(([rel, cnt]) => {
      const st = edgeStyle(rel);
      const hidden = state.hiddenEdges.has(rel);
      return `<button type="button" class="gx-legend-btn ${hidden ? "muted" : ""}" data-toggle-rel="${esc(rel)}">
        <span class="gx-legend-line" style="border-top-color:${esc(st.color)};${st.dash ? "border-top-style:dashed;" : ""}"></span>
        <span>${esc(st.label)}</span>
        <strong>${cnt}</strong>
      </button>`;
    }).join("");
    bar.querySelectorAll("[data-toggle-rel]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rel = btn.dataset.toggleRel;
        if (state.hiddenEdges.has(rel)) state.hiddenEdges.delete(rel);
        else state.hiddenEdges.add(rel);
        renderEdgeLegend();
        renderSvgGraph();
      });
    });
  }

  function renderSvgGraph() {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg || !state.subgraph) return;
    const sub = state.subgraph;
    const nodes = sub.nodes || [];
    const edges = (sub.edges || []).filter((e) => !state.hiddenEdges.has(e.relation));
    const vb = state.viewBox;
    svg.setAttribute("viewBox", `${vb.x.toFixed(1)} ${vb.y.toFixed(1)} ${vb.w.toFixed(1)} ${vb.h.toFixed(1)}`);

    if (!nodes.length) {
      svg.innerHTML = `<text x="540" y="320" text-anchor="middle" fill="#8a92a1" font-size="14">暂无可展示的图谱节点</text>`;
      return;
    }

    const focusId = state.hoveredNodeId;
    const neighborSet = new Set();
    if (focusId) {
      neighborSet.add(focusId);
      for (const e of edges) {
        if (e.source === focusId) neighborSet.add(e.target);
        if (e.target === focusId) neighborSet.add(e.source);
      }
    }

    const colors = new Set(Object.values(EDGE_STYLES).map((x) => x.color));
    colors.add("#64748b");
    const defs = `<defs>
      <filter id="gxCardShadow" x="-12%" y="-18%" width="124%" height="145%">
        <feDropShadow dx="0" dy="2" stdDeviation="3.2" flood-color="#0f172a" flood-opacity="0.07"/>
      </filter>
      <filter id="gxCardShadowActive" x="-15%" y="-20%" width="130%" height="155%">
        <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#0f172a" flood-opacity="0.14"/>
      </filter>
      ${[...colors]
        .map((c) => {
          const id = "arr_" + c.replace("#", "");
          return `<marker id="${id}" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="${c}"/></marker>`;
        })
        .join("")}
    </defs>`;

    // Clean architectural swimlane column guides in layered mode
    let laneBg = "";
    if (state.layout === "layered") {
      const laneTitles = state.graphId === "hierar"
        ? { 0: "Ontology · 社区层", 1: "Fact · 案例特征层", 2: "Rule · 刑法条文层", 3: "Fact · 罪名锚点层" }
        : { 0: "最高法案例层", 1: "司法解释 / 过渡规则", 2: "现行法条核心层", 3: "旧法 / 反向罚则层" };

      const laneCenters = new Map();
      let minTop = Infinity;
      let maxBot = -Infinity;
      for (const n of nodes) {
        const lk = nodeStyle(n.type).lane;
        const p = state.positions.get(n.id);
        if (!p) continue;
        if (!laneCenters.has(lk)) laneCenters.set(lk, []);
        laneCenters.get(lk).push(p.x);
        minTop = Math.min(minTop, p.y - p.h / 2);
        maxBot = Math.max(maxBot, p.y + p.h / 2);
      }

      laneBg = [...laneCenters.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([lk, xs]) => {
          const x = xs.reduce((s, v) => s + v, 0) / xs.length;
          const colW = 204;
          const yTop = minTop - 52;
          const yHeight = Math.max(240, maxBot - minTop + 76);
          return `<g class="gx-lane-col">
            <rect x="${(x - colW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${colW}" height="${yHeight.toFixed(1)}" rx="16" fill="rgba(255,255,255,0.52)" stroke="#ece9e1" stroke-width="1"/>
            <rect x="${(x - 74).toFixed(1)}" y="${(yTop + 10).toFixed(1)}" width="148" height="24" rx="12" fill="#f3f1ea" stroke="#e4e0d5"/>
            <text x="${x.toFixed(1)}" y="${(yTop + 26).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="650" fill="#4f5868">${esc(laneTitles[lk] || `Layer ${lk}`)}</text>
          </g>`;
        })
        .join("");
    }

    // Edges: smooth port-to-port cubic Bézier curves + de-overlapped pill positions
    const placedLabels = [];
    const evalCubic = (p0, p1, p2, p3, t) => {
      const mt = 1 - t;
      return mt * mt * mt * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t * t * t * p3;
    };

    const edgeSvg = edges.map((e, idx) => {
      const p1 = state.positions.get(e.source);
      const p2 = state.positions.get(e.target);
      if (!p1 || !p2) return "";
      const st = edgeStyle(e.relation);
      const sameCol = Math.abs(p2.x - p1.x) < 40;
      let pathD = "";
      let lx = 0;
      let ly = 0;

      if (sameCol) {
        const side = idx % 2 === 0 ? -1 : 1;
        const sx = p1.x + side * (p1.w / 2);
        const sy = p1.y;
        const tx = p2.x + side * (p2.w / 2 + 4);
        const ty = p2.y;
        const bulge = side * Math.min(76, 38 + Math.abs(ty - sy) * 0.16);
        const cx = sx + bulge;
        pathD = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${cx.toFixed(1)} ${sy.toFixed(1)}, ${cx.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
        const t = [0.42, 0.50, 0.58][idx % 3];
        lx = evalCubic(sx, cx, cx, tx, t);
        ly = evalCubic(sy, sy, ty, ty, t);
      } else {
        const goRight = p2.x > p1.x;
        const sx = p1.x + (goRight ? p1.w / 2 : -p1.w / 2);
        const sy = p1.y;
        const tx = p2.x + (goRight ? -(p2.w / 2 + 5) : (p2.w / 2 + 5));
        const ty = p2.y;
        const midX = (sx + tx) / 2;
        pathD = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${midX.toFixed(1)} ${sy.toFixed(1)}, ${midX.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
        // Stagger along the curve so dense fanout labels spread cleanly
        const t = [0.36, 0.50, 0.64][idx % 3];
        lx = evalCubic(sx, midX, midX, tx, t);
        ly = evalCubic(sy, sy, ty, ty, t);
      }

      const pillW = Math.max(46, st.label.length * 10.5 + 14);
      const pillH = 20;
      for (let attempt = 0; attempt < 10; attempt += 1) {
        const hit = placedLabels.find(
          (b) => Math.abs(b.x - lx) < (b.w + pillW) / 2 + 4 && Math.abs(b.y - ly) < pillH + 2
        );
        if (!hit) break;
        ly += (attempt % 2 === 0 ? 1 : -1) * (pillH + 3) * Math.ceil((attempt + 1) / 2);
      }
      placedLabels.push({ x: lx, y: ly, w: pillW });

      const marker = `url(#arr_${st.color.replace("#", "")})`;
      const baseOp = sameCol ? 0.28 : 0.48;
      const baseStroke = sameCol ? 1.25 : 1.5;

      return `<g class="gx-edge" data-source="${esc(e.source)}" data-target="${esc(e.target)}" data-base-op="${baseOp}" data-base-w="${baseStroke}" opacity="${baseOp}">
        <path class="gx-edge-path" d="${pathD}" fill="none" stroke="${st.color}" stroke-width="${baseStroke}" stroke-linecap="round" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""} marker-end="${marker}"/>
        <g class="gx-edge-label" transform="translate(${lx.toFixed(1)},${ly.toFixed(1)})" style="display:${state.showAllLabels ? "inline" : "none"};pointer-events:none">
          <rect x="${(-pillW / 2).toFixed(1)}" y="-9" width="${pillW.toFixed(1)}" height="18" rx="9" fill="#ffffff" stroke="${st.color}" stroke-width="1" opacity="0.96"/>
          <text y="3.5" text-anchor="middle" font-size="9.5" font-weight="600" fill="${st.color}">${esc(st.label)}</text>
        </g>
      </g>`;
    }).join("");

    // Crisp Pill-Card Nodes (DOM stays intact on hover & click — zero thrash!)
    const nodeSvg = nodes.map((n) => {
      const p = state.positions.get(n.id);
      if (!p) return "";
      const st = nodeStyle(n.type);
      const { eyebrow, title } = cardMeta(n);
      const isSelected = n.id === state.selectedNodeId;
      const hw = p.w / 2;
      const hh = p.h / 2;

      return `<g class="gx-node ${isSelected ? "selected" : ""}" data-node-id="${esc(n.id)}" data-color="${esc(st.color)}" data-border="${esc(st.border)}" data-center="${n.is_center ? "1" : "0"}" transform="translate(${p.x.toFixed(1)},${p.y.toFixed(1)})" style="cursor:pointer">
        <rect class="gx-node-halo" x="${(-hw - 4).toFixed(1)}" y="${(-hh - 4).toFixed(1)}" width="${(p.w + 8).toFixed(1)}" height="${(p.h + 8).toFixed(1)}" rx="15" fill="none" stroke="${st.color}" stroke-width="2" opacity="${isSelected ? 0.28 : 0}"/>
        <rect class="gx-node-card" x="${(-hw).toFixed(1)}" y="${(-hh).toFixed(1)}" width="${p.w}" height="${p.h}" rx="12" fill="#ffffff" stroke="${isSelected || n.is_center ? st.color : st.border}" stroke-width="${isSelected || n.is_center ? 2 : 1.25}" filter="${isSelected || n.is_center ? "url(#gxCardShadowActive)" : "url(#gxCardShadow)"}"/>
        <rect x="${(-hw + 1).toFixed(1)}" y="${(-hh + 8).toFixed(1)}" width="4" height="${(p.h - 16).toFixed(1)}" rx="2" fill="${st.color}"/>
        <circle cx="${(-hw + 15).toFixed(1)}" cy="${(-hh + 16).toFixed(1)}" r="3.2" fill="${st.color}" opacity="0.85"/>
        <text x="${(-hw + 23).toFixed(1)}" y="${(-hh + 19.5).toFixed(1)}" font-size="9.5" font-weight="650" fill="${st.color}" letter-spacing="0.2">${esc(eyebrow)}</text>
        <text x="${(-hw + 13).toFixed(1)}" y="${(hh - 12).toFixed(1)}" font-size="${n.is_center ? 12.5 : 12}" font-weight="${n.is_center || isSelected ? 700 : 600}" fill="#151b26">${esc(title)}</text>
      </g>`;
    }).join("");

    svg.innerHTML = defs + laneBg + edgeSvg + nodeSvg;
    bindSvgNodeEvents(svg);
    applyGraphFocusState();
  }

  function applyGraphFocusState() {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    const focusId = state.hoveredNodeId;
    const neighborSet = new Set();
    if (focusId) {
      neighborSet.add(focusId);
      svg.querySelectorAll(".gx-edge").forEach((eg) => {
        if (eg.dataset.source === focusId) neighborSet.add(eg.dataset.target);
        if (eg.dataset.target === focusId) neighborSet.add(eg.dataset.source);
      });
    }

    svg.querySelectorAll(".gx-edge").forEach((eg) => {
      const isFocusedEdge = Boolean(focusId && (eg.dataset.source === focusId || eg.dataset.target === focusId));
      const dimmed = Boolean(focusId && !isFocusedEdge);
      const baseOp = Number(eg.dataset.baseOp || 0.45);
      const baseW = Number(eg.dataset.baseW || 1.5);
      eg.setAttribute("opacity", String(dimmed ? 0.08 : isFocusedEdge ? 0.96 : baseOp));
      const path = eg.querySelector(".gx-edge-path");
      if (path) path.setAttribute("stroke-width", String(isFocusedEdge ? 2.15 : baseW));
      const lbl = eg.querySelector(".gx-edge-label");
      if (lbl) {
        const show = !dimmed && (isFocusedEdge || state.showAllLabels);
        lbl.style.display = show ? "inline" : "none";
      }
    });

    svg.querySelectorAll(".gx-node").forEach((ng) => {
      const nid = ng.dataset.nodeId;
      const isSelected = nid === state.selectedNodeId;
      const isHovered = nid === state.hoveredNodeId;
      const isCenter = ng.dataset.center === "1";
      const dimmed = Boolean(focusId && !neighborSet.has(nid));
      const color = ng.dataset.color || "#2563eb";
      const border = ng.dataset.border || "#cbd5e1";

      ng.classList.toggle("selected", isSelected);
      ng.setAttribute("opacity", String(dimmed ? 0.2 : 1));
      const halo = ng.querySelector(".gx-node-halo");
      if (halo) halo.setAttribute("opacity", String(isSelected ? 0.28 : 0));
      const card = ng.querySelector(".gx-node-card");
      if (card) {
        card.setAttribute("stroke", isSelected || isHovered || isCenter ? color : border);
        card.setAttribute("stroke-width", String(isSelected || isCenter ? 2 : 1.25));
        card.setAttribute("filter", isSelected || isHovered || isCenter ? "url(#gxCardShadowActive)" : "url(#gxCardShadow)");
      }
    });
  }

  function svgPoint(svg, clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    const vb = state.viewBox;
    return {
      x: vb.x + ((clientX - rect.left) / rect.width) * vb.w,
      y: vb.y + ((clientY - rect.top) / rect.height) * vb.h,
    };
  }

  function bindSvgNodeEvents(svg) {
    svg.querySelectorAll(".gx-node").forEach((g) => {
      const nid = g.dataset.nodeId;
      g.addEventListener("mouseenter", () => {
        if (state.draggingNode) return;
        state.hoveredNodeId = nid;
        applyGraphFocusState();
      });
      g.addEventListener("mouseleave", () => {
        if (state.draggingNode) return;
        if (state.hoveredNodeId === nid) state.hoveredNodeId = null;
        applyGraphFocusState();
      });
      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedNodeId = nid;
        applyGraphFocusState();
        renderInspector();
      });
      g.addEventListener("mousedown", (ev) => {
        ev.stopPropagation();
        state.selectedNodeId = nid;
        applyGraphFocusState();
        renderInspector();
        const pt = svgPoint(svg, ev.clientX, ev.clientY);
        const cur = state.positions.get(nid) || { x: pt.x, y: pt.y, w: CARD_W, h: CARD_H };
        state.draggingNode = {
          id: nid, sx: ev.clientX, sy: ev.clientY,
          ox: cur.x - pt.x, oy: cur.y - pt.y, w: cur.w, h: cur.h, moved: false,
        };
      });
    });
  }

  function initCanvasPanZoom() {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    svg.addEventListener("mousedown", (ev) => {
      if (ev.target.closest(".gx-node")) return;
      state.panning = { sx: ev.clientX, sy: ev.clientY, vx: state.viewBox.x, vy: state.viewBox.y };
      svg.style.cursor = "grabbing";
    });
    window.addEventListener("mousemove", (ev) => {
      if (state.draggingNode) {
        if (!state.draggingNode.moved && Math.hypot(ev.clientX - state.draggingNode.sx, ev.clientY - state.draggingNode.sy) < 4) {
          return;
        }
        const pt = svgPoint(svg, ev.clientX, ev.clientY);
        state.positions.set(state.draggingNode.id, {
          x: pt.x + state.draggingNode.ox,
          y: pt.y + state.draggingNode.oy,
          w: state.draggingNode.w,
          h: state.draggingNode.h,
        });
        state.draggingNode.moved = true;
        renderSvgGraph();
      } else if (state.panning) {
        const rect = svg.getBoundingClientRect();
        const dx = ((ev.clientX - state.panning.sx) / rect.width) * state.viewBox.w;
        const dy = ((ev.clientY - state.panning.sy) / rect.height) * state.viewBox.h;
        state.viewBox.x = state.panning.vx - dx;
        state.viewBox.y = state.panning.vy - dy;
        svg.setAttribute("viewBox", `${state.viewBox.x.toFixed(1)} ${state.viewBox.y.toFixed(1)} ${state.viewBox.w.toFixed(1)} ${state.viewBox.h.toFixed(1)}`);
      }
    });
    window.addEventListener("mouseup", () => {
      if (state.draggingNode) {
        const wasMoved = state.draggingNode.moved;
        state.draggingNode = null;
        if (!wasMoved) applyGraphFocusState();
      }
      if (state.panning) {
        state.panning = null;
        svg.style.cursor = "grab";
      }
    });
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      zoomViewBox(ev.deltaY > 0 ? 1.12 : 0.89, ev.clientX, ev.clientY);
    }, { passive: false });
  }

  function zoomViewBox(factor, clientX, clientY) {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    const vb = state.viewBox;
    const nw = Math.max(420, Math.min(2800, vb.w * factor));
    const nh = (nw * vb.h) / Math.max(1, vb.w);
    let cx = vb.x + vb.w / 2;
    let cy = vb.y + vb.h / 2;
    if (clientX !== undefined && clientY !== undefined) {
      const pt = svgPoint(svg, clientX, clientY);
      cx = pt.x; cy = pt.y;
    }
    const rx = (cx - vb.x) / vb.w;
    const ry = (cy - vb.y) / vb.h;
    state.viewBox = { x: cx - rx * nw, y: cy - ry * nh, w: nw, h: nh };
    svg.setAttribute("viewBox", `${state.viewBox.x.toFixed(1)} ${state.viewBox.y.toFixed(1)} ${state.viewBox.w.toFixed(1)} ${state.viewBox.h.toFixed(1)}`);
  }

  /* ==================== Right Node Inspector (Clean & Auditor-Free) ==================== */
  function renderInspector() {
    const box = document.getElementById("gxInspectorBody");
    if (!box || !state.subgraph) return;
    const sub = state.subgraph;
    const node = (sub.nodes || []).find((n) => n.id === state.selectedNodeId) || (sub.nodes || [])[0];
    if (!node) {
      box.innerHTML = `<p class="note">点击画布中的任意卡片查看法条原文、要素清单与关联节点。</p>`;
      return;
    }
    const st = nodeStyle(node.type);

    let extraHtml = "";
    if (node.type === "Cluster") {
      const crimes = (node.top_crimes || []).map((c, i) => `<span class="mini-badge">${esc(c)}${node.top_crime_counts?.[i] ? ` (${node.top_crime_counts[i]})` : ""}</span>`).join("");
      extraHtml = `<div class="gx-text-box" style="margin-top:8px">${esc(node.summary || "")}</div>
        ${crimes ? `<div class="turn-badges" style="margin-top:8px">${crimes}</div>` : ""}`;
    } else if (node.type === "Laws") {
      const deps = (node.judge_dep || []).map((d) => `<li>${esc(d)}</li>`).join("");
      const rels = (node.related_laws || []).map((r) => `<li>${esc(cleanStatuteText(r))}</li>`).join("");
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">${(node.crimes || []).slice(0, 5).map((c) => `<span class="mini-badge teal">${esc(c)}</span>`).join("")}</div>
        <div class="gx-text-box">${esc(cleanStatuteText(node.description || ""))}</div>
        ${deps ? `<h4 style="margin-top:12px">构成要件要素（${node.judge_dep.length} 项）</h4><ol class="gx-check-list">${deps}</ol>` : ""}
        ${rels ? `<details class="turn-details"><summary>关联司法解释（${node.related_laws.length} 条）</summary><ul>${rels}</ul></details>` : ""}
      `;
    } else if (node.type === "Cases") {
      const charges = (node.crime || []).map((c) => `<span class="mini-badge warn">${esc(c)}</span>`).join("");
      const laws = (node.law || []).map((l) => `<span class="mini-badge">刑法第${esc(l)}条</span>`).join("");
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">${charges}${laws}</div>
        <div class="gx-text-box">${esc(cleanStatuteText(node.description || ""))}</div>
      `;
    } else if (node.type === "Statute" || node.type === "LegacyStatute" || node.type === "JudicialInterp") {
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">
          ${node.effective_date ? `<span class="mini-badge teal">施行 ${esc(node.effective_date)}</span>` : ""}
          ${node.norm_type ? `<span class="mini-badge">${esc(node.norm_type)}</span>` : ""}
          ${node.domain ? `<span class="mini-badge">${esc(node.domain)}</span>` : ""}
        </div>
        ${node.change_summary ? `<div class="calc-warn" style="margin:6px 0">${esc(node.change_summary)}</div>` : ""}
        <div class="gx-text-box">${esc(cleanStatuteText(node.description || ""))}</div>
      `;
    } else if (node.type === "Case") {
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">
          ${node.case_type ? `<span class="mini-badge teal">${esc(node.case_type)}</span>` : ""}
          ${node.stance ? `<span class="mini-badge">${esc(node.stance)}</span>` : ""}
          ${(node.tags || []).slice(0, 4).map((t) => `<span class="mini-badge">${esc(t)}</span>`).join("")}
        </div>
        <p class="note" style="color:var(--text)"><strong>${esc(node.full_title || node.label)}</strong></p>
        <div class="gx-text-box" style="margin-top:6px">${esc(cleanStatuteText(node.description || ""))}</div>
      `;
    }

    const nodeMap = new Map((sub.nodes || []).map((n) => [n.id, n]));
    const relEdges = (sub.edges || []).filter((e) => e.source === node.id || e.target === node.id);
    const edgesHtml = relEdges.slice(0, 14).map((e) => {
      const out = e.source === node.id;
      const other = nodeMap.get(out ? e.target : e.source);
      const est = edgeStyle(e.relation);
      const shortOther = other ? compactLegalName(other.label || other.id) : "";
      return `<div class="gx-edge-item" data-jump-node="${esc(other?.id || "")}" title="${esc(other?.label || "")}">
        <span class="gx-rel-dot" style="background:${esc(est.color)}"></span>
        <span class="gx-edge-dir">${out ? "→" : "←"} ${esc(est.label)}</span>
        <strong>${esc(shortOther)}</strong>
      </div>`;
    }).join("");

    box.innerHTML = `
      <div class="gx-insp-head">
        <span class="gx-layer-dot" style="background:${esc(st.color)}"></span>
        <span class="mini-badge">${esc(st.label)}</span>
      </div>
      <h3 style="margin:6px 0 4px;font-size:15px">${esc(node.label || node.id)}</h3>
      ${extraHtml}
      <div style="margin-top:12px"><button type="button" class="secondary-btn" id="gxRecenterBtn" style="width:100%">以此节点为中心展开子图</button></div>
      ${edgesHtml ? `<h4 style="margin-top:14px">直接关联节点（${relEdges.length}）</h4><div class="gx-edge-list">${edgesHtml}</div>` : ""}
    `;

    document.getElementById("gxRecenterBtn")?.addEventListener("click", () => {
      loadSubgraph({ mode: node.type === "Cluster" ? "cluster" : "node", id: node.id });
    });
    box.querySelectorAll("[data-jump-node]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!el.dataset.jumpNode) return;
        state.selectedNodeId = el.dataset.jumpNode;
        applyGraphFocusState();
        renderInspector();
      });
    });
  }

  /* ==================== Bindings ==================== */
  function initBindings() {
    if (state.initialized) return;
    state.initialized = true;

    document.querySelectorAll("[data-graph-switch]").forEach((btn) => {
      btn.addEventListener("click", () => loadGraphExplorer(btn.dataset.graphSwitch));
    });
    document.querySelectorAll("[data-gx-layout]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layout = btn.dataset.gxLayout;
        document.querySelectorAll("[data-gx-layout]").forEach((b) => b.classList.toggle("active", b === btn));
        computeLayout();
        fitViewBox();
        renderSvgGraph();
      });
    });
    const labelToggle = document.getElementById("gxToggleLabels");
    labelToggle?.addEventListener("click", () => {
      state.showAllLabels = !state.showAllLabels;
      labelToggle.classList.toggle("active", state.showAllLabels);
      applyGraphFocusState();
    });
    const searchBtn = document.getElementById("gxSearchBtn");
    const searchInput = document.getElementById("gxSearchInput");
    const doSearch = () => {
      const q = (searchInput?.value || "").trim();
      if (q) loadSubgraph({ mode: "search", q });
    };
    searchBtn?.addEventListener("click", doSearch);
    searchInput?.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); doSearch(); } });

    document.getElementById("gxZoomIn")?.addEventListener("click", () => zoomViewBox(0.84));
    document.getElementById("gxZoomOut")?.addEventListener("click", () => zoomViewBox(1.18));
    document.getElementById("gxZoomReset")?.addEventListener("click", () => {
      computeLayout();
      fitViewBox();
      renderSvgGraph();
    });

    initCanvasPanZoom();
  }

  window.GraphExplorerUI = {
    load: () => {
      initBindings();
      if (!state.overview) loadGraphExplorer(state.graphId);
    },
    switchGraph: (gid) => {
      initBindings();
      loadGraphExplorer(gid);
    },
    searchTerm: async (term, gid) => {
      initBindings();
      if (gid && (state.graphId !== gid || !state.overview)) {
        await loadGraphExplorer(gid);
      }
      const inp = document.getElementById("gxSearchInput");
      if (inp) inp.value = term;
      await loadSubgraph({ mode: "search", q: term });
    },
  };
})();
