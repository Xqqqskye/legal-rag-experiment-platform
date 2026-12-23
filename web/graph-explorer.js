/**
 * Interactive Knowledge Graph Explorer (`图谱可视化`)
 * Renders live subgraphs from BOTH:
 *  1) ACL 2026 LegalGraphRAG 3-layer HierarGraph (15,196 nodes / 73,349 edges) + Auditor ablation replays
 *  2) Platform unified LegalKnowledgeGraph (29,854 statutes + 723 SPC cases + 6 edge families)
 *
 * Features:
 *  - Macro inter-layer relationship schema strip (shows exact directed edges & live counts between layers)
 *  - Two layout engines: Layered Swimlane View (explicitly separates layers!) & Interactive Force-Directed View
 *  - Drag individual nodes, pan background, wheel/button zoom, hover 1-hop highlight, click edge-type filter
 *  - Right inspector with full article text, Rule Layer diagnostic checklist (judge_dep), & 1-click re-center
 */
(function () {
  "use strict";

  const NODE_STYLES = {
    Cluster: { color: "#7c3aed", bg: "#f5f3ff", stroke: "#7c3aed", label: "Ontology 社区", lane: 0, radius: 26 },
    QueryCase: { color: "#0f172a", bg: "#e2e8f0", stroke: "#0f172a", label: "待判测试案", lane: 0, radius: 26 },
    Cases: { color: "#0f766e", bg: "#ecfdf5", stroke: "#0f766e", label: "Fact 案例", lane: 1, radius: 17 },
    Case: { color: "#0f766e", bg: "#ecfdf5", stroke: "#0f766e", label: "最高法案例", lane: 0, radius: 20 },
    JudicialInterp: { color: "#7c3aed", bg: "#f5f3ff", stroke: "#7c3aed", label: "司法解释/过渡", lane: 1, radius: 20 },
    Laws: { color: "#1d4ed8", bg: "#eff6ff", stroke: "#1d4ed8", label: "Fact+Rule 法条", lane: 2, radius: 21 },
    Statute: { color: "#1d4ed8", bg: "#eff6ff", stroke: "#1d4ed8", label: "现行法条", lane: 2, radius: 22 },
    Crimes: { color: "#d97706", bg: "#fffbeb", stroke: "#d97706", label: "Fact 罪名", lane: 3, radius: 19 },
    LegacyStatute: { color: "#d97706", bg: "#fffbeb", stroke: "#d97706", label: "旧法/罚则", lane: 3, radius: 19 },
  };

  const EDGE_STYLES = {
    BELONGS_TO: { color: "#8b5cf6", label: "BELONGS_TO · 归属社区", dash: "" },
    SIMILAR_TO: { color: "#14b8a6", label: "SIMILAR_TO · kNN相似", dash: "4 3" },
    RELATES_TO_LAW: { color: "#3b82f6", label: "RELATES_TO_LAW · 适用法条", dash: "" },
    RELATED_CRIME: { color: "#f59e0b", label: "RELATED_CRIME · 规定罪名", dash: "" },
    AUDITOR_VERIFIED: { color: "#059669", label: "AUDITOR 放行 ✓", dash: "" },
    AUDITOR_PRUNED: { color: "#dc2626", label: "AUDITOR 剪掉 ✕", dash: "6 4" },
    GOLD_MISSED: { color: "#94a3b8", label: "真实法条(未召回)", dash: "2 3" },
    CASE_APPLIES_STATUTE: { color: "#14b8a6", label: "CASE_APPLIES · 案例适用", dash: "" },
    INTERPRETS: { color: "#8b5cf6", label: "INTERPRETS · 司法解释/过渡", dash: "" },
    SUPERSEDES: { color: "#f59e0b", label: "SUPERSEDES · 替代旧法", dash: "" },
    REFERENCES: { color: "#3b82f6", label: "REFERENCES · 显式引用", dash: "5 3" },
    REVERSE_LIABILITY: { color: "#ef4444", label: "REVERSE_LIABILITY · 反向罚则", dash: "4 3" },
  };

  const state = {
    graphId: "hierar", // "hierar" | "unified"
    layout: "layered", // "layered" | "force"
    leftTab: "clusters", // "clusters" | "repro"
    overview: null,
    subgraph: null,
    hiddenEdges: new Set(),
    selectedNodeId: null,
    hoveredNodeId: null,
    positions: new Map(), // id -> {x, y}
    viewBox: { x: 0, y: 0, w: 960, h: 600 },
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
    return NODE_STYLES[type] || { color: "#334155", bg: "#f8fafc", stroke: "#334155", label: type, lane: 1, radius: 18 };
  }

  /* ==================== Data Loading ==================== */
  async function loadGraphExplorer(graphId) {
    if (graphId) state.graphId = graphId;
    document.querySelectorAll("[data-graph-switch]").forEach((b) => {
      b.classList.toggle("active", b.dataset.graphSwitch === state.graphId);
    });
    const status = document.getElementById("graphSubTitle");
    if (status) status.textContent = "正在加载图谱结构与关系数据…";
    try {
      const res = await window.apiFetch(`/api/graph/overview?graph=${encodeURIComponent(state.graphId)}`);
      const ov = await res.json();
      if (!res.ok || !ov.available) throw new Error(ov.error || ov.detail || "图谱未就绪");
      state.overview = ov;
      renderMacroSchema(ov);
      renderLeftBrowser(ov);

      // Load default starter subgraph
      if (state.graphId === "hierar") {
        if (state.leftTab === "repro" && (ov.repro_cases || []).length) {
          await loadSubgraph({ mode: "repro_case", id: ov.repro_cases[0].case_id });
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
    if (status) status.textContent = "正在查询关联子图…";
    try {
      const qs = new URLSearchParams({ graph: state.graphId, mode, id: String(id || ""), q: String(q || ""), limit: "10" });
      const res = await window.apiFetch(`/api/graph/subgraph?${qs.toString()}`);
      const sub = await res.json();
      if (!res.ok) throw new Error(sub.detail || "子图查询失败");
      state.subgraph = sub;
      state.hiddenEdges.clear();
      state.selectedNodeId = sub.center_id || (sub.nodes?.[0]?.id ?? null);
      state.hoveredNodeId = null;
      state.viewBox = { x: 0, y: 0, w: 960, h: 600 };

      document.getElementById("graphCanvasTitle").textContent = sub.title || "知识图谱子图";
      if (status) status.textContent = sub.subtitle || "";

      // Highlight active left item
      document.querySelectorAll(".gx-list-item").forEach((el) => {
        const match = (el.dataset.clusterId && el.dataset.clusterId === String(id)) ||
          (el.dataset.reproId && el.dataset.reproId === String(id)) ||
          (el.dataset.hubId && el.dataset.hubId === String(id));
        el.classList.toggle("active", Boolean(match));
      });

      computeLayout();
      renderEdgeLegend();
      renderSvgGraph();
      renderInspector();
    } catch (err) {
      if (status) status.textContent = `子图查询失败：${err.message}`;
    }
  }

  /* ==================== Macro Inter-Layer Schema Diagram ==================== */
  function renderMacroSchema(ov) {
    const strip = document.getElementById("gxMacroSchema");
    if (!strip) return;
    const layers = ov.layers || [];
    const links = ov.schema_links || [];

    const layerCards = layers.map((ly) => `
      <div class="gx-layer-card" style="--ly-color:${esc(ly.color)}">
        <div class="gx-layer-head">
          <span class="gx-layer-dot" style="background:${esc(ly.color)}"></span>
          <strong>${esc(ly.name)}</strong>
          <span class="gx-layer-cnt">${Number(ly.count || 0).toLocaleString()}</span>
        </div>
        <div class="gx-layer-desc">${esc(ly.desc)}</div>
      </div>`).join("");

    const linkPills = links.map((lk) => `
      <span class="gx-rel-chip" style="--rel-color:${esc(lk.color)}" title="${esc(lk.from)} → ${esc(lk.to)}">
        <span class="gx-rel-dot" style="background:${esc(lk.color)}"></span>
        <code>${esc(lk.relation)}</code>
        <span>${esc(lk.label)}</span>
        <strong>${Number(lk.count || 0).toLocaleString()}</strong>
      </span>`).join("");

    strip.innerHTML = `
      <div class="gx-macro-layers">${layerCards}</div>
      <div class="gx-macro-links"><span class="note" style="margin:0 4px 0 0;font-weight:600">层间有向边关系：</span>${linkPills}</div>
    `;
  }

  /* ==================== Left Panel: Clusters / Repro Auditor Replay / Unified Hubs ==================== */
  function renderLeftBrowser(ov) {
    const tabBar = document.getElementById("gxLeftTabs");
    const listBox = document.getElementById("gxLeftList");
    const quickBar = document.getElementById("gxQuickChips");
    if (!listBox) return;

    if (state.graphId === "hierar") {
      if (tabBar) {
        tabBar.classList.remove("hidden");
        tabBar.innerHTML = `
          <button type="button" class="dock-tab ${state.leftTab === "clusters" ? "active" : ""}" data-gx-left="clusters">61 法律社区</button>
          <button type="button" class="dock-tab ${state.leftTab === "repro" ? "active" : ""}" data-gx-left="repro">Auditor 对比回放</button>
        `;
        tabBar.querySelectorAll("[data-gx-left]").forEach((btn) => {
          btn.addEventListener("click", () => {
            state.leftTab = btn.dataset.gxLeft;
            renderLeftBrowser(ov);
            if (state.leftTab === "repro" && (ov.repro_cases || []).length) {
              loadSubgraph({ mode: "repro_case", id: ov.repro_cases[0].case_id });
            } else if (state.leftTab === "clusters" && (ov.clusters || []).length) {
              loadSubgraph({ mode: "cluster", id: ov.clusters[0].id });
            }
          });
        });
      }
      if (quickBar) {
        quickBar.innerHTML = ["诈骗罪", "第266条", "盗窃罪", "故意伤害罪", "走私", "第151条"].map((kw) =>
          `<button type="button" class="example-chip" data-gx-q="${esc(kw)}">${esc(kw)}</button>`
        ).join("");
      }

      if (state.leftTab === "clusters") {
        listBox.innerHTML = (ov.clusters || []).map((c) => `
          <button type="button" class="gx-list-item" data-cluster-id="${esc(c.id)}">
            <div class="gx-list-top">
              <strong>社区 #${esc(c.id)} · ${esc((c.top_crimes || [])[0] || "综合")}</strong>
              <span class="mini-badge">${Number(c.case_count)} 案</span>
            </div>
            <small>${esc((c.summary || "").slice(0, 48))}</small>
          </button>`).join("");
        listBox.querySelectorAll("[data-cluster-id]").forEach((btn) => {
          btn.addEventListener("click", () => loadSubgraph({ mode: "cluster", id: btn.dataset.clusterId }));
        });
      } else {
        listBox.innerHTML = (ov.repro_cases || []).map((rc) => {
          const badgeCls = rc.tag === "auditor_improved" ? "teal" : (rc.tag === "same_outcome" ? "" : "warn");
          return `<button type="button" class="gx-list-item" data-repro-id="${esc(rc.case_id)}">
            <div class="gx-list-top">
              <strong>案 #${esc(rc.case_id)} · ${esc((rc.true_charges || []).join("、").slice(0, 16))}</strong>
              <span class="mini-badge ${badgeCls}">${esc(rc.tag_label)}</span>
            </div>
            <small>召回 ${rc.retrieved_law_entries.length} 条 → 放行 ${rc.verified_law_entries.length} 条 / 剪掉 ${rc.pruned_law_entries.length} 条</small>
          </button>`;
        }).join("") || `<p class="note" style="padding:8px">暂无复现回放记录。</p>`;
        listBox.querySelectorAll("[data-repro-id]").forEach((btn) => {
          btn.addEventListener("click", () => loadSubgraph({ mode: "repro_case", id: btn.dataset.reproId }));
        });
      }
    } else {
      if (tabBar) tabBar.classList.add("hidden");
      if (quickBar) {
        quickBar.innerHTML = ["民法典第686条", "公司法第47条", "民法典第1087条", "公司法第88条", "民法典第153条"].map((kw) =>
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

  /* ==================== Layout Engines (Layered Swimlane & Force-Directed) ==================== */
  function computeLayout() {
    const sub = state.subgraph;
    state.positions.clear();
    if (!sub || !(sub.nodes || []).length) return;
    const nodes = sub.nodes;
    const edges = sub.edges || [];
    const W = 960;
    const H = 600;

    if (state.layout === "layered") {
      // Group nodes into explicit vertical swimlanes (left -> right by hierarchy layer!)
      const lanes = new Map();
      for (const n of nodes) {
        const lane = nodeStyle(n.type).lane;
        if (!lanes.has(lane)) lanes.set(lane, []);
        lanes.get(lane).push(n);
      }
      const laneKeys = [...lanes.keys()].sort((a, b) => a - b);
      const colSpan = laneKeys.length > 1 ? (W - 200) / (laneKeys.length - 1) : 0;

      laneKeys.forEach((lk, colIdx) => {
        const arr = lanes.get(lk);
        // Put center node in middle of its column
        arr.sort((a, b) => (b.is_center ? 1 : 0) - (a.is_center ? 1 : 0));
        const x = laneKeys.length === 1 ? W / 2 : 100 + colIdx * colSpan;
        const padTop = 76;
        const usableH = H - padTop - 54;
        const step = arr.length > 1 ? usableH / (arr.length - 1) : 0;
        arr.forEach((n, rowIdx) => {
          const y = arr.length === 1 ? H / 2 : padTop + rowIdx * step;
          // Gentle horizontal stagger when column is dense so labels never collide
          const stagger = arr.length >= 7 ? (rowIdx % 2 === 0 ? -24 : 24) : 0;
          state.positions.set(n.id, { x: x + stagger, y });
        });
      });
      return;
    }

    // Force-directed layout (deterministic circular seed + 140 iterations)
    const cx = W / 2, cy = H / 2;
    const pos = new Map();
    const vel = new Map();
    nodes.forEach((n, idx) => {
      if (n.is_center) {
        pos.set(n.id, { x: cx, y: cy });
      } else {
        const angle = (2 * Math.PI * idx) / Math.max(1, nodes.length);
        const r = 160 + (nodeStyle(n.type).lane * 38);
        pos.set(n.id, { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) });
      }
      vel.set(n.id, { vx: 0, vy: 0 });
    });

    const nodeIds = nodes.map((n) => n.id);
    for (let iter = 0; iter < 140; iter += 1) {
      // Repulsion
      for (let i = 0; i < nodeIds.length; i += 1) {
        for (let j = i + 1; j < nodeIds.length; j += 1) {
          const a = pos.get(nodeIds[i]), b = pos.get(nodeIds[j]);
          let dx = a.x - b.x, dy = a.y - b.y;
          let dist = Math.hypot(dx, dy) || 0.1;
          const force = 5200 / (dist * dist);
          dx /= dist; dy /= dist;
          vel.get(nodeIds[i]).vx += dx * force;
          vel.get(nodeIds[i]).vy += dy * force;
          vel.get(nodeIds[j]).vx -= dx * force;
          vel.get(nodeIds[j]).vy -= dy * force;
        }
      }
      // Spring attraction along edges
      for (const e of edges) {
        const a = pos.get(e.source), b = pos.get(e.target);
        if (!a || !b) continue;
        const dx = b.x - a.x, dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 0.1;
        const ideal = e.relation === "SIMILAR_TO" ? 115 : 155;
        const k = (dist - ideal) * 0.045;
        const fx = (dx / dist) * k, fy = (dy / dist) * k;
        vel.get(e.source).vx += fx;
        vel.get(e.source).vy += fy;
        vel.get(e.target).vx -= fx;
        vel.get(e.target).vy -= fy;
      }
      // Center gravity + damping
      for (const n of nodes) {
        const p = pos.get(n.id), v = vel.get(n.id);
        v.vx = (v.vx + (cx - p.x) * 0.012) * 0.78;
        v.vy = (v.vy + (cy - p.y) * 0.012) * 0.78;
        if (!n.is_center) {
          p.x = Math.max(70, Math.min(W - 70, p.x + Math.max(-18, Math.min(18, v.vx))));
          p.y = Math.max(60, Math.min(H - 60, p.y + Math.max(-18, Math.min(18, v.vy))));
        }
      }
    }
    for (const [id, p] of pos.entries()) state.positions.set(id, p);
  }

  /* ==================== Interactive SVG Renderer ==================== */
  function renderEdgeLegend() {
    const bar = document.getElementById("gxEdgeLegend");
    if (!bar || !state.subgraph) return;
    const counts = state.subgraph.edge_type_counts || {};
    const entries = Object.entries(counts);
    if (!entries.length) { bar.innerHTML = ""; return; }
    bar.innerHTML = `<span class="note" style="margin:0 4px 0 0">点击筛选边：</span>` + entries.map(([rel, cnt]) => {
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
    svg.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);

    if (!nodes.length) {
      svg.innerHTML = `<text x="480" y="300" text-anchor="middle" fill="#8a92a1" font-size="14">暂无可展示的图谱节点</text>`;
      return;
    }

    // Active neighborhood for hover/selection focus
    const focusId = state.hoveredNodeId;
    const neighborSet = new Set();
    if (focusId) {
      neighborSet.add(focusId);
      for (const e of edges) {
        if (e.source === focusId) neighborSet.add(e.target);
        if (e.target === focusId) neighborSet.add(e.source);
      }
    }

    // Arrowhead markers per unique color
    const colors = new Set(Object.values(EDGE_STYLES).map((x) => x.color));
    colors.add("#64748b");
    const defs = `<defs>${[...colors].map((c) => {
      const id = "arr_" + c.replace("#", "");
      return `<marker id="${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="${c}"/></marker>`;
    }).join("")}</defs>`;

    // Layered swimlane column headers when in layered mode
    let laneBg = "";
    if (state.layout === "layered") {
      const laneTitles = state.graphId === "hierar"
        ? (sub.repro_detail
            ? { 0: "待判测试案 & 社区", 1: "Fact · 相似历史案例", 2: "Fact+Rule · 候选刑法条文", 3: "Fact · 关联罪名" }
            : { 0: "Ontology · 社区层", 1: "Fact · 案例特征层", 2: "Fact+Rule · 法条诊断层", 3: "Fact · 罪名锚点层" })
        : { 0: "最高法案例层", 1: "司法解释 / 过渡规则", 2: "现行法条核心层", 3: "旧法 / 反向罚则层" };

      const presentLanes = [...new Set(nodes.map((n) => nodeStyle(n.type).lane))].sort((a, b) => a - b);
      const colSpan = presentLanes.length > 1 ? (960 - 200) / (presentLanes.length - 1) : 0;
      laneBg = presentLanes.map((lk, idx) => {
        const x = presentLanes.length === 1 ? 480 : 100 + idx * colSpan;
        return `<g class="gx-lane-header">
          <line x1="${x}" y1="38" x2="${x}" y2="578" stroke="#e8e5dd" stroke-dasharray="4 4" stroke-width="1"/>
          <rect x="${x - 76}" y="10" width="152" height="24" rx="12" fill="#f3f1eb" stroke="#dfdbd0"/>
          <text x="${x}" y="26" text-anchor="middle" font-size="11" font-weight="650" fill="#5b6474">${esc(laneTitles[lk] || `Layer ${lk}`)}</text>
        </g>`;
      }).join("");
    }

    // Edges with gentle curvature to keep labels crisp
    const edgeSvg = edges.map((e, idx) => {
      const p1 = state.positions.get(e.source);
      const p2 = state.positions.get(e.target);
      if (!p1 || !p2) return "";
      const st = edgeStyle(e.relation);
      const dimmed = focusId && e.source !== focusId && e.target !== focusId;
      const dx = p2.x - p1.x, dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy) || 1;
      const n1 = nodes.find((n) => n.id === e.source);
      const n2 = nodes.find((n) => n.id === e.target);
      const r1 = (nodeStyle(n1?.type).radius || 18) + 2;
      const r2 = (nodeStyle(n2?.type).radius || 18) + 7;
      const sx = p1.x + (dx / dist) * r1;
      const sy = p1.y + (dy / dist) * r1;
      const tx = p2.x - (dx / dist) * r2;
      const ty = p2.y - (dy / dist) * r2;
      // Curve slightly off-center (stronger curve for same-column edges like SIMILAR_TO)
      const curveSign = (idx % 2 === 0 ? 1 : -1) * (Math.abs(dx) < 40 ? 28 : 14);
      const mx = (sx + tx) / 2 - (dy / dist) * curveSign;
      const my = (sy + ty) / 2 + (dx / dist) * curveSign;
      const marker = `url(#arr_${st.color.replace("#", "")})`;
      const strokeW = e.relation.startsWith("AUDITOR_") ? 2.4 : (dimmed ? 1 : 1.65);
      const op = dimmed ? 0.14 : (focusId ? 0.95 : 0.72);
      const showMidLabel = !dimmed && (edges.length <= 26 || focusId || e.relation.startsWith("AUDITOR_") || e.relation === "SUPERSEDES" || e.relation === "INTERPRETS");
      const shortRel = e.relation === "AUDITOR_VERIFIED" ? "放行 ✓" : e.relation === "AUDITOR_PRUNED" ? "剪掉 ✕" : e.relation;

      return `<g class="gx-edge" opacity="${op}">
        <path d="M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}"
          fill="none" stroke="${st.color}" stroke-width="${strokeW}" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""} marker-end="${marker}"/>
        ${showMidLabel ? `<text x="${mx.toFixed(1)}" y="${(my - 3).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="${st.color}" paint-order="stroke" stroke="#faf9f6" stroke-width="3">${esc(shortRel)}</text>` : ""}
      </g>`;
    }).join("");

    // Nodes
    const nodeSvg = nodes.map((n) => {
      const p = state.positions.get(n.id);
      if (!p) return "";
      const st = nodeStyle(n.type);
      let stroke = st.stroke;
      let fill = st.bg;
      let dash = "";
      if (n.auditor_status === "verified") { stroke = "#059669"; fill = "#ecfdf5"; }
      else if (n.auditor_status === "pruned") { stroke = "#dc2626"; fill = "#fef2f2"; dash = "4 3"; }
      const r = n.is_center ? st.radius + 4 : st.radius;
      const isSelected = n.id === state.selectedNodeId;
      const dimmed = focusId && !neighborSet.has(n.id);
      const rawLabel = String(n.label || n.id);
      const shortLabel = rawLabel.length > 13 ? rawLabel.slice(0, 12) + "…" : rawLabel;
      const badgeTxt = n.type === "Laws" ? `第${n.entry}条`
        : n.type === "Cluster" ? `#${n.id}`
        : n.type === "Cases" ? `#${n.caseId}`
        : n.type === "QueryCase" ? "待判"
        : n.type === "Statute" ? `第${n.article_number}条`
        : n.type === "LegacyStatute" ? "旧法"
        : n.type === "JudicialInterp" ? "解释"
        : n.type === "Case" ? "案例"
        : "罪名";

      const goldRing = n.is_gold_law ? `<circle r="${r + 5}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="3 2"/>` : "";

      return `<g class="gx-node ${isSelected ? "selected" : ""}" data-node-id="${esc(n.id)}" transform="translate(${p.x.toFixed(1)},${p.y.toFixed(1)})" opacity="${dimmed ? 0.22 : 1}" style="cursor:grab">
        ${isSelected ? `<circle r="${r + 6}" fill="none" stroke="${stroke}" stroke-width="2.5" opacity="0.35"/>` : ""}
        ${goldRing}
        <circle r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${isSelected || n.is_center ? 2.6 : 1.8}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>
        <text y="3.5" text-anchor="middle" font-size="${r >= 22 ? 10.5 : 9.5}" font-weight="700" fill="${stroke}">${esc(badgeTxt.slice(0, 6))}</text>
        <text y="${r + 14}" text-anchor="middle" font-size="11" font-weight="${isSelected || n.is_center ? 700 : 550}" fill="#151b26" paint-order="stroke" stroke="#faf9f6" stroke-width="3.5">${esc(shortLabel)}</text>
      </g>`;
    }).join("");

    svg.innerHTML = defs + laneBg + edgeSvg + nodeSvg;
    bindSvgNodeEvents(svg);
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
        renderSvgGraph();
      });
      g.addEventListener("mouseleave", () => {
        if (state.draggingNode) return;
        state.hoveredNodeId = null;
        renderSvgGraph();
      });
      g.addEventListener("mousedown", (ev) => {
        ev.stopPropagation();
        state.selectedNodeId = nid;
        renderInspector();
        const pt = svgPoint(svg, ev.clientX, ev.clientY);
        const cur = state.positions.get(nid) || pt;
        state.draggingNode = { id: nid, ox: cur.x - pt.x, oy: cur.y - pt.y, moved: false };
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
        const pt = svgPoint(svg, ev.clientX, ev.clientY);
        state.positions.set(state.draggingNode.id, { x: pt.x + state.draggingNode.ox, y: pt.y + state.draggingNode.oy });
        state.draggingNode.moved = true;
        renderSvgGraph();
      } else if (state.panning) {
        const rect = svg.getBoundingClientRect();
        const dx = ((ev.clientX - state.panning.sx) / rect.width) * state.viewBox.w;
        const dy = ((ev.clientY - state.panning.sy) / rect.height) * state.viewBox.h;
        state.viewBox.x = state.panning.vx - dx;
        state.viewBox.y = state.panning.vy - dy;
        svg.setAttribute("viewBox", `${state.viewBox.x} ${state.viewBox.y} ${state.viewBox.w} ${state.viewBox.h}`);
      }
    });
    window.addEventListener("mouseup", () => {
      if (state.draggingNode) {
        const wasMoved = state.draggingNode.moved;
        state.draggingNode = null;
        if (!wasMoved) renderSvgGraph();
      }
      if (state.panning) {
        state.panning = null;
        svg.style.cursor = "grab";
      }
    });
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY > 0 ? 1.12 : 0.89;
      zoomViewBox(factor, ev.clientX, ev.clientY);
    }, { passive: false });
  }

  function zoomViewBox(factor, clientX, clientY) {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    const vb = state.viewBox;
    const nw = Math.max(320, Math.min(2200, vb.w * factor));
    const nh = (nw * 600) / 960;
    let cx = vb.x + vb.w / 2;
    let cy = vb.y + vb.h / 2;
    if (clientX !== undefined && clientY !== undefined) {
      const pt = svgPoint(svg, clientX, clientY);
      cx = pt.x; cy = pt.y;
    }
    const rx = (cx - vb.x) / vb.w;
    const ry = (cy - vb.y) / vb.h;
    state.viewBox = { x: cx - rx * nw, y: cy - ry * nh, w: nw, h: nh };
    svg.setAttribute("viewBox", `${state.viewBox.x} ${state.viewBox.y} ${state.viewBox.w} ${state.viewBox.h}`);
  }

  /* ==================== Right Node & Auditor Comparison Inspector ==================== */
  function renderInspector() {
    const box = document.getElementById("gxInspectorBody");
    if (!box || !state.subgraph) return;
    const sub = state.subgraph;
    const node = (sub.nodes || []).find((n) => n.id === state.selectedNodeId) || (sub.nodes || [])[0];
    if (!node) {
      box.innerHTML = `<p class="note">点击画布中的任意节点查看详细属性与关系边。</p>`;
      return;
    }
    const st = nodeStyle(node.type);

    // Optional Auditor Replay Banner when viewing a repro case
    let reproCard = "";
    if (sub.repro_detail) {
      const rd = sub.repro_detail;
      reproCard = `<div class="gx-repro-card">
        <div class="gx-repro-head">
          <strong>Auditor 消融实测对比（案 #${esc(rd.case_id)}）</strong>
          <span class="mini-badge ${rd.tag === "auditor_improved" ? "teal" : "warn"}">${esc(rd.tag_label)}</span>
        </div>
        <div class="gx-repro-row"><span>真实判决</span><strong>${esc(rd.true_charges.join("、"))}（第${esc(rd.true_laws.join("/第"))}条 · ${rd.true_term ?? "—"}月）</strong></div>
        <div class="gx-repro-row"><span>不用 Auditor</span><strong class="${rd.wo_auditor.charge_ok ? "pass" : "fail"}">${esc(rd.wo_auditor.charges.join("、"))}（第${esc(rd.wo_auditor.laws.join("/第") || "—")}条 · ${rd.wo_auditor.term ?? "—"}月）</strong></div>
        <div class="gx-repro-row"><span>使用 Auditor</span><strong class="${rd.with_auditor.charge_ok ? "pass" : "fail"}">${esc(rd.with_auditor.charges.join("、"))}（第${esc(rd.with_auditor.laws.join("/第") || "—")}条 · ${rd.with_auditor.term ?? "—"}月）</strong></div>
      </div>`;
    }

    // Type-specific structured details
    let extraHtml = "";
    if (node.type === "Cluster") {
      const crimes = (node.top_crimes || []).map((c, i) => `<span class="mini-badge">${esc(c)}${node.top_crime_counts?.[i] ? ` (${node.top_crime_counts[i]})` : ""}</span>`).join("");
      extraHtml = `<p class="note" style="color:var(--text)"><strong>社区摘要：</strong>${esc(node.summary || "")}</p>
        ${crimes ? `<div class="turn-badges" style="margin-top:8px">${crimes}</div>` : ""}`;
    } else if (node.type === "Laws") {
      const auditTag = node.auditor_status === "verified"
        ? `<span class="mini-badge teal">Auditor 放行 ✓</span>`
        : node.auditor_status === "pruned"
          ? `<span class="mini-badge warn">Auditor 剪掉 ✕</span>`
          : "";
      const goldTag = node.is_gold_law ? `<span class="mini-badge" style="background:#fef3c7;color:#92400e">真实适用法条 ★</span>` : "";
      const deps = (node.judge_dep || []).map((d) => `<li>${esc(d)}</li>`).join("");
      const rels = (node.related_laws || []).map((r) => `<li>${esc(r)}</li>`).join("");
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">${auditTag}${goldTag}${(node.crimes || []).slice(0, 4).map((c) => `<span class="mini-badge">${esc(c)}</span>`).join("")}</div>
        <div class="gx-text-box">${esc(node.description || "")}</div>
        ${deps ? `<h4 style="margin-top:10px">Rule 层诊断清单（judge_dep · ${node.judge_dep.length} 项）</h4><ol class="gx-check-list">${deps}</ol>` : ""}
        ${rels ? `<details class="turn-details"><summary>关联司法解释（${node.related_laws.length} 条）</summary><ul>${rels}</ul></details>` : ""}
      `;
    } else if (node.type === "Cases" || node.type === "QueryCase") {
      const charges = (node.crime || node.true_charges || []).map((c) => `<span class="mini-badge warn">${esc(c)}</span>`).join("");
      const laws = (node.law || node.true_laws || []).map((l) => `<span class="mini-badge">刑法第${esc(l)}条</span>`).join("");
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">${charges}${laws}</div>
        <div class="gx-text-box">${esc(node.description || "")}</div>
      `;
    } else if (node.type === "Statute" || node.type === "LegacyStatute" || node.type === "JudicialInterp") {
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">
          ${node.effective_date ? `<span class="mini-badge teal">施行 ${esc(node.effective_date)}</span>` : ""}
          ${node.norm_type ? `<span class="mini-badge">${esc(node.norm_type)}</span>` : ""}
          ${node.domain ? `<span class="mini-badge">${esc(node.domain)}</span>` : ""}
        </div>
        ${node.change_summary ? `<div class="calc-warn" style="margin:6px 0">${esc(node.change_summary)}</div>` : ""}
        <div class="gx-text-box">${esc(node.description || "")}</div>
      `;
    } else if (node.type === "Case") {
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">
          ${node.case_type ? `<span class="mini-badge teal">${esc(node.case_type)}</span>` : ""}
          ${node.stance ? `<span class="mini-badge">${esc(node.stance)}</span>` : ""}
          ${(node.tags || []).slice(0, 4).map((t) => `<span class="mini-badge">${esc(t)}</span>`).join("")}
        </div>
        <p class="note" style="color:var(--text)"><strong>${esc(node.full_title || node.label)}</strong></p>
        <div class="gx-text-box" style="margin-top:6px">${esc(node.description || "")}</div>
      `;
    }

    // Connected edges in current subgraph
    const nodeMap = new Map((sub.nodes || []).map((n) => [n.id, n]));
    const relEdges = (sub.edges || []).filter((e) => e.source === node.id || e.target === node.id);
    const edgesHtml = relEdges.slice(0, 14).map((e) => {
      const out = e.source === node.id;
      const other = nodeMap.get(out ? e.target : e.source);
      const est = edgeStyle(e.relation);
      return `<div class="gx-edge-item" data-jump-node="${esc(other?.id || "")}">
        <span class="gx-rel-dot" style="background:${esc(est.color)}"></span>
        <span>${out ? "→" : "←"} <code>${esc(e.relation)}</code></span>
        <strong>${esc(other?.label || "")}</strong>
      </div>`;
    }).join("");

    const canRecenter = node.type !== "QueryCase";
    box.innerHTML = `
      ${reproCard}
      <div class="gx-insp-head">
        <span class="gx-layer-dot" style="background:${esc(st.color)}"></span>
        <span class="mini-badge">${esc(st.label)}</span>
      </div>
      <h3 style="margin:6px 0 4px">${esc(node.label || node.id)}</h3>
      ${extraHtml}
      ${canRecenter ? `<div style="margin-top:10px"><button type="button" class="secondary-btn" id="gxRecenterBtn">以此节点为中心展开子图</button></div>` : ""}
      ${edgesHtml ? `<h4 style="margin-top:14px">当前关联边（${relEdges.length} 条）</h4><div class="gx-edge-list">${edgesHtml}</div>` : ""}
    `;

    document.getElementById("gxRecenterBtn")?.addEventListener("click", () => {
      loadSubgraph({ mode: node.type === "Cluster" ? "cluster" : "node", id: node.id });
    });
    box.querySelectorAll("[data-jump-node]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!el.dataset.jumpNode) return;
        state.selectedNodeId = el.dataset.jumpNode;
        renderSvgGraph();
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
        renderSvgGraph();
      });
    });
    const searchBtn = document.getElementById("gxSearchBtn");
    const searchInput = document.getElementById("gxSearchInput");
    const doSearch = () => {
      const q = (searchInput?.value || "").trim();
      if (q) loadSubgraph({ mode: "search", q });
    };
    searchBtn?.addEventListener("click", doSearch);
    searchInput?.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); doSearch(); } });

    document.getElementById("gxZoomIn")?.addEventListener("click", () => zoomViewBox(0.82));
    document.getElementById("gxZoomOut")?.addEventListener("click", () => zoomViewBox(1.22));
    document.getElementById("gxZoomReset")?.addEventListener("click", () => {
      state.viewBox = { x: 0, y: 0, w: 960, h: 600 };
      computeLayout();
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
    inspectReproCase: async (caseId) => {
      initBindings();
      if (state.graphId !== "hierar" || !state.overview) {
        await loadGraphExplorer("hierar");
      }
      await loadSubgraph({ mode: "repro_case", id: String(caseId) });
    },
  };
})();
