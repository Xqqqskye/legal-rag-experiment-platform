/**
 * Pro Interactive Legal Knowledge Graph Studio (`图谱可视化`)
 * Supports BOTH:
 *  1) ACL 2026 LegalGraphRAG 3-Layer HierarGraph (15,196 nodes / 73,349 edges / 61 communities)
 *  2) Platform Unified LegalKnowledgeGraph (29,854 statutes + 723 SPC cases + 6 edge families)
 *
 * Capabilities:
 *  - 4 Layout Views: Panorama Constellation (all 61 communities + hub laws), Force Constellation, Radial Hop Rings, Full-Bleed Layered Architecture
 *  - Dual Theme Canvas: Midnight Slate Starlight (default) & Ceramic Light
 *  - Distinct Geometric Node Silhouettes scaled by centrality / case_count
 *  - Double-click drill-down (from Panorama) or incremental neighbor blooming (`POST /api/graph/expand`)
 *  - Cross-layer shortest path tracer (`GET /api/graph/path`) with glowing animated edge flow
 *  - Live colloquial query path tracer (`POST /api/graph/trace-query`) illuminating R_com / R_sem / R_chg -> Rule
 *  - Interactive Minimap, Density Slider, Breadcrumb History, SVG Export, Fullscreen, and Chinese 4D Feature Inspector
 */
(function () {
  "use strict";

  const NODE_STYLES = {
    Cluster:        { color: "#a78bfa", light: "#6d28d9", glow: "rgba(167,139,250,0.45)", label: "Ontology 社区", lane: 0, shape: "orb-ring" },
    Cases:          { color: "#2dd4bf", light: "#0d9488", glow: "rgba(45,212,191,0.40)",  label: "Fact 案例",     lane: 1, shape: "orb" },
    Case:           { color: "#2dd4bf", light: "#0d9488", glow: "rgba(45,212,191,0.40)",  label: "最高法案例",    lane: 0, shape: "orb" },
    JudicialInterp: { color: "#a78bfa", light: "#6d28d9", glow: "rgba(167,139,250,0.42)", label: "司法解释",      lane: 1, shape: "orb-ring" },
    Laws:           { color: "#60a5fa", light: "#2563eb", glow: "rgba(96,165,250,0.50)",  label: "Fact 刑法条文", lane: 2, shape: "hex" },
    Statute:        { color: "#60a5fa", light: "#2563eb", glow: "rgba(96,165,250,0.50)",  label: "现行法条",      lane: 2, shape: "hex" },
    Crimes:         { color: "#fbbf24", light: "#b45309", glow: "rgba(251,191,36,0.44)",  label: "Fact 罪名锚点",   lane: 2, shape: "diamond" },
    JudicialRule:   { color: "#38bdf8", light: "#0284c7", glow: "rgba(56,189,248,0.52)",  label: "Rule 两高司法解释", lane: 3, shape: "rule" },
    RuleElement:    { color: "#34d399", light: "#059669", glow: "rgba(52,211,153,0.48)",  label: "Rule 构成要件",   lane: 3, shape: "rule" },
    LegacyStatute:  { color: "#fbbf24", light: "#b45309", glow: "rgba(251,191,36,0.44)",  label: "旧法 / 罚则",     lane: 3, shape: "diamond" },
    QueryCase:      { color: "#fb7185", light: "#e11d48", glow: "rgba(251,113,133,0.65)", label: "案情起点",        lane: 0, shape: "beacon" },
  };

  const EDGE_STYLES = {
    CLUSTER_LAW_BRIDGE:   { color: "#60a5fa", light: "#2563eb", label: "社区高频法条", dash: "" },
    CROSS_COMMUNITY_SIM:  { color: "#a78bfa", light: "#7c3aed", label: "跨社区语义桥", dash: "4 3" },
    BELONGS_TO:           { color: "#a78bfa", light: "#6366f1", label: "归属社区",     dash: "" },
    SIMILAR_TO:           { color: "#2dd4bf", light: "#0d9488", label: "语义相似",     dash: "4 3" },
    RELATES_TO_LAW:       { color: "#60a5fa", light: "#2563eb", label: "适用法条",     dash: "" },
    RELATED_CRIME:        { color: "#fbbf24", light: "#d97706", label: "规定罪名",     dash: "" },
    HAS_JUDICIAL_RULE:    { color: "#38bdf8", light: "#0284c7", label: "两高司法解释", dash: "" },
    HAS_ELEMENT:          { color: "#34d399", light: "#059669", label: "构成要件规则", dash: "" },
    CASE_APPLIES_STATUTE: { color: "#2dd4bf", light: "#0d9488", label: "案例适用",     dash: "" },
    INTERPRETS:           { color: "#a78bfa", light: "#6d28d9", label: "司法解释",     dash: "" },
    SUPERSEDES:           { color: "#fbbf24", light: "#d97706", label: "替代旧法",     dash: "" },
    REFERENCES:           { color: "#60a5fa", light: "#2563eb", label: "法条引用",     dash: "5 3" },
    REVERSE_LIABILITY:    { color: "#f87171", light: "#dc2626", label: "反向罚则",     dash: "4 3" },
    QUERY_R_COM:          { color: "#fb7185", light: "#e11d48", label: "R_com 社区召回", dash: "6 4" },
    QUERY_R_SEM:          { color: "#38bdf8", light: "#0284c7", label: "R_sem 相似案",   dash: "6 4" },
    QUERY_R_CHG:          { color: "#fbbf24", light: "#d97706", label: "R_chg 罪名锚定", dash: "6 4" },
  };

  const TRACE_PRESETS = {
    hierar: [
      { title: "转化型抢劫（盗窃转抢劫）", text: "深夜盗窃电动车被车主发现后，掏出随身水果刀威胁车主并抢走手机逃跑" },
      { title: "贩卖毒品与容留吸毒", text: "多次向他人零包贩卖冰毒海洛因，并在租住处容留多名吸毒人员吸食毒品" },
      { title: "电信网络诈骗与掩饰隐瞒", text: "明知他人实施电信网络诈骗，仍提供多张银行卡帮助转账取现并从中抽成获利" },
      { title: "酒后口角故意伤害致重伤", text: "在烧烤摊饮酒后因口角发生争执，持啤酒瓶击打被害人头部致重伤二级" },
    ],
    unified: [
      { title: "民法典保证方式推定反转", text: "2019年给朋友借款签了保证合同但没有约定保证方式，是一般保证还是连带责任保证？" },
      { title: "2024新公司法未届期股权转让", text: "股东将尚未届满出资期限的股权转让后，受让人未按期实缴，原股东是否承担补充责任？" },
      { title: "民法典离婚财产分割照顾无过错方", text: "婚内一方转移共同财产且存在重大过错，离婚时如何分割夫妻共同财产？" },
      { title: "被迫解除劳动合同经济补偿", text: "用人单位未足额支付劳动报酬且未缴社保，员工被迫离职能否要求支付经济补偿？" },
    ],
  };

  const CARD_W = 188;
  const CARD_H = 54;
  const CENTER_W = 200;
  const CENTER_H = 60;

  const state = {
    graphId: "hierar",        // "hierar" | "unified"
    layout: "panorama",       // "panorama" | "force" | "radial" | "layered"
    theme: "dark",            // "dark" | "light"
    leftTab: "clusters",      // "clusters" | "laws" | "trace"
    domainFilter: "all",
    density: 16,
    showAllLabels: false,
    overview: null,
    subgraph: null,
    hiddenEdges: new Set(),
    selectedNodeId: null,
    hoveredNodeId: null,
    pathSourceId: null,
    activePathNodes: new Set(),
    activePathEdges: new Set(),
    activePathSteps: [],
    history: [],              // breadcrumb stack: [{label, req, layout}]
    currentReq: { mode: "panorama", id: "", q: "" },
    positions: new Map(),     // id -> {x, y, w, h, r}
    domainHulls: [],          // [{id, label, color, cx, cy, rx, ry}]
    radialRings: [],          // [{r, label}]
    stageBounds: { w: 1280, h: 760 },
    viewBox: { x: 0, y: 0, w: 1280, h: 760 },
    draggingNode: null,
    panning: null,
    initialized: false,
  };

  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function isDark() {
    return state.theme === "dark";
  }

  function nodeStyle(type) {
    const st = NODE_STYLES[type] || { color: "#94a3b8", light: "#475569", glow: "rgba(148,163,184,0.35)", label: type, lane: 1, shape: "orb" };
    return { ...st, activeColor: isDark() ? st.color : st.light };
  }

  function edgeStyle(rel) {
    const st = EDGE_STYLES[rel] || { color: "#94a3b8", light: "#64748b", label: rel, dash: "" };
    return { ...st, activeColor: isDark() ? st.color : st.light };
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

  function parse4DCaseDescription(raw) {
    const text = cleanStatuteText(raw);
    const defs = [
      { keys: ["Defendant Info"], label: "被告人特征", color: "#8b5cf6" },
      { keys: ["Criminal Acts"], label: "犯罪行为", color: "#0d9488" },
      { keys: ["Victim/Property Characteristics", "Victim and Property Characteristics"], label: "被害人与财物", color: "#2563eb" },
      { keys: ["Intent/Remorse", "Intent and Remorse"], label: "主观意图与悔罪", color: "#d97706" },
    ];
    const hits = [];
    for (const d of defs) {
      for (const k of d.keys) {
        const idx = text.indexOf(k + ":");
        if (idx !== -1) {
          hits.push({ label: d.label, color: d.color, idx, len: k.length + 1 });
          break;
        }
      }
    }
    if (!hits.length) return null;
    hits.sort((a, b) => a.idx - b.idx);
    return hits.map((h, i) => {
      const start = h.idx + h.len;
      const end = i + 1 < hits.length ? hits[i + 1].idx : text.length;
      return { label: h.label, color: h.color, value: text.slice(start, end).trim() };
    });
  }

  function extractDistinctCaseAct(n) {
    const dims = parse4DCaseDescription(n.description || "");
    if (dims) {
      const actDim = dims.find((d) => d.label === "犯罪行为");
      const vicDim = dims.find((d) => d.label === "被害人与财物");
      const rawActs = (actDim?.value || "")
        .replace(/\.$/, "")
        .split(/[,，、;；]/)
        .map((s) => s.trim())
        .filter(Boolean);
      const crimeSet = new Set((n.crime || []).map((c) => c.replace(/罪$/, "")));
      const specific = rawActs.filter((a) => !crimeSet.has(a));
      const picks = (specific.length ? specific : rawActs).slice(0, 2);
      if (picks.length < 2 && vicDim) {
        const vTok = vicDim.value
          .replace(/\.$/, "")
          .split(/[,，、;；]/)
          .map((s) => s.trim())
          .find((s) => s && !/^数额(较大|巨大|特别巨大)$/.test(s));
        if (vTok) picks.push(vTok);
      }
      if (picks.length) return picks.join(" · ");
    }
    return ((n.crime || []).slice(0, 2).join("·")) || String(n.label || n.id || "");
  }

  function nodeRadius(n) {
    if (n.type === "QueryCase") return 26;
    if (n.type === "JudicialRule") return 18;
    if (n.type === "RuleElement") return 15;
    if (n.type === "Cluster") {
      const cc = Number(n.case_count || 60);
      return Math.max(15, Math.min(34, 12 + Math.sqrt(cc) * 0.78));
    }
    if (n.type === "Laws" || n.type === "Statute") {
      if (n.is_center || n.is_hub) return 24;
      const cc = Number(n.case_count || 40);
      return Math.max(16, Math.min(25, 14 + Math.sqrt(cc) * 0.42));
    }
    if (n.type === "Cases" || n.type === "Case") {
      if (n.is_center) return 22;
      const pr = Number(n.pagerank || 0);
      const deg = Number(n.degree || 4);
      return Math.max(12, Math.min(19, 11 + Math.min(5, deg * 0.35) + pr * 600));
    }
    return n.is_center ? 21 : 15;
  }

  function cardMeta(n) {
    const artSuffix = n.article_number ? ` · 第 ${n.article_number} 条` : "";
    const caseCrimeTag = (n.crime || []).slice(0, 2).map((c) => c.replace(/罪$/, "")).join("+");
    const eyebrow =
      n.type === "QueryCase" ? "实时案情起点"
      : n.type === "JudicialRule" ? `两高解释 · ${(n.label || "").slice(0, 10)}`
      : n.type === "RuleElement" ? `构成要件 #${n.element_index || ""}`
      : n.type === "Laws" ? `刑法 · 第 ${n.entry} 条`
      : n.type === "Cluster" ? `社区 #${n.id}${n.case_count ? ` · ${n.case_count}案` : ""}`
      : n.type === "Cases" ? `#${n.caseId || n.id}${caseCrimeTag ? ` · ${caseCrimeTag.slice(0, 9)}` : ""}`
      : n.type === "Statute" ? `现行法${artSuffix}`
      : n.type === "LegacyStatute" ? `旧法 / 罚则${artSuffix}`
      : n.type === "JudicialInterp" ? `司法解释${artSuffix}`
      : n.type === "Case" ? (n.case_type || "最高法案例")
      : "刑法罪名";

    let title = String(n.label || n.id || "").trim();
    if (n.type === "JudicialRule") {
      title = n.card_gist || title;
    } else if (n.type === "RuleElement") {
      title = title.replace(/^是否/, "");
    } else if (n.type === "Laws" && (n.crimes || []).length) {
      title = n.crimes.slice(0, 2).join(" / ");
    } else if (n.type === "Cluster") {
      title = (n.scene_tags || []).length
        ? `${(n.top_crimes || [""])[0].replace(/罪$/, "").slice(0, 4)}：${n.scene_tags.slice(0, 2).join("·")}`
        : (n.top_crimes || [])[0] || title.replace(/^社区\s*#\d+\s*[·:]?\s*/, "");
    } else if (n.type === "Cases") {
      title = n.fact_headline || extractDistinctCaseAct(n);
    } else if (n.type === "JudicialInterp" || n.type === "Statute" || n.type === "LegacyStatute") {
      const baseLaw = n.law_key || title.replace(/第[零〇一二两三四五六七八九十百千0-9]+条.*$/, "");
      title = compactLegalName(baseLaw);
    }
    const shortTitle = title.length > 13 ? title.slice(0, 12) + "…" : title;
    return { eyebrow, title: shortTitle, fullTitle: title };
  }

  function orbBadgeCode(n) {
    if (n.type === "QueryCase") return "问";
    if (n.type === "JudicialRule") return "释";
    if (n.type === "RuleElement") return `R${n.element_index || ""}`;
    if (n.type === "Cluster") return `#${n.id}`;
    if (n.type === "Laws") return `§${n.entry}`;
    if (n.type === "Statute") return n.article_number ? `§${n.article_number}` : "法";
    if (n.type === "JudicialInterp") return "释";
    if (n.type === "LegacyStatute") return "旧";
    if (n.type === "Cases") return "案";
    if (n.type === "Case") return "例";
    return "罪";
  }

  /* ==================== Data Loading & History ==================== */
  function syncLayoutButtons() {
    document.querySelectorAll("[data-gx-layout]").forEach((b) => {
      b.classList.toggle("active", b.dataset.gxLayout === state.layout);
    });
  }

  function pushBreadcrumb(label, req, layout) {
    if (req.mode === "panorama") {
      state.history = [{ label: "全景星座", req, layout: "panorama" }];
    } else {
      if (!state.history.length) {
        state.history.push({ label: "全景星座", req: { mode: "panorama", id: "", q: "" }, layout: "panorama" });
      }
      const last = state.history[state.history.length - 1];
      if (!last || last.req.mode !== req.mode || String(last.req.id) !== String(req.id) || String(last.req.q) !== String(req.q)) {
        state.history.push({ label, req: { ...req }, layout });
        if (state.history.length > 6) state.history = [state.history[0], ...state.history.slice(-5)];
      }
    }
    renderBreadcrumbs();
  }

  function renderBreadcrumbs() {
    const box = document.getElementById("gxBreadcrumbs");
    const backBtn = document.getElementById("gxBackBtn");
    if (backBtn) backBtn.classList.toggle("hidden", state.history.length <= 1);
    if (!box) return;
    const visibleCrumbs = state.history.length > 2 ? [state.history[0], state.history[state.history.length - 1]] : state.history;
    box.innerHTML = visibleCrumbs
      .map((item, vIdx) => {
        const idx = state.history.indexOf(item);
        const isLast = vIdx === visibleCrumbs.length - 1;
        const sep = vIdx > 0 ? `<span class="gx-crumb-sep">${state.history.length > 2 ? "› … ›" : "›"}</span>` : "";
        return `${sep}<button type="button" class="gx-crumb ${isLast ? "current" : ""}" data-crumb-idx="${idx}">${esc(item.label)}</button>`;
      })
      .join("");
    box.querySelectorAll("[data-crumb-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.crumbIdx);
        const item = state.history[idx];
        if (!item) return;
        state.history = state.history.slice(0, idx + 1);
        state.layout = item.layout;
        syncLayoutButtons();
        loadSubgraph(item.req, { skipHistory: true });
      });
    });
  }

  async function loadGraphExplorer(graphId) {
    if (graphId) state.graphId = graphId;
    state.domainFilter = "all";
    state.pathSourceId = null;
    clearPathHighlight(false);
    document.querySelectorAll("[data-graph-switch]").forEach((b) => {
      b.classList.toggle("active", b.dataset.graphSwitch === state.graphId);
    });
    const status = document.getElementById("graphSubTitle");
    if (status) status.textContent = "正在加载全量图谱结构…";
    try {
      const res = await window.apiFetch(`/api/graph/overview?graph=${encodeURIComponent(state.graphId)}`);
      const ov = await res.json();
      if (!res.ok || !ov.available) throw new Error(ov.error || ov.detail || "图谱未就绪");
      state.overview = ov;
      renderInlineStats(ov);
      renderLeftBrowser(ov);
      renderTracePresets();

      state.layout = "panorama";
      syncLayoutButtons();
      await loadSubgraph({ mode: "panorama", id: "", q: "" }, { crumbLabel: "全景星座" });
    } catch (err) {
      if (status) status.textContent = `加载失败：${err.message}`;
    }
  }

  async function loadSubgraph({ mode = "panorama", id = "", q = "" } = {}, opts = {}) {
    const status = document.getElementById("graphSubTitle");
    if (status) status.textContent = "正在计算图谱拓扑…";
    try {
      const qs = new URLSearchParams({
        graph: state.graphId,
        mode,
        id: String(id || ""),
        q: String(q || ""),
        limit: String(state.density),
      });
      const res = await window.apiFetch(`/api/graph/subgraph?${qs.toString()}`);
      const sub = await res.json();
      if (!res.ok) throw new Error(sub.detail || "子图查询失败");

      // Strip legacy Auditor edges cleanly
      sub.edges = (sub.edges || []).filter((e) => !String(e.relation || "").startsWith("AUDITOR_") && e.relation !== "GOLD_MISSED");
      const cleanCounts = {};
      for (const e of sub.edges) cleanCounts[e.relation] = (cleanCounts[e.relation] || 0) + 1;
      sub.edge_type_counts = cleanCounts;
      delete sub.repro_detail;

      state.currentReq = { mode, id, q };
      state.subgraph = sub;
      state.hiddenEdges.clear();
      if (!opts.keepPath) clearPathHighlight(false);

      // Smart layout sync: Panorama stays panorama; drill-down switches to force/radial/layered
      if (mode === "panorama") {
        state.layout = "panorama";
      } else if (state.layout === "panorama") {
        state.layout = "force";
      }
      syncLayoutButtons();

      const defaultSel =
        sub.center_id ||
        (sub.nodes || []).find((n) => n.is_hub)?.id ||
        (sub.nodes || [])[0]?.id ||
        null;
      state.selectedNodeId = defaultSel;
      state.hoveredNodeId = null;

      const crumb =
        opts.crumbLabel ||
        (mode === "panorama"
          ? "全景星座"
          : mode === "cluster"
          ? `社区 #${id}`
          : mode === "search"
          ? `定位:${q.slice(0, 8)}`
          : (sub.nodes || []).find((n) => n.id === sub.center_id)?.label?.slice(0, 10) || "子图");
      if (!opts.skipHistory) pushBreadcrumb(crumb, { mode, id, q }, state.layout);

      updateCanvasHeader();
      highlightActiveLeftItem(id);

      computeLayout();
      fitViewBox();
      renderEdgeLegend();
      renderSvgGraph();
      renderInspector();
    } catch (err) {
      if (status) status.textContent = `子图加载失败：${err.message}`;
    }
  }

  function updateCanvasHeader() {
    const sub = state.subgraph;
    if (!sub) return;
    const titleEl = document.getElementById("graphCanvasTitle");
    const subEl = document.getElementById("graphSubTitle");
    const inSubDrill = state.history.length > 1;
    const compactTitle =
      sub.mode === "panorama"
        ? state.graphId === "hierar"
          ? "HierarGraph 全景星座"
          : "统一单图谱生态全景"
        : String(sub.title || "知识图谱").replace(/^ACL 2026\s*[·:]\s*/, "").replace(/^本平台\s*[·:]\s*/, "");
    if (titleEl) {
      // Avoid repeating the breadcrumb name when drilled into a node/cluster so header never clips at 1280px
      titleEl.textContent = inSubDrill ? `${(sub.nodes || []).length} 节点 · ${(sub.edges || []).length} 边` : compactTitle;
      titleEl.title = sub.title || compactTitle;
    }
    if (subEl) {
      subEl.textContent = inSubDrill ? "" : `${(sub.nodes || []).length} 节点 · ${(sub.edges || []).length} 关系边`;
      subEl.title = sub.subtitle || "";
    }
  }

  function highlightActiveLeftItem(id) {
    document.querySelectorAll(".gx-list-item").forEach((el) => {
      const match =
        (id && el.dataset.clusterId === String(id)) ||
        (id && el.dataset.lawId === String(id)) ||
        (id && el.dataset.hubId === String(id));
      el.classList.toggle("active", Boolean(match));
    });
  }

  /* ==================== Incremental Bloom Expand, Path Tracer & Live Query Trace ==================== */
  async function expandNodeOnCanvas(nodeId) {
    if (!state.subgraph || !nodeId) return;
    const existingIds = (state.subgraph.nodes || []).map((n) => n.id);
    const subEl = document.getElementById("graphSubTitle");
    if (subEl) subEl.textContent = "正在增量展开关联节点…";
    try {
      const res = await window.apiFetch("/api/graph/expand", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ graph: state.graphId, node_id: nodeId, existing_ids: existingIds, limit: 10 }),
      });
      const data = await res.json();
      const newNodes = data.new_nodes || [];
      const newEdges = data.new_edges || [];
      if (!newNodes.length) {
        if (subEl) subEl.textContent = "该节点的主要关联节点均已在当前画布中展示。";
        return;
      }

      const existNodeSet = new Set(existingIds);
      const anchor = state.positions.get(nodeId) || { x: state.stageBounds.w / 2, y: state.stageBounds.h / 2 };

      // Place blooming nodes gracefully around the anchor node
      newNodes.forEach((n, idx) => {
        if (existNodeSet.has(n.id)) return;
        state.subgraph.nodes.push(n);
        const angle = (2 * Math.PI * idx) / newNodes.length - Math.PI / 2;
        const dist = 140 + (idx % 2) * 38;
        const r = nodeRadius(n);
        state.positions.set(n.id, {
          x: anchor.x + Math.cos(angle) * dist,
          y: anchor.y + Math.sin(angle) * dist,
          w: CARD_W,
          h: CARD_H,
          r,
        });
      });

      const existEdgeKeys = new Set((state.subgraph.edges || []).map((e) => `${e.source}->${e.target}:${e.relation}`));
      for (const e of newEdges) {
        const k = `${e.source}->${e.target}:${e.relation}`;
        if (!existEdgeKeys.has(k)) {
          existEdgeKeys.add(k);
          state.subgraph.edges.push(e);
        }
      }
      const counts = {};
      for (const e of state.subgraph.edges) counts[e.relation] = (counts[e.relation] || 0) + 1;
      state.subgraph.edge_type_counts = counts;

      if (state.layout === "layered" || state.layout === "radial") {
        computeLayout();
      } else {
        relaxPositions(40);
      }
      fitViewBox();
      renderEdgeLegend();
      renderSvgGraph();
      renderInspector();
      if (subEl) {
        subEl.textContent = `已增量展开 +${newNodes.length} 个关联节点（当前共 ${state.subgraph.nodes.length} 节点 · ${state.subgraph.edges.length} 边）`;
      }
    } catch (err) {
      if (subEl) subEl.textContent = `展开失败：${err.message}`;
    }
  }

  async function findShortestPath(sourceId, targetId) {
    const banner = document.getElementById("gxPathBanner");
    if (banner) {
      banner.classList.remove("hidden");
      banner.innerHTML = `<span>正在全图检索最短跨层路径…</span>`;
    }
    try {
      const qs = new URLSearchParams({ graph: state.graphId, source: sourceId, target: targetId });
      const res = await window.apiFetch(`/api/graph/path?${qs.toString()}`);
      const data = await res.json();
      if (!res.ok || !data.found) {
        if (banner) {
          banner.innerHTML = `<span>未找到连通路径：${esc(data.error || "两节点距离超过 6 跳")}</span><button type="button" class="gx-hud-btn" id="gxClearPathBtn">关闭</button>`;
          document.getElementById("gxClearPathBtn")?.addEventListener("click", () => clearPathHighlight(true));
        }
        return;
      }

      state.activePathNodes = new Set(data.path_node_ids || []);
      state.activePathEdges = new Set(data.path_edge_keys || []);
      state.activePathSteps = data.path_steps || [];
      state.pathSourceId = null;

      if (data.subgraph) {
        state.subgraph = data.subgraph;
        state.hiddenEdges.clear();
        state.layout = "force";
        syncLayoutButtons();
        state.selectedNodeId = targetId;
        pushBreadcrumb(`路径(${data.hop_count}跳)`, { mode: "path", id: `${sourceId}->${targetId}`, q: "" }, "force");
        updateCanvasHeader();
        computeLayout();
        fitViewBox();
        renderEdgeLegend();
        renderSvgGraph();
        renderInspector();
      }
      renderPathBanner();
    } catch (err) {
      if (banner) banner.innerHTML = `<span>路径查询出错：${esc(err.message)}</span>`;
    }
  }

  function renderPathBanner() {
    const banner = document.getElementById("gxPathBanner");
    if (!banner) return;
    if (!state.activePathSteps.length && !state.pathSourceId) {
      banner.classList.add("hidden");
      return;
    }
    banner.classList.remove("hidden");
    if (state.pathSourceId && !state.activePathSteps.length) {
      const srcNode = (state.subgraph?.nodes || []).find((n) => n.id === state.pathSourceId);
      banner.innerHTML = `
        <span><strong>路径起点已锁定：</strong>${esc(srcNode?.label || state.pathSourceId)} — 请点击另一节点，然后在右侧点击「追踪到此节点」</span>
        <button type="button" class="gx-hud-btn" id="gxClearPathBtn">取消起点</button>
      `;
    } else {
      const stepsHtml = state.activePathSteps
        .map((s, idx) => `${idx > 0 ? `<span class="gx-crumb-sep">→</span>` : ""}<button type="button" class="gx-path-pill" data-path-jump="${esc(s.id)}">${esc(s.label)}</button>`)
        .join("");
      banner.innerHTML = `
        <div class="gx-path-steps"><strong>跨层最短路径（${Math.max(0, state.activePathSteps.length - 1)} 跳）：</strong>${stepsHtml}</div>
        <button type="button" class="gx-hud-btn" id="gxClearPathBtn">清除路径</button>
      `;
      banner.querySelectorAll("[data-path-jump]").forEach((b) => {
        b.addEventListener("click", () => {
          state.selectedNodeId = b.dataset.pathJump;
          applyGraphFocusState();
          renderInspector();
        });
      });
    }
    document.getElementById("gxClearPathBtn")?.addEventListener("click", () => clearPathHighlight(true));
  }

  function clearPathHighlight(reapply = true) {
    state.pathSourceId = null;
    state.activePathNodes.clear();
    state.activePathEdges.clear();
    state.activePathSteps = [];
    const banner = document.getElementById("gxPathBanner");
    if (banner) banner.classList.add("hidden");
    if (reapply) {
      applyGraphFocusState();
      renderInspector();
    }
  }

  async function runLiveQueryTrace(queryText) {
    const q = String(queryText || "").trim();
    if (!q) return;
    const subEl = document.getElementById("graphSubTitle");
    if (subEl) subEl.textContent = "正在追踪三路图谱召回路径…";
    try {
      const res = await window.apiFetch("/api/graph/trace-query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ graph: state.graphId, query: q, limit: state.density }),
      });
      const sub = await res.json();
      if (!res.ok) throw new Error(sub.detail || "案情追踪失败");

      clearPathHighlight(false);
      state.subgraph = sub;
      state.hiddenEdges.clear();
      state.activePathNodes = new Set(sub.path_node_ids || []);
      state.layout = "radial";
      syncLayoutButtons();
      state.selectedNodeId = sub.center_id || (sub.nodes || [])[0]?.id || null;
      pushBreadcrumb("案情追踪", { mode: "trace", id: "", q }, "radial");
      updateCanvasHeader();
      computeLayout();
      fitViewBox();
      renderEdgeLegend();
      renderSvgGraph();
      renderInspector();
    } catch (err) {
      if (subEl) subEl.textContent = `案情追踪失败：${err.message}`;
    }
  }

  /* ==================== Top Inline Stats & Left Navigator ==================== */
  function renderInlineStats(ov) {
    const box = document.getElementById("gxMacroSchema");
    if (!box) return;
    const stats = ov.stats || {};
    const totalNodes = Number(stats.total_nodes || 0);
    const totalEdges = Number(
      stats.total_edges ?? Object.values(stats.edge_counts || {}).reduce((acc, v) => acc + Number(v || 0), 0)
    );
    const layers = ov.layers || [];
    const layerChips = layers
      .map(
        (ly) =>
          `<span class="gx-stat-chip" title="${esc(ly.desc || "")}"><span class="gx-layer-dot" style="background:${esc(ly.color)}"></span>${esc(ly.name.replace(/层$/, ""))} <strong>${Number(ly.count || 0).toLocaleString()}</strong></span>`
      )
      .join("");
    box.innerHTML = `${layerChips}<span class="gx-stat-chip">总计 <strong>${totalNodes.toLocaleString()}</strong> 节点 / <strong>${totalEdges.toLocaleString()}</strong> 边</span>`;
  }

  function renderTracePresets() {
    const box = document.getElementById("gxTracePresets");
    if (!box) return;
    const items = TRACE_PRESETS[state.graphId] || TRACE_PRESETS.hierar;
    box.innerHTML = items
      .map(
        (p, idx) => `<button type="button" class="gx-trace-preset" data-trace-preset="${idx}">
          <strong>${esc(p.title)}</strong>
          <span>${esc(p.text.slice(0, 42))}…</span>
        </button>`
      )
      .join("");
    box.querySelectorAll("[data-trace-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = items[Number(btn.dataset.tracePreset)];
        if (!preset) return;
        const inp = document.getElementById("gxTraceInput");
        if (inp) inp.value = preset.text;
        runLiveQueryTrace(preset.text);
      });
    });
  }

  function renderLeftBrowser(ov) {
    const tabBar = document.getElementById("gxLeftTabs");
    const domBar = document.getElementById("gxDomainFilterBar");
    const listBox = document.getElementById("gxLeftList");
    const tracePane = document.getElementById("gxTracePane");
    if (!listBox || !tabBar) return;

    const isHierar = state.graphId === "hierar";
    if (!isHierar && state.leftTab === "laws") state.leftTab = "clusters";

    if (isHierar) {
      tabBar.style.gridTemplateColumns = "repeat(3, minmax(0, 1fr))";
      tabBar.innerHTML = `
        <button type="button" class="dock-tab ${state.leftTab === "clusters" ? "active" : ""}" data-gx-left="clusters">社区 (${(ov.clusters || []).length})</button>
        <button type="button" class="dock-tab ${state.leftTab === "laws" ? "active" : ""}" data-gx-left="laws">刑法 (${(ov.top_laws || []).length})</button>
        <button type="button" class="dock-tab ${state.leftTab === "trace" ? "active" : ""}" data-gx-left="trace">案情追踪</button>
      `;
    } else {
      tabBar.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
      tabBar.innerHTML = `
        <button type="button" class="dock-tab ${state.leftTab !== "trace" ? "active" : ""}" data-gx-left="clusters">核心枢纽 (${(ov.hubs || []).length})</button>
        <button type="button" class="dock-tab ${state.leftTab === "trace" ? "active" : ""}" data-gx-left="trace">案情追踪</button>
      `;
    }

    tabBar.querySelectorAll("[data-gx-left]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.leftTab = btn.dataset.gxLeft;
        renderLeftBrowser(ov);
      });
    });

    const showTrace = state.leftTab === "trace";
    listBox.classList.toggle("hidden", showTrace);
    tracePane?.classList.toggle("hidden", !showTrace);
    if (showTrace) {
      domBar?.classList.add("hidden");
      return;
    }

    if (isHierar && state.leftTab === "clusters") {
      const domDefs = [
        { id: "all", label: "全部", color: "#64748b" },
        { id: "property", label: "财产", color: "#f59e0b" },
        { id: "person", label: "人身", color: "#f43f5e" },
        { id: "society", label: "社会", color: "#8b5cf6" },
        { id: "economy", label: "经济", color: "#06b6d4" },
      ];
      if (domBar) {
        domBar.classList.remove("hidden");
        domBar.innerHTML = domDefs
          .map(
            (d) => `<button type="button" class="gx-dom-chip ${state.domainFilter === d.id ? "active" : ""}" data-dom-filter="${d.id}">
              ${d.id !== "all" ? `<span class="gx-rel-dot" style="background:${d.color}"></span>` : ""}${d.label}
            </button>`
          )
          .join("");
        domBar.querySelectorAll("[data-dom-filter]").forEach((b) => {
          b.addEventListener("click", () => {
            state.domainFilter = b.dataset.domFilter;
            renderLeftBrowser(ov);
          });
        });
      }

      const allClusters = ov.clusters || [];
      const maxCases = Math.max(1, ...allClusters.map((c) => Number(c.case_count || 1)));
      const filtered = state.domainFilter === "all" ? allClusters : allClusters.filter((c) => c.domain === state.domainFilter);
      listBox.innerHTML = filtered
        .map((c) => {
          const pct = Math.max(6, Math.round((Number(c.case_count || 0) / maxCases) * 100));
          const sceneLine = (c.scene_tags || []).length
            ? `典型场景：${c.scene_tags.slice(0, 4).join(" · ")}`
            : (c.summary || "").slice(0, 38);
          return `<button type="button" class="gx-list-item" data-cluster-id="${esc(c.id)}">
            <div class="gx-list-top">
              <strong>#${esc(c.id)} ${esc((c.top_crimes || [])[0] || "综合社区")}</strong>
              <span class="mini-badge">${Number(c.case_count)} 案</span>
            </div>
            <small>${esc(sceneLine)}</small>
            <div class="gx-bar-track"><div class="gx-bar-fill" style="width:${pct}%;background:${esc(c.domain_color || "#8b5cf6")}"></div></div>
          </button>`;
        })
        .join("");
      listBox.querySelectorAll("[data-cluster-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.layout === "panorama") {
            state.layout = "force";
            syncLayoutButtons();
          }
          loadSubgraph({ mode: "cluster", id: btn.dataset.clusterId });
        });
      });
    } else if (isHierar && state.leftTab === "laws") {
      domBar?.classList.add("hidden");
      const laws = ov.top_laws || [];
      const maxLawC = Math.max(1, ...laws.map((l) => Number(l.case_count || 1)));
      listBox.innerHTML = laws
        .map((lw) => {
          const pct = Math.max(8, Math.round((Number(lw.case_count || 0) / maxLawC) * 100));
          return `<button type="button" class="gx-list-item" data-law-id="${esc(lw.id)}">
            <div class="gx-list-top">
              <strong>${esc(lw.label)}</strong>
              <span class="mini-badge teal">${Number(lw.case_count)} 案</span>
            </div>
            <small>${esc((lw.crimes || []).join(" · ") || "刑法分则条文")}</small>
            <div class="gx-bar-track"><div class="gx-bar-fill" style="width:${pct}%;background:#3b82f6"></div></div>
          </button>`;
        })
        .join("");
      listBox.querySelectorAll("[data-law-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.layout === "panorama") {
            state.layout = "radial";
            syncLayoutButtons();
          }
          loadSubgraph({ mode: "node", id: btn.dataset.lawId });
        });
      });
    } else {
      domBar?.classList.add("hidden");
      listBox.innerHTML = (ov.hubs || [])
        .map(
          (h) => `<button type="button" class="gx-list-item" data-hub-id="${esc(h.id)}">
            <div class="gx-list-top"><strong>${esc(h.label)}</strong></div>
            <small>${esc(h.note)}</small>
          </button>`
        )
        .join("");
      listBox.querySelectorAll("[data-hub-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.layout === "panorama") {
            state.layout = "radial";
            syncLayoutButtons();
          }
          loadSubgraph({ mode: "node", id: btn.dataset.hubId });
        });
      });
    }
  }

  /* ==================== 4 Layout Engines (Panorama / Force / Radial / Layered) ==================== */
  function relaxPositions(iterations = 24) {
    const ids = [...state.positions.keys()];
    const useCardBox = state.layout === "layered";
    for (let pass = 0; pass < iterations; pass += 1) {
      let any = false;
      for (let i = 0; i < ids.length; i += 1) {
        for (let j = i + 1; j < ids.length; j += 1) {
          const a = state.positions.get(ids[i]);
          const b = state.positions.get(ids[j]);
          if (useCardBox) {
            const minDx = (a.w + b.w) / 2 + 24;
            const minDy = (a.h + b.h) / 2 + 18;
            const ox = minDx - Math.abs(a.x - b.x);
            const oy = minDy - Math.abs(a.y - b.y);
            if (ox > 0 && oy > 0) {
              any = true;
              if (oy < ox) {
                const s = a.y >= b.y ? 1 : -1;
                a.y += s * oy * 0.5;
                b.y -= s * oy * 0.5;
              } else {
                const s = a.x >= b.x ? 1 : -1;
                a.x += s * ox * 0.5;
                b.x -= s * ox * 0.5;
              }
            }
          } else {
            let dx = a.x - b.x;
            let dy = a.y - b.y;
            let dist = Math.hypot(dx, dy) || 0.01;
            const minD = (a.r || 18) + (b.r || 18) + (state.layout === "panorama" ? 30 : 44);
            if (dist < minD) {
              any = true;
              const push = (minD - dist) * 0.52;
              dx /= dist;
              dy /= dist;
              a.x += dx * push;
              a.y += dy * push;
              b.x -= dx * push;
              b.y -= dy * push;
            }
          }
        }
      }
      if (!any) break;
    }
  }

  function computeLayout() {
    const sub = state.subgraph;
    state.positions.clear();
    state.domainHulls = [];
    state.radialRings = [];
    if (!sub || !(sub.nodes || []).length) return;
    const nodes = sub.nodes;
    const edges = sub.edges || [];

    if (state.layout === "panorama") {
      computePanoramaLayout(nodes, edges, sub.domains || []);
      return;
    }
    if (state.layout === "radial") {
      computeRadialLayout(nodes, edges, sub.center_id);
      return;
    }
    if (state.layout === "layered") {
      computeLayeredLayout(nodes, edges);
      return;
    }
    computeForceLayout(nodes, edges);
  }

  function computePanoramaLayout(nodes, edges, domains) {
    const W = 1660;
    const H = 1040;
    const cx = W / 2;
    const cy = H / 2;
    state.stageBounds = { w: W, h: H };

    // 4 Well-Separated Spatial Territory Quadrants orbiting the central Law Hub Ring
    const fallbackDomains = [
      { id: "property", label: "侵犯财产罪", color: "#f59e0b" },
      { id: "person", label: "人身与公共安全", color: "#f43f5e" },
      { id: "economy", label: "经济与职务犯罪", color: "#06b6d4" },
      { id: "society", label: "妨害社会管理", color: "#8b5cf6" },
    ];
    const domList = domains.length ? domains : fallbackDomains;
    const anchors = [
      { x: cx - 500, y: cy - 265, place: "top" },
      { x: cx + 500, y: cy - 265, place: "top" },
      { x: cx - 500, y: cy + 275, place: "bottom" },
      { x: cx + 500, y: cy + 275, place: "bottom" },
    ];
    const domPos = new Map();
    domList.forEach((d, idx) => {
      const a = anchors[idx % anchors.length];
      domPos.set(d.id, { ...d, cx: a.x, cy: a.y, place: a.place });
    });

    // Separate hub laws (inner luminous ring) vs community / satellite nodes (grouped into 4 territories)
    const hubs = nodes.filter((n) => n.is_hub || n.type === "Laws" || (state.graphId === "unified" && n.type === "Statute" && n.is_hub));
    const hubSet = new Set(hubs.map((h) => h.id));
    const others = nodes.filter((n) => !hubSet.has(n.id));

    // Place Law Hubs on an uncluttered inner elliptical constellation ring
    hubs.forEach((n, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(1, hubs.length) - Math.PI / 2;
      const rx = hubs.length > 10 ? 225 : 175;
      const ry = hubs.length > 10 ? 170 : 135;
      state.positions.set(n.id, {
        x: cx + Math.cos(angle) * rx,
        y: cy + Math.sin(angle) * ry,
        w: CARD_W,
        h: CARD_H,
        r: nodeRadius(n),
      });
    });

    // Group remaining nodes by domain and place via golden-angle phyllotaxis spiral
    const byDom = new Map();
    const nodeHome = new Map();
    for (const n of others) {
      const did = domPos.has(n.domain) ? n.domain : domList[0].id;
      if (!byDom.has(did)) byDom.set(did, []);
      byDom.get(did).push(n);
    }

    const golden = 2.399963229728653;
    for (const [did, arr] of byDom.entries()) {
      const info = domPos.get(did) || { cx, cy, label: did, color: "#8b5cf6", place: "top" };
      arr.sort((a, b) => Number(b.case_count || b.degree || 0) - Number(a.case_count || a.degree || 0));
      arr.forEach((n, idx) => {
        const r = nodeRadius(n);
        const rad = idx === 0 ? 0 : 52 + Math.sqrt(idx) * 60;
        const theta = idx * golden;
        const px = info.cx + Math.cos(theta) * rad * 1.15;
        const py = info.cy + Math.sin(theta) * rad * 0.85;
        state.positions.set(n.id, { x: px, y: py, w: CARD_W, h: CARD_H, r });
        nodeHome.set(n.id, { x: info.cx, y: info.cy });
      });
    }

    // Gentle edge attraction WITH strong domain homing spring so the 4 lobes stay cleanly separated!
    for (let iter = 0; iter < 24; iter += 1) {
      for (const e of edges) {
        const a = state.positions.get(e.source);
        const b = state.positions.get(e.target);
        if (!a || !b) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const pull = e.relation === "CROSS_COMMUNITY_SIM" ? 0.004 : 0.002;
        if (!hubSet.has(e.source)) { a.x += dx * pull; a.y += dy * pull; }
        if (!hubSet.has(e.target)) { b.x -= dx * pull; b.y -= dy * pull; }
      }
      for (const [nid, home] of nodeHome.entries()) {
        const p = state.positions.get(nid);
        if (!p) continue;
        p.x += (home.x - p.x) * 0.025;
        p.y += (home.y - p.y) * 0.025;
      }
      relaxPositions(2);
    }
    relaxPositions(28);

    // Compute enclosing territory hulls with outer-edge label placement (top for upper lobes, bottom for lower lobes)
    for (const [did, arr] of byDom.entries()) {
      if (!arr.length) continue;
      const info = domPos.get(did);
      let sx = 0, sy = 0;
      for (const n of arr) {
        const p = state.positions.get(n.id);
        sx += p.x;
        sy += p.y;
      }
      const mcx = sx / arr.length;
      const mcy = sy / arr.length;
      let maxRx = 118, maxRy = 102;
      for (const n of arr) {
        const p = state.positions.get(n.id);
        maxRx = Math.max(maxRx, Math.abs(p.x - mcx) + p.r + 48);
        maxRy = Math.max(maxRy, Math.abs(p.y - mcy) + p.r + 44);
      }
      state.domainHulls.push({
        id: did,
        label: info?.label || did,
        color: info?.color || "#8b5cf6",
        place: info?.place || (mcy < cy ? "top" : "bottom"),
        count: arr.length,
        cx: mcx,
        cy: mcy,
        rx: maxRx,
        ry: maxRy,
      });
    }
  }

  function computeRadialLayout(nodes, edges, centerId) {
    const W = 1280;
    const H = 820;
    const cx = W / 2;
    const cy = H / 2;
    state.stageBounds = { w: W, h: H };

    const anchorId = centerId && nodes.some((n) => n.id === centerId) ? centerId : nodes[0].id;
    const adj = new Map();
    for (const n of nodes) adj.set(n.id, []);
    for (const e of edges) {
      adj.get(e.source)?.push(e.target);
      adj.get(e.target)?.push(e.source);
    }

    const hops = new Map([[anchorId, 0]]);
    const q = [anchorId];
    while (q.length) {
      const cur = q.shift();
      const d = hops.get(cur);
      for (const nb of adj.get(cur) || []) {
        if (!hops.has(nb)) {
          hops.set(nb, Math.min(3, d + 1));
          q.push(nb);
        }
      }
    }

    const rings = new Map();
    for (const n of nodes) {
      const h = hops.has(n.id) ? hops.get(n.id) : 2;
      if (!rings.has(h)) rings.set(h, []);
      rings.get(h).push(n);
    }

    const ringRadii = { 0: 0, 1: 205, 2: 375, 3: 515 };
    const ringLabels = { 1: "1-hop 核心直连", 2: "2-hop 跨层扩展", 3: "外围关联层" };
    for (const [hop, arr] of rings.entries()) {
      const rad = ringRadii[hop] ?? 420;
      if (hop > 0) state.radialRings.push({ cx, cy, r: rad, label: ringLabels[hop] || `${hop}-hop` });
      // Group by layer lane so similar legal entities stay clustered in angular arcs
      arr.sort((a, b) => nodeStyle(a.type).lane - nodeStyle(b.type).lane);
      arr.forEach((n, idx) => {
        const angle = (2 * Math.PI * idx) / Math.max(1, arr.length) - Math.PI / 2;
        state.positions.set(n.id, {
          x: cx + Math.cos(angle) * rad,
          y: cy + Math.sin(angle) * rad,
          w: CARD_W,
          h: CARD_H,
          r: nodeRadius(n),
        });
      });
    }
    relaxPositions(18);
  }

  function computeForceLayout(nodes, edges) {
    const W = 1340;
    const H = 840;
    const cx = W / 2;
    const cy = H / 2;
    state.stageBounds = { w: W, h: H };

    const pos = new Map();
    const vel = new Map();
    nodes.forEach((n, idx) => {
      const r = nodeRadius(n);
      if (n.is_center) {
        pos.set(n.id, { x: cx, y: cy, w: CENTER_W, h: CENTER_H, r });
      } else {
        const angle = (2 * Math.PI * idx) / Math.max(1, nodes.length) - Math.PI / 2;
        const rad = 165 + nodeStyle(n.type).lane * 52 + (idx % 3) * 24;
        pos.set(n.id, { x: cx + Math.cos(angle) * rad, y: cy + Math.sin(angle) * rad, w: CARD_W, h: CARD_H, r });
      }
      vel.set(n.id, { vx: 0, vy: 0 });
    });

    const ids = nodes.map((n) => n.id);
    for (let iter = 0; iter < 180; iter += 1) {
      for (let i = 0; i < ids.length; i += 1) {
        for (let j = i + 1; j < ids.length; j += 1) {
          const a = pos.get(ids[i]);
          const b = pos.get(ids[j]);
          let dx = a.x - b.x;
          let dy = a.y - b.y;
          let dist = Math.hypot(dx, dy) || 0.1;
          const rep = 16500 / (dist * dist);
          dx /= dist;
          dy /= dist;
          vel.get(ids[i]).vx += dx * rep;
          vel.get(ids[i]).vy += dy * rep;
          vel.get(ids[j]).vx -= dx * rep;
          vel.get(ids[j]).vy -= dy * rep;
        }
      }
      for (const e of edges) {
        const a = pos.get(e.source);
        const b = pos.get(e.target);
        if (!a || !b) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 0.1;
        const ideal = e.relation === "SIMILAR_TO" ? 130 : 190;
        const k = (dist - ideal) * 0.032;
        const fx = (dx / dist) * k;
        const fy = (dy / dist) * k;
        vel.get(e.source).vx += fx;
        vel.get(e.source).vy += fy;
        vel.get(e.target).vx -= fx;
        vel.get(e.target).vy -= fy;
      }
      for (const n of nodes) {
        const p = pos.get(n.id);
        const v = vel.get(n.id);
        v.vx = (v.vx + (cx - p.x) * 0.01) * 0.74;
        v.vy = (v.vy + (cy - p.y) * 0.01) * 0.74;
        if (!n.is_center) {
          p.x += Math.max(-24, Math.min(24, v.vx));
          p.y += Math.max(-24, Math.min(24, v.vy));
        }
      }
    }
    for (const [id, p] of pos.entries()) state.positions.set(id, p);
    relaxPositions(30);
  }

  function computeLayeredLayout(nodes, edges) {
    const adj = new Map();
    for (const n of nodes) adj.set(n.id, new Set());
    for (const e of edges) {
      adj.get(e.source)?.add(e.target);
      adj.get(e.target)?.add(e.source);
    }

    const lanes = new Map();
    for (const n of nodes) {
      const lane = nodeStyle(n.type).lane;
      if (!lanes.has(lane)) lanes.set(lane, []);
      lanes.get(lane).push(n);
    }
    const laneKeys = [...lanes.keys()].sort((a, b) => a - b);
    const maxColCount = Math.max(...laneKeys.map((k) => lanes.get(k).length), 1);

    const W = Math.max(1140, laneKeys.length * 288);
    const rowGap = 76;
    const topPad = 82;
    const botPad = 52;
    const H = Math.max(580, topPad + botPad + (maxColCount - 1) * rowGap + CENTER_H);
    state.stageBounds = { w: W, h: H };

    const leftMargin = 132;
    const rightMargin = 132;
    const colSpan = laneKeys.length > 1 ? (W - leftMargin - rightMargin) / (laneKeys.length - 1) : 0;

    const yById = new Map();
    laneKeys.forEach((lk, colIdx) => {
      const arr = lanes.get(lk);
      if (colIdx === 0) {
        arr.sort((a, b) => (b.is_center ? 1 : 0) - (a.is_center ? 1 : 0));
      } else {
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
        state.positions.set(n.id, { x, y, w, h, r: nodeRadius(n) });
      });
    });
  }

  function fitViewBox() {
    if (!state.positions.size) {
      state.viewBox = { x: 0, y: 0, w: state.stageBounds.w, h: state.stageBounds.h };
      return;
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of state.positions.values()) {
      const rx = state.layout === "layered" ? p.w / 2 : (p.r || 24) + 38;
      const ry = state.layout === "layered" ? p.h / 2 : (p.r || 24) + 28;
      minX = Math.min(minX, p.x - rx);
      maxX = Math.max(maxX, p.x + rx);
      minY = Math.min(minY, p.y - ry);
      maxY = Math.max(maxY, p.y + ry);
    }
    for (const h of state.domainHulls) {
      minX = Math.min(minX, h.cx - h.rx - 14);
      maxX = Math.max(maxX, h.cx + h.rx + 14);
      minY = Math.min(minY, h.cy - h.ry - 24);
      maxY = Math.max(maxY, h.cy + h.ry + 16);
    }
    const padX = state.layout === "layered" ? 40 : 56;
    const padTop = state.layout === "layered" ? 64 : 46;
    const padBot = state.layout === "panorama" ? 158 : state.layout === "layered" ? 215 : 108;
    const contentW = Math.max(660, maxX - minX + padX * 2);
    const contentH = Math.max(440, maxY - minY + padTop + padBot);
    state.viewBox = { x: minX - padX, y: minY - padTop, w: contentW, h: contentH };
    renderMinimap();
  }

  /* ==================== Rich SVG Constellation & Layered Renderer ==================== */
  function renderEdgeLegend() {
    const bar = document.getElementById("gxEdgeLegend");
    if (!bar || !state.subgraph) return;
    const counts = state.subgraph.edge_type_counts || {};
    const entries = Object.entries(counts);
    if (!entries.length) {
      bar.innerHTML = "";
      return;
    }
    bar.innerHTML = entries
      .map(([rel, cnt]) => {
        const st = edgeStyle(rel);
        const hidden = state.hiddenEdges.has(rel);
        return `<button type="button" class="gx-legend-btn ${hidden ? "muted" : ""}" data-toggle-rel="${esc(rel)}">
          <span class="gx-legend-line" style="border-top-color:${esc(st.activeColor)};${st.dash ? "border-top-style:dashed;" : ""}"></span>
          <span>${esc(st.label)}</span>
          <strong>${cnt}</strong>
        </button>`;
      })
      .join("");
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

  function hexPoints(r) {
    const pts = [];
    for (let i = 0; i < 6; i += 1) {
      const a = (Math.PI / 3) * i - Math.PI / 6;
      pts.push(`${(Math.cos(a) * r).toFixed(1)},${(Math.sin(a) * r).toFixed(1)}`);
    }
    return pts.join(" ");
  }

  function diamondPoints(r) {
    return `0,${(-r * 1.15).toFixed(1)} ${(r * 1.12).toFixed(1)},0 0,${(r * 1.15).toFixed(1)} ${(-r * 1.12).toFixed(1)},0`;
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
      svg.innerHTML = `<text x="640" y="380" text-anchor="middle" fill="#94a3b8" font-size="14">暂无可展示的图谱节点</text>`;
      return;
    }

    const dark = isDark();
    const isCardMode = state.layout === "layered";
    const edgeColors = new Set(Object.values(EDGE_STYLES).map((x) => (dark ? x.color : x.light)));
    edgeColors.add("#38bdf8");
    edgeColors.add("#fb7185");

    const defs = `<defs>
      <filter id="gxGlowSoft" x="-45%" y="-45%" width="190%" height="190%">
        <feGaussianBlur stdDeviation="5.5" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
      <filter id="gxCardShadow" x="-12%" y="-18%" width="124%" height="145%">
        <feDropShadow dx="0" dy="2" stdDeviation="3.5" flood-color="${dark ? "#000000" : "#0f172a"}" flood-opacity="${dark ? "0.42" : "0.08"}"/>
      </filter>
      <filter id="gxCardShadowActive" x="-18%" y="-24%" width="136%" height="160%">
        <feDropShadow dx="0" dy="4" stdDeviation="7" flood-color="${dark ? "#38bdf8" : "#0f172a"}" flood-opacity="${dark ? "0.28" : "0.16"}"/>
      </filter>
      ${[...edgeColors]
        .map((c) => {
          const id = "arr_" + c.replace("#", "");
          return `<marker id="${id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="${c}"/></marker>`;
        })
        .join("")}
    </defs>`;

    // Backdrop guides: 4-Domain Territory Clouds (Panorama) / Concentric Rings (Radial) / Swimlanes (Layered)
    let backdropHtml = "";
    if (state.layout === "panorama" && state.domainHulls.length) {
      backdropHtml = state.domainHulls
        .map((h) => {
          const badgeY = h.place === "bottom" ? h.cy + h.ry - 10 : h.cy - h.ry - 16;
          return `<g class="gx-domain-hull">
            <ellipse cx="${h.cx.toFixed(1)}" cy="${h.cy.toFixed(1)}" rx="${h.rx.toFixed(1)}" ry="${h.ry.toFixed(1)}"
              fill="${h.color}" fill-opacity="${dark ? "0.07" : "0.06"}"
              stroke="${h.color}" stroke-opacity="${dark ? "0.32" : "0.24"}" stroke-width="1.4" stroke-dasharray="6 5"/>
            <rect x="${(h.cx - 94).toFixed(1)}" y="${badgeY.toFixed(1)}" width="188" height="28" rx="14"
              fill="${dark ? "#0f172a" : "#ffffff"}" stroke="${h.color}" stroke-opacity="0.7" stroke-width="1.2"/>
            <text x="${h.cx.toFixed(1)}" y="${(badgeY + 18.5).toFixed(1)}" text-anchor="middle" font-size="13" font-weight="700" fill="${h.color}">${esc(h.label)} (${h.count})</text>
          </g>`;
        })
        .join("");
    } else if (state.layout === "radial" && state.radialRings.length) {
      backdropHtml = state.radialRings
        .map(
          (rg) => `<g class="gx-radial-guide">
            <circle cx="${rg.cx.toFixed(1)}" cy="${rg.cy.toFixed(1)}" r="${rg.r.toFixed(1)}"
              fill="none" stroke="${dark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.18)"}" stroke-width="1.2" stroke-dasharray="5 5"/>
            <text x="${rg.cx.toFixed(1)}" y="${(rg.cy - rg.r - 7).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${dark ? "#64748b" : "#94a3b8"}">${esc(rg.label)}</text>
          </g>`
        )
        .join("");
    } else if (isCardMode) {
      const laneTitles =
        state.graphId === "hierar"
          ? { 0: "① Ontology · 主题社区层", 1: "② Fact · 真实案情层", 2: "② Fact · 刑法与罪名层", 3: "③ Rule · 司法解释与要件层" }
          : { 0: "最高法案例层", 1: "司法解释 / 过渡规则", 2: "现行法条核心层", 3: "旧法 / 反向罚则层" };

      const laneCenters = new Map();
      let minTop = Infinity, maxBot = -Infinity;
      for (const n of nodes) {
        const lk = nodeStyle(n.type).lane;
        const p = state.positions.get(n.id);
        if (!p) continue;
        if (!laneCenters.has(lk)) laneCenters.set(lk, []);
        laneCenters.get(lk).push(p.x);
        minTop = Math.min(minTop, p.y - p.h / 2);
        maxBot = Math.max(maxBot, p.y + p.h / 2);
      }
      backdropHtml = [...laneCenters.entries()]
        .sort((a, b) => a[0] - b[0])
        .map(([lk, xs]) => {
          const x = xs.reduce((s, v) => s + v, 0) / xs.length;
          const colW = 232;
          const yTop = minTop - 50;
          const yH = Math.max(240, maxBot - minTop + 74);
          return `<g class="gx-lane-col">
            <rect x="${(x - colW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${colW}" height="${yH.toFixed(1)}" rx="16"
              fill="${dark ? "rgba(15,23,42,0.58)" : "rgba(255,255,255,0.62)"}"
              stroke="${dark ? "rgba(148,163,184,0.16)" : "#e8e5dc"}" stroke-width="1"/>
            <rect x="${(x - 92).toFixed(1)}" y="${(yTop + 10).toFixed(1)}" width="184" height="24" rx="12"
              fill="${dark ? "#1e293b" : "#f3f1ea"}" stroke="${dark ? "#334155" : "#e4e0d5"}"/>
            <text x="${x.toFixed(1)}" y="${(yTop + 26).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="650" fill="${dark ? "#cbd5e1" : "#4f5868"}">${esc(laneTitles[lk] || `Layer ${lk}`)}</text>
          </g>`;
        })
        .join("");
    }

    // Edges: Smooth curved Bézier / Quadratic arcs + weight scaling + staggered Chinese pills
    const placedLabels = [];
    const evalCubic = (p0, p1, p2, p3, t) => {
      const mt = 1 - t;
      return mt * mt * mt * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t * t * t * p3;
    };

    // Precompute smooth vertical port offsets for Layered cards so multiple edges fan out like silk ribbons!
    const portOffsets = new Map();
    if (isCardMode) {
      const sideBuckets = new Map();
      edges.forEach((e, idx) => {
        const p1 = state.positions.get(e.source);
        const p2 = state.positions.get(e.target);
        if (!p1 || !p2) return;
        const sameCol = Math.abs(p2.x - p1.x) < 40;
        if (sameCol) return;
        const sSide = p2.x > p1.x ? "R" : "L";
        const tSide = p2.x > p1.x ? "L" : "R";
        const ks = `${e.source}:${sSide}`;
        const kt = `${e.target}:${tSide}`;
        if (!sideBuckets.has(ks)) sideBuckets.set(ks, []);
        if (!sideBuckets.has(kt)) sideBuckets.set(kt, []);
        sideBuckets.get(ks).push({ idx, end: "s", otherY: p2.y });
        sideBuckets.get(kt).push({ idx, end: "t", otherY: p1.y });
      });
      for (const [bucketKey, list] of sideBuckets.entries()) {
        list.sort((a, b) => a.otherY - b.otherY);
        const nid = bucketKey.slice(0, -2);
        const p = state.positions.get(nid);
        const span = Math.min((p?.h || CARD_H) * 0.64, Math.max(0, (list.length - 1) * 6.5));
        list.forEach((item, i) => {
          const frac = list.length === 1 ? 0 : i / (list.length - 1) - 0.5;
          portOffsets.set(`${item.idx}:${item.end}`, frac * span);
        });
      }
    }

    const edgeSvg = edges
      .map((e, idx) => {
        const p1 = state.positions.get(e.source);
        const p2 = state.positions.get(e.target);
        if (!p1 || !p2) return "";
        const st = edgeStyle(e.relation);
        const edgeKey = `${e.source}->${e.target}:${e.relation}`;
        const weight = Number(e.weight || 1);
        const wBoost = weight > 1 ? Math.min(2.0, Math.log2(weight) * 0.42) : 0;

        let pathD = "";
        let lx = 0, ly = 0;
        let sameCol = false;
        let suppressArrow = false;

        if (isCardMode) {
          sameCol = Math.abs(p2.x - p1.x) < 40;
          if (sameCol) {
            const side = e.relation === "RELATED_CRIME" ? 1 : -1;
            const sx = p1.x + side * (p1.w / 2);
            const sy = p1.y;
            const tx = p2.x + side * (p2.w / 2 + 4);
            const ty = p2.y;
            const bulge = side * Math.min(62, 28 + Math.abs(ty - sy) * 0.14);
            const cx = sx + bulge;
            pathD = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${cx.toFixed(1)} ${sy.toFixed(1)}, ${cx.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
            const t = [0.42, 0.50, 0.58][idx % 3];
            lx = evalCubic(sx, cx, cx, tx, t);
            ly = evalCubic(sy, sy, ty, ty, t);
          } else {
            const goRight = p2.x > p1.x;
            const sOff = portOffsets.get(`${idx}:s`) || 0;
            const tOff = portOffsets.get(`${idx}:t`) || 0;
            const sx = p1.x + (goRight ? p1.w / 2 : -p1.w / 2);
            const sy = p1.y + sOff;
            const tx = p2.x + (goRight ? -(p2.w / 2 + 5) : p2.w / 2 + 5);
            const ty = p2.y + tOff;
            const midX = (sx + tx) / 2;
            pathD = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${midX.toFixed(1)} ${sy.toFixed(1)}, ${midX.toFixed(1)} ${ty.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
            const t = [0.36, 0.50, 0.64][idx % 3];
            lx = evalCubic(sx, midX, midX, tx, t);
            ly = evalCubic(sy, sy, ty, ty, t);
            suppressArrow = !goRight && e.relation === "BELONGS_TO";
          }
        } else {
          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const dist = Math.hypot(dx, dy) || 1;
          const r1 = (p1.r || 16) + 2;
          const r2 = (p2.r || 16) + 6;
          const sx = p1.x + (dx / dist) * r1;
          const sy = p1.y + (dy / dist) * r1;
          const tx = p2.x - (dx / dist) * r2;
          const ty = p2.y - (dy / dist) * r2;
          const curveSign = idx % 2 === 0 ? 1 : -1;
          const curveAmp = Math.min(44, dist * 0.14) * curveSign;
          const mx = (sx + tx) / 2 - (dy / dist) * curveAmp;
          const my = (sy + ty) / 2 + (dx / dist) * curveAmp;
          pathD = `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)}, ${tx.toFixed(1)} ${ty.toFixed(1)}`;
          lx = 0.25 * sx + 0.5 * mx + 0.25 * tx;
          ly = 0.25 * sy + 0.5 * my + 0.25 * ty;
        }

        const pillText = weight > 1 ? `${st.label} · ${weight}` : st.label;
        const pillW = Math.max(48, pillText.length * 9.5 + 14);
        const pillH = 20;
        for (let attempt = 0; attempt < 8; attempt += 1) {
          const hit = placedLabels.find(
            (b) => Math.abs(b.x - lx) < (b.w + pillW) / 2 + 4 && Math.abs(b.y - ly) < pillH + 2
          );
          if (!hit) break;
          ly += (attempt % 2 === 0 ? 1 : -1) * (pillH + 3) * Math.ceil((attempt + 1) / 2);
        }
        placedLabels.push({ x: lx, y: ly, w: pillW });

        const marker = `url(#arr_${st.activeColor.replace("#", "")})`;
        const isQueryEdge = String(e.relation || "").startsWith("QUERY_");
        const baseOp = isQueryEdge ? 0.88 : state.layout === "panorama" ? (e.relation === "CROSS_COMMUNITY_SIM" ? 0.28 : 0.42) : sameCol ? 0.30 : 0.52;
        const baseW = (isQueryEdge ? 2.1 : state.layout === "panorama" ? 1.25 : 1.55) + wBoost;

        return `<g class="gx-edge" data-source="${esc(e.source)}" data-target="${esc(e.target)}" data-edge-key="${esc(edgeKey)}" data-query="${isQueryEdge ? "1" : "0"}" data-base-op="${baseOp}" data-base-w="${baseW.toFixed(2)}" opacity="${baseOp}">
          <path class="gx-edge-path ${isQueryEdge ? "gx-edge-flow" : ""}" d="${pathD}" fill="none" stroke="${st.activeColor}" stroke-width="${baseW.toFixed(2)}" stroke-linecap="round" ${st.dash ? `stroke-dasharray="${st.dash}"` : ""} ${suppressArrow ? "" : `marker-end="${marker}"`}/>
          <g class="gx-edge-label" transform="translate(${lx.toFixed(1)},${ly.toFixed(1)})" style="display:${state.showAllLabels ? "inline" : "none"};pointer-events:none">
            <rect x="${(-pillW / 2).toFixed(1)}" y="-9" width="${pillW.toFixed(1)}" height="18" rx="9" fill="${dark ? "#0f172a" : "#ffffff"}" stroke="${st.activeColor}" stroke-width="1" opacity="0.96"/>
            <text y="3.5" text-anchor="middle" font-size="9.5" font-weight="600" fill="${st.activeColor}">${esc(pillText)}</text>
          </g>
        </g>`;
      })
      .join("");

    // Determine which nodes show resting labels in dense 79-node Panorama so the constellation looks clean & crisp
    const topPanoramaLabels = new Set();
    if (state.layout === "panorama") {
      const sorted = [...nodes].filter((n) => !n.is_hub).sort((a, b) => Number(b.case_count || 0) - Number(a.case_count || 0));
      sorted.slice(0, 14).forEach((n) => topPanoramaLabels.add(n.id));
      nodes.forEach((n) => {
        if (n.is_hub) topPanoramaLabels.add(n.id);
      });
    }

    // Nodes: Geometric Constellation Orbs / Hexagons / Diamonds / Beacons OR Layered Pill-Cards
    const nodeSvg = nodes
      .map((n) => {
        const p = state.positions.get(n.id);
        if (!p) return "";
        const st = nodeStyle(n.type);
        const { eyebrow, title } = cardMeta(n);
        const isSelected = n.id === state.selectedNodeId;
        const accent = n.domain_color && n.type === "Cluster" && state.layout === "panorama" ? n.domain_color : st.activeColor;

        if (isCardMode) {
          const hw = p.w / 2;
          const hh = p.h / 2;
          const cardFill = dark ? "#111b2e" : "#ffffff";
          const borderIdle = dark ? "rgba(148,163,184,0.28)" : "#d9d5cb";
          const textMain = dark ? "#f1f5f9" : "#151b26";
          return `<g class="gx-node ${isSelected ? "selected" : ""}" data-node-id="${esc(n.id)}" data-color="${esc(accent)}" data-border="${esc(borderIdle)}" data-center="${n.is_center ? "1" : "0"}" data-mode="card" transform="translate(${p.x.toFixed(1)},${p.y.toFixed(1)})" style="cursor:pointer">
            <rect class="gx-node-halo" x="${(-hw - 4).toFixed(1)}" y="${(-hh - 4).toFixed(1)}" width="${(p.w + 8).toFixed(1)}" height="${(p.h + 8).toFixed(1)}" rx="15" fill="none" stroke="${accent}" stroke-width="2" opacity="${isSelected ? 0.35 : 0}"/>
            <rect class="gx-node-card" x="${(-hw).toFixed(1)}" y="${(-hh).toFixed(1)}" width="${p.w}" height="${p.h}" rx="12" fill="${cardFill}" stroke="${isSelected || n.is_center ? accent : borderIdle}" stroke-width="${isSelected || n.is_center ? 2 : 1.25}" filter="${isSelected || n.is_center ? "url(#gxCardShadowActive)" : "url(#gxCardShadow)"}"/>
            <rect x="${(-hw + 1).toFixed(1)}" y="${(-hh + 8).toFixed(1)}" width="4" height="${(p.h - 16).toFixed(1)}" rx="2" fill="${accent}"/>
            <circle cx="${(-hw + 15).toFixed(1)}" cy="${(-hh + 16).toFixed(1)}" r="3.2" fill="${accent}"/>
            <text x="${(-hw + 23).toFixed(1)}" y="${(-hh + 19.5).toFixed(1)}" font-size="9.5" font-weight="650" fill="${accent}">${esc(eyebrow)}</text>
            <text x="${(-hw + 13).toFixed(1)}" y="${(hh - 12).toFixed(1)}" font-size="${n.is_center ? 12.5 : 12}" font-weight="${n.is_center || isSelected ? 700 : 600}" fill="${textMain}">${esc(title)}</text>
          </g>`;
        }

        // Geometric Constellation Node
        const r = p.r || nodeRadius(n);
        const code = orbBadgeCode(n);
        const showLabelAtRest = state.layout !== "panorama" || topPanoramaLabels.has(n.id) || isSelected;
        const labelText =
          n.type === "Laws"
            ? `第${n.entry}条 · ${(n.crimes || [])[0]?.slice(0, 6) || ""}`
            : n.type === "Cluster"
            ? `${title.slice(0, 8)}`
            : title.slice(0, 9);
        const pillW = Math.max(54, labelText.length * 10.2 + 14);
        const fillBody = dark ? "#0f172a" : "#ffffff";
        const labelBg = dark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.94)";
        const labelStroke = dark ? "rgba(148,163,184,0.28)" : "#e2dfd6";
        const labelFill = dark ? "#e2e8f0" : "#1e293b";

        let shapeHtml = "";
        if (st.shape === "beacon") {
          shapeHtml = `
            <circle class="gx-pulse-ring" r="${(r + 4).toFixed(1)}" fill="none" stroke="${accent}" stroke-width="2"/>
            <circle r="${(r + 6).toFixed(1)}" fill="${accent}" opacity="0.22"/>
            <circle class="gx-node-card" r="${r.toFixed(1)}" fill="${accent}" stroke="#ffffff" stroke-width="2.2" filter="url(#gxGlowSoft)"/>
            <text y="4.5" text-anchor="middle" font-size="13" font-weight="800" fill="#ffffff">${esc(code)}</text>
          `;
        } else if (st.shape === "hex") {
          shapeHtml = `
            <polygon class="gx-node-halo" points="${hexPoints(r + 6)}" fill="${accent}" opacity="${isSelected ? 0.30 : 0.12}"/>
            <polygon class="gx-node-card" points="${hexPoints(r)}" fill="${fillBody}" stroke="${accent}" stroke-width="${isSelected || n.is_center || n.is_hub ? 2.4 : 1.7}" filter="${dark ? "url(#gxGlowSoft)" : "url(#gxCardShadow)"}"/>
            <text y="3.8" text-anchor="middle" font-size="${r >= 22 ? 10.5 : 9.5}" font-weight="750" fill="${accent}">${esc(code)}</text>
          `;
        } else if (st.shape === "rule") {
          shapeHtml = `
            <rect class="gx-node-halo" x="${(-r - 4).toFixed(1)}" y="${(-r * 0.85 - 4).toFixed(1)}" width="${((r + 4) * 2).toFixed(1)}" height="${((r * 0.85 + 4) * 2).toFixed(1)}" rx="10" fill="${accent}" opacity="${isSelected ? 0.30 : 0.12}"/>
            <rect class="gx-node-card" x="${(-r).toFixed(1)}" y="${(-r * 0.85).toFixed(1)}" width="${(r * 2).toFixed(1)}" height="${(r * 1.7).toFixed(1)}" rx="7" fill="${fillBody}" stroke="${accent}" stroke-width="${isSelected ? 2.2 : 1.6}" filter="${dark ? "url(#gxGlowSoft)" : "url(#gxCardShadow)"}"/>
            <text y="3.5" text-anchor="middle" font-size="9.5" font-weight="750" fill="${accent}">${esc(code)}</text>
          `;
        } else if (st.shape === "diamond") {
          shapeHtml = `
            <polygon class="gx-node-halo" points="${diamondPoints(r + 5)}" fill="${accent}" opacity="${isSelected ? 0.28 : 0.10}"/>
            <polygon class="gx-node-card" points="${diamondPoints(r)}" fill="${fillBody}" stroke="${accent}" stroke-width="${isSelected || n.is_center ? 2.2 : 1.6}" filter="${dark ? "url(#gxGlowSoft)" : "url(#gxCardShadow)"}"/>
            <text y="3.5" text-anchor="middle" font-size="9.5" font-weight="750" fill="${accent}">${esc(code)}</text>
          `;
        } else if (st.shape === "orb-ring") {
          shapeHtml = `
            <circle class="gx-node-halo" r="${(r + 7).toFixed(1)}" fill="${accent}" opacity="${isSelected ? 0.30 : 0.11}"/>
            <circle r="${(r + 3.5).toFixed(1)}" fill="none" stroke="${accent}" stroke-width="1" stroke-dasharray="3 3" opacity="0.55"/>
            <circle class="gx-node-card" r="${r.toFixed(1)}" fill="${fillBody}" stroke="${accent}" stroke-width="${isSelected || n.is_center ? 2.4 : 1.8}" filter="${dark ? "url(#gxGlowSoft)" : "url(#gxCardShadow)"}"/>
            <text y="${n.case_count && r >= 22 ? "-1" : "3.5"}" text-anchor="middle" font-size="${r >= 24 ? 11 : 9.5}" font-weight="750" fill="${accent}">${esc(code)}</text>
            ${n.case_count && r >= 22 ? `<text y="10.5" text-anchor="middle" font-size="8.5" font-weight="600" fill="${dark ? "#94a3b8" : "#64748b"}">${n.case_count}案</text>` : ""}
          `;
        } else {
          shapeHtml = `
            <circle class="gx-node-halo" r="${(r + 5.5).toFixed(1)}" fill="${accent}" opacity="${isSelected ? 0.30 : 0.10}"/>
            <circle class="gx-node-card" r="${r.toFixed(1)}" fill="${fillBody}" stroke="${accent}" stroke-width="${isSelected || n.is_center ? 2.2 : 1.6}" filter="${dark ? "url(#gxGlowSoft)" : "url(#gxCardShadow)"}"/>
            <circle r="${Math.max(4, r * 0.34).toFixed(1)}" fill="${accent}" opacity="0.85"/>
          `;
        }

        const labelY = r + 15;
        return `<g class="gx-node ${isSelected ? "selected" : ""}" data-node-id="${esc(n.id)}" data-color="${esc(accent)}" data-border="${esc(accent)}" data-center="${n.is_center ? "1" : "0"}" data-mode="orb" data-rest-label="${showLabelAtRest ? "1" : "0"}" transform="translate(${p.x.toFixed(1)},${p.y.toFixed(1)})" style="cursor:pointer">
          ${shapeHtml}
          <g class="gx-node-pill-lbl" transform="translate(0,${labelY.toFixed(1)})" style="display:${showLabelAtRest ? "inline" : "none"}">
            <rect x="${(-pillW / 2).toFixed(1)}" y="-9" width="${pillW.toFixed(1)}" height="18" rx="9" fill="${labelBg}" stroke="${isSelected ? accent : labelStroke}" stroke-width="${isSelected ? 1.2 : 0.8}"/>
            <text y="3.5" text-anchor="middle" font-size="10" font-weight="${isSelected || n.is_hub || n.is_center ? 700 : 550}" fill="${labelFill}">${esc(labelText)}</text>
          </g>
        </g>`;
      })
      .join("");

    svg.innerHTML = defs + backdropHtml + edgeSvg + nodeSvg;
    bindSvgNodeEvents(svg);
    applyGraphFocusState();
    renderMinimap();
  }

  function applyGraphFocusState() {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    const focusId = state.hoveredNodeId;
    const hasPath = state.activePathNodes.size > 0;
    const neighborSet = new Set();
    if (focusId) {
      neighborSet.add(focusId);
      svg.querySelectorAll(".gx-edge").forEach((eg) => {
        if (eg.dataset.source === focusId) neighborSet.add(eg.dataset.target);
        if (eg.dataset.target === focusId) neighborSet.add(eg.dataset.source);
      });
    }

    svg.querySelectorAll(".gx-edge").forEach((eg) => {
      const ek = eg.dataset.edgeKey || "";
      const isPathEdge = state.activePathEdges.has(ek);
      const isFocusedEdge = Boolean(focusId && (eg.dataset.source === focusId || eg.dataset.target === focusId));
      const isQueryEdge = eg.dataset.query === "1";
      const dimmed = Boolean((focusId && !isFocusedEdge) || (!focusId && hasPath && !isPathEdge && !isQueryEdge));
      const baseOp = Number(eg.dataset.baseOp || 0.45);
      const baseW = Number(eg.dataset.baseW || 1.5);

      eg.setAttribute("opacity", String(dimmed ? 0.08 : isFocusedEdge || isPathEdge ? 0.98 : baseOp));
      const path = eg.querySelector(".gx-edge-path");
      if (path) {
        path.setAttribute("stroke-width", String(isPathEdge ? Math.max(3.0, baseW + 1.2) : isFocusedEdge ? Math.max(2.3, baseW + 0.6) : baseW));
        path.classList.toggle("gx-edge-flow", isFocusedEdge || isPathEdge || isQueryEdge);
      }
      const lbl = eg.querySelector(".gx-edge-label");
      if (lbl) {
        const show = !dimmed && (isFocusedEdge || isPathEdge || state.showAllLabels);
        lbl.style.display = show ? "inline" : "none";
      }
    });

    svg.querySelectorAll(".gx-node").forEach((ng) => {
      const nid = ng.dataset.nodeId;
      const isSelected = nid === state.selectedNodeId;
      const isHovered = nid === state.hoveredNodeId;
      const isCenter = ng.dataset.center === "1";
      const isPathNode = state.activePathNodes.has(nid);
      const dimmed = Boolean((focusId && !neighborSet.has(nid)) || (!focusId && hasPath && !isPathNode));
      const color = ng.dataset.color || "#60a5fa";
      const border = ng.dataset.border || "#94a3b8";

      ng.classList.toggle("selected", isSelected);
      ng.setAttribute("opacity", String(dimmed ? 0.16 : 1));
      const halo = ng.querySelector(".gx-node-halo");
      if (halo) halo.setAttribute("opacity", String(isSelected || isHovered || isPathNode ? 0.36 : ng.dataset.mode === "card" ? 0 : 0.11));
      const card = ng.querySelector(".gx-node-card");
      if (card && ng.dataset.mode === "card") {
        card.setAttribute("stroke", isSelected || isHovered || isCenter || isPathNode ? color : border);
        card.setAttribute("stroke-width", String(isSelected || isCenter || isPathNode ? 2.1 : 1.25));
      }
      const pillLbl = ng.querySelector(".gx-node-pill-lbl");
      if (pillLbl) {
        const restShow = ng.dataset.restLabel === "1";
        const show = !dimmed && (restShow || isSelected || isHovered || isPathNode || neighborSet.has(nid));
        pillLbl.style.display = show ? "inline" : "none";
      }
    });
  }

  /* ==================== Live Interactive Minimap ==================== */
  function renderMinimap() {
    const mini = document.getElementById("gxMinimapSvg");
    if (!mini || !state.positions.size || !state.subgraph) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of state.positions.values()) {
      minX = Math.min(minX, p.x - 40);
      maxX = Math.max(maxX, p.x + 40);
      minY = Math.min(minY, p.y - 40);
      maxY = Math.max(maxY, p.y + 40);
    }
    const spanX = Math.max(100, maxX - minX);
    const spanY = Math.max(100, maxY - minY);
    const pad = 8;
    const W = 160, H = 100;
    const scale = Math.min((W - pad * 2) / spanX, (H - pad * 2) / spanY);
    const ox = (W - spanX * scale) / 2;
    const oy = (H - spanY * scale) / 2;

    const toMini = (x, y) => ({ mx: ox + (x - minX) * scale, my: oy + (y - minY) * scale });
    const dots = (state.subgraph.nodes || [])
      .map((n) => {
        const p = state.positions.get(n.id);
        if (!p) return "";
        const { mx, my } = toMini(p.x, p.y);
        const col = n.domain_color && n.type === "Cluster" ? n.domain_color : nodeStyle(n.type).activeColor;
        const r = n.id === state.selectedNodeId ? 3.2 : n.is_hub || n.is_center ? 2.4 : 1.7;
        return `<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="${r}" fill="${col}" opacity="0.9"/>`;
      })
      .join("");

    const vb = state.viewBox;
    const tl = toMini(vb.x, vb.y);
    const vw = Math.max(12, vb.w * scale);
    const vh = Math.max(10, vb.h * scale);

    mini.dataset.minX = String(minX);
    mini.dataset.minY = String(minY);
    mini.dataset.scale = String(scale);
    mini.dataset.ox = String(ox);
    mini.dataset.oy = String(oy);

    mini.innerHTML = `${dots}<rect x="${tl.mx.toFixed(1)}" y="${tl.my.toFixed(1)}" width="${vw.toFixed(1)}" height="${vh.toFixed(1)}" rx="3" fill="rgba(56,189,248,0.12)" stroke="#38bdf8" stroke-width="1.2"/>`;
  }

  /* ==================== Pointer Events, Tooltip, Drag, Double-Click Drill/Expand ==================== */
  function svgPoint(svg, clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    const vb = state.viewBox;
    return {
      x: vb.x + ((clientX - rect.left) / rect.width) * vb.w,
      y: vb.y + ((clientY - rect.top) / rect.height) * vb.h,
    };
  }

  function showHoverTip(node, ev) {
    const tip = document.getElementById("gxHoverTip");
    const stage = document.getElementById("gxSvgStage");
    if (!tip || !stage || !node) return;
    const st = nodeStyle(node.type);
    const hint =
      state.layout === "panorama"
        ? "单击看详情 · 双击深入探索"
        : "单击看详情 · 双击增量展开邻居";
    const extra =
      node.type === "Cluster"
        ? `${node.case_count || 0} 案 · ${(node.scene_tags || []).length ? node.scene_tags.slice(0, 3).join(" / ") : (node.top_crimes || []).slice(0, 2).join(" / ")}`
        : node.type === "Laws"
        ? `${node.case_count || 0} 案适用 · ${(node.judicial_explanations || []).length} 条司法解释 · ${(node.judge_dep || []).length} 项要件`
        : node.type === "JudicialRule"
        ? `${node.card_gist || ""} · ${(node.description || "").slice(0, 56)}…`
        : node.type === "Cases"
        ? (node.fact_full ? node.fact_full.replace(/\s+/g, " ").slice(0, 74) + "…" : (node.crime || []).join(" / "))
        : node.domain_label || st.label;

    const tipTitle = node.type === "Cases" && node.fact_headline ? `#${node.caseId || node.id} · ${node.fact_headline}` : node.label || node.id;
    tip.innerHTML = `<strong>${esc(tipTitle)}</strong><div>${esc(extra)}</div><span>${hint}</span>`;
    const rect = stage.getBoundingClientRect();
    const left = Math.min(rect.width - 268, Math.max(10, ev.clientX - rect.left + 14));
    const top = Math.min(rect.height - 90, Math.max(10, ev.clientY - rect.top - 12));
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
    tip.classList.remove("hidden");
  }

  function hideHoverTip() {
    document.getElementById("gxHoverTip")?.classList.add("hidden");
  }

  function bindSvgNodeEvents(svg) {
    const nodeMap = new Map((state.subgraph?.nodes || []).map((n) => [n.id, n]));
    svg.querySelectorAll(".gx-node").forEach((g) => {
      const nid = g.dataset.nodeId;
      const nodeObj = nodeMap.get(nid);
      g.addEventListener("mouseenter", (ev) => {
        if (state.draggingNode) return;
        state.hoveredNodeId = nid;
        applyGraphFocusState();
        showHoverTip(nodeObj, ev);
      });
      g.addEventListener("mousemove", (ev) => {
        if (state.draggingNode) return;
        showHoverTip(nodeObj, ev);
      });
      g.addEventListener("mouseleave", () => {
        if (state.draggingNode) return;
        if (state.hoveredNodeId === nid) state.hoveredNodeId = null;
        applyGraphFocusState();
        hideHoverTip();
      });
      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedNodeId = nid;
        applyGraphFocusState();
        renderInspector();
      });
      g.addEventListener("dblclick", (ev) => {
        ev.stopPropagation();
        hideHoverTip();
        if (!nodeObj || nodeObj.type === "QueryCase") return;
        if (state.layout === "panorama") {
          state.layout = nodeObj.type === "Cluster" ? "force" : "radial";
          syncLayoutButtons();
          loadSubgraph({ mode: nodeObj.type === "Cluster" ? "cluster" : "node", id: nid });
        } else {
          expandNodeOnCanvas(nid);
        }
      });
      g.addEventListener("mousedown", (ev) => {
        ev.stopPropagation();
        state.selectedNodeId = nid;
        applyGraphFocusState();
        renderInspector();
        const pt = svgPoint(svg, ev.clientX, ev.clientY);
        const cur = state.positions.get(nid) || { x: pt.x, y: pt.y, w: CARD_W, h: CARD_H, r: 18 };
        state.draggingNode = {
          id: nid,
          sx: ev.clientX,
          sy: ev.clientY,
          ox: cur.x - pt.x,
          oy: cur.y - pt.y,
          w: cur.w,
          h: cur.h,
          r: cur.r,
          moved: false,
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
        if (!state.draggingNode.moved && Math.hypot(ev.clientX - state.draggingNode.sx, ev.clientY - state.draggingNode.sy) < 5) {
          return;
        }
        hideHoverTip();
        const pt = svgPoint(svg, ev.clientX, ev.clientY);
        state.positions.set(state.draggingNode.id, {
          x: pt.x + state.draggingNode.ox,
          y: pt.y + state.draggingNode.oy,
          w: state.draggingNode.w,
          h: state.draggingNode.h,
          r: state.draggingNode.r,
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
        renderMinimap();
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
    svg.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        zoomViewBox(ev.deltaY > 0 ? 1.12 : 0.89, ev.clientX, ev.clientY);
      },
      { passive: false }
    );

    // Minimap click-to-pan
    const mini = document.getElementById("gxMinimapSvg");
    mini?.addEventListener("click", (ev) => {
      const rect = mini.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * 160;
      const my = ((ev.clientY - rect.top) / rect.height) * 100;
      const scale = Number(mini.dataset.scale || 1);
      const minX = Number(mini.dataset.minX || 0);
      const minY = Number(mini.dataset.minY || 0);
      const ox = Number(mini.dataset.ox || 0);
      const oy = Number(mini.dataset.oy || 0);
      const worldX = minX + (mx - ox) / scale;
      const worldY = minY + (my - oy) / scale;
      state.viewBox.x = worldX - state.viewBox.w / 2;
      state.viewBox.y = worldY - state.viewBox.h / 2;
      svg.setAttribute("viewBox", `${state.viewBox.x.toFixed(1)} ${state.viewBox.y.toFixed(1)} ${state.viewBox.w.toFixed(1)} ${state.viewBox.h.toFixed(1)}`);
      renderMinimap();
    });
  }

  function zoomViewBox(factor, clientX, clientY) {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    const vb = state.viewBox;
    const nw = Math.max(360, Math.min(3600, vb.w * factor));
    const nh = (nw * vb.h) / Math.max(1, vb.w);
    let cx = vb.x + vb.w / 2;
    let cy = vb.y + vb.h / 2;
    if (clientX !== undefined && clientY !== undefined) {
      const pt = svgPoint(svg, clientX, clientY);
      cx = pt.x;
      cy = pt.y;
    }
    const rx = (cx - vb.x) / vb.w;
    const ry = (cy - vb.y) / vb.h;
    state.viewBox = { x: cx - rx * nw, y: cy - ry * nh, w: nw, h: nh };
    svg.setAttribute("viewBox", `${state.viewBox.x.toFixed(1)} ${state.viewBox.y.toFixed(1)} ${state.viewBox.w.toFixed(1)} ${state.viewBox.h.toFixed(1)}`);
    renderMinimap();
  }

  function exportGraphSvg() {
    const svg = document.getElementById("gxSvgCanvas");
    if (!svg) return;
    const clone = svg.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    bg.setAttribute("x", String(state.viewBox.x));
    bg.setAttribute("y", String(state.viewBox.y));
    bg.setAttribute("width", String(state.viewBox.w));
    bg.setAttribute("height", String(state.viewBox.h));
    bg.setAttribute("fill", isDark() ? "#0b1220" : "#faf9f5");
    clone.insertBefore(bg, clone.firstChild);
    const blob = new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `legal-knowledge-graph-${state.graphId}-${state.layout}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  /* ==================== Right Topology & Legal Detail Inspector ==================== */
  function renderInspector() {
    const box = document.getElementById("gxInspectorBody");
    if (!box || !state.subgraph) return;
    const sub = state.subgraph;
    const node = (sub.nodes || []).find((n) => n.id === state.selectedNodeId) || (sub.nodes || [])[0];
    if (!node) {
      box.innerHTML = `<p class="note">点击画布中任意节点查看法条原文、四维案情、构成要件与关联路径。</p>`;
      return;
    }
    const st = nodeStyle(node.type);
    const nodeMap = new Map((sub.nodes || []).map((n) => [n.id, n]));
    const relEdges = (sub.edges || []).filter((e) => e.source === node.id || e.target === node.id);

    const kpiMetric1 = node.type === "Cluster" || node.type === "Laws" ? `${Number(node.case_count || 0)} 案` : `${Number(node.degree || relEdges.length)}`;
    const kpiLabel1 = node.type === "Cluster" || node.type === "Laws" ? "关联案量" : "全图度数";
    const kpiMetric2 = node.pagerank ? (Number(node.pagerank) * 1000).toFixed(2) : node.community_span ? `${node.community_span} 社区` : `${relEdges.length} 条`;
    const kpiLabel2 = node.pagerank ? "PageRank‰" : node.community_span ? "跨社区覆盖" : "当前连边";

    let extraHtml = "";
    if (node.type === "JudicialRule") {
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">
          <span class="mini-badge teal">两高司法解释 · Rule Layer</span>
          ${node.law_label ? `<span class="mini-badge">${esc(node.law_label)}</span>` : ""}
        </div>
        <div class="gx-je-card">
          <strong>《${esc(node.source_title || node.label || "")}》${esc(node.article_ref || "")}</strong>
          ${esc(cleanStatuteText(node.description || ""))}
        </div>
      `;
    } else if (node.type === "RuleElement") {
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">
          <span class="mini-badge teal">ACL 2026 Rule Layer</span>
          ${node.law_label ? `<span class="mini-badge">${esc(node.law_label)}</span>` : ""}
        </div>
        <div class="gx-text-box">${esc(node.description || node.label || "")}</div>
      `;
    } else if (node.type === "QueryCase") {
      const ch = node.matched_channels || {};
      extraHtml = `
        <div class="gx-text-box">${esc(node.description || "")}</div>
        ${(ch.candidate_laws || []).length ? `<h4 style="margin-top:10px">汇聚候选法条</h4><div class="turn-badges" style="margin-top:5px">${ch.candidate_laws.map((l) => `<span class="mini-badge teal">${esc(l)}</span>`).join("")}</div>` : ""}
      `;
    } else if (node.type === "Cluster") {
      const scenes = (node.scene_tags || []).map((s) => `<span class="mini-badge teal">${esc(s)}</span>`).join("");
      const crimes = (node.top_crimes || [])
        .map((c, i) => `<span class="mini-badge">${esc(c)}${node.top_crime_counts?.[i] ? ` (${node.top_crime_counts[i]})` : ""}</span>`)
        .join("");
      const samplesHtml = (node.sample_cases || []).length
        ? `<h4 style="margin-top:11px">典型真实案情举例</h4><div class="gx-sample-list">${node.sample_cases
            .map(
              (sc) => `<button type="button" class="gx-sample-case" data-drill-case="${esc(sc.id)}">
                <strong>#${esc(sc.caseId)} · ${esc(sc.headline)}</strong>
                <small>${esc(sc.excerpt)}…</small>
              </button>`
            )
            .join("")}</div>`
        : "";
      extraHtml = `
        ${scenes ? `<div class="turn-badges" style="margin:6px 0">${scenes}</div>` : ""}
        ${samplesHtml}
        ${crimes ? `<h4 style="margin-top:11px">高频关联罪名</h4><div class="turn-badges" style="margin-top:5px">${crimes}</div>` : ""}
      `;
    } else if (node.type === "Laws") {
      const deps = (node.judge_dep || []).map((d) => `<li>${esc(d)}</li>`).join("");
      const jeList = node.judicial_explanations || [];
      const jeHtml = jeList.length
        ? `<h4 style="margin-top:12px">两高司法解释具体标准（${jeList.length} 条）</h4>${jeList
            .slice(0, 4)
            .map(
              (je) => `<div class="gx-je-card"><strong>${esc(je.short_title)}${je.card_gist ? ` · ${esc(je.card_gist)}` : ""}</strong>${esc(cleanStatuteText(je.text).slice(0, 260))}${je.text.length > 260 ? "…" : ""}</div>`
            )
            .join("")}`
        : "";
      extraHtml = `
        <div class="turn-badges" style="margin:6px 0">${(node.crimes || []).slice(0, 5).map((c) => `<span class="mini-badge teal">${esc(c)}</span>`).join("")}</div>
        <div class="gx-text-box">${esc(cleanStatuteText(node.description || ""))}</div>
        ${jeHtml}
        ${deps ? `<details class="turn-details" style="margin-top:10px" ${jeList.length ? "" : "open"}><summary>构成要件清单（${node.judge_dep.length} 项）</summary><ol class="gx-check-list">${deps}</ol></details>` : ""}
      `;
    } else if (node.type === "Cases") {
      const charges = (node.crime || []).map((c) => `<span class="mini-badge warn">${esc(c)}</span>`).join("");
      const laws = (node.law || []).map((l) => `<span class="mini-badge">刑法第${esc(l)}条</span>`).join("");
      const ftags = (node.fact_tags || []).map((t) => `<span class="mini-badge teal">${esc(t)}</span>`).join("");
      const cleanDef = String(node.defendant_name || "").replace(/^被告人\s*/, "");
      const fullFactHtml = node.fact_full
        ? `<div class="gx-fact-card"><div class="gx-fact-card-head"><span>原案裁判/指控事实全文</span>${cleanDef ? `<span>被告人：${esc(cleanDef)}</span>` : ""}</div>${esc(cleanStatuteText(node.fact_full))}</div>`
        : "";
      const dims = parse4DCaseDescription(node.description || "");
      const bodyHtml = dims
        ? `<details class="turn-details" style="margin-top:10px" ${node.fact_full ? "" : "open"}><summary>四维本体提纯特征</summary><div class="gx-4d-grid">${dims.map((d) => `<div class="gx-4d-card" style="border-left-color:${d.color}"><strong>${esc(d.label)}</strong>${esc(d.value)}</div>`).join("")}</div></details>`
        : !node.fact_full
        ? `<div class="gx-text-box">${esc(cleanStatuteText(node.description || ""))}</div>`
        : "";
      extraHtml = `<div class="turn-badges" style="margin:6px 0">${charges}${laws}${ftags}</div>${fullFactHtml}${bodyHtml}`;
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

    const canPathTarget = state.pathSourceId && state.pathSourceId !== node.id && node.type !== "QueryCase";
    const actionHtml =
      node.type === "QueryCase"
        ? ""
        : `<div class="gx-action-grid">
            <button type="button" class="secondary-btn" id="gxRecenterBtn">${state.layout === "panorama" ? "深入探索此节点" : "以此为中心重绘"}</button>
            <button type="button" class="secondary-btn" id="gxExpandNodeBtn">+ 增量展开关联</button>
            ${
              canPathTarget
                ? `<button type="button" class="run-btn gx-btn-wide" id="gxTraceToHereBtn" style="height:32px;font-size:12px">追踪最短路径到此节点</button>`
                : `<button type="button" class="secondary-btn gx-btn-wide" id="gxSetPathSrcBtn">${state.pathSourceId === node.id ? "✓ 已设为路径起点（请再选终点）" : "设为跨层路径起点"}</button>`
            }
          </div>`;

    const edgesHtml = relEdges
      .slice(0, 16)
      .map((e) => {
        const out = e.source === node.id;
        const other = nodeMap.get(out ? e.target : e.source);
        const est = edgeStyle(e.relation);
        const shortOther = other
          ? other.type === "Cases" && other.fact_headline
            ? `#${other.caseId} · ${other.fact_headline}`
            : other.type === "JudicialRule" && other.card_gist
            ? `${other.label} · ${other.card_gist}`
            : compactLegalName(other.label || other.id)
          : "";
        return `<div class="gx-edge-item" data-jump-node="${esc(other?.id || "")}" title="${esc(other?.fact_headline || other?.label || "")}">
          <span class="gx-rel-dot" style="background:${esc(est.light)}"></span>
          <span class="gx-edge-dir">${out ? "→" : "←"} ${esc(est.label)}</span>
          <strong>${esc(shortOther)}</strong>
        </div>`;
      })
      .join("");

    const inspTitle =
      node.type === "Cases" && node.fact_headline
        ? `案例 #${node.caseId || node.id} · ${node.fact_headline}`
        : node.type === "JudicialRule" && node.card_gist
        ? `${node.label}（${node.card_gist}）`
        : node.label || node.id;

    box.innerHTML = `
      <div class="gx-insp-head">
        <span class="gx-layer-dot" style="background:${esc(st.light)}"></span>
        <span class="mini-badge">${esc(st.label)}</span>
        ${node.domain_label ? `<span class="mini-badge teal">${esc(node.domain_label)}</span>` : ""}
      </div>
      <h3 style="margin:6px 0 2px;font-size:15px">${esc(inspTitle)}</h3>
      <div class="gx-metric-row">
        <div class="gx-metric-tile"><small>${kpiLabel1}</small><strong>${kpiMetric1}</strong></div>
        <div class="gx-metric-tile"><small>${kpiLabel2}</small><strong>${kpiMetric2}</strong></div>
        <div class="gx-metric-tile"><small>画布邻边</small><strong>${relEdges.length} 条</strong></div>
      </div>
      ${actionHtml}
      ${extraHtml}
      ${edgesHtml ? `<h4 style="margin-top:14px">直接关联节点（${relEdges.length}）</h4><div class="gx-edge-list">${edgesHtml}</div>` : ""}
    `;

    document.getElementById("gxRecenterBtn")?.addEventListener("click", () => {
      if (state.layout === "panorama") {
        state.layout = node.type === "Cluster" ? "force" : "radial";
        syncLayoutButtons();
      }
      loadSubgraph({ mode: node.type === "Cluster" ? "cluster" : "node", id: node.id });
    });
    document.getElementById("gxExpandNodeBtn")?.addEventListener("click", () => {
      if (state.layout === "panorama") {
        state.layout = "force";
        syncLayoutButtons();
        loadSubgraph({ mode: node.type === "Cluster" ? "cluster" : "node", id: node.id });
      } else {
        expandNodeOnCanvas(node.id);
      }
    });
    document.getElementById("gxSetPathSrcBtn")?.addEventListener("click", () => {
      state.pathSourceId = node.id;
      state.activePathSteps = [];
      state.activePathNodes.clear();
      state.activePathEdges.clear();
      renderPathBanner();
      renderInspector();
    });
    document.getElementById("gxTraceToHereBtn")?.addEventListener("click", () => {
      if (state.pathSourceId) findShortestPath(state.pathSourceId, node.id);
    });
    box.querySelectorAll("[data-jump-node]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!el.dataset.jumpNode) return;
        state.selectedNodeId = el.dataset.jumpNode;
        applyGraphFocusState();
        renderInspector();
      });
    });
    box.querySelectorAll("[data-drill-case]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!btn.dataset.drillCase) return;
        if (state.layout === "panorama") {
          state.layout = "force";
          syncLayoutButtons();
        }
        loadSubgraph({ mode: "node", id: btn.dataset.drillCase });
      });
    });
  }

  /* ==================== Event Bindings ==================== */
  function initBindings() {
    if (state.initialized) return;
    state.initialized = true;

    document.querySelectorAll("[data-graph-switch]").forEach((btn) => {
      btn.addEventListener("click", () => loadGraphExplorer(btn.dataset.graphSwitch));
    });

    document.querySelectorAll("[data-gx-layout]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextLayout = btn.dataset.gxLayout;
        state.layout = nextLayout;
        syncLayoutButtons();
        if (nextLayout === "panorama" && state.currentReq.mode !== "panorama") {
          loadSubgraph({ mode: "panorama", id: "", q: "" }, { crumbLabel: "全景星座" });
        } else if (nextLayout !== "panorama" && state.currentReq.mode === "panorama" && state.subgraph) {
          // Switching directly from Panorama to Force/Radial/Layered: if a specific node is selected, drill into it or re-layout panorama
          const sel = (state.subgraph.nodes || []).find((n) => n.id === state.selectedNodeId);
          if (sel && nextLayout === "layered") {
            loadSubgraph({ mode: sel.type === "Cluster" ? "cluster" : "node", id: sel.id });
          } else {
            computeLayout();
            fitViewBox();
            renderSvgGraph();
          }
        } else {
          computeLayout();
          fitViewBox();
          renderSvgGraph();
        }
      });
    });

    const themeBtn = document.getElementById("gxThemeToggle");
    themeBtn?.addEventListener("click", () => {
      state.theme = isDark() ? "light" : "dark";
      const wrap = document.getElementById("gxCanvasWrap");
      wrap?.classList.toggle("gx-theme-dark", isDark());
      wrap?.classList.toggle("gx-theme-light", !isDark());
      themeBtn.textContent = isDark() ? "浅色画布" : "暗夜星图";
      renderEdgeLegend();
      renderSvgGraph();
    });

    const toggleLeftBtn = document.getElementById("gxToggleLeft");
    toggleLeftBtn?.addEventListener("click", () => {
      const grid = document.getElementById("gxStudioGrid");
      const collapsed = grid?.classList.toggle("left-collapsed");
      toggleLeftBtn.textContent = collapsed ? "展开目录" : "收起目录";
    });

    const fsBtn = document.getElementById("gxFullscreenBtn");
    fsBtn?.addEventListener("click", () => {
      const shell = document.getElementById("graphMode");
      const isFs = shell?.classList.toggle("gx-is-fullscreen");
      fsBtn.textContent = isFs ? "✕ 退出全屏" : "⛶ 全屏";
      setTimeout(() => {
        fitViewBox();
        renderSvgGraph();
      }, 60);
    });

    document.getElementById("gxBackBtn")?.addEventListener("click", () => {
      if (state.history.length <= 1) return;
      state.history.pop();
      const prev = state.history[state.history.length - 1];
      state.layout = prev.layout;
      syncLayoutButtons();
      loadSubgraph(prev.req, { skipHistory: true });
    });

    const densitySlider = document.getElementById("gxDensitySlider");
    const densityVal = document.getElementById("gxDensityVal");
    densitySlider?.addEventListener("input", () => {
      state.density = Number(densitySlider.value);
      if (densityVal) densityVal.textContent = String(state.density);
    });
    densitySlider?.addEventListener("change", () => {
      state.density = Number(densitySlider.value);
      loadSubgraph(state.currentReq, { skipHistory: true });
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
      if (!q) return;
      if (state.layout === "panorama") {
        state.layout = "radial";
        syncLayoutButtons();
      }
      loadSubgraph({ mode: "search", q });
    };
    searchBtn?.addEventListener("click", doSearch);
    searchInput?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        doSearch();
      }
    });

    document.getElementById("gxRunTraceBtn")?.addEventListener("click", () => {
      const q = (document.getElementById("gxTraceInput")?.value || "").trim();
      if (q) runLiveQueryTrace(q);
    });

    document.getElementById("gxZoomIn")?.addEventListener("click", () => zoomViewBox(0.82));
    document.getElementById("gxZoomOut")?.addEventListener("click", () => zoomViewBox(1.2));
    document.getElementById("gxZoomReset")?.addEventListener("click", () => {
      computeLayout();
      fitViewBox();
      renderSvgGraph();
    });
    document.getElementById("gxExportSvgBtn")?.addEventListener("click", exportGraphSvg);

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
      state.layout = "radial";
      syncLayoutButtons();
      await loadSubgraph({ mode: "search", q: term });
    },
  };
})();
