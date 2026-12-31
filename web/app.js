/**
 * GraphClarify · Main 3-Module Workspace Controller
 * Clean 3-workspace navigation (Multi-Turn Clarification Chat / Four-Layer Graph Studio / Clarification Eval Dashboard),
 * editorial Markdown-lite assistant rendering, collapsible citation drawers,
 * competing-charge & element-gap diagnosis cards, and floating composer controls.
 */
(function () {
  "use strict";

  const escapeHtml = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const MODEL_INFO = {
    "qwen3.8-flash": { short: "最新速度档", hint: "低延迟分析与快速回答基线。" },
    "qwen3.7-flash": { short: "稳定速度基线", hint: "上一代 Flash 速度对照。" },
    "qwen3.5-flash": { short: "历史速度基线", hint: "旧版 Flash 对照组。" },
    "qwen3.5-27b": { short: "稠密核验主力", hint: "兼顾法理严谨度与引用遵循。" },
    "qwen3.5-35b-a3b": { short: "MoE 高速拆解", hint: "低延迟 JSON 拆解与改写主力。" },
    "qwen3.8-27b": { short: "中等规模", hint: "中等参数规模对比基线。" },
    "qwen3.7-plus": { short: "平衡基线", hint: "法律适用性与速度平衡。" },
    "qwen3.7-max": { short: "上一代旗舰", hint: "旗舰代际升级对照。" },
    "qwen3.8-max": { short: "当前旗舰", hint: "适合高风险回答与独立评估。" },
    "qwen3.5-plus": { short: "历史 Plus", hint: "旧版 Plus 对照组。" },
    "deepseek-v4-flash": { short: "跨家族速度", hint: "跨模型家族对照。" },
    "deepseek-v4-pro": { short: "跨家族推理", hint: "强推理跨家族对照。" },
    "glm-5.2": { short: "中文跨家族", hint: "中文法律鲁棒性对照。" },
  };

  /* ==================== State ==================== */
  const PROMPT_STORAGE_KEY = "legal-rag-prompt-lab-v1";
  let promptCatalog = [];
  let activePromptStage = "analysis";
  let promptProfiles = { A: {}, B: {} };
  let promptEditorsReady = false;
  let activeLabTab = "harness";

  let chatSessions = [];
  let activeChatSession = null;
  let chatSending = false;
  let chatCreating = null;
  let chatLoadVersion = 0;

  let evaluationCases = [];
  let activeBatchId = null;
  let batchPollTimer = null;

  let wbInitialized = false;
  let calculatorCatalog = [];
  let activeCalcId = "labor_severance";
  let artifactTemplates = [];
  let activeArtifactId = "labor_arbitration";
  let lastParsedDoc = null;
  let legalToolCatalog = [];
  let activeToolCategory = "all";
  let activeToolId = "law_check";

  /* ==================== Navigation (Pure 3 Top Views) ==================== */
  function setMode(mode, opts = {}) {
    const valid = ["chat", "graph", "lab"].includes(mode) ? mode : "chat";
    ["chat", "graph", "lab"].forEach((name) => {
      document.getElementById(`${name}Mode`)?.classList.toggle("hidden", name !== valid);
      const btn = document.getElementById(`${name}ModeBtn`);
      if (btn) {
        btn.classList.toggle("active", name === valid);
        btn.setAttribute("aria-selected", String(name === valid));
      }
    });
    if (opts.skipAutoLoad) return;
    if (valid === "chat") {
      loadChatSessions().catch((error) => {
        showChatError(error);
        const list = document.getElementById("chatSessionList");
        if (list) {
          list.innerHTML = `<div class="answer-warning">会话列表暂不可用。</div><button class="secondary-btn" id="retryChatSessions" style="margin-top:8px">重试</button>`;
          document.getElementById("retryChatSessions")?.addEventListener("click", () => loadChatSessions().catch(showChatError));
        }
      });
    }
    if (valid === "graph" && window.GraphExplorerUI) window.GraphExplorerUI.load();
    if (valid === "lab" && window.ClarifyEvalUI) window.ClarifyEvalUI.load();
  }

  function setLabTab(tab) {
    activeLabTab = tab || "clarify";
    if (window.ClarifyEvalUI) window.ClarifyEvalUI.load();
  }

  /* ==================== Markdown-lite & Citation Formatting ==================== */
  function clipped(text, limit = 160) {
    const value = String(text || "").replace(/\s+/g, " ").trim();
    return value.length > limit ? value.slice(0, limit) + "…" : value;
  }

  function sourceKind(item) {
    if (!item) return "法条";
    if (item.corpus === "law") return "法条";
    if (item.corpus === "case" || item.case_id || item.chunk_type) return "案例";
    return /(?:案|判决书|裁定书)$/.test(String(item.title || "").trim()) ? "案例" : "法条";
  }

  function sourceTagClass(kind) {
    if (kind === "案例") return "case";
    if (kind === "私域" || kind === "多模态") return "private";
    if (kind === "联网") return "online";
    return "";
  }

  function sourceTypeMap(contexts) {
    return new Map((contexts || []).map((item) => [Number(item.id), sourceKind(item)]));
  }

  function groupCaseContexts(contexts) {
    const groups = [];
    const byCase = new Map();
    for (const item of contexts || []) {
      if (sourceKind(item) !== "案例") {
        groups.push({ item, items: [item] });
        continue;
      }
      const key = String(item.parent_id || item.case_id || item.title || item.id);
      let group = byCase.get(key);
      if (!group) {
        group = { item, items: [] };
        byCase.set(key, group);
        groups.push(group);
      }
      group.items.push(item);
    }
    return groups;
  }

  function citationHtml(entry, prefix = "source", kinds = new Map()) {
    const local = (entry.evidence_ids || []).map((id) => {
      const kind = kinds.get(Number(id)) || "法条";
      return `<a class="citation-chip" href="#${prefix}-${Number(id)}" title="定位到${kind}${Number(id)}">[${kind}${Number(id)}]</a>`;
    }).join("");
    const online = (entry.online_evidence_ids || []).map((id) =>
      `<a class="citation-chip" href="#${prefix}-online-${Number(id)}" title="定位到联网法源${Number(id)}">[联网${Number(id)}]</a>`
    ).join("");
    return local + online;
  }

  function linkifyCitations(text, prefix = "source", kinds = new Map()) {
    return escapeHtml(text || "").replace(/\[(联网)?(\d+)\]/g, (_, online, id) => {
      const number = Number(id);
      const target = `${prefix}-${online ? "online-" : ""}${number}`;
      const label = online ? `联网${number}` : `${kinds.get(number) || "法条"}${number}`;
      return `<a class="citation-chip" href="#${target}" title="定位到${label}">[${label}]</a>`;
    });
  }

  function formatInlineProse(raw, prefix, kinds) {
    let html = linkifyCitations(raw, prefix, kinds);
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    return html;
  }

  function renderEditorialMarkdown(text, prefix = "source", kinds = new Map()) {
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let listType = null;
    let paraBuf = [];

    const flushPara = () => {
      if (!paraBuf.length) return;
      out.push(`<p>${paraBuf.map((l) => formatInlineProse(l, prefix, kinds)).join("<br>")}</p>`);
      paraBuf = [];
    };
    const closeList = () => {
      if (!listType) return;
      out.push(`</${listType}>`);
      listType = null;
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushPara();
        closeList();
        continue;
      }
      const hMatch = line.match(/^#{1,4}\s+(.+)$/);
      if (hMatch) {
        flushPara();
        closeList();
        out.push(`<h4>${formatInlineProse(hMatch[1], prefix, kinds)}</h4>`);
        continue;
      }
      const ulMatch = line.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        flushPara();
        if (listType !== "ul") { closeList(); out.push("<ul>"); listType = "ul"; }
        out.push(`<li>${formatInlineProse(ulMatch[1], prefix, kinds)}</li>`);
        continue;
      }
      const olMatch = line.match(/^(\d+)[.、]\s+(.+)$/);
      if (olMatch) {
        flushPara();
        if (listType !== "ol") { closeList(); out.push("<ol>"); listType = "ol"; }
        out.push(`<li>${formatInlineProse(olMatch[2], prefix, kinds)}</li>`);
        continue;
      }
      closeList();
      paraBuf.push(line);
    }
    flushPara();
    closeList();
    return `<div class="assistant-prose">${out.join("") || `<p>${linkifyCitations(text || "", prefix, kinds)}</p>`}</div>`;
  }

  /* ==================== Service Health & Model Config ==================== */
  function setServiceStatus(state, text) {
    const top = document.getElementById("topServiceStatus");
    if (top) {
      top.className = `status-pill-top ${state || ""}`;
      top.querySelector("span:last-child").textContent = state === "ready" ? "服务就绪" : state === "error" ? "服务离线" : "连接中…";
      top.title = text;
    }
    const lab = document.getElementById("serviceStatus");
    if (lab) lab.textContent = text;
  }

  function updateModelHint(selectId) {
    const select = document.getElementById(selectId);
    if (!select) return;
    const info = MODEL_INFO[select.value];
    const small = select.closest(".model-choice")?.querySelector("small");
    if (info && small) small.textContent = info.hint;
  }

  function fillModelSelect(id, options, selected, showDefault = false) {
    const select = document.getElementById(id);
    if (!select) return;
    select.innerHTML = (options || []).map((model) => {
      const info = MODEL_INFO[model];
      const suffix = info ? ` · ${info.short}` : "";
      const defaultText = showDefault && model === selected ? " · 默认" : "";
      return `<option value="${escapeHtml(model)}" ${model === selected ? "selected" : ""}>${escapeHtml(model + suffix + defaultText)}</option>`;
    }).join("");
    select.disabled = false;
  }

  function syncEvaluationModel() {
    const sel = document.getElementById("evaluationModel");
    const cb = document.getElementById("runEvaluation");
    if (sel && cb) sel.disabled = !cb.checked;
  }

  function syncOnlineModels() {
    [
      ["onlineModel", "useOnlineSearch"],
      ["cmpAOnline", "cmpAWeb"],
      ["cmpBOnline", "cmpBWeb"],
      ["batchAOnline", "batchAWeb"],
      ["batchBOnline", "batchBWeb"],
    ].forEach(([selId, cbId]) => {
      const sel = document.getElementById(selId);
      const cb = document.getElementById(cbId);
      if (sel && cb) sel.disabled = !cb.checked;
    });
  }

  async function checkHealth() {
    try {
      const response = await apiFetch("/api/healthz");
      const data = await response.json();
      if (!response.ok || !data.ready) throw new Error(data.error || "服务尚未就绪");
      setServiceStatus("ready", `实时服务就绪 · 语料截止 ${data.corpus_cutoff}`);
      [
        ["analysisModel", data.model_options.analysis, data.analysis_model],
        ["rerankModel", data.model_options.rerank, data.rerank_model],
        ["answerModel", data.model_options.answer, data.answer_model],
        ["evaluationModel", data.model_options.evaluation, data.evaluation_model],
        ["onlineModel", data.model_options.online, data.online_search_model],
      ].forEach(([id, options, selected]) => {
        fillModelSelect(id, options, selected, true);
        updateModelHint(id);
      });
      ["A", "B"].forEach((prefix) => {
        fillModelSelect(`cmp${prefix}Analysis`, data.model_options.analysis, data.analysis_model);
        fillModelSelect(`cmp${prefix}Rerank`, data.model_options.rerank, data.rerank_model);
        fillModelSelect(`cmp${prefix}Answer`, data.model_options.answer, data.answer_model);
        fillModelSelect(`cmp${prefix}Evaluation`, data.model_options.evaluation, data.evaluation_model);
        fillModelSelect(`cmp${prefix}Online`, data.model_options.online, data.online_search_model);
        fillModelSelect(`batch${prefix}Analysis`, data.model_options.analysis, data.analysis_model);
        fillModelSelect(`batch${prefix}Rerank`, data.model_options.rerank, data.rerank_model);
        fillModelSelect(`batch${prefix}Answer`, data.model_options.answer, data.answer_model);
        fillModelSelect(`batch${prefix}Evaluation`, data.model_options.evaluation, data.evaluation_model);
        fillModelSelect(`batch${prefix}Online`, data.model_options.online, data.online_search_model);
      });
      syncEvaluationModel();
      syncOnlineModels();
    } catch (error) {
      setServiceStatus("error", `服务不可用：${error.message}`);
    }
  }

  /* ==================== Rich Turn Metadata Blocks ==================== */
  function evidenceMatrix(rows, prefix, kinds) {
    if (!rows?.length) return "";
    const chipClass = (status) => (status === "已陈述" ? "stated" : status === "缺失" ? "missing" : "pending");
    const trs = rows.map((row) => `<tr>
      <td><strong>${escapeHtml(row.element)}</strong></td>
      <td>${escapeHtml(row.fact || "—")}</td>
      <td><span class="status-chip ${chipClass(row.status)}">${escapeHtml(row.status)}</span></td>
      <td>${escapeHtml(row.needed || "—")} ${citationHtml(row, prefix, kinds)}</td>
    </tr>`).join("");
    return `<details class="turn-details"><summary>要件与证据对照表（${rows.length} 项）</summary>
      <table class="matrix-table"><thead><tr><th>构成要件</th><th>已陈述事实</th><th>状态</th><th>待补证据</th></tr></thead><tbody>${trs}</tbody></table></details>`;
  }

  function temporalAlertBlock(temporal, explicitHardFilter = null) {
    const hf = explicitHardFilter || temporal?.hard_filter || null;
    const alerts = temporal?.alerts || [];
    const blocks = [];

    if (hf?.active) {
      const blockedFuture = Number(hf.static_excluded_future || 0) + Number(hf.versioned_excluded_future || 0);
      const blockedExpired = Number(hf.static_excluded_expired || 0) + Number(hf.versioned_excluded_expired || 0);
      const srcLabel = hf.anchor_source === "explicit"
        ? "手动指定日期"
        : String(hf.anchor_source || "").startsWith("case_memory")
          ? `案件记忆(${hf.anchor_source.split(":")[1] || "日期"})`
          : `案情自动识别「${hf.raw_date_match || hf.fact_date}」`;
      const inForceHtml = (hf.in_force_versions || []).map((v) => {
        const win = `${v.valid_from || "?"} ~ ${v.valid_to || "现行有效"}`;
        return `<li><span class="mini-badge teal">${escapeHtml(win)}</span> <strong>${escapeHtml(v.title || "")}</strong>${v.amendment_note ? `<div class="note" style="margin:2px 0 0">${escapeHtml(v.amendment_note)}</div>` : ""}</li>`;
      }).join("");
      const transHtml = (hf.transitional_rules_attached || []).map((v) =>
        `<li><span class="mini-badge">跨期衔接</span> <strong>${escapeHtml(v.title || "")}</strong>${v.amendment_note ? ` <span class="note">（${escapeHtml(v.amendment_note)}）</span>` : ""}</li>`
      ).join("");
      const blockedListHtml = (hf.blocked_wrong_era || []).map((b) =>
        `<li><span class="mini-badge warn">已硬拦截</span> ${escapeHtml(b.title || "")} <span class="note">（${escapeHtml(b.reason_label || "")}）</span></li>`
      ).join("");
      blocks.push(`<div class="temporal-filter-card">
        <div class="temporal-alert-head">
          <span class="mini-badge teal">检索前日期硬过滤</span>
          <strong>锚点 ${escapeHtml(hf.fact_date || "")}（${escapeHtml(srcLabel)}）</strong>
          <span class="note" style="margin:0">不变式 <code>${escapeHtml(hf.invariant || "valid_from <= T < valid_to")}</code> · 拦截未来法 ${blockedFuture} / 已废止 ${blockedExpired}</span>
        </div>
        ${inForceHtml ? `<div class="temporal-sub"><strong>有效历史/现行全文命中（${(hf.in_force_versions || []).length}）</strong><ul>${inForceHtml}</ul></div>` : ""}
        ${transHtml ? `<div class="temporal-sub"><strong>自动挂载跨期衔接/溯及力规则（${(hf.transitional_rules_attached || []).length}）</strong><ul>${transHtml}</ul></div>` : ""}
        ${blockedListHtml ? `<details class="temporal-blocked-list"><summary>检索前已硬截断的错期/未来法条（${(hf.blocked_wrong_era || []).length} 条，防新近偏倚）</summary><ul>${blockedListHtml}</ul></details>` : ""}
        ${hf.fallback_to_unfiltered_static ? `<p class="note" style="margin-top:4px;color:#92400e">注：该冷门条文暂未收录独立历史版本，已安全回退最新汇总库并提示核验修订差异。</p>` : ""}
      </div>`);
    }

    if (temporal?.has_cross_period_risk && alerts.length) {
      const cards = alerts.map((a) => {
        const legacy = (a.superseded_legacy || []).map((x) => `《${x.legacy_law}》第${x.legacy_article}条${x.change_summary ? `（${x.change_summary}）` : ""}`).join("；");
        const trans = a.transitional_law ? `已挂载《${a.transitional_law}》第${a.transitional_article}条` : "";
        return `<div class="temporal-alert-item">
          <div class="temporal-alert-head">
            <span class="mini-badge warn">跨期时间效力预警</span>
            <strong>事实日期 ${escapeHtml(a.fact_date || "")} ＜ 《${escapeHtml(a.law_key || "")}》第${Number(a.article_number || 0)}条施行日 ${escapeHtml(a.modern_effective_date || "")}</strong>
          </div>
          <p class="temporal-alert-text">${escapeHtml(a.warning || "")}</p>
          ${legacy ? `<p class="note"><strong>旧法变迁：</strong>${escapeHtml(legacy)}</p>` : ""}
          ${trans ? `<p class="note"><strong>衔接规则：</strong>${escapeHtml(trans)}</p>` : ""}
        </div>`;
      }).join("");
      blocks.push(cards);
    }

    return blocks.length ? `<div class="temporal-alert-box">${blocks.join("")}</div>` : "";
  }

  function driftGuardBlock(guard) {
    if (!guard || (!guard.anchor_query && !(guard.overreach_blocked || []).length && !(guard.cosine_filtered || []).length)) return "";
    const blocked = (guard.overreach_blocked || []).map((x) => `<li><span class="mini-badge warn">越界拦截</span> ${escapeHtml(x.query || "")} <span class="note">（${escapeHtml(x.reason || "")}）</span></li>`).join("");
    const cosDropped = (guard.cosine_filtered || []).map((x) => `<li><span class="mini-badge warn">漂移 ${Number(x.cosine || 0).toFixed(2)}</span> ${escapeHtml(x.query || "")}</li>`).join("");
    const totalBlocked = (guard.overreach_blocked || []).length + (guard.cosine_filtered || []).length;
    if (!totalBlocked) return "";
    return `<details class="turn-details"><summary>改写防漂移拦截（${totalBlocked} 条）</summary>
      <p class="note"><strong>保真锚点：</strong>${escapeHtml(guard.anchor_query || "—")}</p>
      <ul>${blocked}${cosDropped}</ul></details>`;
  }

  function lawGraphBlock(graph) {
    const edges = graph?.edges || [];
    if (!edges.length) return "";
    return `<details class="turn-details"><summary>时态法条图谱扩展（+${edges.length} 条）</summary>
      <div class="graph-edge-list">${edges.map((edge) => `<div class="graph-edge"><strong>${escapeHtml(edge.from_title)}</strong> → <span class="mini-badge">${escapeHtml(edge.relation_type || "引用")}</span> <strong>${escapeHtml(edge.to_title)}</strong> <span class="note">（${escapeHtml(edge.raw_ref || "")}）</span></div>`).join("")}</div></details>`;
  }

  function caseAnalysisBlock(analysis, prefix = "source") {
    if (!analysis || analysis.status !== "completed" || !(analysis.case_comparisons || []).length) return "";
    const scope = analysis.sample_scope || {};
    const jump = (id) => (id ? `<a class="citation-chip" href="#${prefix}-${Number(id)}">[案例${Number(id)}]</a>` : "");
    const supList = (analysis.supported_points || []).map((item) => `<li>${escapeHtml(item.point)} ${jump(item.evidence_id)}</li>`).join("") || "<li>未见明确支持条目</li>";
    const rejList = (analysis.unsupported_points || []).map((item) => `<li>${escapeHtml(item.point)} ${jump(item.evidence_id)}</li>`).join("") || "<li>未见明确驳回条目</li>";
    const comps = (analysis.case_comparisons || []).map((item) => `<div class="case-comp-item">
      <div><strong>${escapeHtml(item.title)}</strong> <span class="mini-badge">${escapeHtml(item.court_stance)}</span> ${jump(item.evidence_id)}</div>
      <p class="note" style="margin-top:4px">${escapeHtml(item.holding_summary || "")}</p>
    </div>`).join("");
    return `<details class="turn-details"><summary>类案裁判尺度对比（${Number(scope.case_count || 0)} 件）</summary>
      ${analysis.overall_takeaway ? `<p style="margin-top:4px;font-size:12.5px">${escapeHtml(analysis.overall_takeaway)}</p>` : ""}
      <div class="case-analysis-grid">
        <div class="case-col support"><h5>支持要点</h5><ul>${supList}</ul></div>
        <div class="case-col reject"><h5>不支持 / 限定要点</h5><ul>${rejList}</ul></div>
      </div>${comps}</details>`;
  }

  function deepResearchBlock(dr) {
    if (!dr?.enabled) return "";
    const hops = (dr.hops || []).map((h) => `<li><strong>Hop ${Number(h.hop)}</strong>（相关性 ${Number(h.relevance_score || 0)}/100 · 放行 ${Number(h.verified_count || 0)} / 拦截 ${Number(h.rejected_count || 0)}）：${escapeHtml(h.verdict || h.query || "")}</li>`).join("");
    const proc = (dr.procedural_notes || []).length ? `<p class="note"><strong>程序提醒：</strong>${dr.procedural_notes.map(escapeHtml).join("；")}</p>` : "";
    const crimes = (dr.crime_guard_checks || []).length ? `<p class="note"><strong>罪名校验：</strong>${dr.crime_guard_checks.map((c) => `${escapeHtml(c.charge)} → ${escapeHtml(c.expected_article)}`).join("；")}</p>` : "";
    return `<details class="turn-details"><summary>DeepVerifier 核验轨迹（放行 ${Number(dr.verified_law_count || 0)} 条${dr.re_explored ? " · 已补检" : ""} · ${Number(dr.elapsed_sec || 0).toFixed(1)}s）</summary>${hops ? `<ul>${hops}</ul>` : ""}${crimes}${proc}</details>`;
  }

  function articleChecks(rows) {
    if (!rows?.length) return "";
    return `<details class="turn-details"><summary>联网条文核验（${rows.length} 条）</summary><ul>` + rows.map((row) => {
      const label = escapeHtml([row.law, row.article, row.status].join(" · "));
      return "<li>" + (/^https:\/\/(?:[a-z0-9-]+\.)*gov\.cn\//i.test(row.url || "")
        ? `<a href="${escapeHtml(row.url)}" target="_blank" rel="noopener noreferrer">${label}</a>` : label) + "</li>";
    }).join("") + "</ul></details>";
  }

  function turnMetaBadges(result) {
    const badges = [];
    const hf = result.temporal_filter || result.law_graph?.temporal?.hard_filter;
    if (hf?.active) {
      const blockedN = (hf.blocked_wrong_era || []).length + Number(hf.static_excluded_future || 0);
      badges.push(`<span class="mini-badge teal">日期硬过滤 · ${escapeHtml(hf.fact_date || "")}${blockedN > 0 ? ` · 拦截 ${blockedN}` : ""}</span>`);
    }
    if (result.law_graph?.temporal?.has_cross_period_risk) badges.push(`<span class="mini-badge warn">跨期时效 · ${escapeHtml(result.law_graph.temporal.fact_date || "")}</span>`);
    if (result.deep_research?.enabled) {
      badges.push(`<span class="mini-badge teal">DeepVerifier 放行 ${Number(result.deep_research.verified_law_count || 0)}</span>`);
    }
    if ((result.law_graph?.expanded_count || 0) > 0) badges.push(`<span class="mini-badge">图谱 +${Number(result.law_graph.expanded_count)}</span>`);
    if ((result.privacy?.masked_identifiers || 0) > 0) badges.push(`<span class="mini-badge teal">PII 已脱敏 ${Number(result.privacy.masked_identifiers)}</span>`);
    return badges.length ? `<div class="turn-badges">${badges.join("")}</div>` : "";
  }

  /* ==================== Chat Sessions & Editorial Stream ==================== */
  function showChatError(error) {
    const box = document.getElementById("chatMessages");
    const stream = box?.querySelector(".chat-stream-inner") || box;
    if (!stream) return;
    stream.querySelectorAll(".chat-error").forEach((node) => node.remove());
    stream.insertAdjacentHTML("beforeend", `<div class="answer-warning chat-error" role="alert">${escapeHtml(error.message || String(error))}</div>`);
    box.scrollTop = box.scrollHeight;
  }

  function renderChatSessions() {
    const node = document.getElementById("chatSessionList");
    if (!node) return;
    node.innerHTML = chatSessions.map((item) => {
      const shortDate = String(item.updated_at || "").replace("T", " ").slice(5, 16);
      return `<button type="button" class="chat-session ${activeChatSession && item.id === activeChatSession.id ? "active" : ""}" data-session-id="${escapeHtml(item.id)}">
        <strong>${escapeHtml(item.title || "新的法律咨询")}</strong>
        <small>${Number(item.message_count || 0)} 条消息 · ${escapeHtml(shortDate)}</small>
      </button>`;
    }).join("") || `<p class="note" style="padding:8px">点击上方「+ 新建」开始咨询。</p>`;
    node.querySelectorAll(".chat-session").forEach((button) => {
      button.disabled = chatSending;
      button.addEventListener("click", () => loadChatSession(button.dataset.sessionId).catch(showChatError));
    });
  }

  function renderGraphClarificationCard(gc, compact = false) {
    if (!gc || !gc.applicable || !(gc.competing_charges || []).length) return "";
    const converged = gc.convergence_status === "converged";
    const activeCharges = (gc.competing_charges || []).filter((c) => c.likelihood !== "unlikely");
    const excludedCharges = (gc.competing_charges || []).filter((c) => c.likelihood === "unlikely");
    const displayCharges = (activeCharges.length ? activeCharges : (gc.competing_charges || [])).slice(0, 3);
    const satCount = displayCharges.reduce((acc, c) => acc + (c.satisfied_elements || []).length, 0);
    const missCount = displayCharges.reduce((acc, c) => acc + (c.missing_elements || []).length, 0);
    const statusBadge = converged
      ? `<span class="mini-badge teal">要件已收敛（✓${satCount}）</span>`
      : `<span class="mini-badge warn">待核实要件（✓${satCount} / ?${missCount}）</span>`;
    const chargesHtml = displayCharges.map((c) => {
      const sat = (c.satisfied_elements || []).slice(0, 4).map((e) => `<span class="gc-el sat">✓ ${escapeHtml(e)}</span>`).join("");
      const miss = (c.missing_elements || []).slice(0, 4).map((e) => `<span class="gc-el miss">? ${escapeHtml(e)}</span>`).join("");
      return `<div class="gc-charge-item">
        <div class="gc-charge-head">
          <strong>${escapeHtml(c.charge || "")}</strong>
          <span class="mini-badge">${escapeHtml(c.article || "")}</span>
        </div>
        ${sat || miss ? `<div class="gc-el-list">${sat}${miss}</div>` : ""}
      </div>`;
    }).join("");
    const excludedHtml = excludedCharges.length
      ? `<div class="note" style="margin-top:6px;font-size:11px">已自动排除低相关干扰：${excludedCharges.map((c) => escapeHtml(`${c.charge || ""}(${c.article || ""})`)).join("、")}</div>`
      : "";
    const qsHtml = !compact && (gc.proactive_questions || []).length
      ? `<div class="gc-q-list">${(gc.proactive_questions || []).map((q) => {
          const chips = (q.quick_replies || []).slice(0, 4).map((opt) =>
            `<button type="button" class="gc-quick-chip" data-quick-reply="${escapeHtml(opt)}">+ ${escapeHtml(opt)}</button>`
          ).join("");
          return `<div class="gc-q-row">
            <div class="gc-q-meta">🎯 ${escapeHtml(q.distinguishes || q.target_element || "区分关键要件")}</div>
            <button type="button" class="secondary-btn gc-q-btn" data-intake="${escapeHtml(q.question || "")}">↳ 回答：${escapeHtml(q.question || "")}</button>
            ${chips ? `<div class="gc-quick-row">${chips}</div>` : ""}
          </div>`;
        }).join("")}</div>`
      : "";
    return `<div class="gc-card ${compact ? "gc-compact" : ""}">
      <div class="gc-card-head">
        <span>图谱竞争罪名与要件核对</span>
        ${statusBadge}
      </div>
      ${gc.case_stage_summary ? `<p class="note" style="margin:4px 0 8px">${escapeHtml(gc.case_stage_summary)}</p>` : ""}
      <div class="gc-charge-grid">${chargesHtml}</div>
      ${excludedHtml}
      ${qsHtml}
    </div>`;
  }

  function renderCaseFacts(memory, panel, selectedId) {
    if (!panel) return;
    const gcDockHtml = renderGraphClarificationCard(memory?.graph_clarification, true);
    const cases = Object.entries(memory.cases || {});
    if (!cases.length && Object.keys(memory.entities || {}).length) cases.push(["case-1", { facts: memory.entities }]);
    if (!cases.length) {
      panel.innerHTML = gcDockHtml + `
        <div class="memory-tier-box">
          <div class="memory-tier-title"><span>已核验法条</span><span>0 条</span></div>
          <p class="note" style="margin:0">对话中核验通过的核心法条将自动沉淀在此。</p>
        </div>
        <p class="note">开始对话后，系统将基于四层法律图谱提取案情要素、竞争罪名与待核实要件。</p>`;
      return;
    }
    const [caseId, file] = cases.find(([id]) => id === (selectedId || memory.active_case_id)) || cases[0];
    const facts = Object.entries(file.facts || {});
    const verifiedStatutes = Array.isArray(file.verified_statutes) ? file.verified_statutes : [];
    const names = ["案发时间", "涉案财物/金额", "暴力/行为细节", "伤情鉴定结果", "单位/主体性质", "资金去向", "共犯分工(主/从犯)", "到案经过(自首/被抓)", "退赃退赔与谅解"];
    const conflicts = (memory.conflicts || []).filter((item) => item.case_id === caseId && item.status === "待确认");

    const caseSelector = cases.length > 1
      ? `<div class="case-selector-row"><label>切换子案件<select data-case-select>${cases.map(([id, item], idx) =>
          `<option value="${escapeHtml(id)}"${id === caseId ? " selected" : ""}>案件 ${idx + 1}${item.summary ? ` · ${escapeHtml(item.summary.slice(0, 26))}` : ""}</option>`
        ).join("")}</select></label></div>`
      : "";

    const knowledgeHtml = `<div class="memory-tier-box">
      <div class="memory-tier-title"><span>已核验法条</span><span>${verifiedStatutes.length} 条</span></div>
      ${verifiedStatutes.length
        ? `<div class="turn-badges" style="margin-top:4px">${verifiedStatutes.map((s) => `<span class="mini-badge teal">${escapeHtml(s)}</span>`).join("")}</div>`
        : `<p class="note" style="margin:0">深度核验通过的法条将自动归档在此。</p>`}
    </div>`;

    const factsHtml = facts.map(([field, value]) => {
      const content = typeof value === "string" ? value : JSON.stringify(value);
      const confirmed = file.fact_provenance?.[field]?.source === "user_confirmed";
      return `<form class="fact-form fact-card">
        <div class="fact-card-head">
          <span class="fact-field-name">${escapeHtml(field)}</span>
          <span class="fact-status-dot ${confirmed ? "confirmed" : "pending"}">${confirmed ? "已确认" : "待确认"}</span>
        </div>
        <input name="field" type="hidden" value="${escapeHtml(field)}">
        <div class="fact-input-row">
          <input name="value" maxlength="500" required value="${escapeHtml(content)}" aria-label="${escapeHtml(field)}">
          <button type="submit" class="fact-act-btn" title="保存并确认">✓</button>
          <button type="button" class="fact-act-btn del" data-remove-fact title="移除该字段">×</button>
        </div>
      </form>`;
    }).join("") || `<p class="note">暂无结构化事实字段。</p>`;

    const remainingNames = names.filter((name) => !Object.hasOwn(file.facts || {}, name));
    const addFieldHtml = remainingNames.length ? `
      <details class="add-fact-details">
        <summary>+ 手动补充案情字段</summary>
        <form class="fact-form add-fact-form">
          <label>字段<select name="field" required>${remainingNames.map((n) => `<option>${n}</option>`).join("")}</select></label>
          <label>内容<input name="value" maxlength="500" required placeholder="输入事实内容…"></label>
          <button type="submit" class="secondary-btn" style="justify-self:start">新增并确认</button>
        </form>
      </details>` : "";

    panel.innerHTML = caseSelector + gcDockHtml + knowledgeHtml +
      `<div class="memory-tier-title" style="margin:0 0 8px"><span>结构化案情事实</span><span>${facts.length} 项</span></div>` +
      `<div class="fact-list">${factsHtml}</div>` +
      (conflicts.length ? `<div class="calc-warn" style="margin-top:8px">待核对冲突：${conflicts.map((c) => escapeHtml(`${c.field}（${c.old} / ${c.new}）`)).join("、")}</div>` : "") +
      addFieldHtml +
      `<p class="note" data-fact-error role="status"></p>`;

    const sel = panel.querySelector("[data-case-select]");
    if (sel) sel.onchange = (ev) => renderCaseFacts(memory, panel, ev.target.value);

    for (const form of panel.querySelectorAll(".fact-form")) {
      const save = async (remove) => {
        if (chatSending) {
          const errEl = panel.querySelector("[data-fact-error]");
          if (errEl) errEl.textContent = "请等待本轮回复完成。";
          return;
        }
        const session = activeChatSession;
        const buttons = [...panel.querySelectorAll("button")];
        buttons.forEach((b) => { b.disabled = true; });
        try {
          const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(session.id)}/facts`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ case_id: caseId, field: form.elements.field.value, value: remove ? null : form.elements.value.value }),
          });
          const data = await response.json();
          if (activeChatSession?.id === session.id) {
            activeChatSession.case_memory = data.case_memory;
            renderCaseFacts(data.case_memory, panel, caseId);
            syncDockWithSession(data.case_memory);
          }
        } catch (error) {
          const errEl = panel.querySelector("[data-fact-error]");
          if (activeChatSession?.id === session.id && errEl) errEl.textContent = error.message;
        } finally {
          buttons.forEach((b) => { b.disabled = false; });
        }
      };
      form.onsubmit = (ev) => { ev.preventDefault(); save(false); };
      const rmBtn = form.querySelector("[data-remove-fact]");
      if (rmBtn) rmBtn.onclick = () => save(true);
    }
  }

  function renderEmptyChatState() {
    return `<div class="chat-empty">
      <div class="chat-empty-mark" aria-hidden="true">图</div>
      <h3>今天想探讨什么法律问题？</h3>
      <p>基于四层单向约束法律图谱桥接残缺口语案情、展开 1-hop 易混竞争罪名并发起高区分度多轮追问，结合总则/分则双通道路由与检索前日期硬过滤。</p>
      <div class="starter-grid">
        <button type="button" class="starter-card" data-starter="我朋友昨晚去便利店顺了一部手机，出门被保安拽住时推搡打了几下跑掉了，现在被派出所带走，会定什么罪？">
          <span>图谱多轮追问 · 易混转化罪名</span>
          <strong>顺走手机出门被拦推搡逃跑：盗窃罪还是转化型抢劫？</strong>
        </button>
        <button type="button" class="starter-card" data-starter="家里人在一家理财公司当主管帮着拉客户投资，现在平台爆雷被办案机关带走了，会怎么判？">
          <span>图谱要件补全 · 主从犯与定性</span>
          <strong>理财平台爆雷被带走：非吸还是集资诈骗？需核实哪些要件？</strong>
        </button>
        <button type="button" class="starter-card" data-starter="我在2019年给朋友借款签了保证合同但未约定保证方式，现在被起诉，承担一般保证还是连带责任保证？">
          <span>跨期新旧法 · 日期硬过滤</span>
          <strong>2019 年未约定保证方式的保证合同，现在起诉如何认定？</strong>
        </button>
      </div>
    </div>`;
  }

  function renderChatSession(session) {
    activeChatSession = session;
    const titleEl = document.getElementById("chatTitle");
    if (titleEl) titleEl.textContent = session.title || "新的法律咨询";
    const memory = session.case_memory || {};
    renderCaseFacts(memory, document.getElementById("chatMemory"));
    syncDockWithSession(memory);

    const messages = session.messages || [];
    const container = document.getElementById("chatMessages");
    if (!container) return;

    if (!messages.length) {
      container.innerHTML = `<div class="chat-stream-inner">${renderEmptyChatState()}</div>`;
      container.querySelectorAll("[data-starter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const inp = document.getElementById("chatInput");
          if (inp && !inp.disabled) {
            inp.value = btn.dataset.starter;
            sendChatMessage();
          }
        });
      });
      renderChatSessions();
      return;
    }

    const html = messages.map((item, index) => {
      const result = item.result || {};
      const timeText = String(item.created_at || "").replace("T", " ").slice(5, 16);
      if (item.role === "user") {
        return `<div class="chat-message user">${escapeHtml(item.content || "")}<span class="chat-meta">${escapeHtml(timeText)}</span></div>`;
      }
      const prefix = `chat-source-${index}`;
      const contexts = result.contexts || [];
      const kinds = sourceTypeMap(contexts);
      const grouped = groupCaseContexts(contexts);

      const evidenceItems = grouped.map((group) => {
        const ctx = group.item;
        const kind = sourceKind(ctx);
        const tagCls = sourceTagClass(kind);
        const label = kind === "案例"
          ? (ctx.chunk_type === "case_summary" ? "案件摘要" : ctx.chunk_type === "section_summary" ? `${ctx.section || "章节"}摘要` : "原文节选")
          : (ctx.temporal_window ? `${ctx.is_transitional_rule ? "跨期衔接规则" : "多版本历史全文"} · ${ctx.temporal_window}` : "法条原文");
        const passages = [...new Map(group.items.map((part) => [String(part.text || "").replace(/\s+/g, " ").trim(), part.text || ""]).filter(([k]) => k)).values()];
        const aliases = group.items.slice(1).map((part) => `<span id="${prefix}-${Number(part.id)}"></span>`).join("");
        const amendNote = ctx.amendment_note ? `<p class="note" style="margin:4px 0 6px"><strong>版本变迁说明：</strong>${escapeHtml(ctx.amendment_note)}</p>` : "";
        return `<details id="${prefix}-${Number(ctx.id)}"><summary><span class="src-tag ${tagCls}">${kind}${Number(ctx.id)}</span>${escapeHtml(ctx.title || "未命名材料")} <span class="note" style="margin:0">· ${escapeHtml(label)}</span></summary>${aliases}${amendNote}${passages.map((t) => `<p>${escapeHtml(t)}</p>`).join("")}</details>`;
      }).join("");

      const onlineItems = (result.online_sources || []).map((source) => {
        const url = source.final_url || source.url || "";
        const link = /^https?:\/\//.test(url) ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer" style="font-size:12px">打开官方原文 ↗</a>` : "";
        return `<details id="${prefix}-online-${Number(source.id)}"><summary><span class="src-tag online">联网${Number(source.id)}</span>${escapeHtml(source.title || "官方法源")}</summary><div style="margin-top:6px">${link}</div><p>${escapeHtml(source.summary || source.snippet || "")}</p></details>`;
      }).join("");

      const totalSources = grouped.length + (result.online_sources || []).length;
      const evidenceDrawer = totalSources > 0
        ? `<details class="evidence-drawer"><summary><span>引用依据与溯源（${totalSources} 条）</span><span class="note" style="margin:0">点击展开原文</span></summary><div class="evidence-drawer-body"><div class="chat-evidence-list">${evidenceItems}${onlineItems}</div></div></details>`
        : "";

      const guard = result.correction?.status === "qualified" ? '<p class="note">证据核验未完全通过，回答已自动收紧表述。</p>' : "";
      const gcCardHtml = renderGraphClarificationCard(result.graph_clarification, false);
      const gaps = [...new Set([...(result.follow_up_questions || []), ...(Array.isArray(result.analysis?.missing_facts) ? result.analysis.missing_facts : [])].filter((v) => typeof v === "string" && v.trim()))].slice(0, 3);
      const intake = index === messages.length - 1 && gaps.length && !gcCardHtml
        ? `<div class="turn-intake"><strong>补充案情</strong>${gaps.map((g) => `<button type="button" class="secondary-btn" data-intake="${escapeHtml(g)}">${escapeHtml(g)}</button>`).join("")}</div>`
        : "";

      return `<div class="chat-message assistant">
        <div class="assistant-avatar" aria-hidden="true">图</div>
        <div class="assistant-body">
          ${renderEditorialMarkdown(item.content || "", prefix, kinds)}
          ${gcCardHtml}
          ${turnMetaBadges(result)}
          ${temporalAlertBlock(result.law_graph?.temporal, result.temporal_filter)}
          ${guard}
          ${evidenceDrawer}
          ${evidenceMatrix(result.evidence_matrix, prefix, kinds)}
          ${deepResearchBlock(result.deep_research)}
          ${lawGraphBlock(result.law_graph)}
          ${driftGuardBlock(result.rewrite_drift_guard)}
          ${caseAnalysisBlock(result.case_analysis, prefix)}
          ${articleChecks(result.article_verification)}
          ${intake}
          <span class="chat-meta">${escapeHtml(timeText)}</span>
        </div>
      </div>`;
    }).join("");

    container.innerHTML = `<div class="chat-stream-inner">${html}</div>`;
    container.scrollTop = container.scrollHeight;
    renderChatSessions();
  }

  async function readChatEvents(response, handlers) {
    const cb = typeof handlers === "function" ? { onProgress: handlers } : (handlers || {});
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const timeout = setTimeout(() => reader.cancel(), 240000);
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) throw new Error("连接已结束，请刷新会话确认是否保存。");
        buffer += decoder.decode(value, { stream: true });
        let boundary;
        while ((boundary = buffer.indexOf("\n\n")) >= 0) {
          const lines = buffer.slice(0, boundary).split("\n");
          buffer = buffer.slice(boundary + 2);
          const dataLine = lines.find((line) => line.startsWith("data: "));
          if (!dataLine) continue;
          const data = JSON.parse(dataLine.slice(6));
          if (lines.includes("event: result")) return data;
          if (lines.includes("event: error")) throw new Error(data.detail || "本轮处理失败。");
          if (lines.includes("event: progress")) cb.onProgress?.(data.label, data.stage);
          if (lines.includes("event: status")) cb.onStatus?.(data);
          if (lines.includes("event: draft_delta")) cb.onDraftDelta?.(data.delta || "");
          if (lines.includes("event: draft_withheld")) cb.onDraftWithheld?.(data);
        }
      }
    } finally {
      clearTimeout(timeout);
      await reader.cancel().catch(() => {});
    }
  }

  async function createChatSession() {
    if (chatCreating) return chatCreating;
    chatCreating = (async () => {
      const response = await apiFetch("/api/chat/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "新的法律咨询" }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "会话创建失败");
      chatSessions = [data, ...chatSessions.filter((item) => item.id !== data.id)];
      chatLoadVersion += 1;
      renderChatSession(data);
      return data;
    })();
    try { return await chatCreating; } finally { chatCreating = null; }
  }

  async function loadChatSessions() {
    const version = ++chatLoadVersion;
    const response = await apiFetch("/api/chat/sessions?limit=30");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "会话读取失败");
    if (version !== chatLoadVersion || chatSending) return;
    chatSessions = data.sessions || [];
    renderChatSessions();
    if (activeChatSession && chatSessions.some((item) => item.id === activeChatSession.id)) {
      await loadChatSession(activeChatSession.id);
    } else if (chatSessions.length) {
      await loadChatSession(chatSessions[0].id);
    } else {
      await createChatSession();
    }
  }

  async function loadChatSession(sessionId) {
    const version = ++chatLoadVersion;
    const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "会话读取失败");
    if (version === chatLoadVersion && !chatSending) renderChatSession(data);
  }

  async function sendChatMessage() {
    const input = document.getElementById("chatInput");
    const message = input.value.trim();
    if (!message || chatSending) { input.focus(); return; }
    if (message.length > 1200) { showChatError(new Error("单条消息最多 1200 字，请分段发送。")); return; }

    document.getElementById("chatAdvPopover")?.classList.add("hidden");
    const button = document.getElementById("sendChatMessage");
    chatSending = true;
    button.disabled = true;
    button.querySelector("span").textContent = "处理中…";
    const timeline = document.getElementById("chatProgress");
    timeline.replaceChildren();
    document.getElementById("chatLatency").textContent = "正在检索与核验…";
    input.disabled = true;
    ["newChatSession", "deleteChatSession"].forEach((id) => { const el = document.getElementById(id); if (el) el.disabled = true; });
    renderChatSessions();

    try {
      if (!activeChatSession) await createChatSession();
      const sessionId = activeChatSession.id;
      const box = document.getElementById("chatMessages");
      let stream = box.querySelector(".chat-stream-inner");
      if (!stream || stream.querySelector(".chat-empty")) {
        box.innerHTML = `<div class="chat-stream-inner"></div>`;
        stream = box.querySelector(".chat-stream-inner");
      }
      stream.insertAdjacentHTML("beforeend",
        `<div class="chat-message user chat-pending">${escapeHtml(message)}</div>` +
        `<div class="chat-message assistant chat-pending" id="chatDraftBubble">` +
        `<div class="assistant-avatar" aria-hidden="true">图</div>` +
        `<div class="assistant-body"><div class="chat-draft-box">` +
        `<div class="draft-state-bar"><span class="draft-badge" id="chatDraftBadge">检索中</span><span id="chatDraftStatus">正在理解案情并检索法条与案例…</span></div>` +
        `<div id="chatDraftText" style="white-space:pre-wrap;font-size:14px;line-height:1.75"></div>` +
        `</div></div></div>`
      );
      box.scrollTop = box.scrollHeight;

      const chatRerankMode = document.getElementById("chatRerankMode")?.value || "direct_rrf";
      const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}/messages/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          auto_route: document.getElementById("chatAutoRoute")?.checked !== false,
          rerank_mode: chatRerankMode,
          skip_rerank: chatRerankMode === "direct_rrf",
          include_cases: document.getElementById("chatIncludeCases")?.checked !== false,
          law_graph_hops: document.getElementById("chatLawGraph")?.checked !== false ? 1 : 0,
          deep_research_mode: document.getElementById("chatDeepResearch")?.checked !== false,
          corrective_rag: Boolean(document.getElementById("chatCorrectiveRag")?.checked),
          use_online_search: Boolean(document.getElementById("chatOnline")?.checked),
          run_evaluation: Boolean(document.getElementById("chatReview")?.checked),
          fact_date: (document.getElementById("chatFactDate")?.value || "").trim() || null,
          temporal_hard_filter: document.getElementById("chatTemporalHardFilter")?.checked !== false,
        }),
      });

      let draftAccum = "";
      const data = await readChatEvents(response, {
        onProgress(label) {
          timeline.querySelectorAll("li.stage-active").forEach((li) => li.classList.remove("stage-active"));
          const step = document.createElement("li");
          step.className = "stage-active";
          step.textContent = label;
          timeline.append(step);
          const st = document.getElementById("chatDraftStatus");
          if (st) st.textContent = label;
          document.getElementById("chatLatency").textContent = label;
        },
        onStatus(payload) {
          const b = document.getElementById("chatDraftBadge");
          const st = document.getElementById("chatDraftStatus");
          if (b) {
            b.className = `draft-badge ${payload.state === "verifying" ? "verifying" : ""}`;
            b.textContent = payload.state === "verifying" ? "校验中" : "流式生成";
          }
          if (st && payload.label) st.textContent = payload.label;
        },
        onDraftDelta(delta) {
          draftAccum += delta;
          const txt = document.getElementById("chatDraftText");
          if (txt) {
            txt.textContent = draftAccum;
            box.scrollTop = box.scrollHeight;
          }
        },
        onDraftWithheld(payload) {
          draftAccum = "";
          const b = document.getElementById("chatDraftBadge");
          const st = document.getElementById("chatDraftStatus");
          const txt = document.getElementById("chatDraftText");
          if (b) { b.className = "draft-badge withheld"; b.textContent = "已拦截"; }
          if (st) st.textContent = payload.reason || "证据校验未通过，已拦截草稿。";
          if (txt) txt.textContent = payload.fallback_answer || "";
        },
      });

      input.value = "";
      timeline.replaceChildren();
      renderChatSession(data.session);
      chatSessions = [{ ...data.session, message_count: (data.session.messages || []).length }, ...chatSessions.filter((item) => item.id !== data.session.id)];
      renderChatSessions();
      const t = data.result.timings_sec || {};
      document.getElementById("chatLatency").textContent = `耗时 ${Number(t.total || 0).toFixed(2)}s · 检索 ${Number(t.retrieval || 0).toFixed(2)}s · 生成 ${Number(t.answer || 0).toFixed(2)}s`;
    } catch (error) {
      document.querySelectorAll(".chat-pending").forEach((node) => node.remove());
      showChatError(error);
      document.getElementById("chatLatency").textContent = "本轮未完成，输入已保留。";
    } finally {
      chatSending = false;
      input.disabled = false;
      ["newChatSession", "deleteChatSession"].forEach((id) => { const el = document.getElementById(id); if (el) el.disabled = false; });
      button.disabled = false;
      button.querySelector("span").textContent = "发送";
      renderChatSessions();
      input.focus();
    }
  }

  async function deleteChatSession() {
    if (!activeChatSession || !confirm("确定删除当前会话及其案情记忆吗？")) return;
    const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(activeChatSession.id)}`, { method: "DELETE" });
    const data = await response.json();
    if (!response.ok) { alert(data.detail || "删除失败"); return; }
    activeChatSession = null;
    chatSessions = chatSessions.filter((item) => item.id !== data.id);
    if (chatSessions.length) await loadChatSession(chatSessions[0].id);
    else await createChatSession();
  }

  /* ==================== Right Case Dock & Workbench Tools ==================== */
  function setDockCollapsed(collapsed) {
    const layout = document.getElementById("chatWorkspaceLayout");
    const btn = document.getElementById("toggleChatMemory");
    if (!layout) return;
    layout.classList.toggle("dock-collapsed", collapsed);
    if (btn) {
      btn.setAttribute("aria-expanded", String(!collapsed));
      btn.classList.toggle("active", !collapsed);
      const label = btn.querySelector("span");
      if (label) label.textContent = collapsed ? "要件面板" : "收起面板";
    }
    if (!collapsed && activeChatSession) {
      renderCaseFacts(activeChatSession.case_memory || {}, document.getElementById("chatMemory"));
    }
  }

  function setWorkbenchTab(tab) {
    setDockCollapsed(false);
    document.querySelectorAll("[data-wb-tab]").forEach((btn) => btn.classList.toggle("active", btn.dataset.wbTab === tab));
    ["memory", "calc", "evidence", "contract", "artifact"].forEach((name) => {
      const el = document.getElementById("wbPanel" + name[0].toUpperCase() + name.slice(1));
      if (el) el.classList.toggle("hidden", name !== tab);
    });
    if (tab === "artifact" && artifactTemplates.length) renderArtifactTabs();
  }

  function syncDockWithSession(memory) {
    const facts = memory?.entities || {};
    const count = Object.keys(facts).length;
    const activeId = memory?.active_case_id || "case-1";
    const vCount = (memory?.cases?.[activeId]?.verified_statutes || []).length;
    const badge = document.getElementById("dockFactBadge");
    if (badge) badge.textContent = `${count} 事实 · ${vCount} 法条`;
    if (artifactTemplates.length) renderArtifactTabs();
  }

  function sendNoteToChatInput(promptText) {
    setMode("chat");
    const input = document.getElementById("chatInput");
    if (!input || input.disabled) return;
    input.value = promptText;
    input.focus();
  }

  async function initWorkbench() {
    if (wbInitialized) return;
    if (!document.getElementById("calcTypeTabs") && !document.getElementById("toolSelectChips")) return;
    wbInitialized = true;
    try {
      const [calcRes, tplRes, toolRes] = await Promise.all([
        apiFetch("/api/calculators"),
        apiFetch("/api/artifacts/templates"),
        apiFetch("/api/tools"),
      ]);
      const [calcData, tplData, toolData] = await Promise.all([calcRes.json(), tplRes.json(), toolRes.json()]);
      calculatorCatalog = calcData.calculators || [];
      artifactTemplates = tplData.templates || [];
      legalToolCatalog = toolData.tools || [];
      renderCalculatorTabs();
      renderArtifactTabs();
      renderLegalToolsPanel();
    } catch (err) {
      const st = document.getElementById("calcStatus");
      if (st) st.textContent = `工具初始化失败：${err.message}`;
    }
  }

  function renderCalculatorTabs() {
    const wrap = document.getElementById("calcTypeTabs");
    if (!wrap) return;
    wrap.innerHTML = calculatorCatalog.map((item) =>
      `<button type="button" class="wb-tab ${item.id === activeCalcId ? "active" : ""}" data-calc-id="${escapeHtml(item.id)}">${escapeHtml(item.name)}</button>`
    ).join("");
    wrap.querySelectorAll("[data-calc-id]").forEach((btn) => btn.addEventListener("click", () => {
      activeCalcId = btn.dataset.calcId;
      renderCalculatorTabs();
    }));
    const current = calculatorCatalog.find((item) => item.id === activeCalcId) || calculatorCatalog[0];
    if (!current) return;
    document.getElementById("calcStatuteNote").textContent = `依据：${current.statute}`;
    document.getElementById("calcFormFields").innerHTML = (current.fields || []).map((field) => {
      if (field.type === "select") {
        return `<label class="full">${escapeHtml(field.label)}<select name="${escapeHtml(field.name)}">${(field.options || []).map((opt) => `<option value="${escapeHtml(opt.value)}" ${opt.value === field.default ? "selected" : ""}>${escapeHtml(opt.label)}</option>`).join("")}</select></label>`;
      }
      if (field.type === "boolean") {
        return `<label class="wb-check-row"><input type="checkbox" name="${escapeHtml(field.name)}" ${field.default ? "checked" : ""}> ${escapeHtml(field.label)}</label>`;
      }
      const step = field.type === "number" ? 'step="any"' : "";
      return `<label>${escapeHtml(field.label)}<input type="${escapeHtml(field.type || "text")}" name="${escapeHtml(field.name)}" ${step} ${field.required ? "required" : ""} placeholder="${escapeHtml(field.placeholder || "")}" value="${escapeHtml(field.default ?? "")}"></label>`;
    }).join("");
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error("文件读取失败"));
      reader.readAsDataURL(file);
    });
  }

  async function parseEvidencePayload(filename, base64Content) {
    const statusEl = document.getElementById("evidenceStatus");
    if (statusEl) statusEl.textContent = `正在解析 ${filename}…`;
    try {
      const res = await apiFetch("/api/documents/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename, content_base64: base64Content, use_llm: document.getElementById("evidenceUseLlm").checked }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "解析失败");
      lastParsedDoc = data;
      if (statusEl) statusEl.textContent = `解析完成：${data.document_type} · ${data.page_count} 页`;
      document.getElementById("evidencePreviewArea").innerHTML = `
        <div class="turn-badges"><span class="mini-badge">${escapeHtml(data.document_type)}</span><span class="mini-badge teal">PII 脱敏 ${Number(data.privacy?.masked_identifiers || 0)} 项</span></div>
        ${data.ocr_note ? `<div class="calc-warn">${escapeHtml(data.ocr_note)}</div>` : ""}
        <p class="note" style="margin-top:6px"><strong>摘要：</strong>${escapeHtml(data.summary || "")}</p>
        <details class="turn-details"><summary>解析文本（${Number(data.text_length || 0)} 字）</summary><pre style="white-space:pre-wrap;font-size:11.5px;margin-top:6px">${escapeHtml(data.text_preview || "")}</pre></details>`;
      renderProposedFacts(data.proposed_facts || []);
    } catch (err) {
      if (statusEl) statusEl.textContent = `解析失败：${err.message}`;
    }
  }

  function renderProposedFacts(facts) {
    const area = document.getElementById("proposedFactsArea");
    if (!area) return;
    if (!facts.length) {
      area.innerHTML = `<p class="note">未抽取到结构化事实，可在“案情”页手动补充。</p>`;
      return;
    }
    area.innerHTML = `<form id="confirmFactsForm">${facts.map((item, idx) => `
      <div class="proposed-fact-row">
        <input type="checkbox" name="use_${idx}" checked>
        <input type="text" name="field_${idx}" value="${escapeHtml(item.field)}">
        <input type="text" name="value_${idx}" value="${escapeHtml(item.value)}">
      </div>`).join("")}
      <div style="display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap">
        <button type="submit" class="run-btn">确认并写入案情</button>
        <span class="note" id="confirmFactsStatus" style="margin:0"></span>
      </div></form>`;
    document.getElementById("confirmFactsForm").onsubmit = async (event) => {
      event.preventDefault();
      const form = event.target;
      const selected = [];
      for (let i = 0; i < facts.length; i += 1) {
        if (form.elements[`use_${i}`]?.checked) {
          const field = form.elements[`field_${i}`].value.trim();
          const value = form.elements[`value_${i}`].value.trim();
          if (field && value) selected.push({ field, value });
        }
      }
      if (!selected.length) { document.getElementById("confirmFactsStatus").textContent = "请至少勾选一条事实。"; return; }
      try {
        if (!activeChatSession) await createChatSession();
        const caseId = activeChatSession.case_memory?.active_case_id || "case-1";
        const res = await apiFetch(`/api/chat/sessions/${encodeURIComponent(activeChatSession.id)}/facts/confirm`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ case_id: caseId, facts: selected, source: lastParsedDoc?.filename || "evidence_upload" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "写入失败");
        activeChatSession.case_memory = data.case_memory;
        renderCaseFacts(data.case_memory, document.getElementById("chatMemory"));
        syncDockWithSession(data.case_memory);
        document.getElementById("confirmFactsStatus").textContent = `已写入 ${data.confirmed_fields.length} 项事实！`;
      } catch (err) {
        document.getElementById("confirmFactsStatus").textContent = `写入失败：${err.message}`;
      }
    };
  }

  function renderArtifactTabs() {
    const wrap = document.getElementById("artifactTemplateTabs");
    if (!wrap) return;
    wrap.innerHTML = artifactTemplates.map((tpl) =>
      `<button type="button" class="wb-tab ${tpl.id === activeArtifactId ? "active" : ""}" data-artifact-id="${escapeHtml(tpl.id)}">${escapeHtml(tpl.name)}</button>`
    ).join("");
    wrap.querySelectorAll("[data-artifact-id]").forEach((btn) => btn.addEventListener("click", () => {
      activeArtifactId = btn.dataset.artifactId;
      renderArtifactTabs();
      refreshArtifactPreview();
    }));
    const current = artifactTemplates.find((t) => t.id === activeArtifactId) || artifactTemplates[0];
    if (!current) return;
    document.getElementById("artifactTemplateDesc").textContent = current.description;
    const facts = activeChatSession?.case_memory?.entities || {};
    document.getElementById("artifactOverrideFields").innerHTML = (current.recommended_fields || []).slice(0, 8).map((field) =>
      `<label>${escapeHtml(field)}<input type="text" data-artifact-field="${escapeHtml(field)}" value="${escapeHtml(facts[field] || "")}" placeholder="留空自动标黄"></label>`
    ).join("");
  }

  function artifactPayload() {
    const overrides = {};
    document.querySelectorAll("[data-artifact-field]").forEach((inp) => {
      if (inp.value.trim()) overrides[inp.dataset.artifactField] = inp.value.trim();
    });
    return {
      template_id: activeArtifactId,
      session_id: activeChatSession?.id || null,
      overrides,
      confirmed_only: document.getElementById("artifactConfirmedOnly").checked,
    };
  }

  async function refreshArtifactPreview() {
    document.getElementById("artifactStatus").textContent = "正在生成预览…";
    try {
      const res = await apiFetch("/api/artifacts/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(artifactPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "预览失败");
      document.getElementById("artifactPreviewTitle").textContent = data.title || "文书预览";
      const missing = data.missing_fields || [];
      document.getElementById("artifactMissingBadge").textContent = `待补：${missing.length}`;
      document.getElementById("artifactMissingList").innerHTML = missing.slice(0, 8).map((m) => `<span class="mini-badge warn">${escapeHtml(m)}</span>`).join("");
      document.getElementById("artifactPreviewBox").innerHTML = escapeHtml(data.plain_text || "").replace(/(【待补：[^】]+】)/g, '<mark class="missing-mark">$1</mark>');
      document.getElementById("artifactStatus").textContent = `已填 ${Object.keys(data.filled_fields || {}).length} 项 · 待补 ${missing.length} 项`;
    } catch (err) {
      document.getElementById("artifactStatus").textContent = `预览失败：${err.message}`;
    }
  }

  /* ==================== Lab: 15 Legal Tools ==================== */
  function renderLegalToolsPanel() {
    const chips = document.getElementById("toolSelectChips");
    if (!chips || !legalToolCatalog.length) return;
    const list = activeToolCategory === "all" ? legalToolCatalog : legalToolCatalog.filter((t) => t.category === activeToolCategory);
    if (!list.some((t) => t.id === activeToolId) && list.length) activeToolId = list[0].id;
    document.querySelectorAll("[data-tool-cat]").forEach((btn) => btn.classList.toggle("active", btn.dataset.toolCat === activeToolCategory));
    chips.innerHTML = list.map((t) => `<button type="button" class="wb-tab ${t.id === activeToolId ? "active" : ""}" data-tool-id="${escapeHtml(t.id)}">${escapeHtml(t.name)}</button>`).join("");
    chips.querySelectorAll("[data-tool-id]").forEach((btn) => btn.addEventListener("click", () => {
      activeToolId = btn.dataset.toolId;
      renderLegalToolsPanel();
    }));
    const current = list.find((t) => t.id === activeToolId) || list[0];
    if (!current) return;
    document.getElementById("activeToolDesc").innerHTML = `<strong>${escapeHtml(current.name)}</strong> (<code>${escapeHtml(current.id)}</code>)：${escapeHtml(current.description)}`;
    document.getElementById("legalToolFields").innerHTML = (current.params || []).map((p) => {
      if (p.type === "select") {
        return `<label class="full">${escapeHtml(p.label)}<select name="${escapeHtml(p.name)}">${(p.options || []).map((opt) => `<option value="${escapeHtml(opt)}" ${opt === p.default ? "selected" : ""}>${escapeHtml(opt)}</option>`).join("")}</select></label>`;
      }
      if (p.type === "textarea") {
        return `<label class="full">${escapeHtml(p.label)}<textarea name="${escapeHtml(p.name)}" rows="3" ${p.required ? "required" : ""} placeholder="${escapeHtml(p.placeholder || "")}"></textarea></label>`;
      }
      return `<label class="full">${escapeHtml(p.label)}<input type="${escapeHtml(p.type || "text")}" name="${escapeHtml(p.name)}" ${p.required ? "required" : ""} placeholder="${escapeHtml(p.placeholder || "")}" value="${escapeHtml(p.default ?? "")}"></label>`;
    }).join("");
  }

  /* ==================== Lab: Prompt Profiles ==================== */
  function defaultPrompt(stage) {
    return (promptCatalog.find((item) => item.id === stage) || {}).default_prompt || "";
  }
  function promptValue(side, stage) {
    return Object.prototype.hasOwnProperty.call(promptProfiles[side] || {}, stage) ? promptProfiles[side][stage] : defaultPrompt(stage);
  }
  function flushPromptEditors() {
    if (!promptCatalog.length || !promptEditorsReady) return;
    promptProfiles.A[activePromptStage] = document.getElementById("promptEditorA").value;
    promptProfiles.B[activePromptStage] = document.getElementById("promptEditorB").value;
  }
  function promptOverrides(profile) {
    if (profile === "default") return {};
    flushPromptEditors();
    const values = promptProfiles[profile] || {};
    return Object.fromEntries(promptCatalog
      .filter((s) => String(values[s.id] ?? s.default_prompt).trim() !== String(s.default_prompt).trim())
      .map((s) => [s.id, String(values[s.id] ?? s.default_prompt).trim()]));
  }
  function promptConfigFromSelect(id) {
    const profile = document.getElementById(id)?.value || "default";
    return { prompt_profile: profile === "default" ? "默认提示词" : `实验室 ${profile}`, prompt_overrides: promptOverrides(profile) };
  }
  function updatePromptStatus(message = "") {
    const changedA = Object.keys(promptOverrides("A")).length;
    const changedB = Object.keys(promptOverrides("B")).length;
    const vA = document.getElementById("promptVersionA");
    const vB = document.getElementById("promptVersionB");
    const st = document.getElementById("promptSaveState");
    if (vA) vA.textContent = changedA ? `修改 ${changedA} 项` : "默认";
    if (vB) vB.textContent = changedB ? `修改 ${changedB} 项` : "默认";
    if (st) st.textContent = message || `A 修改 ${changedA} 项 · B 修改 ${changedB} 项`;
  }
  function showPromptStage(stage) {
    flushPromptEditors();
    activePromptStage = stage;
    const meta = promptCatalog.find((item) => item.id === stage);
    if (!meta) return;
    document.querySelectorAll(".prompt-stage-btn").forEach((b) => b.classList.toggle("active", b.dataset.stage === stage));
    document.getElementById("promptMeta").innerHTML = `
      <div><span>链路位置</span><strong>Step ${meta.step} · ${escapeHtml(meta.label)}</strong></div>
      <div><span>输入</span><strong>${escapeHtml(meta.input)}</strong></div>
      <div><span>输出</span><strong>${escapeHtml(meta.output)}</strong></div>`;
    document.getElementById("promptEditorA").value = promptValue("A", stage);
    document.getElementById("promptEditorB").value = promptValue("B", stage);
    promptEditorsReady = true;
    updatePromptStatus();
  }
  async function loadPromptCatalog() {
    if (promptCatalog.length) return;
    const response = await apiFetch("/api/prompts");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "提示词读取失败");
    promptCatalog = data.stages || [];
    try {
      const stored = JSON.parse(localStorage.getItem(PROMPT_STORAGE_KEY) || "null");
      if (stored && stored.A && stored.B) promptProfiles = stored;
    } catch (_) {}
    document.getElementById("promptStageTabs").innerHTML = promptCatalog.map((item) =>
      `<button type="button" class="prompt-stage-btn" data-stage="${escapeHtml(item.id)}" role="tab">Step ${item.step} · ${escapeHtml(item.label)}</button>`
    ).join("");
    document.querySelectorAll(".prompt-stage-btn").forEach((btn) => btn.addEventListener("click", () => showPromptStage(btn.dataset.stage)));
    showPromptStage(activePromptStage);
  }

  /* ==================== Lab: Single Pipeline Run ==================== */
  const intentBadge = (l) => `<span class="badge ${l === "法律类" ? "b-legal" : l === "违规类" ? "b-illegal" : l === "闲聊类" ? "b-chat" : "b-unk"}">${l}</span>`;
  const intentForDisplay = (intent) =>
    intent === "法律咨询" || intent === "法律类" || intent === "legal_consultation" ? "法律类" :
    intent === "违规请求" || intent === "违规类" || intent === "harmful_request" ? "违规类" :
    intent === "闲聊" || intent === "闲聊类" || intent === "non_legal" ? "闲聊类" :
    intent === "ambiguous" ? "信息不足" : intent;

  function hitList(items, label) {
    return items.map((item, idx) => {
      const text = typeof item === "string" ? item : item.text;
      const title = typeof item === "string" ? "" : item.title;
      const kind = typeof item === "string" ? "法条" : sourceKind(item);
      return `<div class="law-hit"><span class="rank">${idx + 1}</span><div><span class="method-tag">${kind} · ${label}</span>${title ? `<strong>${escapeHtml(title)}</strong>` : ""}<div class="law-text">${escapeHtml(clipped(text, 190))}</div></div></div>`;
    }).join("");
  }

  function renderStructuredAnswer(data) {
    const structured = data.answer_structured || {};
    const conclusion = structured.conclusion || {};
    const sections = structured.sections || [];
    const kinds = sourceTypeMap(data.contexts || []);
    if (!conclusion.text && !sections.length) return `<div class="answer-box">${linkifyCitations(data.answer || "", "source", kinds)}</div>`;
    const lead = conclusion.text ? `<div class="answer-lead"><strong>初步结论</strong><p>${linkifyCitations(conclusion.text, "source", kinds)}${citationHtml(conclusion, "source", kinds)}</p></div>` : "";
    const cards = sections.map((s) => `<div class="answer-section-card"><h4>${escapeHtml(s.title || "建议")}</h4><ol>${(s.items || []).map((i) => `<li>${linkifyCitations(i.text || "", "source", kinds)}${citationHtml(i, "source", kinds)}</li>`).join("")}</ol></div>`).join("");
    const uncertain = (structured.uncertainties || []).length ? `<div class="answer-section-card"><h4>尚待确认</h4><ol>${structured.uncertainties.map((i) => `<li>${escapeHtml(i)}</li>`).join("")}</ol></div>` : "";
    return `<div class="answer-structured">${lead}${cards}${uncertain}</div>`;
  }

  async function runInteractive() {
    const input = document.getElementById("askInput");
    const question = input.value.trim();
    if (!question) { input.focus(); return; }
    const button = document.getElementById("runDemo");
    button.disabled = true;
    button.textContent = "运行中…";
    document.getElementById("latency").textContent = "正在执行实时检索与生成…";
    document.querySelectorAll(".chain-step").forEach((s) => s.classList.remove("done"));
    document.getElementById("chainPanel").classList.add("show");
    document.getElementById("chainSummary").innerHTML = `<div class="summary-cell"><div class="eyebrow">状态</div><div class="main">正在处理请求…</div></div>`;
    ["fusionSection", "rerankSection", "onlineSection", "contextSection", "answerSection", "evaluationSection"].forEach((id) => {
      document.getElementById(id).style.display = "block";
    });
    const rerankMode = document.getElementById("singleRerankMode").value;
    const mode = document.getElementById("retrieveMode").value;
    try {
      const response = await apiFetch("/api/legal-query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          include_cases: document.getElementById("includeCases")?.checked !== false,
          use_rewrite: document.getElementById("useRewrite")?.checked !== false,
          multi_query: document.getElementById("useMultiQuery").checked,
          evidence_guard: document.getElementById("useEvidenceGuard").checked,
          corrective_rag: document.getElementById("useCorrectiveRag").checked,
          deep_research_mode: document.getElementById("useDeepResearch").checked,
          law_graph_hops: document.getElementById("useLawGraph").checked ? 1 : 0,
          fact_date: (document.getElementById("singleFactDate")?.value || "").trim() || null,
          temporal_hard_filter: document.getElementById("useTemporalHardFilter")?.checked !== false,
          retrieval_mode: mode,
          rerank_mode: rerankMode,
          final_top_k: Number(document.getElementById("finalTopK").value),
          run_evaluation: document.getElementById("runEvaluation").checked,
          use_online_search: document.getElementById("useOnlineSearch").checked,
          skip_rerank: rerankMode === "direct_rrf",
          analysis_model: document.getElementById("analysisModel").value,
          rerank_model: document.getElementById("rerankModel").value,
          answer_model: document.getElementById("answerModel").value,
          evaluation_model: document.getElementById("evaluationModel").value,
          online_search_model: document.getElementById("onlineModel").value,
          ...promptConfigFromSelect("singlePromptProfile"),
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "实时请求失败");
      const intent = intentForDisplay(data.intent);
      if (intent !== "法律类") {
        document.getElementById("chainSummary").innerHTML = `<div class="summary-cell"><div class="eyebrow">意图</div><div class="main">${intentBadge(intent)}</div></div>`;
        document.getElementById("retrievalSection").innerHTML = `<div class="flow-head"><h3>${escapeHtml(data.answer || "非法律咨询，未进入法条检索")}</h3></div>`;
        ["fusionSection", "rerankSection", "onlineSection", "contextSection", "answerSection", "evaluationSection"].forEach((id) => { document.getElementById(id).style.display = "none"; });
        document.getElementById("latency").textContent = `完成 · ${Number(data.timings_sec?.total || 0).toFixed(2)}s`;
        return;
      }
      const bm25 = data.retrieval.bm25 || [], qwen37 = data.retrieval.qwen37 || [], casesBm25 = data.retrieval.cases_bm25 || [], cases = data.retrieval.cases_qwen37 || [], fusion = data.retrieval.fusion || [], ranking = data.ranking || [];
      document.getElementById("chainSummary").innerHTML = `
        <div class="summary-cell"><div class="eyebrow">意图路由</div><div class="main">${intentBadge(intent)} → 实时 RAG</div></div>
        <div class="summary-cell"><div class="eyebrow">检索查询</div><div class="main">${(data.retrieval_queries || [data.retrieval_query]).map(escapeHtml).join("<br>")}</div></div>
        <div class="summary-cell"><div class="eyebrow">模型路由</div><div class="main">分析 ${escapeHtml(data.models.analysis)}<br>回答 ${escapeHtml(data.models.answer)}</div></div>`;
      const cols = [
        `<div class="retrieval-col"><h4>BM25 法条 · ${bm25.length}</h4><div class="retrieval-scroll">${hitList(bm25, "BM25")}</div></div>`,
        `<div class="retrieval-col"><h4>向量法条 · ${qwen37.length}</h4><div class="retrieval-scroll">${hitList(qwen37, "Qwen3.7")}</div></div>`,
        casesBm25.length ? `<div class="retrieval-col"><h4>BM25 案例 · ${casesBm25.length}</h4><div class="retrieval-scroll">${hitList(casesBm25, "案例BM25")}</div></div>` : "",
        cases.length ? `<div class="retrieval-col"><h4>向量案例 · ${cases.length}</h4><div class="retrieval-scroll">${hitList(cases, "案例向量")}</div></div>` : "",
      ].filter(Boolean).join("");
      document.getElementById("retrievalSection").innerHTML = `<div class="flow-head"><h3>Step 3 · 初召回 (${escapeHtml(mode)})</h3></div><div class="retrieval-grid">${cols}</div>`;
      document.getElementById("fusionSection").innerHTML = `<div class="flow-head"><h3>Step 4 · RRF 融合 (${fusion.length} 条)</h3></div><div class="fusion-list">${fusion.slice(0, 8).map((item, idx) => `<div class="fusion-item"><span class="rank">${idx + 1}</span><div><span class="method-tag">${sourceKind(item)}</span><strong>${escapeHtml(item.title || "")}</strong><div class="law-text">${escapeHtml(clipped(item.text, 180))}</div></div><div class="score">${Number(item.score).toFixed(4)}</div></div>`).join("")}</div>`;
      const maxScore = Math.max(...ranking.map((x) => Number(x.score)), 1);
      document.getElementById("rerankSection").innerHTML = `<div class="flow-head"><h3>Step 5 · 精排 Top ${ranking.length}</h3></div><div class="rerank-list">${ranking.map((item, idx) => `<div class="rerank-item"><div class="rerank-meta"><span class="rank">${idx + 1}</span><span class="method-tag">${sourceKind(item)}</span><div class="score-track"><div class="score-fill" style="width:${Math.max(5, Number(item.score) / maxScore * 100).toFixed(0)}%"></div></div><span class="score">${Number(item.score).toFixed(0)}</span></div><strong>${escapeHtml(item.title || "")}</strong><div class="law-text">${escapeHtml(clipped(item.text, 240))}</div></div>`).join("")}</div>`;
      const online = data.online_verification || { status: "disabled", official_sources: [] };
      document.getElementById("onlineSection").innerHTML = online.status === "disabled"
        ? `<div class="flow-head"><h3>Step 6 · 联网核验（未启用）</h3></div>`
        : `<div class="flow-head"><h3>Step 6 · 联网核验（${escapeHtml(online.status)}）</h3></div><div class="context-box">${escapeHtml(online.summary || "")}</div>${articleChecks(online.article_checks)}`;
      const contexts = data.contexts || [];
      document.getElementById("contextSection").innerHTML = `<div class="flow-head"><h3>Step 7 · 引用上下文 (${contexts.length} 条)</h3></div><div class="evidence-list">${contexts.map((it) => `<article id="source-${Number(it.id)}" class="evidence-card"><h5>[${sourceKind(it)}${Number(it.id)}] ${escapeHtml(it.title || "")}${it.temporal_window ? ` <span class="mini-badge teal">${escapeHtml(it.temporal_window)}</span>` : ""}</h5>${it.amendment_note ? `<p class="note" style="margin:2px 0 6px">${escapeHtml(it.amendment_note)}</p>` : ""}<p>${escapeHtml(it.text || "")}</p></article>`).join("")}</div>`;
      const kinds = sourceTypeMap(contexts);
      document.getElementById("answerSection").innerHTML = `<div class="flow-head"><h3>Step 8 · 受约束法律回答</h3></div>${renderStructuredAnswer(data)}${turnMetaBadges(data)}${temporalAlertBlock(data.law_graph?.temporal, data.temporal_filter)}${deepResearchBlock(data.deep_research)}${evidenceMatrix(data.evidence_matrix, "source", kinds)}${lawGraphBlock(data.law_graph)}${caseAnalysisBlock(data.case_analysis, "source")}`;
      const ev = data.evaluation || { status: "disabled" };
      if (ev.status === "completed") {
        const metrics = Object.entries(ev.scores || {}).map(([k, v]) => `<div class="metric-row"><span>${escapeHtml(k)}</span><div class="metric-track"><div class="metric-fill" style="width:${Math.max(0, Math.min(100, Number(v)))}%"></div></div><strong>${Number(v).toFixed(0)}</strong></div>`).join("");
        document.getElementById("evaluationSection").innerHTML = `<div class="flow-head"><h3>Step 9 · 自动质量评估</h3></div><div class="evaluation-head"><div class="overall-score"><strong>${Number(ev.overall_score || 0).toFixed(0)}</strong><span>综合分</span></div><div class="metric-grid">${metrics}</div></div><div class="qbox">${escapeHtml(ev.summary || "")}</div>`;
      } else {
        document.getElementById("evaluationSection").style.display = "none";
      }
      document.querySelectorAll(".chain-step").forEach((s, i) => s.classList.toggle("done", i < 8 || ev.status === "completed"));
      const t = data.timings_sec || {}, cost = data.cost || {};
      document.getElementById("latency").textContent = `总耗时 ${Number(t.total || 0).toFixed(2)}s · ${Number(cost.total_tokens || 0)} tokens · 估算 ¥${Number(cost.estimated_cny || 0).toFixed(4)}`;
    } catch (error) {
      document.getElementById("chainSummary").innerHTML = `<div class="summary-cell"><div class="eyebrow">失败</div><div class="main">${escapeHtml(error.message)}</div></div>`;
      ["fusionSection", "rerankSection", "onlineSection", "contextSection", "answerSection", "evaluationSection"].forEach((id) => { document.getElementById(id).style.display = "none"; });
      document.getElementById("latency").textContent = "请求失败";
    } finally {
      button.disabled = false;
      button.textContent = "实时运行";
    }
  }

  /* ==================== Lab: A/B Compare & Batch Evaluation ==================== */
  function pipelineConfig(kind, prefix, label) {
    return {
      label,
      use_rewrite: document.getElementById(`${kind}${prefix}Rewrite`).checked,
      multi_query: document.getElementById(`${kind}${prefix}Multi`).checked,
      evidence_guard: document.getElementById(`${kind}${prefix}Guard`).checked,
      include_cases: document.getElementById(`${kind}${prefix}IncludeCases`).checked,
      retrieval_mode: document.getElementById(`${kind}${prefix}Retrieval`).value,
      final_top_k: Number(document.getElementById(`${kind}${prefix}TopK`).value),
      run_evaluation: document.getElementById(`${kind}${prefix}Eval`).checked,
      use_online_search: document.getElementById(`${kind}${prefix}Web`).checked,
      analysis_model: document.getElementById(`${kind}${prefix}Analysis`).value,
      rerank_model: document.getElementById(`${kind}${prefix}Rerank`).value,
      answer_model: document.getElementById(`${kind}${prefix}Answer`).value,
      evaluation_model: document.getElementById(`${kind}${prefix}Evaluation`).value,
      online_search_model: document.getElementById(`${kind}${prefix}Online`).value,
      ...promptConfigFromSelect(`${kind}${prefix}PromptProfile`),
    };
  }

  const formatDelta = (v, suffix = "") => (v == null ? "—" : `${Number(v) > 0 ? "+" : ""}${Number(v).toFixed(suffix === " 秒" ? 2 : 2)}${suffix}`);
  const pct = (v) => (v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
  const scoreFmt = (v) => (v == null ? "—" : Number(v).toFixed(1));

  async function runComparison() {
    const question = document.getElementById("compareInput").value.trim();
    if (!question) return;
    const button = document.getElementById("runCompare");
    button.disabled = true; button.textContent = "运行中…";
    document.getElementById("compareStatus").textContent = "正在顺序执行方案 A 与方案 B…";
    document.getElementById("compareResult").classList.remove("show");
    try {
      const response = await apiFetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, pipeline_a: pipelineConfig("cmp", "A", "方案 A"), pipeline_b: pipelineConfig("cmp", "B", "方案 B") }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "对照实验失败");
      const [runA, runB] = data.runs;
      const c = data.comparison || {};
      const m = (r) => ({ score: r.result?.evaluation?.overall_score, latency: Number(r.result?.timings_sec?.total || 0), tokens: Number(r.result?.cost?.total_tokens || 0) });
      const a = m(runA), b = m(runB);
      document.getElementById("compareResult").innerHTML = `
        <div class="card">
          <h3>实验结论</h3>
          <div class="delta-grid">
            <div class="delta-card"><span>质量变化 B − A</span><strong>${formatDelta(c.quality_delta_b_minus_a, " 分")}</strong></div>
            <div class="delta-card"><span>延迟变化 B − A</span><strong>${formatDelta(c.latency_delta_b_minus_a, " 秒")}</strong></div>
            <div class="delta-card"><span>成本变化 B − A</span><strong>${c.cost_delta_b_minus_a == null ? "—" : `¥${formatDelta(c.cost_delta_b_minus_a)}`}</strong></div>
          </div>
          <div class="attribution">${escapeHtml(c.attribution || "")}</div>
          <table style="margin-top:12px"><tr><th>指标</th><th>${escapeHtml(runA.label)}</th><th>${escapeHtml(runB.label)}</th></tr>
            <tr><td>质量分</td><td>${a.score ?? "—"}</td><td>${b.score ?? "—"}</td></tr>
            <tr><td>总延迟</td><td>${a.latency.toFixed(2)}s</td><td>${b.latency.toFixed(2)}s</td></tr>
            <tr><td>Tokens</td><td>${a.tokens}</td><td>${b.tokens}</td></tr>
          </table>
        </div>
        <div class="compare-answer-grid">
          <div class="compare-answer"><h4>${escapeHtml(runA.label)}</h4><div class="answer-box">${escapeHtml(runA.result?.answer || "")}</div></div>
          <div class="compare-answer"><h4>${escapeHtml(runB.label)}</h4><div class="answer-box">${escapeHtml(runB.result?.answer || "")}</div></div>
        </div>`;
      document.getElementById("compareResult").classList.add("show");
      document.getElementById("compareStatus").textContent = "A/B 对照完成。";
    } catch (error) {
      document.getElementById("compareStatus").textContent = `实验失败：${error.message}`;
    } finally {
      button.disabled = false; button.textContent = "运行 A/B 实验";
    }
  }

  function selectedCaseIds() { return [...document.querySelectorAll(".case-check:checked")].map((n) => n.value); }
  function updateBatchEstimate() {
    const count = selectedCaseIds().length;
    document.getElementById("caseCount").textContent = `${evaluationCases.length} 条样本 · 已选 ${count} 条`;
    document.getElementById("batchEstimate").textContent = count ? `将执行 ${count * 2} 条链路。` : "请至少选择 1 条样本。";
  }
  function renderEvaluationCases(preserve = true) {
    const prev = preserve ? new Set(selectedCaseIds()) : new Set(evaluationCases.slice(0, 5).map((i) => i.id));
    document.getElementById("caseList").innerHTML = evaluationCases.map((item) => `
      <label class="case-row">
        <input class="case-check" type="checkbox" value="${escapeHtml(item.id)}" ${prev.has(item.id) ? "checked" : ""}>
        <span><strong>${escapeHtml(item.question)}</strong><span class="case-meta">${escapeHtml(item.category)} · ${escapeHtml((item.expected_laws || []).join("、") || "无")}</span></span>
        <span class="difficulty">${escapeHtml(item.difficulty)}</span>
        <span class="case-meta">≥${Number(item.quality_threshold || 0).toFixed(0)}</span>
      </label>`).join("") || `<p class="note" style="padding:10px">暂无样本。</p>`;
    document.querySelectorAll(".case-check").forEach((n) => n.addEventListener("change", updateBatchEstimate));
    updateBatchEstimate();
  }
  async function loadEvaluationCases() {
    try {
      const res = await apiFetch("/api/evaluation-cases");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "评测集读取失败");
      const first = evaluationCases.length === 0;
      evaluationCases = data.cases || [];
      renderEvaluationCases(!first);
    } catch (err) {
      document.getElementById("caseList").innerHTML = `<div class="answer-warning">${escapeHtml(err.message)}</div>`;
    }
  }
  async function saveEvaluationCases(cases) {
    const res = await apiFetch("/api/evaluation-cases/import", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cases }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "保存失败");
    evaluationCases = data.cases || [];
    renderEvaluationCases(false);
    return data;
  }
  const statusText = (s) => ({ queued: "排队中", running: "运行中", completed: "已完成", failed: "失败", cancelled: "已取消", cancelling: "取消中", interrupted: "已中断" }[s] || s);

  async function pollBatchExperiment(id) {
    clearTimeout(batchPollTimer);
    try {
      const res = await apiFetch(`/api/batch-experiments/${encodeURIComponent(id)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "读取失败");
      activeBatchId = id;
      const ratio = data.total_cases ? data.completed_cases / data.total_cases : 0;
      document.getElementById("batchProgress").classList.add("show");
      document.getElementById("batchProgressTitle").textContent = `${data.name} · ${statusText(data.status)}`;
      document.getElementById("batchProgressFill").style.width = `${Math.min(100, ratio * 100).toFixed(1)}%`;
      document.getElementById("batchProgressText").textContent = `已完成 ${data.completed_cases} / ${data.total_cases}`;
      document.getElementById("cancelBatch").disabled = !["queued", "running", "cancelling"].includes(data.status);
      if (["queued", "running", "cancelling"].includes(data.status)) {
        batchPollTimer = setTimeout(() => pollBatchExperiment(id), 2500);
      } else {
        renderBatchExperiment(data);
        loadExperimentHistory();
      }
    } catch (err) {
      document.getElementById("batchProgressText").textContent = err.message;
    }
  }

  function renderBatchExperiment(data) {
    const out = document.getElementById("batchResult");
    if (!data.summary) {
      out.innerHTML = `<div class="card"><div class="answer-warning">${escapeHtml(data.error || statusText(data.status))}</div></div>`;
      out.classList.add("show"); return;
    }
    const s = data.summary, a = s.pipeline_a, b = s.pipeline_b;
    const rows = (data.case_results || []).map((item) => {
      if (item.result?.error) return `<tr><td>${escapeHtml(item.question)}</td><td colspan="4" class="fail">${escapeHtml(item.result.error)}</td></tr>`;
      const [rA, rB] = item.result.runs, ba = rA.benchmark || {}, bb = rB.benchmark || {};
      return `<tr><td>${escapeHtml(clipped(item.question, 64))}</td><td class="${ba.passed ? "pass" : "fail"}">${scoreFmt(ba.quality_score)}</td><td class="${bb.passed ? "pass" : "fail"}">${scoreFmt(bb.quality_score)}</td><td>${pct(ba.law_recall)} / ${pct(bb.law_recall)}</td><td>${escapeHtml([...(ba.failures || []), ...(bb.failures || [])].join("；") || "—")}</td></tr>`;
    }).join("");
    out.innerHTML = `<div class="card"><h3>${escapeHtml(data.name)}</h3><div class="attribution" style="margin-top:8px">${escapeHtml(s.attribution)}</div>
      <div class="kpi-grid">
        <div class="kpi"><span>平均质量</span><strong>${scoreFmt(a.average_quality)} → ${scoreFmt(b.average_quality)}</strong></div>
        <div class="kpi"><span>通过率</span><strong>${pct(a.pass_rate)} → ${pct(b.pass_rate)}</strong></div>
        <div class="kpi"><span>平均延迟</span><strong>${Number(a.average_latency_sec).toFixed(1)}s → ${Number(b.average_latency_sec).toFixed(1)}s</strong></div>
        <div class="kpi"><span>估算成本</span><strong>¥${Number(a.total_cost_cny).toFixed(3)} → ¥${Number(b.total_cost_cny).toFixed(3)}</strong></div>
      </div>
      <div class="case-result-table"><table><tr><th>样本</th><th>A</th><th>B</th><th>法源召回</th><th>问题</th></tr>${rows}</table></div></div>`;
    out.classList.add("show");
  }

  async function loadExperimentHistory() {
    try {
      const res = await apiFetch("/api/batch-experiments?limit=25");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "历史读取失败");
      document.getElementById("historyList").innerHTML = (data.experiments || []).map((item) =>
        `<button type="button" class="history-item ${item.id === activeBatchId ? "active" : ""}" data-id="${escapeHtml(item.id)}"><span class="history-top"><span>${escapeHtml(item.name)}</span><span class="status-pill">${escapeHtml(statusText(item.status))}</span></span><span class="case-meta">${item.completed_cases}/${item.total_cases} 条</span></button>`
      ).join("") || `<p class="note">尚无实验记录。</p>`;
    } catch (err) {
      document.getElementById("historyList").innerHTML = `<div class="answer-warning">${escapeHtml(err.message)}</div>`;
    }
  }

  /* ==================== Event Bindings ==================== */
  document.getElementById("chatModeBtn")?.addEventListener("click", () => setMode("chat"));
  document.getElementById("graphModeBtn")?.addEventListener("click", () => setMode("graph"));
  document.getElementById("labModeBtn")?.addEventListener("click", () => setMode("lab"));
  document.getElementById("traceActiveChatInGraphBtn")?.addEventListener("click", () => {
    const userMsgs = (activeChatSession?.messages || [])
      .filter((m) => m.role === "user" && m.content)
      .map((m) => m.content.trim())
      .filter(Boolean);
    const draft = (document.getElementById("chatInput")?.value || "").trim();
    const q = userMsgs.length
      ? userMsgs.slice(-2).join("；")
      : (draft || "深夜盗窃电动车被车主发现后，持刀威胁车主并抢走手机逃跑");
    const pinnedArticles = activeChatSession?.case_memory?.graph_clarification?.pinned_article_ids || [];
    setMode("graph", { skipAutoLoad: true });
    window.GraphExplorerUI?.traceCaseQuery(q, pinnedArticles);
  });

  document.getElementById("newChatSession")?.addEventListener("click", () => createChatSession().catch((e) => alert(e.message)));
  document.getElementById("sendChatMessage")?.addEventListener("click", sendChatMessage);
  document.getElementById("deleteChatSession")?.addEventListener("click", () => deleteChatSession().catch((e) => alert(e.message)));
  document.getElementById("toggleChatMemory")?.addEventListener("click", () => {
    const layout = document.getElementById("chatWorkspaceLayout");
    setDockCollapsed(!layout?.classList.contains("dock-collapsed"));
  });
  document.getElementById("closeCaseDockBtn")?.addEventListener("click", () => setDockCollapsed(true));

  // Composer Advanced Popover toggle + click-outside close
  const advPopover = document.getElementById("chatAdvPopover");
  const advToggleBtn = document.getElementById("toggleChatAdvBtn");
  advToggleBtn?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const isHidden = advPopover.classList.toggle("hidden");
    advToggleBtn.setAttribute("aria-expanded", String(!isHidden));
    advToggleBtn.classList.toggle("active", !isHidden);
  });
  document.getElementById("closeChatAdvBtn")?.addEventListener("click", () => {
    advPopover?.classList.add("hidden");
    advToggleBtn?.setAttribute("aria-expanded", "false");
    advToggleBtn?.classList.remove("active");
  });
  document.addEventListener("click", (ev) => {
    if (advPopover && !advPopover.classList.contains("hidden") && !advPopover.contains(ev.target) && !advToggleBtn?.contains(ev.target)) {
      advPopover.classList.add("hidden");
      advToggleBtn?.setAttribute("aria-expanded", "false");
      advToggleBtn?.classList.remove("active");
    }
  });

  // Preset mode pills (sync checkboxes + top header badge)
  const PRESET_LABELS = { fast: "极速追问", deep: "图谱门控核验", authority: "联网核验" };
  document.querySelectorAll("[data-chat-preset]").forEach((btn) => btn.addEventListener("click", () => {
    const mode = btn.dataset.chatPreset;
    document.querySelectorAll("[data-chat-preset]").forEach((b) => b.classList.toggle("active", b === btn));
    const set = (id, val) => { const el = document.getElementById(id); if (el) el.checked = val; };
    if (mode === "fast") {
      set("chatAutoRoute", true); set("chatLawGraph", true); set("chatDeepResearch", false); set("chatCorrectiveRag", false); set("chatOnline", false); set("chatReview", false);
    } else if (mode === "authority") {
      set("chatAutoRoute", true); set("chatLawGraph", true); set("chatDeepResearch", true); set("chatCorrectiveRag", false); set("chatOnline", true); set("chatReview", true);
    } else {
      set("chatAutoRoute", true); set("chatLawGraph", true); set("chatDeepResearch", true); set("chatCorrectiveRag", false); set("chatOnline", false); set("chatReview", false);
    }
    const badge = document.getElementById("chatActiveModeBadge");
    if (badge) badge.textContent = PRESET_LABELS[mode] || "深度核验";
  }));

  document.getElementById("chatInput")?.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") sendChatMessage();
  });

  document.getElementById("chatMessages")?.addEventListener("click", (ev) => {
    const quick = ev.target.closest("button[data-quick-reply]");
    const input = document.getElementById("chatInput");
    if (quick && input && !input.disabled) {
      const val = String(quick.dataset.quickReply || "").trim();
      if (val) {
        const cur = input.value.trim();
        if (!cur) {
          input.value = val;
        } else if (!cur.includes(val)) {
          const sep = /[：:，,；;]$/.test(cur) ? "" : "；";
          input.value = `${cur}${sep}${val}`;
        }
        quick.classList.add("selected");
        input.focus();
      }
      return;
    }
    const action = ev.target.closest("button[data-intake]");
    if (action && input && !input.disabled && !input.value.trim()) {
      input.value = `补充案情（${action.dataset.intake}）：`;
      input.focus();
    }
  });

  // Citation jump: open parent drawer + target source + highlight pulse
  document.addEventListener("click", (ev) => {
    const link = ev.target.closest("a.citation-chip");
    if (!link) return;
    const target = document.getElementById((link.getAttribute("href") || "").slice(1));
    if (!target) return;
    ev.preventDefault();
    if (target.tagName === "DETAILS") target.open = true;
    let parent = target.parentElement;
    while (parent) {
      if (parent.tagName === "DETAILS") parent.open = true;
      parent = parent.parentElement;
    }
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.remove("cite-pulse");
    void target.offsetWidth;
    target.classList.add("cite-pulse");
    setTimeout(() => target.classList.remove("cite-pulse"), 1800);
  });

  // Right dock tabs & tools
  document.querySelectorAll("[data-wb-tab]").forEach((btn) => btn.addEventListener("click", () => setWorkbenchTab(btn.dataset.wbTab)));

  document.getElementById("calcPrefillFromMemory")?.addEventListener("click", () => {
    const facts = activeChatSession?.case_memory?.entities || {};
    const form = document.getElementById("calcForm");
    const numFrom = (t) => (String(t || "").match(/\d+(?:\.\d+)?/) || [""])[0];
    const dateFrom = (t) => (String(t || "").match(/\d{4}-\d{1,2}-\d{1,2}/) || [""])[0];
    if (form.elements.monthly_wage && facts["月工资"]) form.elements.monthly_wage.value = numFrom(facts["月工资"]);
    if (form.elements.start_date && facts["入职时间"]) form.elements.start_date.value = dateFrom(facts["入职时间"]);
    if (form.elements.end_date && facts["离职时间"]) form.elements.end_date.value = dateFrom(facts["离职时间"]);
    if (form.elements.principal && facts["借款本金"]) form.elements.principal.value = numFrom(facts["借款本金"]);
    document.getElementById("calcStatus").textContent = Object.keys(facts).length ? "已尝试带入本案事实。" : "当前会话暂无案情记忆。";
  });

  document.getElementById("calcForm")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const params = {};
    for (const el of ev.target.elements) {
      if (!el.name) continue;
      if (el.type === "checkbox") params[el.name] = el.checked;
      else if (el.value !== "") params[el.name] = el.type === "number" ? Number(el.value) : el.value;
    }
    document.getElementById("calcStatus").textContent = "测算中…";
    try {
      const res = await apiFetch("/api/calculators/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ calculator_id: activeCalcId, params }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "测算失败");
      document.getElementById("calcStatus").textContent = "测算完成";
      const rows = (data.breakdown || []).map((r) => `<tr><td>${escapeHtml(r.label)}</td><td>${escapeHtml(r.value)}</td></tr>`).join("");
      const warns = (data.warnings || []).map((w) => `<li>${escapeHtml(w)}</li>`).join("");
      document.getElementById("calcResultArea").innerHTML = `<div class="calc-card">
        <h3>${escapeHtml(data.title)}</h3><div class="calc-primary">${escapeHtml(data.primary_result)}</div>
        <p class="note">${escapeHtml(data.summary)}</p><div class="calc-formula">${escapeHtml(data.formula)}</div>
        <table class="calc-table"><tbody>${rows}</tbody></table>
        ${warns ? `<div class="calc-warn"><ul style="padding-left:16px">${warns}</ul></div>` : ""}
        <div style="margin-top:10px"><button type="button" class="secondary-btn" id="sendCalcToChatBtn">带入对话追问</button></div></div>`;
      document.getElementById("sendCalcToChatBtn")?.addEventListener("click", () => {
        sendNoteToChatInput(`按${data.title}测算结果为 ${data.primary_result}（${data.summary}），请结合本案分析主张路径与核心证据。`);
      });
    } catch (err) {
      document.getElementById("calcStatus").textContent = `有误：${err.message}`;
    }
  });

  document.getElementById("evidenceDropzone")?.addEventListener("click", () => document.getElementById("evidenceFileInput").click());
  document.getElementById("evidenceFileInput")?.addEventListener("change", async (ev) => {
    const file = ev.target.files[0]; if (!file) return;
    try { await parseEvidencePayload(file.name, await readFileAsBase64(file)); } finally { ev.target.value = ""; }
  });
  document.getElementById("loadSampleNoticeBtn")?.addEventListener("click", async () => {
    const sample = `解除劳动合同通知书\n劳动者姓名：王测试（身份证号：110101199001011234）\n用人单位：北京星辰示例科技有限公司\n入职时间：2022-03-01\n离职时间：2026-10-15\n月工资：15000 元\n解除原因：公司业务调整单方解除，不予支付经济补偿。`;
    await parseEvidencePayload("解除劳动合同通知书_示例.txt", btoa(unescape(encodeURIComponent(sample))));
  });

  document.getElementById("loadSampleContractBtn")?.addEventListener("click", () => {
    document.getElementById("contractTypeInput").value = "劳动合同";
    document.getElementById("contractTextInput").value = [
      "第一条 合同期限二年，试用期八个月，试用期期间不缴纳社会保险。",
      "第二条 乙方自愿放弃社会保险，由甲方每月发放 500 元补贴代替。",
      "第三条 甲方有权随时单方调岗降薪或无条件解除且不支付任何补偿。",
      "第四条 乙方离职后三年内不得从事相近行业，违约金 500000 元。",
    ].join("\n");
  });
  document.getElementById("uploadContractFileBtn")?.addEventListener("click", () => document.getElementById("contractFileInput").click());
  document.getElementById("contractFileInput")?.addEventListener("change", async (ev) => {
    const file = ev.target.files[0]; if (!file) return;
    try {
      const res = await apiFetch("/api/documents/parse", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename: file.name, content_base64: await readFileAsBase64(file), use_llm: false }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "导入失败");
      document.getElementById("contractTextInput").value = data.text_preview || "";
      document.getElementById("contractReviewStatus").textContent = `已导入 ${file.name}`;
    } catch (err) { document.getElementById("contractReviewStatus").textContent = err.message; }
    finally { ev.target.value = ""; }
  });

  document.getElementById("runContractReviewBtn")?.addEventListener("click", async () => {
    const text = document.getElementById("contractTextInput").value.trim();
    if (text.length < 15) { document.getElementById("contractReviewStatus").textContent = "请先粘贴合同条款。"; return; }
    const btn = document.getElementById("runContractReviewBtn");
    btn.disabled = true; btn.textContent = "体检中…";
    try {
      const res = await apiFetch("/api/contracts/review", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ contract_text: text, contract_type: document.getElementById("contractTypeInput").value.trim(), use_llm: document.getElementById("contractUseLlm").checked, retrieve_laws: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "审阅失败");
      const c = data.risk_counts || {};
      document.getElementById("contractReviewStatus").textContent = `高风险 ${c.high || 0} · 中风险 ${c.medium || 0} · 低风险 ${c.low || 0}`;
      const renderDiff = (toks) => (toks || []).map((t) => t.op === "delete" ? `<span class="diff-del">${escapeHtml(t.text)}</span>` : t.op === "insert" ? `<span class="diff-ins">${escapeHtml(t.text)}</span>` : escapeHtml(t.text)).join("");
      document.getElementById("contractReviewResult").innerHTML = (data.clause_reviews || []).map((rev) => `
        <div class="review-card risk-${escapeHtml(rev.risk_level)}">
          <div style="display:flex;justify-content:space-between;gap:8px"><strong>条款 #${Number(rev.clause_index)} · ${escapeHtml(rev.risk_title)}</strong><span class="mini-badge ${rev.risk_level === "high" ? "warn" : ""}">${rev.risk_level === "high" ? "高风险" : "中风险"}</span></div>
          <p class="note" style="color:var(--text)">${escapeHtml(rev.issue)}</p>
          <div class="diff-box">${renderDiff(rev.diff_tokens)}</div>
        </div>`).join("") || `<p class="note">未检出明显高/中风险条款。</p>`;
    } catch (err) { document.getElementById("contractReviewStatus").textContent = `审阅失败：${err.message}`; }
    finally { btn.disabled = false; btn.textContent = "开始体检"; }
  });

  document.getElementById("previewArtifactBtn")?.addEventListener("click", refreshArtifactPreview);
  document.getElementById("downloadArtifactBtn")?.addEventListener("click", async () => {
    const btn = document.getElementById("downloadArtifactBtn");
    btn.disabled = true; btn.textContent = "导出中…";
    try {
      const res = await apiFetch("/api/artifacts/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(artifactPayload()) });
      if (!res.ok) throw new Error("文书生成失败");
      const blob = await res.blob();
      const tpl = artifactTemplates.find((t) => t.id === activeArtifactId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a"); a.href = url; a.download = tpl?.filename || "legal_artifact.docx";
      document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
      document.getElementById("artifactStatus").textContent = `已导出 ${tpl?.filename || "legal_artifact.docx"}`;
    } catch (err) { document.getElementById("artifactStatus").textContent = `导出失败：${err.message}`; }
    finally { btn.disabled = false; btn.textContent = "导出 .docx"; }
  });

  // Lab controls
  document.getElementById("runDemo")?.addEventListener("click", runInteractive);
  document.getElementById("askInput")?.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runInteractive(); });
  document.querySelectorAll("#singleMode .example-chip").forEach((chip) => chip.addEventListener("click", () => {
    document.getElementById("askInput").value = chip.textContent;
    runInteractive();
  }));
  document.getElementById("runEvaluation")?.addEventListener("change", syncEvaluationModel);
  ["useOnlineSearch", "cmpAWeb", "cmpBWeb"].forEach((id) => document.getElementById(id)?.addEventListener("change", syncOnlineModels));
  ["batchAWeb", "batchBWeb"].forEach((id) => document.getElementById(id)?.addEventListener("change", () => { syncOnlineModels(); updateBatchEstimate(); }));
  ["analysisModel", "rerankModel", "answerModel", "evaluationModel", "onlineModel"].forEach((id) => document.getElementById(id)?.addEventListener("change", () => updateModelHint(id)));
  document.getElementById("runCompare")?.addEventListener("click", runComparison);

  document.getElementById("runBatch")?.addEventListener("click", async () => {
    const caseIds = selectedCaseIds();
    if (!caseIds.length) return;
    const btn = document.getElementById("runBatch");
    btn.disabled = true; btn.textContent = "创建中…";
    try {
      const res = await apiFetch("/api/batch-experiments", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: document.getElementById("batchName").value.trim() || "批量 A/B 实验", case_ids: caseIds, pipeline_a: pipelineConfig("batch", "A", "方案 A"), pipeline_b: pipelineConfig("batch", "B", "方案 B") }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "创建失败");
      activeBatchId = data.id;
      document.getElementById("batchProgress").classList.add("show");
      document.getElementById("batchResult").classList.remove("show");
      await pollBatchExperiment(data.id);
    } catch (err) { document.getElementById("batchEstimate").textContent = err.message; }
    finally { btn.disabled = false; btn.textContent = "开始批量实验"; }
  });
  document.getElementById("refreshHistory")?.addEventListener("click", loadExperimentHistory);
  document.getElementById("historyList")?.addEventListener("click", (ev) => {
    const item = ev.target.closest(".history-item");
    if (item) { activeBatchId = item.dataset.id; pollBatchExperiment(activeBatchId); }
  });
  document.getElementById("selectAllCases")?.addEventListener("click", () => {
    const boxes = [...document.querySelectorAll(".case-check")];
    const should = boxes.some((b) => !b.checked);
    boxes.forEach((b) => { b.checked = should; });
    updateBatchEstimate();
  });
  document.getElementById("selectCoreCases")?.addEventListener("click", () => {
    [...document.querySelectorAll(".case-check")].forEach((b, i) => { b.checked = i < 5; });
    updateBatchEstimate();
  });
  document.getElementById("importCases")?.addEventListener("click", () => document.getElementById("caseFile").click());
  document.getElementById("caseFile")?.addEventListener("change", async (ev) => {
    const file = ev.target.files[0]; if (!file) return;
    try {
      const text = (await file.text()).replace(/^\uFEFF/, "");
      const cases = file.name.toLowerCase().endsWith(".json") ? (Array.isArray(JSON.parse(text)) ? JSON.parse(text) : JSON.parse(text).cases) : [];
      if (cases.length) await saveEvaluationCases(cases);
    } finally { ev.target.value = ""; }
  });
  document.getElementById("addCase")?.addEventListener("click", async () => {
    const q = document.getElementById("newCaseQuestion").value.trim(); if (!q) return;
    await saveEvaluationCases([{ question: q, category: document.getElementById("newCaseCategory").value.trim() || "未分类", expected_laws: document.getElementById("newCaseLaws").value.split(/[、;|]/).map((s) => s.trim()).filter(Boolean), expected_intent: "法律咨询", quality_threshold: 80 }]);
    ["newCaseQuestion", "newCaseCategory", "newCaseLaws"].forEach((id) => { document.getElementById(id).value = ""; });
  });
  document.getElementById("cancelBatch")?.addEventListener("click", async () => {
    if (!activeBatchId) return;
    await apiFetch(`/api/batch-experiments/${encodeURIComponent(activeBatchId)}/cancel`, { method: "POST" });
    pollBatchExperiment(activeBatchId);
  });

  document.getElementById("promptEditorA")?.addEventListener("input", () => { promptProfiles.A[activePromptStage] = document.getElementById("promptEditorA").value; updatePromptStatus("有未保存修改"); });
  document.getElementById("promptEditorB")?.addEventListener("input", () => { promptProfiles.B[activePromptStage] = document.getElementById("promptEditorB").value; updatePromptStatus("有未保存修改"); });
  document.getElementById("resetPromptA")?.addEventListener("click", () => { promptProfiles.A[activePromptStage] = defaultPrompt(activePromptStage); showPromptStage(activePromptStage); });
  document.getElementById("resetPromptB")?.addEventListener("click", () => { promptProfiles.B[activePromptStage] = defaultPrompt(activePromptStage); showPromptStage(activePromptStage); });
  document.getElementById("copyPromptAToB")?.addEventListener("click", () => { flushPromptEditors(); promptProfiles.B[activePromptStage] = promptProfiles.A[activePromptStage]; showPromptStage(activePromptStage); });
  document.getElementById("resetAllPrompts")?.addEventListener("click", () => { promptProfiles = { A: {}, B: {} }; promptEditorsReady = false; localStorage.removeItem(PROMPT_STORAGE_KEY); showPromptStage(activePromptStage); updatePromptStatus("已恢复默认"); });
  document.getElementById("savePrompts")?.addEventListener("click", () => { flushPromptEditors(); localStorage.setItem(PROMPT_STORAGE_KEY, JSON.stringify(promptProfiles)); updatePromptStatus("已保存到本地"); });
  document.getElementById("usePromptsInCompare")?.addEventListener("click", () => {
    flushPromptEditors();
    document.getElementById("cmpAPromptProfile").value = "A";
    document.getElementById("cmpBPromptProfile").value = "B";
    setLabTab("compare");
  });

  document.querySelectorAll("[data-tool-cat]").forEach((btn) => btn.addEventListener("click", () => {
    activeToolCategory = btn.dataset.toolCat;
    renderLegalToolsPanel();
  }));
  document.getElementById("legalToolForm")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const args = {};
    for (const el of ev.target.elements) {
      if (!el.name) continue;
      if (el.value !== "") args[el.name] = el.type === "number" ? Number(el.value) : el.value;
    }
    const st = document.getElementById("legalToolStatus");
    const out = document.getElementById("legalToolResultArea");
    st.textContent = "执行中…";
    try {
      const res = await apiFetch("/api/tools/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tool_name: activeToolId, arguments: args, session_id: activeChatSession?.id || null }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "执行失败");
      st.textContent = `完成 · ${Number(data.elapsed_sec || 0).toFixed(2)}s`;
      if (data.case_memory && activeChatSession) {
        activeChatSession.case_memory = data.case_memory;
        renderCaseFacts(data.case_memory, document.getElementById("chatMemory"));
        syncDockWithSession(data.case_memory);
      }
      out.innerHTML = `<div class="calc-card"><div class="turn-badges"><span class="mini-badge teal">${escapeHtml(activeToolId)}</span><span class="mini-badge">${Number(data.elapsed_sec || 0).toFixed(2)}s</span></div><pre style="white-space:pre-wrap;word-break:break-word;font-size:12px;margin-top:8px;max-height:320px;overflow:auto">${escapeHtml(JSON.stringify(data.result, null, 2))}</pre></div>`;
    } catch (err) { st.textContent = `失败：${err.message}`; }
  });

  /* ==================== Public Cross-View Helpers & Boot ==================== */
  window.LegalApp = {
    openChatWithPrompt(promptText) {
      setMode("chat");
      const input = document.getElementById("chatInput");
      if (input && !input.disabled) {
        input.value = String(promptText || "");
        input.focus();
      }
    },
    traceInGraph(queryText) {
      setMode("graph", { skipAutoLoad: true });
      window.GraphExplorerUI?.traceCaseQuery(queryText);
    },
  };

  setMode("chat");
  checkHealth();
})();
