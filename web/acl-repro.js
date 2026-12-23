/**
 * ACL 2026 LegalGraphRAG Complete Live Replication Studio
 * - Tab 1: Live 3-Agent Pipeline (Ontology -> Researcher -> Auditor[full/soft/none] -> Adjudicator)
 * - Tab 2: Official CAIL 4-Arm Reproduction Benchmark & Hallucination Audit Dashboard
 * - Tab 3: Official CAIL 48-Case Paired Replay Browser (1-click load into live workbench)
 */
(() => {
  "use strict";

  const apiFetch = window.LegalRagApi ? window.LegalRagApi.apiFetch : fetch;

  const SAMPLE_CASES = [
    {
      label: "口语转化型抢劫",
      name: "张某",
      fact_date: "",
      fact: "半夜翻墙进邻居家院子，本来只想顺手偷点现金，结果房主老王突然醒来喊抓贼，张某情急之下顺手抄起院子里的木棍把老王打晕致轻伤二级，随后抢走桌上的手机和3200元现金逃离现场，次日被抓获后如实供述。",
    },
    {
      label: "2019年13岁跨期刑修十一",
      name: "李某",
      fact_date: "2019-06-30",
      fact: "2019年6月，年仅13周岁的未成年人李某因口角持刀故意伤害同村被害人致人死亡。2021年刑法修正案（十一）生效后，司法机关讨论能否依据新修订的刑法第十七条第三款对其追诉刑事责任。",
    },
    {
      label: "2023年民企高管同类营业",
      name: "赵某",
      fact_date: "2023-06-01",
      fact: "2023年6月，某民营科技公司总经理赵某利用职务便利，私下注册壳公司经营与所任职民营企业完全相同的业务并转移客户订单，获利260万元。2024年3月刑法修正案（十二）施行后，公司报案要求追究其刑法第165条非法经营同类营业罪。",
    },
    {
      label: "电信网络诈骗团伙",
      name: "王某",
      fact_date: "",
      fact: "王某伙同他人在出租屋内架设虚拟拨号设备，冒充某知名电商平台客服拨打电话，以商品质量问题需要理赔退款为由，诱骗被害人扫描钓鱼二维码并转走银行卡内资金共计18.6万元，王某分得赃款4万元，案发后退赔部分损失。",
    },
  ];

  const ROUTE_LABELS = {
    community_expansion: "R_com 社区扩展",
    semantic_match: "R_sem 语义直配",
    charge_anchored: "R_chg 罪名锚定",
    lexical_law_fallback: "词法兜底",
  };

  const state = {
    loaded: false,
    subTab: "live",
    overview: null,
    cases: [],
    diffOnly: false,
    searchQ: "",
    activeCaseId: null,
    running: false,
  };

  function esc(val) {
    return String(val ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
  }

  function fmtTerm(termObj) {
    if (!termObj) return "—";
    if (termObj.death_penalty) return "死刑";
    if (termObj.life_imprisonment || termObj.life_penalty) return "无期徒刑";
    const m = Number(termObj.imprisonment || 0);
    if (!m) return "0 个月 / 免刑或无罪";
    if (m >= 12 && m % 12 === 0) return `${m} 个月（${m / 12} 年）`;
    return `${m} 个月`;
  }

  function setSubTab(tab) {
    state.subTab = ["live", "benchmark", "cases"].includes(tab) ? tab : "live";
    document.querySelectorAll("[data-acl-tab]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.aclTab === state.subTab);
    });
    ["live", "benchmark", "cases"].forEach((name) => {
      const id = "aclPanel" + name[0].toUpperCase() + name.slice(1);
      document.getElementById(id)?.classList.toggle("hidden", name !== state.subTab);
    });
  }

  function renderSampleChips() {
    const box = document.getElementById("aclSampleChips");
    if (!box) return;
    box.innerHTML = SAMPLE_CASES.map(
      (s, i) => `<button type="button" class="example-chip" data-acl-sample="${i}">${esc(s.label)}</button>`
    ).join("");
    box.querySelectorAll("[data-acl-sample]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = SAMPLE_CASES[Number(btn.dataset.aclSample)];
        if (!s) return;
        state.activeCaseId = null;
        document.getElementById("aclDefName").value = s.name;
        document.getElementById("aclFactInput").value = s.fact;
        const fd = document.getElementById("aclFactDate");
        if (fd) fd.value = s.fact_date || "";
        const gtHint = document.getElementById("aclLoadedCaseHint");
        if (gtHint) gtHint.textContent = `已载入示例：${s.label}`;
      });
    });
  }

  function renderOverview() {
    const ov = state.overview;
    if (!ov) return;
    const gs = ov.graph_stats || {};
    const nt = gs.node_types || {};
    const repro = ov.reproduction || {};
    const arms = repro.arms || {};
    const full = arms.legalgraphrag_full || {};
    const wo = arms.legalgraphrag_wo_auditor || {};
    const naive = arms.naive_rag || {};
    const rt = ov.runtime || {};

    const runtimeBadge = document.getElementById("aclRuntimeBadge");
    if (runtimeBadge) {
      const isVec = rt.backend_mode === "hierargraph_pkl_vector";
      runtimeBadge.textContent = isVec
        ? `原版 HierarGraph 向量图谱就绪 · ${Number(gs.total_nodes || 15196).toLocaleString()} 节点 / ${Number(gs.total_edges || 73349).toLocaleString()} 边`
        : `轻量法条模式（${esc(rt.backend_mode || "fallback")}）`;
    }

    const kpiBox = document.getElementById("aclBenchmarkKpis");
    if (kpiBox) {
      const lawDelta = (Number(full.law_article_accuracy || 0) - Number(naive.law_article_accuracy || 0)).toFixed(1);
      const maeDelta = (Number(naive.term_mae_months || 0) - Number(full.term_mae_months || 0)).toFixed(1);
      kpiBox.innerHTML = `
        <div class="acl-kpi"><small>HierarGraph 完整规模</small><strong>${Number(gs.total_nodes || 15196).toLocaleString()}</strong><span>节点 · ${Number(gs.total_edges || 73349).toLocaleString()} 边 · ${Number(nt.Cluster || 61)} 社区</span></div>
        <div class="acl-kpi"><small>法条预测 ACC（CAIL 79被告）</small><strong>${Number(full.law_article_accuracy || 0).toFixed(1)}%</strong><span>比 Naive RAG 高 +${lawDelta}%</span></div>
        <div class="acl-kpi"><small>刑期预测 MAE</small><strong>${Number(full.term_mae_months || 0).toFixed(1)} 月</strong><span>比 Naive RAG 误差降 ${maeDelta} 月</span></div>
        <div class="acl-kpi"><small>脱离上下文引用幻觉</small><strong>${Number(wo.out_of_context_cite_pct || 0).toFixed(1)}% / ${Number(full.out_of_context_cite_pct || 0).toFixed(1)}%</strong><span>Naive RAG 高达 ${Number(naive.out_of_context_cite_pct || 0).toFixed(1)}% · Fig6 口径 ${Number(full.untraceable_correct_pct || 0).toFixed(1)}%</span></div>
      `;
    }

    const tblBox = document.getElementById("aclBenchmarkTable");
    if (tblBox) {
      const rows = [
        ["Arm 1 · Direct LLM（无 RAG 裸问）", arms.direct_llm],
        ["Arm 2 · Naive RAG（扁平向量检索）", arms.naive_rag],
        ["Arm 3 · LegalGraphRAG（w/o Auditor）", arms.legalgraphrag_wo_auditor],
        ["Arm 4 · LegalGraphRAG Full（论文原版）", arms.legalgraphrag_full],
      ];
      tblBox.innerHTML = `<table class="matrix-table">
        <thead><tr>
          <th>评测臂（官方 CAIL 48 案 / 79 被告人）</th>
          <th>罪名 ACC</th><th>罪名 F1</th><th>法条 ACC</th><th>法条 F1</th><th>刑期 MAE (月)</th><th>脱离上下文引用幻觉</th><th>论文 Fig 6 无据猜对</th>
        </tr></thead>
        <tbody>${rows
          .map(([label, m], idx) => {
            if (!m) return "";
            const hi = idx >= 2 ? ' style="background:rgba(15,118,110,0.04)"' : "";
            return `<tr${hi}>
              <td><strong>${esc(label)}</strong></td>
              <td>${Number(m.charge_accuracy || 0).toFixed(1)}%</td>
              <td>${Number(m.charge_micro_f1 || 0).toFixed(1)}%</td>
              <td><strong>${Number(m.law_article_accuracy || 0).toFixed(1)}%</strong></td>
              <td>${Number(m.law_article_micro_f1 || 0).toFixed(1)}%</td>
              <td>${Number(m.term_mae_months || 0).toFixed(2)}</td>
              <td><span class="mini-badge ${Number(m.out_of_context_cite_pct) <= 6 ? "teal" : "warn"}">${Number(m.out_of_context_cite_pct || 0).toFixed(1)}%</span></td>
              <td>${Number(m.untraceable_correct_pct || 0).toFixed(1)}%</td>
            </tr>`;
          })
          .join("")}</tbody>
      </table>`;
    }

    const partBox = document.getElementById("aclPartBreakdown");
    if (partBox) {
      const parts = Object.keys((full.by_part) || {});
      if (parts.length) {
        partBox.innerHTML = `<table class="matrix-table">
          <thead><tr>
            <th>刑法分则四大类</th>
            <th>Naive RAG 法条 ACC</th><th>w/o Auditor 法条 ACC</th><th>Full 法条 ACC</th><th>Auditor 增益</th>
            <th>w/o Auditor 刑期 MAE</th><th>Full 刑期 MAE</th>
          </tr></thead>
          <tbody>${parts
            .map((p) => {
              const pn = (naive.by_part || {})[p] || {};
              const pw = (wo.by_part || {})[p] || {};
              const pf = (full.by_part || {})[p] || {};
              const nLaw = Number(pn.law_article_accuracy || 0) * 100;
              const wLaw = Number(pw.law_article_accuracy || 0) * 100;
              const fLaw = Number(pf.law_article_accuracy || 0) * 100;
              const delta = fLaw - wLaw;
              return `<tr>
                <td><strong>${esc(p)}</strong></td>
                <td>${nLaw.toFixed(1)}%</td>
                <td>${wLaw.toFixed(1)}%</td>
                <td><strong>${fLaw.toFixed(1)}%</strong></td>
                <td><span class="mini-badge ${delta > 0 ? "teal" : ""}">${delta >= 0 ? "+" : ""}${delta.toFixed(1)}%</span></td>
                <td>${Number(pw.term_mae || 0).toFixed(1)} 月</td>
                <td><strong>${Number(pf.term_mae || 0).toFixed(1)} 月</strong></td>
              </tr>`;
            })
            .join("")}</tbody>
        </table>`;
      }
    }
  }

  function renderCasesList() {
    const box = document.getElementById("aclCasesList");
    if (!box) return;
    let items = state.cases || [];
    if (state.diffOnly) items = items.filter((c) => c.has_auditor_diff);
    const q = state.searchQ.trim().toLowerCase();
    if (q) {
      items = items.filter(
        (c) =>
          c.case_id.toLowerCase().includes(q) ||
          (c.gold_charges || []).join(" ").toLowerCase().includes(q) ||
          (c.fact || "").toLowerCase().includes(q)
      );
    }
    const cntEl = document.getElementById("aclCasesCount");
    if (cntEl) cntEl.textContent = `显示 ${items.length} / ${state.cases.length} 案`;

    if (!items.length) {
      box.innerHTML = `<p class="note">未匹配到官方 CAIL 案例。</p>`;
      return;
    }

    box.innerHTML = items
      .map((c) => {
        const f0 = (c.arms?.legalgraphrag_full || [])[0];
        const w0 = (c.arms?.legalgraphrag_wo_auditor || [])[0];
        const n0 = (c.arms?.naive_rag || [])[0];
        const fmtArm = (label, d) => {
          if (!d) return "";
          const badge = d.law_exact ? "teal" : d.charge_exact ? "" : "warn";
          return `<div class="acl-arm-mini">
            <span class="mini-badge ${badge}">${esc(label)}</span>
            <span>罪名：<strong>${esc((d.pred_charges || []).join("、") || "—")}</strong></span>
            <span>法条：${esc((d.pred_laws || []).map((x) => `第${x}条`).join("、") || "—")}</span>
            ${d.pruned_laws?.length ? `<span class="note">Auditor 剪除：${esc(d.pruned_laws.map((x) => `第${x}条`).join("、"))}</span>` : ""}
          </div>`;
        };
        return `<article class="acl-case-card">
          <div class="acl-case-head">
            <div>
              <strong>官方 CAIL #${esc(c.case_id)}</strong>
              <span class="mini-badge teal">标准罪名：${esc((c.gold_charges || []).join("、"))}</span>
              <span class="mini-badge">标准法条：${esc((c.gold_laws || []).map((x) => `第${x}条`).join("、"))}</span>
              ${c.has_auditor_diff ? '<span class="mini-badge warn">Auditor 产生差异</span>' : ""}
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <button type="button" class="secondary-btn" data-acl-load-case="${esc(c.case_id)}" style="height:28px;padding:0 10px;font-size:12px">带入实时工作台</button>
              <button type="button" class="secondary-btn" data-acl-jump-graph="${esc(c.case_id)}" style="height:28px;padding:0 10px;font-size:12px">图谱回放 →</button>
            </div>
          </div>
          <p class="note" style="margin:6px 0 8px;line-height:1.55">${esc(c.fact_preview)}…</p>
          <div class="acl-arm-grid">
            ${fmtArm("Naive RAG", n0)}
            ${fmtArm("w/o Auditor", w0)}
            ${fmtArm("Full Auditor", f0)}
          </div>
        </article>`;
      })
      .join("");

    box.querySelectorAll("[data-acl-load-case]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.aclLoadCase;
        const found = state.cases.find((x) => x.case_id === cid);
        if (!found) return;
        state.activeCaseId = cid;
        document.getElementById("aclDefName").value = (found.defendants || [])[0] || "被告人";
        document.getElementById("aclFactInput").value = found.fact;
        const fd = document.getElementById("aclFactDate");
        if (fd) fd.value = "";
        const hint = document.getElementById("aclLoadedCaseHint");
        if (hint) {
          hint.textContent = `已载入官方 CAIL #${cid}（标准答案：${(found.gold_charges || []).join("、")} / ${(found.gold_laws || []).map((x) => `第${x}条`).join("、")} / ${found.gold_term_months}个月）`;
        }
        setSubTab("live");
      });
    });

    box.querySelectorAll("[data-acl-jump-graph]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.aclJumpGraph;
        document.getElementById("graphModeBtn")?.click();
        setTimeout(() => {
          if (window.GraphExplorerUI && window.GraphExplorerUI.inspectReproCase) {
            window.GraphExplorerUI.inspectReproCase(cid);
          }
        }, 250);
      });
    });
  }

  function renderSingleRun(data) {
    const f = data.ontology_features || {};
    const res = data.researcher || {};
    const aud = data.auditor || {};
    const adj = data.adjudicator || {};
    const faith = data.faithfulness || {};
    const gt = data.ground_truth_comparison;
    const met = data.metrics || {};
    const t = met.timings_sec || {};
    const tc = data.temporal_criminal || {};

    const dimCard = (title, arr) =>
      `<div class="acl-dim-card"><strong>${esc(title)}</strong><div class="turn-badges" style="margin-top:4px">${
        (arr || []).length ? arr.map((x) => `<span class="mini-badge">${esc(x)}</span>`).join("") : '<span class="note">无显式特征</span>'
      }</div></div>`;

    const temporalHtml = tc.active
      ? `<div class="temporal-filter-card" style="margin-top:10px">
          <div class="temporal-alert-head">
            <span class="mini-badge teal">刑法修正案日期硬过滤已触发</span>
            <strong>案发日期 ${esc(tc.fact_date || "")} · 遵循刑法第 12 条从旧兼从轻</strong>
          </div>
          ${(tc.hits || []).map((h) => `<p style="margin:4px 0"><strong>[${esc(h.valid_from)} ~ ${esc(h.valid_to || "现行")}] ${esc(h.title)}</strong>：${esc((h.text || "").slice(0, 180))}</p>`).join("")}
          ${(tc.blocked || []).length ? `<p class="note">检索前硬拦截未来刑法修正案：${tc.blocked.map((b) => esc(b.title)).join("；")}</p>` : ""}
        </div>`
      : "";

    const clustersHtml = (res.clusters || [])
      .map(
        (cl) => `<div class="acl-sub-item">
          <div><span class="mini-badge teal">社区 #${esc(cl.communityId)}</span> <span class="note">${Number(cl.member_count || 0)} 案 · 相似度 ${Number(cl.similarity || 0).toFixed(3)}</span></div>
          <p class="note" style="margin:4px 0 0">${esc((cl.summary || "").slice(0, 180))}</p>
        </div>`
      )
      .join("") || '<p class="note">未启用或未命中社区簇。</p>';

    const casesHtml = (res.cases || [])
      .map(
        (cs) => `<div class="acl-sub-item">
          <div><strong>历史判例 #${esc(cs.caseId)}</strong> ${(cs.routes || []).map((r) => `<span class="mini-badge">${esc(ROUTE_LABELS[r] || r)}</span>`).join(" ")}</div>
          <p class="note" style="margin:3px 0 0">原判罪名：<strong>${esc((cs.crime || []).join("、") || "—")}</strong> · 适用法条：${esc((cs.law || []).map((x) => `第${x}条`).join("、") || "—")}</p>
          <p class="note" style="margin:2px 0 0">${esc((cs.description || "").slice(0, 140))}</p>
        </div>`
      )
      .join("") || '<p class="note">未命中历史相似案例。</p>';

    const auditHtml = (aud.records || [])
      .map((rec) => {
        const cls = rec.status === "pruned" || rec.status === "inapplicable" ? "warn" : "teal";
        const tag =
          rec.status === "verified" || rec.status === "applicable"
            ? "✓ 放行"
            : rec.status === "pruned" || rec.status === "inapplicable"
              ? "✗ 剪除"
              : rec.status === "bypassed"
                ? "跳过核验"
                : rec.status === "floor_retained"
                  ? "保底保留"
                  : "存疑保留";
        const checks = (rec.checklist || [])
          .map((ck) => {
            const sym = ck.satisfied === true ? "✅" : ck.satisfied === false ? "❌" : "⚪";
            return `<li>${sym} <strong>${esc(ck.element)}</strong>${ck.reason ? ` <span class="note">— ${esc(ck.reason)}</span>` : ""}</li>`;
          })
          .join("");
        return `<details class="acl-audit-card ${rec.applicable ? "pass" : "pruned"}" ${rec.applicable ? "open" : ""}>
          <summary>
            <span class="mini-badge ${cls}">${tag}</span>
            <strong>刑法第 ${Number(rec.entry || 0)} 条</strong>
            <span class="note">（${esc((rec.crimes || []).join("、"))}）</span>
          </summary>
          <p class="note" style="margin:6px 0">${esc(rec.reason || "")}</p>
          ${checks ? `<ul class="acl-checklist">${checks}</ul>` : ""}
        </details>`;
      })
      .join("") || '<p class="note">无候选法条。</p>';

    const gtHtml = gt
      ? `<div class="acl-gt-box">
          <strong>官方 CAIL #${esc(gt.case_id)} 标准答案核对：</strong>
          <span class="mini-badge ${gt.charge_exact_match ? "teal" : "warn"}">罪名${gt.charge_exact_match ? "完全一致 ✓" : "有偏差"}（标准：${esc((gt.gold_charges || []).join("、"))}）</span>
          <span class="mini-badge ${gt.law_exact_match ? "teal" : "warn"}">法条${gt.law_exact_match ? "完全一致 ✓" : "有偏差"}（标准：${esc((gt.gold_laws || []).map((x) => `第${x}条`).join("、"))}）</span>
          <span class="mini-badge">刑期标准 ${Number(gt.gold_term_months || 0)} 个月（误差 ${Number(gt.term_abs_err_months || 0)} 月）</span>
        </div>`
      : "";

    const firstLawEntry = (adj.law_entries || [])[0] || (aud.verified_entries || [])[0] || "";

    return `
      <div class="acl-stage-card acl-verdict-hero">
        <div class="acl-stage-head">
          <div>
            <span class="mini-badge teal">Step 3 · Adjudicator 最终刑事裁判预测</span>
            <span class="mini-badge">${esc(data.config?.model || "")} · ${Number(met.llm_calls || 0)} 次 LLM · ${Number(t.total || 0).toFixed(2)}s</span>
            <span class="mini-badge ${faith.grounded ? "teal" : "warn"}">${
              faith.grounded
                ? "证据忠实度 100%（0 越权引用）"
                : `越权脱离上下文条号：${(faith.out_of_context_entries || []).map((x) => `第${x}条`).join("、")}`
            }</span>
          </div>
          ${firstLawEntry ? `<button type="button" class="secondary-btn" id="aclJumpLawGraphBtn" data-law-entry="${esc(firstLawEntry)}" style="height:28px;padding:0 10px;font-size:12px">在图谱画布查看第 ${esc(firstLawEntry)} 条子图 →</button>` : ""}
        </div>
        <div class="acl-verdict-grid">
          <div class="acl-verdict-cell"><small>预测罪名</small><strong>${esc((adj.charge_name || []).join("、"))}</strong></div>
          <div class="acl-verdict-cell"><small>适用刑法条文</small><strong>${esc((adj.law_article || []).join("、") || "—")}</strong></div>
          <div class="acl-verdict-cell"><small>预估刑期</small><strong>${esc(fmtTerm(adj.term_of_imprisonment))}</strong></div>
        </div>
        ${adj.reasoning ? `<p class="acl-reasoning">${esc(adj.reasoning)}</p>` : ""}
        ${gtHtml}
        ${temporalHtml}
      </div>

      <div class="acl-stage-card">
        <div class="acl-stage-head">
          <strong>Step 0 · 四维法学本体特征提纯（${Number(t.ontology_alignment || 0).toFixed(2)}s）</strong>
          <span class="note">把口语案情洗成标准检索特征，去除无关干扰词</span>
        </div>
        <div class="acl-dim-grid">
          ${dimCard("① 被告人属性", f.defendant_info)}
          ${dimCard("② 犯罪行为与手段", f.criminal_acts)}
          ${dimCard("③ 被害人 / 财物特征", f.victim_property_details)}
          ${dimCard("④ 主观意图与悔罪", f.intent_remorse)}
        </div>
      </div>

      <div class="acl-stage-card">
        <div class="acl-stage-head">
          <strong>Step 1 · Researcher 三路分层召回（${Number(t.researcher || 0).toFixed(2)}s）</strong>
          <span class="note">R_com 社区(${(res.clusters || []).length}) ∪ R_sem 类案(${(res.cases || []).length}) ∪ R_chg 预判罪名(${esc((res.predicted_anchor_charges || []).join("、") || "关")}) → 候选刑法 ${(res.candidate_laws || []).length} 条</span>
        </div>
        <div class="acl-two-col">
          <div><h4 style="font-size:12.5px;margin:0 0 6px">命中社区大类（由粗到细）</h4>${clustersHtml}</div>
          <div><h4 style="font-size:12.5px;margin:0 0 6px">相似历史判例（故事翻译桥）</h4>${casesHtml}</div>
        </div>
      </div>

      <div class="acl-stage-card">
        <div class="acl-stage-head">
          <strong>Step 2 · Auditor Rule-Layer 构成要件核验（模式：${esc(aud.mode)} · ${Number(t.auditor || 0).toFixed(2)}s）</strong>
          <span class="note">放行 ${(aud.verified_entries || []).length} 条 · 剪除 ${(aud.pruned_entries || []).length} 条${aud.overpruned_empty ? " · ⚠️ 出现全剪空过度裁剪" : ""}</span>
        </div>
        <div class="acl-audit-list">${auditHtml}</div>
      </div>
    `;
  }

  function renderCompareRun(payload) {
    const wo = payload.without_auditor || {};
    const wi = payload.with_auditor || {};
    const modeLabel = payload.compare_mode === "full" ? "Full 原论文硬删 Auditor" : "Soft 轻量单次批审 Auditor";
    const card = (title, d) => {
      const adj = d.adjudicator || {};
      const aud = d.auditor || {};
      const faith = d.faithfulness || {};
      const met = d.metrics || {};
      return `<div class="acl-stage-card">
        <div class="acl-stage-head">
          <strong>${esc(title)}</strong>
          <span class="mini-badge">${Number(met.llm_calls || 0)} 次 LLM · ${Number(met.timings_sec?.total || 0).toFixed(2)}s</span>
        </div>
        <div class="acl-verdict-grid">
          <div class="acl-verdict-cell"><small>预测罪名</small><strong>${esc((adj.charge_name || []).join("、"))}</strong></div>
          <div class="acl-verdict-cell"><small>适用法条</small><strong>${esc((adj.law_article || []).join("、") || "—")}</strong></div>
          <div class="acl-verdict-cell"><small>预估刑期</small><strong>${esc(fmtTerm(adj.term_of_imprisonment))}</strong></div>
        </div>
        <p class="note" style="margin:8px 0">放行法条：${esc((aud.verified_entries || []).map((x) => `第${x}条`).join("、") || "空")} ｜ 剪除法条：${esc((aud.pruned_entries || []).map((x) => `第${x}条`).join("、") || "无")} ｜ 忠实度：<strong>${faith.grounded ? "100% 忠实 ✓" : "越权引用 ⚠️"}</strong></p>
        <p class="acl-reasoning">${esc(adj.reasoning || "")}</p>
      </div>`;
    };
    return `<div class="acl-two-col">${card("对照组 A · w/o Auditor（关闭核验）", wo)}${card(`实验组 B · ${modeLabel}`, wi)}</div>`;
  }

  async function runAnalyze() {
    if (state.running) return;
    const fact = (document.getElementById("aclFactInput")?.value || "").trim();
    if (fact.length < 10) {
      alert("请输入至少 10 字的刑事案情描述。");
      return;
    }
    state.running = true;
    const btn = document.getElementById("runAclAnalyzeBtn");
    const cmpBtn = document.getElementById("runAclCompareBtn");
    const st = document.getElementById("aclRunStatus");
    const out = document.getElementById("aclLiveResult");
    if (btn) btn.disabled = true;
    if (cmpBtn) cmpBtn.disabled = true;
    if (st) st.textContent = "正在执行 ACL 2026 三智能体流水线（特征提纯 → 三路召回 → Auditor 核验 → Adjudicator 判决）…";
    if (out) out.innerHTML = `<div class="acl-stage-card"><p class="note">正在调用 HierarGraph 与大模型推理，Full Auditor 逐项核验通常耗时 8–20 秒（Soft-Auditor 约 4–8 秒）…</p></div>`;

    try {
      const resp = await apiFetch("/api/acl/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fact,
          defendant_name: (document.getElementById("aclDefName")?.value || "被告人").trim() || "被告人",
          auditor_mode: document.getElementById("aclAuditorMode")?.value || "soft",
          use_community: document.getElementById("aclUseCommunity")?.checked !== false,
          use_semantic: document.getElementById("aclUseSemantic")?.checked !== false,
          use_charge_anchor: document.getElementById("aclUseChargeAnchor")?.checked !== false,
          enable_temporal_filter: document.getElementById("aclUseTemporal")?.checked !== false,
          fact_date: (document.getElementById("aclFactDate")?.value || "").trim() || null,
          case_id: state.activeCaseId,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "推理失败");
      if (out) {
        out.innerHTML = renderSingleRun(data);
        document.getElementById("aclJumpLawGraphBtn")?.addEventListener("click", (ev) => {
          const entry = ev.currentTarget.dataset.lawEntry;
          document.getElementById("graphModeBtn")?.click();
          setTimeout(() => {
            const inp = document.getElementById("gxSearchInput");
            if (inp) {
              inp.value = `第${entry}条`;
              document.getElementById("gxSearchBtn")?.click();
            }
          }, 250);
        });
      }
      if (st) st.textContent = `完成 · ${Number(data.metrics?.llm_calls || 0)} 次 LLM · 总耗时 ${Number(data.metrics?.timings_sec?.total || 0).toFixed(2)}s`;
    } catch (err) {
      if (out) out.innerHTML = `<div class="answer-warning">${esc(err.message)}</div>`;
      if (st) st.textContent = "执行失败";
    } finally {
      state.running = false;
      if (btn) btn.disabled = false;
      if (cmpBtn) cmpBtn.disabled = false;
    }
  }

  async function runCompareAuditor() {
    if (state.running) return;
    const fact = (document.getElementById("aclFactInput")?.value || "").trim();
    if (fact.length < 10) {
      alert("请输入至少 10 字的刑事案情描述。");
      return;
    }
    state.running = true;
    const btn = document.getElementById("runAclAnalyzeBtn");
    const cmpBtn = document.getElementById("runAclCompareBtn");
    const st = document.getElementById("aclRunStatus");
    const out = document.getElementById("aclLiveResult");
    const modeSel = document.getElementById("aclAuditorMode")?.value || "soft";
    const compareMode = modeSel === "full" ? "full" : "soft";
    if (btn) btn.disabled = true;
    if (cmpBtn) cmpBtn.disabled = true;
    if (st) st.textContent = `正在同案并发对比：w/o Auditor vs ${compareMode === "full" ? "Full 原版 Auditor" : "Soft 批审 Auditor"}…`;
    if (out) out.innerHTML = `<div class="acl-stage-card"><p class="note">正在并发执行两臂对比推理，请稍候…</p></div>`;

    try {
      const resp = await apiFetch("/api/acl/compare-auditor", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fact,
          defendant_name: (document.getElementById("aclDefName")?.value || "被告人").trim() || "被告人",
          compare_mode: compareMode,
          enable_temporal_filter: document.getElementById("aclUseTemporal")?.checked !== false,
          fact_date: (document.getElementById("aclFactDate")?.value || "").trim() || null,
          case_id: state.activeCaseId,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "对比失败");
      if (out) out.innerHTML = renderCompareRun(data);
      if (st) st.textContent = "同案对比完成";
    } catch (err) {
      if (out) out.innerHTML = `<div class="answer-warning">${esc(err.message)}</div>`;
      if (st) st.textContent = "对比失败";
    } finally {
      state.running = false;
      if (btn) btn.disabled = false;
      if (cmpBtn) cmpBtn.disabled = false;
    }
  }

  function bindEvents() {
    document.querySelectorAll("[data-acl-tab]").forEach((btn) => {
      btn.addEventListener("click", () => setSubTab(btn.dataset.aclTab));
    });
    document.getElementById("runAclAnalyzeBtn")?.addEventListener("click", runAnalyze);
    document.getElementById("runAclCompareBtn")?.addEventListener("click", runCompareAuditor);
    document.getElementById("aclCasesDiffOnly")?.addEventListener("change", (ev) => {
      state.diffOnly = Boolean(ev.target.checked);
      renderCasesList();
    });
    document.getElementById("aclCasesSearch")?.addEventListener("input", (ev) => {
      state.searchQ = String(ev.target.value || "");
      renderCasesList();
    });
  }

  async function load() {
    if (!state.loaded) {
      state.loaded = true;
      renderSampleChips();
      bindEvents();
      const inp = document.getElementById("aclFactInput");
      if (inp && !inp.value.trim()) {
        inp.value = SAMPLE_CASES[0].fact;
        document.getElementById("aclDefName").value = SAMPLE_CASES[0].name;
      }
    }
    try {
      const [ovRes, csRes] = await Promise.all([apiFetch("/api/acl/overview"), apiFetch("/api/acl/cases")]);
      if (ovRes.ok) {
        state.overview = await ovRes.json();
        renderOverview();
      }
      if (csRes.ok) {
        const csData = await csRes.json();
        state.cases = csData.cases || [];
        renderCasesList();
      }
    } catch (err) {
      const rt = document.getElementById("aclRuntimeBadge");
      if (rt) rt.textContent = `加载 ACL 数据失败：${err.message}`;
    }
  }

  window.ACLReproStudio = { load, setSubTab };
})();
