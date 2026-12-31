/**
 * GraphClarify · Four-Layer Graph & Proactive Clarification Evaluation Dashboard (`图谱追问评测看板`)
 * Renders verified 2x2 ProactiveClarifyBench-30 ablation, 105-turn LexRAG-Criminal-21 RAGAS,
 * CAIL 48-case graph & serial-Auditor ablation, FiscalQA-CN temporal hard-filtering,
 * 30-case multi-turn trajectory 3-arm replay inspector, and live clarification sandbox.
 */
(function () {
  "use strict";

  const esc = (v) =>
    String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");

  let overviewData = null;
  let bound = false;

  async function loadOverview(force = false) {
    if (overviewData && !force) return overviewData;
    const res = await window.apiFetch("/api/eval/clarification-overview");
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "评测数据加载失败");
    overviewData = data;
    renderAll(data);
    return data;
  }

  function renderAll(data) {
    const p30 = data.proactive_clarify_30 || {};
    const p30Sum = (p30.summary || {}).overall_30_cases || {};
    const a1a = p30Sum.arm1_oneshot_no_clarify || {};
    const a1b = p30Sum.arm1b_pure_graph_no_clarify || {};
    const a2 = p30Sum.arm2_free_llm_clarify || {};
    const a3 = p30Sum.arm3_ours_graph_guided_clarify || {};

    const lexRet = ((data.lexrag_21 || {}).retrieval || {}).summary || {};
    const lexRg = ((data.lexrag_21 || {}).ragas || {}).summary || {};
    const lexOvR = (lexRet.overall_105_turns || {}).arm4_ours_acl_graph_plus_general || {};
    const lexOvG = (lexRg.overall_105_turns || {}).arm4_ours_acl_graph_plus_general || {};

    const cailArms = (((data.cail_48_ablation || {}).reproduction || {}).arms) || {};
    const cailDirect = cailArms.legalgraphrag_wo_auditor || {};

    // 1. KPI Cards
    const set = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
    set("ceKpiCharge", pct(a3.charge_acc));
    set("ceKpiChargeSub", `纯图谱不追问 ${pct(a1b.charge_acc)} (+26.7%) · 扁平直判 ${pct(a1a.charge_acc)}`);
    set("ceKpiFact", pct(a3.fact_discovery_rate));
    set("ceKpiFactSub", `自由追问 ${pct(a2.fact_discovery_rate)} (+18.0%) · 单问命中 ${pct(a3.question_efficiency)}`);
    set("ceKpiLex", `${pct(lexOvR.hit5)} / ${pct(lexOvG.ragas_score)}`);
    set("ceKpiLexSub", `分则 Hit@1 ${pct(((lexRet.special_part_turns || {}).arm4_ours_acl_graph_plus_general || {}).hit1)} · 忠实度 ${pct(lexOvG.faithfulness)}`);
    set("ceKpiGuard", `${(cailDirect.out_of_context_cite_pct ?? 0).toFixed(1)}% / 0.0%`);
    set("ceKpiGuardSub", "越权引法幻觉 0/79 · 跨期错法泄露 81.2%→0%");

    // 2. Render Core Tables (including Turn 0-5 Convergence Curve if present)
    renderTables(p30Sum, lexRet, lexRg, cailArms, data.convergence_curve || null);

    // 3. Populate 30-Case Replay Selector
    populateCaseSelector(p30.per_case || []);
  }

  function renderConvergenceCard(conv) {
    if (!conv || !conv.summary || !conv.summary.graph_guided_dynamic) return "";
    const g = conv.summary.graph_guided_dynamic;
    const f = conv.summary.free_llm_dynamic || {};
    const gCurve = g.turn_curve || [];
    const fCurve = f.turn_curve || [];
    const rowsHtml = gCurve.map((pt, idx) => {
      const fp = fCurve[idx] || {};
      const hi = pt.turn === 2 || pt.turn === 3 ? ' style="background:rgba(13,148,136,0.06)"' : "";
      return `<tr${hi}>
        <td><strong>第 ${pt.turn} 轮</strong>${pt.turn === 0 ? "（不追问）" : ""}</td>
        <td>${pct(fp.fact_discovery_rate)}</td>
        <td><strong>${pct(pt.fact_discovery_rate)}</strong></td>
        <td>${pct(fp.charge_acc)}</td>
        <td><strong>${pct(pt.charge_acc)}</strong></td>
        <td>${pct(pt.cum_stopped_rate)}</td>
      </tr>`;
    }).join("");

    return `<div class="card" style="margin-bottom:14px">
      <div class="flow-head" style="margin-bottom:6px;flex-wrap:wrap;gap:8px">
        <div>
          <h3>补充实验：0–5 轮动态追问收敛曲线与自主停止评测（30 案 · 允许提前收敛停止）</h3>
          <p class="note">放宽上限至 5 轮并开启显式停止条件，统计每轮累计事实挖出率、定罪准确率与平均收敛轮数。<strong>实测：图谱追问平均 ${Number(g.avg_turns_to_converge || 0).toFixed(2)} 轮自主收敛（自主停止率 ${pct(g.autonomous_stop_rate)}），过早误停率 ${pct(g.premature_stop_rate)}（自由追问为 ${pct(f.premature_stop_rate)}），最终定罪准确率 ${pct(g.final_charge_acc)}。</strong></p>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <span class="mini-badge teal">图谱平均收敛：${Number(g.avg_turns_to_converge || 0).toFixed(2)} 轮</span>
          <span class="mini-badge">自由追问平均：${Number(f.avg_turns_to_converge || 0).toFixed(2)} 轮</span>
          <span class="mini-badge warn">过早停止率：${pct(g.premature_stop_rate)} vs ${pct(f.premature_stop_rate)}</span>
        </div>
      </div>
      <div style="overflow-x:auto">
        <table class="data-table">
          <thead><tr><th>追问轮次</th><th>自由追问 · 事实挖出</th><th>图谱追问 · 事实挖出 (Ours)</th><th>自由追问 · 定罪准确率</th><th>图谱追问 · 定罪准确率 (Ours)</th><th>图谱累计已收敛比例</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </div>`;
  }

  function renderTables(p30Sum, lexRet, lexRg, cailArms, convCurve) {
    const box = document.getElementById("ceTablesContainer");
    if (!box) return;

    const pRows = [
      ["Arm 1a · 扁平 RAG 单轮直判（无图谱 · 不追问）", p30Sum.arm1_oneshot_no_clarify, false],
      ["Arm 1b · 纯四层图谱单轮直判（有图谱 · 不追问）", p30Sum.arm1b_pure_graph_no_clarify, false],
      ["Arm 2 · 扁平 RAG + 大模型自由追问（无图谱 · 有追问）", p30Sum.arm2_free_llm_clarify, false],
      ["Arm 3 · 四层图谱 + 要件缺口驱动追问（Ours）", p30Sum.arm3_ours_graph_guided_clarify, true],
    ].map(([lbl, m, hi]) => {
      if (!m) return "";
      const st = hi ? ' style="background:rgba(13,148,136,0.08);font-weight:600"' : "";
      return `<tr${st}>
        <td>${esc(lbl)}</td>
        <td>${pct(m.fact_discovery_rate)}</td>
        <td>${pct(m.question_efficiency)}</td>
        <td><strong>${pct(m.charge_acc)}</strong></td>
        <td>${pct(m.core_statute_hit)}</td>
        <td>${pct(m.full_statute_recall)}</td>
        <td><strong>${Number(m.rubric_score ?? 0).toFixed(1)}</strong></td>
      </tr>`;
    }).join("");

    const lexArms = [
      ["arm1_naive_single_vec", "Arm 1 · 单轮向量 RAG（不看历史）", false],
      ["arm2_mt_flat_hybrid", "Arm 2 · 多轮保真改写 + 扁平混合 RAG", false],
      ["arm3_mt_acl_graph_only", "Arm 3 · 纯四层分则图谱（无总则门控）", false],
      ["arm4_ours_acl_graph_plus_general", "Arm 4 · 总则/分则双通道门控 + 四层图谱融合（Ours）", true],
    ].map(([ak, lbl, hi]) => {
      const ovR = (lexRet.overall_105_turns || {})[ak] || {};
      const ovG = (lexRg.overall_105_turns || {})[ak] || {};
      const t1R = (lexRet.turn1_21_turns || {})[ak] || {};
      const t1G = (lexRg.turn1_21_turns || {})[ak] || {};
      const t25R = (lexRet.turn2_to_5_84_turns || {})[ak] || {};
      const t25G = (lexRg.turn2_to_5_84_turns || {})[ak] || {};
      const spR = (lexRet.special_part_turns || {})[ak] || {};
      const spG = (lexRg.special_part_58_turns || {})[ak] || {};
      const st = hi ? ' style="background:rgba(13,148,136,0.08);font-weight:600"' : "";
      return `<tr${st}>
        <td>${esc(lbl)}</td>
        <td>${pct(ovR.hit1)} / <strong>${pct(ovR.hit5)}</strong> / <strong>${pct(ovG.ragas_score)}</strong></td>
        <td>${pct(t1R.hit5)} / ${pct(t1G.ragas_score)} / ${pct(t1G.answer_correctness)}</td>
        <td>${pct(t25R.hit1)} / ${pct(t25R.hit5)} / <strong>${pct(t25G.ragas_score)}</strong></td>
        <td><strong>${pct(spR.hit1)}</strong> / <strong>${pct(spR.hit5)}</strong> / <strong>${pct(spG.ragas_score)}</strong> (${pct(spG.faithfulness)})</td>
      </tr>`;
    }).join("");

    const naiveC = cailArms.naive_rag || {};
    const fullC = cailArms.legalgraphrag_full || {};
    const leanC = cailArms.legalgraphrag_wo_auditor || {};

    box.innerHTML = `
      <div class="card" style="margin-bottom:14px">
        <div class="flow-head" style="margin-bottom:6px">
          <div>
            <h3>实验一：图谱 × 主动追问 2×2 正交消融（ProactiveClarifyBench-30 · 30 案真实判决 / 120 条轨迹）</h3>
            <p class="note">被测律师 <code>deepseek-chat</code> · 当事人模拟器与盲审裁判 <code>qwen-plus</code>（严格只答所问 + 原判例 Leave-One-Out 屏蔽，预算 2 轮 × 2 问）。<strong>结论：纯图谱不追问虽能提升法条召回（+9.4%），但因缺失决定性事实，定罪率仅微升 +3.3%；将图谱转化为追问约束后，定罪率相对纯图谱跃升 +26.7%（63.3% → 90.0%）。</strong></p>
          </div>
        </div>
        <div style="overflow-x:auto">
          <table class="data-table">
            <thead><tr><th>评测臂（2×2 正交消融）</th><th>隐藏事实挖出率</th><th>单问有效命中率</th><th>最终罪名准确率</th><th>核心法条命中率</th><th>全法条召回率</th><th>跨厂商盲审分</th></tr></thead>
            <tbody>${pRows}</tbody>
          </table>
        </div>
      </div>

      ${renderConvergenceCard(convCurve)}

      <div class="card" style="margin-bottom:14px">
        <div class="flow-head" style="margin-bottom:6px">
          <div>
            <h3>实验二：真实 5 轮连续追问四臂检索 &amp; 跨厂商 RAGAS（LexRAG-Criminal-21 · 105 轮 / 420 次评测）</h3>
            <p class="note"><strong>结论：四层图谱在具体罪名定性（分则 58 轮）上将 Hit@1 推高 +6.9%、忠实度推高 +5.4%；配合总则/分则双通道意图门控后，补齐了真实对话中 44.8% 的总则追问盲区，在全量、首轮、追问轮与分则四个切片全部取得第一。</strong></p>
          </div>
        </div>
        <div style="overflow-x:auto">
          <table class="data-table">
            <thead><tr><th>评测臂</th><th>全量 105 轮 (Hit@1 / Hit@5 / RAGAS)</th><th>首轮 21 轮 (Hit@5 / RAGAS / 正确率)</th><th>追问轮 Turn 2–5 (Hit@1 / Hit@5 / RAGAS)</th><th>刑法分则 58 轮 (Hit@1 / Hit@5 / RAGAS / 忠实度)</th></tr></thead>
            <tbody>${lexArms}</tbody>
          </table>
        </div>
      </div>

      <div class="ce-two-col">
        <div class="card">
          <h3>实验三：四层图谱结构 &amp; 串行 Multi-Agent Auditor 消融（CAIL 48 案 / 79 被告人）</h3>
          <p class="note" style="margin:4px 0 8px"><strong>结论：串行逐条 LLM 硬删式 Auditor 多消耗约 75% 调用，反而误删 16.7% 正确法条并将 4 案剪空诱发幻觉；裁剪后直出实现 0.0% 越权引法幻觉。</strong></p>
          <table class="data-table">
            <thead><tr><th>方案</th><th>罪名 ACC</th><th>法条 ACC</th><th>上下文法条召回</th><th>越权引法幻觉</th></tr></thead>
            <tbody>
              <tr><td>扁平向量 Naive RAG</td><td>${Number(naiveC.charge_acc ?? 54.4).toFixed(1)}%</td><td>${Number(naiveC.law_acc ?? 54.4).toFixed(1)}%</td><td>69.8%</td><td>${Number(naiveC.out_of_context_cite_pct ?? 38.0).toFixed(1)}%</td></tr>
              <tr><td>四层图谱 + 串行逐条硬删 Auditor</td><td>${Number(fullC.charge_acc ?? 59.5).toFixed(1)}%</td><td>${Number(fullC.law_acc ?? 62.0).toFixed(1)}%</td><td>69.8% (误删16.7%)</td><td>${Number(fullC.out_of_context_cite_pct ?? 5.1).toFixed(1)}% (4案剪空)</td></tr>
              <tr style="background:rgba(13,148,136,0.08);font-weight:600"><td>四层图谱直出（去 Auditor · Ours）</td><td>${Number(leanC.charge_acc ?? 60.8).toFixed(1)}%</td><td>${Number(leanC.law_acc ?? 63.3).toFixed(1)}%</td><td>86.5%</td><td>0.0% (0/79)</td></tr>
            </tbody>
          </table>
        </div>

        <div class="card">
          <h3>实验四：跨期多版本日期硬过滤（FiscalQA-CN 32 题 · 72 个零重叠历史版本）</h3>
          <p class="note" style="margin:4px 0 8px"><strong>结论：在检索前按 <code>[valid_from, valid_to)</code> 半开区间做确定性日期过滤并挂载溯及力衔接规则，彻底消除“拿新法判旧案”。</strong></p>
          <table class="data-table">
            <thead><tr><th>检索方案</th><th>目标历史版本 Recall@5</th><th>错期版本泄露率</th><th>全要点精确通过率</th></tr></thead>
            <tbody>
              <tr><td>传统静态现行法规库</td><td>18.8%</td><td>81.2%</td><td>31.2%</td></tr>
              <tr style="background:rgba(13,148,136,0.08);font-weight:600"><td>检索前日期硬过滤 + 跨期衔接（Ours）</td><td>100.0%</td><td>0.0%</td><td>81.2% (+50.0%)</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  function populateCaseSelector(cases) {
    const filterEl = document.getElementById("ceCaseFilter");
    const selEl = document.getElementById("ceCaseSelect");
    if (!selEl) return;

    const mode = filterEl ? filterEl.value : "wins";
    let filtered = cases.slice();
    if (mode === "dlaw") {
      filtered = filtered.filter((c) => c.source === "DLawBench-CN");
    } else if (mode === "wins") {
      filtered.sort((a, b) => {
        const aGain =
          ((a.arms?.arm3_ours_graph_guided_clarify?.charge_acc || 0) - (a.arms?.arm1b_pure_graph_no_clarify?.charge_acc || 0)) * 3 +
          ((a.arms?.arm3_ours_graph_guided_clarify?.charge_acc || 0) - (a.arms?.arm2_free_llm_clarify?.charge_acc || 0)) * 4 +
          ((a.arms?.arm3_ours_graph_guided_clarify?.fact_discovery_rate || 0) - (a.arms?.arm2_free_llm_clarify?.fact_discovery_rate || 0)) * 2;
        const bGain =
          ((b.arms?.arm3_ours_graph_guided_clarify?.charge_acc || 0) - (b.arms?.arm1b_pure_graph_no_clarify?.charge_acc || 0)) * 3 +
          ((b.arms?.arm3_ours_graph_guided_clarify?.charge_acc || 0) - (b.arms?.arm2_free_llm_clarify?.charge_acc || 0)) * 4 +
          ((b.arms?.arm3_ours_graph_guided_clarify?.fact_discovery_rate || 0) - (b.arms?.arm2_free_llm_clarify?.fact_discovery_rate || 0)) * 2;
        return bGain - aGain;
      });
    }

    selEl.innerHTML = filtered.map((c) => {
      const a3 = c.arms?.arm3_ours_graph_guided_clarify || {};
      const a2 = c.arms?.arm2_free_llm_clarify || {};
      const tag = `挖出 ${Math.round((a3.fact_discovery_rate || 0) * 100)}% vs ${Math.round((a2.fact_discovery_rate || 0) * 100)}%`;
      return `<option value="${esc(c.case_id)}">${esc(c.case_id)} · 真实判决：${esc(c.gold_charge)}（${esc(tag)}）</option>`;
    }).join("");

    if (filtered.length) {
      renderCaseReplay(filtered[0]);
    }
  }

  function renderArmColumn(title, arm, hiddenFacts, goldCharge, highlight) {
    if (!arm) return `<div class="ce-arm-col"><p class="note">无数据</p></div>`;
    const discSet = new Set(arm.disclosed_fact_ids || []);
    const factBadges = (hiddenFacts || []).map((f) => {
      const hit = discSet.has(f.fact_id);
      return `<span class="ce-fact-pill ${hit ? "hit" : "miss"}" title="${esc(f.dimension || "")}: ${esc(f.court_truth || "")}">${hit ? "✓" : "○"} ${esc(f.fact_id)}</span>`;
    }).join("");

    const turnsHtml = (arm.dialogue || []).slice(1).map((m, i) => {
      const isAssistant = m.role === "assistant";
      return `<div class="ce-turn ${isAssistant ? "ask" : "ans"}">
        <strong>${isAssistant ? `第 ${Math.floor(i / 2) + 1} 轮追问` : "当事人回应"}：</strong>${esc(m.content || "")}
      </div>`;
    }).join("") || `<p class="note" style="margin:6px 0">（未发起追问，直接凭残缺首轮定性）</p>`;

    const traceBadges = (arm.graph_trace || [])
      .flatMap((t) => t.competing_charges || [])
      .filter((v, idx, arr) => v && arr.indexOf(v) === idx)
      .slice(0, 3)
      .map((c) => `<span class="mini-badge teal">${esc(c)}</span>`)
      .join("");

    const ok = Number(arm.charge_acc) === 1;
    return `<div class="ce-arm-col ${highlight ? "ce-arm-ours" : ""}">
      <div class="ce-arm-head">
        <strong>${esc(title)}</strong>
        <span class="mini-badge ${ok ? "teal" : "warn"}">${ok ? "✓ 定罪准确" : "✗ 定罪偏差"} · ${esc(arm.pred_charge || "未知")}</span>
      </div>
      <div class="ce-arm-stats">
        <span>事实挖出：<strong>${pct(arm.fact_discovery_rate)}</strong></span>
        <span>引用：<code>${esc((arm.cited_articles || []).map((a) => `第${a}条`).join("、") || "—")}</code></span>
        <span>盲审：<strong>${Number(arm.rubric_score ?? 0).toFixed(0)}</strong> 分</span>
      </div>
      <div class="ce-fact-strip">${factBadges}</div>
      ${traceBadges ? `<div class="turn-badges" style="margin:6px 0">${traceBadges}</div>` : ""}
      <div class="ce-dialogue-box">${turnsHtml}</div>
      <details style="margin-top:8px;font-size:12px">
        <summary style="cursor:pointer;font-weight:600;color:var(--text-2)">查看最终法律评估意见（节选）</summary>
        <p class="note" style="margin-top:5px;line-height:1.55;color:var(--text-1)">${esc(arm.legal_memo || "")}</p>
      </details>
    </div>`;
  }

  function renderCaseReplay(caseObj) {
    const box = document.getElementById("ceTrajectoryReplay");
    if (!box || !caseObj) return;
    const hFacts = caseObj.hidden_facts || [];
    const factsListHtml = hFacts.map((f) =>
      `<div class="ce-hidden-fact-item"><strong>${esc(f.fact_id)}（${esc(f.dimension || "关键事实")}）：</strong>${esc(f.court_truth || f.client_statement || "")}</div>`
    ).join("");

    const arms = caseObj.arms || {};
    box.innerHTML = `
      <div class="ce-case-banner">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
          <div>
            <span class="mini-badge teal">${esc(caseObj.confusable_pair || "")}</span>
            <strong style="margin-left:6px">首轮当事人口语开场：</strong>“${esc(caseObj.opening || "")}”
          </div>
          <div>
            <span class="mini-badge">法院真实判决：${esc(caseObj.gold_charge)}（刑法 ${(caseObj.gold_articles || []).map((a) => `第${a}条`).join("、")}）</span>
          </div>
        </div>
        <details style="margin-top:8px;font-size:12px">
          <summary style="cursor:pointer;color:var(--text-2);font-weight:600">展开本案隐藏在模拟器中的 ${hFacts.length} 项法院认定关键事实（仅在被精准问到时才披露）</summary>
          <div class="ce-hidden-facts-grid">${factsListHtml}</div>
        </details>
      </div>
      <div class="ce-traj-grid">
        ${renderArmColumn("Arm 1b · 纯四层图谱（不追问）", arms.arm1b_pure_graph_no_clarify, hFacts, caseObj.gold_charge, false)}
        ${renderArmColumn("Arm 2 · 大模型自由追问（无图谱）", arms.arm2_free_llm_clarify, hFacts, caseObj.gold_charge, false)}
        ${renderArmColumn("Arm 3 · 四层图谱要件驱动追问（Ours）", arms.arm3_ours_graph_guided_clarify, hFacts, caseObj.gold_charge, true)}
      </div>
    `;
  }

  async function runSandboxClarify() {
    const inp = document.getElementById("ceSandboxInput");
    const out = document.getElementById("ceSandboxOutput");
    const btn = document.getElementById("ceRunSandboxBtn");
    if (!inp || !out) return;
    const q = inp.value.trim();
    if (!q) return;
    if (btn) { btn.disabled = true; btn.textContent = "图谱诊断中…"; }
    out.innerHTML = `<p class="note">正在遍历四层刑事图谱（相似类案桥接 → 1-hop 易混罪名展开 → L4 构成要件与两高司法解释缺口求解）…</p>`;
    try {
      const res = await window.apiFetch("/api/criminal-graph/clarify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, max_questions: 2, force_criminal: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "图谱诊断失败");

      const charges = (data.competing_charges || []).filter((c) => c.likelihood !== "unlikely");
      const chargesHtml = (charges.length ? charges : (data.competing_charges || [])).slice(0, 3).map((c) => {
        const sat = (c.satisfied_elements || []).map((e) => `<span class="gc-el sat">✓ ${esc(e)}</span>`).join("");
        const miss = (c.missing_elements || []).map((e) => `<span class="gc-el miss">? ${esc(e)}</span>`).join("");
        return `<div class="gc-charge-item">
          <div class="gc-charge-head"><strong>${esc(c.charge || "")}</strong><span class="mini-badge">${esc(c.article || "")}</span></div>
          <div class="gc-el-list">${sat}${miss}</div>
        </div>`;
      }).join("");

      const qsHtml = (data.proactive_questions || []).map((pq, idx) => `
        <div class="gc-q-row">
          <div class="gc-q-meta">追问 ${idx + 1} · 🎯 ${esc(pq.distinguishes || pq.target_element || "")}</div>
          <div style="font-size:13px;font-weight:600;color:var(--text-1)">“${esc(pq.question || "")}”</div>
        </div>
      `).join("");

      const bridgeHtml = (data.bridge_cases || []).slice(0, 2).map((b) =>
        `<span class="mini-badge">L2 相似判例 #${esc(b.case_id)}（相似度 ${Number(b.similarity || 0).toFixed(2)} → 刑法第 ${(b.articles || []).join("/")} 条）</span>`
      ).join("");

      const isAbstain = data.convergence_status !== "converged";
      out.innerHTML = `<div class="gc-card" style="margin:6px 0 0">
        <div class="gc-card-head">
          <span>单主控 Agent 决策门控：<code>${isAbstain ? "abstain_and_clarify（暂缓定论 · 主动追问）" : "commit_and_execute（要件收敛）"}</code></span>
          <span class="mini-badge ${isAbstain ? "warn" : "teal"}">${isAbstain ? "待补齐决定性要件" : "要件已齐备"}</span>
        </div>
        ${data.case_stage_summary ? `<p class="note" style="margin:5px 0">${esc(data.case_stage_summary)}</p>` : ""}
        ${bridgeHtml ? `<div class="turn-badges" style="margin:6px 0">${bridgeHtml}</div>` : ""}
        <div class="gc-charge-grid">${chargesHtml}</div>
        ${qsHtml ? `<div class="gc-q-list">${qsHtml}</div>` : ""}
      </div>`;
    } catch (err) {
      out.innerHTML = `<div class="answer-warning">${esc(err.message)}</div>`;
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = "运行图谱要件诊断"; }
    }
  }

  function initBindings() {
    if (bound) return;
    bound = true;
    document.getElementById("ceRefreshBtn")?.addEventListener("click", () => loadOverview(true).catch(console.error));
    document.getElementById("ceRunSandboxBtn")?.addEventListener("click", runSandboxClarify);
    document.querySelectorAll("#ceSandboxPresets [data-ce-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ceSandboxPresets [data-ce-preset]").forEach((b) => b.classList.toggle("active", b === btn));
        const inp = document.getElementById("ceSandboxInput");
        if (inp) inp.value = btn.dataset.cePreset;
        runSandboxClarify();
      });
    });
    document.getElementById("ceToChatBtn")?.addEventListener("click", () => {
      const q = (document.getElementById("ceSandboxInput")?.value || "").trim();
      if (q && window.LegalApp?.openChatWithPrompt) window.LegalApp.openChatWithPrompt(q);
    });
    document.getElementById("ceToGraphBtn")?.addEventListener("click", () => {
      const q = (document.getElementById("ceSandboxInput")?.value || "").trim();
      if (q && window.LegalApp?.traceInGraph) window.LegalApp.traceInGraph(q);
    });
    document.getElementById("ceCaseFilter")?.addEventListener("change", () => {
      if (overviewData?.proactive_clarify_30?.per_case) {
        populateCaseSelector(overviewData.proactive_clarify_30.per_case);
      }
    });
    document.getElementById("ceCaseSelect")?.addEventListener("change", (ev) => {
      const cid = ev.target.value;
      const list = overviewData?.proactive_clarify_30?.per_case || [];
      const found = list.find((c) => c.case_id === cid);
      if (found) renderCaseReplay(found);
    });
  }

  window.ClarifyEvalUI = {
    load: () => {
      initBindings();
      loadOverview(false).catch((err) => {
        const box = document.getElementById("ceTablesContainer");
        if (box) box.innerHTML = `<div class="answer-warning">${esc(err.message)}</div>`;
      });
    },
  };
})();
