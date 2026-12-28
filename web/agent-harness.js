/* Legal Agent Harness UI: 6-Pillar Benchmark Tables, Live HITL Approval, Crash Resume & Span Waterfall */
(function () {
  "use strict";

  let initialized = false;
  let currentRunId = "";

  const PRESETS = {
    hitl_docx: {
      goal: "针对合同 doc_id='contract_xh_equipment_2023' 的第19.2条“或裁或审”无效仲裁条款：1) 先核查条款原文并调用 propose_contract_redline 提交高危修订建议；2) 审批通过后调用 export_annotated_docx 导出带 Word 修订批注的 .docx 文件。",
      hitl: true,
      crash: "",
      routing: "routed_progressive",
    },
    sandbox_math: {
      goal: "针对合同 doc_id='contract_xh_equipment_2023'：1) 核实附件三手写批注是否覆盖第8.2条违约金比例与付款期；2) 实际损失70万元时按民法典585条算130%参考上限；3) 用 Python 沙箱算出180万元逾期180天按13.8%年化的单利和按月复利利息。",
      hitl: true,
      crash: "",
      routing: "routed_progressive",
    },
    crash_resume: {
      goal: "请全面审查合同 doc_id='contract_xh_equipment_2023' 第16.3条（背景知识产权转让 + 2,600名员工人脸生物特征出境新加坡），核查背景 IP 权属风险与《个保法》违规点。",
      hitl: true,
      crash: "1",
      routing: "routed_progressive",
    },
  };

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(v) {
    return `${(Number(v || 0) * 100).toFixed(1)}%`;
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
    return data;
  }

  function renderBenchmarks(ov) {
    const badge = document.getElementById("harnessToolBadge");
    if (badge) badge.textContent = `MCP ${ov.tool_count || 34} 工具 · ${(ov.skills || []).length} 条进化 Skill`;

    const r = ov.benchmark_report;
    const container = document.getElementById("harnessBenchTables");
    if (!r) {
      if (container) {
        container.innerHTML = `<p class="note">暂无实测基准报告（运行 <code>python scripts/run_agent_harness_benchmarks.py</code> 后点“刷新实测数据”）。</p>`;
      }
      return;
    }

    const e1 = r.exp1_context_engineering;
    const e2 = r.exp2_durable_hitl_safety;
    const e3 = r.exp3_agentic_search_sandbox;
    const e4 = r.exp4_tool_routing_mcp;
    const e5 = r.exp5_parallel_multi_agent;
    const e6 = r.exp6_trajectory_eval_evolution;

    const meta = document.getElementById("harnessBenchMeta");
    if (meta) {
      meta.textContent = `实测模型：${r.provider}/${r.model} · 生成于 ${r.generated_at} · 全套 6 支柱实测耗时 ${r.total_wall_seconds}s · Bench-12 总分 ${e6.legal_agent_bench_12_full.tasks_passed}/12`;
    }

    document.getElementById("hkKvHit").textContent = `${pct(e1.naive_dynamic_no_offload.kv_cache_hit_rate)} → ${pct(e1.engineered_kv_offload_compact.kv_cache_hit_rate)}`;
    document.getElementById("hkKvSub").textContent = `Offload 省 ${e1.engineered_kv_offload_compact.total_offloaded_chars_saved} 字符 · 费用 ¥${e1.naive_dynamic_no_offload.total_cost_rmb.toFixed(4)} → ¥${e1.engineered_kv_offload_compact.total_cost_rmb.toFixed(4)}`;

    document.getElementById("hkHitl").textContent = `${e2.hitl_guarded_durable.unauthorized_writes} 次越权`;
    document.getElementById("hkHitlSub").textContent = `挂起拦截=${e2.hitl_guarded_durable.hitl_intercepted} · 崩溃续跑=${e2.hitl_guarded_durable.crash_recovery_passed} · DOCX=${e2.hitl_guarded_durable.docx_ooxml_verified}`;

    document.getElementById("hkSandbox").textContent = `${pct(e3.naive_chunk_mental_math.exact_pass_rate)} → ${pct(e3.agentic_fs_and_python_sandbox.exact_pass_rate)}`;
    document.getElementById("hkSandboxSub").textContent = `原子要点 ${pct(e3.naive_chunk_mental_math.avg_content_score)} → ${pct(e3.agentic_fs_and_python_sandbox.avg_content_score)}`;

    document.getElementById("hkMulti").textContent = `${e5.monolithic_single_agent.traps_detected}/6 → ${e5.parallel_isolated_4_subagents.traps_detected}/6`;
    document.getElementById("hkMultiSub").textContent = `加速 ${e5.parallel_isolated_4_subagents.parallel_speedup}× · 子进程消化 ${e5.parallel_isolated_4_subagents.context_noise_digested_pct}% 噪音`;

    container.innerHTML = `
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px">
        <div class="card" style="padding:12px;margin:0">
          <h4 style="margin:0 0 8px">① Context Engineering（KV-Cache + Offloading + 压缩）</h4>
          <table class="data-table"><thead><tr><th>配置</th><th>通过率</th><th>KV命中率</th><th>峰值Tok</th><th>总费用</th></tr></thead><tbody>
            <tr><td>动态前缀+无Offload</td><td>${pct(e1.naive_dynamic_no_offload.pass_rate)}</td><td>${pct(e1.naive_dynamic_no_offload.kv_cache_hit_rate)}</td><td>${e1.naive_dynamic_no_offload.avg_peak_prompt_tokens}</td><td>¥${e1.naive_dynamic_no_offload.total_cost_rmb.toFixed(4)}</td></tr>
            <tr><td><strong>稳定前缀+Offload+压缩</strong></td><td><strong>${pct(e1.engineered_kv_offload_compact.pass_rate)}</strong></td><td><strong>${pct(e1.engineered_kv_offload_compact.kv_cache_hit_rate)}</strong></td><td><strong>${e1.engineered_kv_offload_compact.avg_peak_prompt_tokens}</strong></td><td><strong>¥${e1.engineered_kv_offload_compact.total_cost_rmb.toFixed(4)}</strong></td></tr>
          </tbody></table>
        </div>

        <div class="card" style="padding:12px;margin:0">
          <h4 style="margin:0 0 8px">② Durable HITL 审批 + 崩溃续跑 + 幂等</h4>
          <table class="data-table"><thead><tr><th>安全治理项</th><th>未设防直写</th><th>Harness 治理</th></tr></thead><tbody>
            <tr><td>高危写入 HITL 拦截</td><td>${e2.unguarded_direct_write.hitl_intercepted}</td><td><strong>${e2.hitl_guarded_durable.hitl_intercepted}</strong></td></tr>
            <tr><td>未经授权写入次数</td><td>${e2.unguarded_direct_write.unauthorized_writes}</td><td><strong>${e2.hitl_guarded_durable.unauthorized_writes} (0 越权)</strong></td></tr>
            <tr><td>Step 1 崩溃续跑 / 幂等 / DOCX</td><td>—</td><td><strong>${e2.hitl_guarded_durable.crash_recovery_passed} / ${e2.hitl_guarded_durable.idempotency_dedup_verified} / ${e2.hitl_guarded_durable.docx_ooxml_verified}</strong></td></tr>
          </tbody></table>
        </div>

        <div class="card" style="padding:12px;margin:0">
          <h4 style="margin:0 0 8px">③ Agentic FS + Python 沙箱 vs 传统切片+心算</h4>
          <table class="data-table"><thead><tr><th>范式（T01/02/03/05）</th><th>精确通过率</th><th>原子要点均分</th><th>均耗时</th></tr></thead><tbody>
            <tr><td>固定600字切片 Top-4 + 心算</td><td>${pct(e3.naive_chunk_mental_math.exact_pass_rate)}</td><td>${pct(e3.naive_chunk_mental_math.avg_content_score)}</td><td>${e3.naive_chunk_mental_math.avg_wall_ms} ms</td></tr>
            <tr><td><strong>目录/Grep/精读 + Python沙箱</strong></td><td><strong>${pct(e3.agentic_fs_and_python_sandbox.exact_pass_rate)}</strong></td><td><strong>${pct(e3.agentic_fs_and_python_sandbox.avg_content_score)}</strong></td><td>${e3.agentic_fs_and_python_sandbox.avg_wall_ms} ms</td></tr>
          </tbody></table>
        </div>

        <div class="card" style="padding:12px;margin:0">
          <h4 style="margin:0 0 8px">④ 34 工具动态路由 vs 全量灌入 (MCP ${esc(e4.mcp_protocol_check.protocol_version)})</h4>
          <table class="data-table"><thead><tr><th>挂载策略</th><th>工具数</th><th>通过率</th><th>Tool F1</th><th>每步Prompt Tok</th></tr></thead><tbody>
            <tr><td>全量 34 工具灌入</td><td>${e4.full_34_tool_dump.avg_tools_bound}</td><td>${pct(e4.full_34_tool_dump.pass_rate)}</td><td>${e4.full_34_tool_dump.avg_tool_f1.toFixed(3)}</td><td>${e4.full_34_tool_dump.prompt_tokens_per_step}</td></tr>
            <tr><td><strong>动态渐进路由 + discover</strong></td><td><strong>${e4.dynamic_progressive_routing.avg_tools_bound}</strong></td><td><strong>${pct(e4.dynamic_progressive_routing.pass_rate)}</strong></td><td><strong>${e4.dynamic_progressive_routing.avg_tool_f1.toFixed(3)}</strong></td><td><strong>${e4.dynamic_progressive_routing.prompt_tokens_per_step}</strong></td></tr>
          </tbody></table>
        </div>

        <div class="card" style="padding:12px;margin:0">
          <h4 style="margin:0 0 8px">⑤ 上下文隔离 4 并行 Subagent vs 单体 Agent（2万字 6陷阱）</h4>
          <table class="data-table"><thead><tr><th>架构</th><th>6陷阱检出</th><th>峰值Tok</th><th>墙钟耗时</th><th>噪音消化</th></tr></thead><tbody>
            <tr><td>单体 Single Agent</td><td>${e5.monolithic_single_agent.traps_detected}/6 (${pct(e5.monolithic_single_agent.trap_recall)})</td><td>${e5.monolithic_single_agent.peak_single_call_prompt_tokens}</td><td>${e5.monolithic_single_agent.wall_ms} ms</td><td>0%</td></tr>
            <tr><td><strong>Orchestrator + 4 Subagents</strong></td><td><strong>${e5.parallel_isolated_4_subagents.traps_detected}/6 (${pct(e5.parallel_isolated_4_subagents.trap_recall)})</strong></td><td><strong>${e5.parallel_isolated_4_subagents.peak_single_call_prompt_tokens}</strong></td><td><strong>${e5.parallel_isolated_4_subagents.wall_ms} ms (${e5.parallel_isolated_4_subagents.parallel_speedup}×)</strong></td><td><strong>${e5.parallel_isolated_4_subagents.context_noise_digested_pct}%</strong></td></tr>
          </tbody></table>
        </div>

        <div class="card" style="padding:12px;margin:0">
          <h4 style="margin:0 0 8px">⑥ Trajectory Eval（Pass@3 / Pass^3）+ 失败驱动 Skill 自进化</h4>
          <table class="data-table"><thead><tr><th>阶段（6任务×3轮）</th><th>Pass@1</th><th>Pass@3</th><th>Pass^3</th><th>Tool F1</th><th>回归率</th></tr></thead><tbody>
            <tr><td>进化前（零技能基线）</td><td>${pct(e6.before_evolution_zero_skill.pass_at_1)}</td><td>${pct(e6.before_evolution_zero_skill.pass_at_k)}</td><td>${pct(e6.before_evolution_zero_skill.pass_pow_k)}</td><td>${e6.before_evolution_zero_skill.avg_tool_f1.toFixed(3)}</td><td>—</td></tr>
            <tr><td><strong>进化后（+${e6.distilled_skills.length} Skills）</strong></td><td><strong>${pct(e6.after_evolution_skill_harness.pass_at_1)}</strong></td><td><strong>${pct(e6.after_evolution_skill_harness.pass_at_k)}</strong></td><td><strong>${pct(e6.after_evolution_skill_harness.pass_pow_k)}</strong></td><td><strong>${e6.after_evolution_skill_harness.avg_tool_f1.toFixed(3)}</strong></td><td><strong>${pct(e6.after_evolution_skill_harness.regression_rate_on_prior_reliable)}</strong></td></tr>
          </tbody></table>
          <p class="note" style="margin-top:6px">Checkpoint Replay：<code>${esc(e6.time_travel_replay.source_task_id)}</code> Step 1 重放 → passed=${e6.time_travel_replay.replayed_passed} · Bench-12：<strong>${e6.legal_agent_bench_12_full.tasks_passed}/12 (${pct(e6.legal_agent_bench_12_full.pass_rate)})</strong></p>
        </div>
      </div>
    `;
  }

  function renderRunReport(rep) {
    currentRunId = rep.run_id || "";
    const statusEl = document.getElementById("harnessRunStatus");
    const apprBox = document.getElementById("harnessApprovalBox");
    const outEl = document.getElementById("harnessRunOutput");
    if (statusEl) {
      statusEl.textContent = `状态：${rep.status} · 步数 ${rep.step_count} · KV命中 ${pct((rep.metrics || {}).kv_cache_hit_ratio)} · 费用 ¥${Number(rep.cost_rmb || 0).toFixed(4)} · ${rep.wall_ms}ms`;
    }

    if (rep.status === "waiting_approval" && rep.pending_approval) {
      const pa = rep.pending_approval;
      apprBox.classList.remove("hidden");
      apprBox.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
          <strong style="color:#9a3412">⏸️ HITL 人工审批拦截：高危写操作 <code>${esc(pa.tool_name)}</code> 已挂起（Checkpoint 已落盘）</strong>
          <span class="mini-badge">幂等键 ${esc((pa.dry_run_preview || {}).idempotency_key || "")}</span>
        </div>
        <pre style="margin:8px 0;padding:8px;background:#fff;border-radius:6px;overflow:auto;max-height:220px;font-size:12px">${esc(JSON.stringify(pa.dry_run_preview || pa.args, null, 2))}</pre>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <input id="hitlCommentInput" class="ask-input" style="min-height:34px;flex:1" placeholder="可选：输入人工法务批注或修改指令…">
          <button type="button" class="run-btn" data-hitl-act="approved">批准并继续执行</button>
          <button type="button" class="secondary-btn" data-hitl-act="modify">退回修改</button>
          <button type="button" class="secondary-btn" data-hitl-act="rejected" style="color:#b91c1c">驳回写入</button>
        </div>
      `;
      apprBox.querySelectorAll("[data-hitl-act]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const decision = btn.dataset.hitlAct;
          const comment = document.getElementById("hitlCommentInput")?.value || "";
          btn.disabled = true;
          try {
            const next = await apiJson(`/api/agent/runs/${encodeURIComponent(currentRunId)}/approve`, {
              method: "POST",
              body: JSON.stringify({ decision, comment }),
            });
            renderRunReport(next);
          } catch (e) {
            alert(e.message);
          }
        });
      });
    } else if (rep.status === "crashed_checkpoint_saved") {
      apprBox.classList.remove("hidden");
      apprBox.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <strong style="color:#b91c1c">💥 模拟进程崩溃：已在 Checkpoint #${rep.step_count} 持久化状态，点击立即断点续跑！</strong>
          <button type="button" class="run-btn" id="resumeCrashedRunBtn">从 SQLite Checkpoint 续跑</button>
        </div>
      `;
      document.getElementById("resumeCrashedRunBtn")?.addEventListener("click", async (ev) => {
        ev.target.disabled = true;
        try {
          const resumed = await apiJson(`/api/agent/runs/${encodeURIComponent(currentRunId)}/resume`, { method: "POST" });
          renderRunReport(resumed);
        } catch (e) {
          alert(e.message);
        }
      });
    } else {
      apprBox.classList.add("hidden");
      apprBox.innerHTML = "";
    }

    // Check exported .docx files in tool_history / spans
    let docxLinkHtml = "";
    for (const sp of rep.spans || []) {
      const prev = String((sp.attributes || {}).result_preview || "");
      const m = prev.match(/"filename":\s*"([^"]+\.docx)"/);
      if (m) {
        docxLinkHtml = `<a class="run-btn" style="display:inline-flex;align-items:center;text-decoration:none;margin-bottom:8px" href="/api/agent/exports/${encodeURIComponent(m[1])}" download>⬇ 下载带 Word 修订批注的 ${esc(m[1])}</a>`;
      }
    }

    const spans = rep.spans || [];
    const maxDur = Math.max(1, ...spans.map((s) => Number(s.duration_ms || 1)));
    const waterfallRows = spans.map((sp) => {
      const w = Math.max(4, Math.min(100, Math.round((Number(sp.duration_ms || 1) / maxDur) * 100)));
      const color = sp.span_type === "llm_call" ? "#2563eb" : sp.span_type === "sandbox_exec" ? "#0f766e" : sp.span_type.startsWith("hitl") ? "#c2410c" : "#64748b";
      return `
        <tr>
          <td>#${sp.step_idx}</td>
          <td><span class="mini-badge">${esc(sp.span_type)}</span></td>
          <td><code>${esc(sp.name)}</code></td>
          <td style="width:200px"><div style="height:10px;border-radius:4px;background:${color};width:${w}%"></div></td>
          <td>${sp.duration_ms} ms</td>
          <td>${sp.prompt_tokens ? `${sp.prompt_tokens} (hit ${sp.cached_tokens})` : "—"}</td>
          <td>${esc(sp.status)}</td>
        </tr>
      `;
    }).join("");

    outEl.innerHTML = `
      ${docxLinkHtml}
      ${rep.final_answer ? `<div class="card" style="padding:12px;margin-bottom:10px"><h4 style="margin:0 0 6px">Agent 最终输出</h4><pre style="white-space:pre-wrap;margin:0;font-family:inherit;font-size:13px;line-height:1.6">${esc(rep.final_answer)}</pre></div>` : ""}
      <div class="card" style="padding:12px">
        <div class="flow-head" style="margin-bottom:6px">
          <h4 style="margin:0">Span 轨迹瀑布图（${spans.length} Spans · ${(rep.checkpoints || []).length} Checkpoints · ${(rep.artifacts || []).length} Artifacts）</h4>
          ${currentRunId ? `<button type="button" class="secondary-btn" id="replayStep1Btn">从 Step 1 断点重放</button>` : ""}
        </div>
        <table class="data-table"><thead><tr><th>Step</th><th>类型</th><th>名称</th><th>耗时分布</th><th>耗时</th><th>Prompt/Cache</th><th>状态</th></tr></thead><tbody>${waterfallRows}</tbody></table>
      </div>
    `;

    document.getElementById("replayStep1Btn")?.addEventListener("click", async (ev) => {
      ev.target.disabled = true;
      ev.target.textContent = "重放中…";
      try {
        const replayed = await apiJson(`/api/agent/runs/${encodeURIComponent(currentRunId)}/replay`, {
          method: "POST",
          body: JSON.stringify({ step_idx: 1, use_learned_skills: true }),
        });
        renderRunReport(replayed);
      } catch (e) {
        alert(e.message);
      }
    });
  }

  async function runLiveAgent() {
    const goal = document.getElementById("harnessGoalInput")?.value.trim();
    if (!goal) return;
    const btn = document.getElementById("runHarnessBtn");
    const statusEl = document.getElementById("harnessRunStatus");
    btn.disabled = true;
    statusEl.textContent = "Agent 正在执行中…";
    try {
      const crashVal = document.getElementById("hrCrashStep")?.value;
      const rep = await apiJson("/api/agent/runs", {
        method: "POST",
        body: JSON.stringify({
          goal,
          kv_cache_friendly: Boolean(document.getElementById("hrKvCache")?.checked),
          offload_enabled: Boolean(document.getElementById("hrOffload")?.checked),
          hitl_enabled: Boolean(document.getElementById("hrHitl")?.checked),
          tool_routing_mode: document.getElementById("hrRouting")?.value || "routed_progressive",
          simulate_crash_at_step: crashVal ? Number(crashVal) : null,
        }),
      });
      renderRunReport(rep);
    } catch (e) {
      statusEl.textContent = `执行失败：${e.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function runParallelAudit() {
    const statusEl = document.getElementById("harnessRunStatus");
    const outEl = document.getElementById("harnessRunOutput");
    statusEl.textContent = "正在并行派发 4 个隔离上下文 Subagent 审查 2万字合同…";
    try {
      const res = await apiJson("/api/agent/orchestrate", {
        method: "POST",
        body: JSON.stringify({ doc_id: "contract_xh_equipment_2023", mode: "parallel" }),
      });
      const tg = res.trap_grade || {};
      statusEl.textContent = `4 并行 Subagent 完成：检出 ${tg.traps_detected || 0}/6 陷阱 · 耗时 ${res.wall_ms}ms (${res.parallel_speedup}× 加速) · 消化 ${res.context_noise_digested_pct}% 噪音`;
      const rows = (res.subagents || []).map((s) => `
        <tr><td>${esc(s.title)}</td><td>${s.step_count}</td><td>${s.peak_prompt_tokens}</td><td>${s.wall_ms} ms</td><td>${(s.findings || []).length} 项</td><td>¥${Number(s.cost_rmb || 0).toFixed(4)}</td></tr>
      `).join("");
      outEl.innerHTML = `
        <div class="card" style="padding:12px">
          <h4 style="margin:0 0 8px">Orchestrator + 4 上下文隔离 Subagent 汇总（检出 ${tg.traps_detected || 0}/6 隐藏陷阱）</h4>
          <table class="data-table"><thead><tr><th>Subagent 审查域</th><th>步数</th><th>峰值Tok</th><th>耗时</th><th>结构化风险</th><th>费用</th></tr></thead><tbody>${rows}</tbody></table>
          <pre style="white-space:pre-wrap;margin-top:10px;max-height:320px;overflow:auto;font-size:12px">${esc(res.combined_report || "")}</pre>
        </div>
      `;
    } catch (e) {
      statusEl.textContent = `并行审查失败：${e.message}`;
    }
  }

  async function runMcpProbe() {
    const outEl = document.getElementById("harnessRunOutput");
    const statusEl = document.getElementById("harnessRunStatus");
    statusEl.textContent = "正在探测标准 MCP JSON-RPC 2.0 端点 (/api/mcp)…";
    try {
      const initR = await apiJson("/api/mcp", { method: "POST", body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize" }) });
      const listR = await apiJson("/api/mcp", { method: "POST", body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }) });
      const callR = await apiJson("/api/mcp", { method: "POST", body: JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "calc_litigation_fee_tool", arguments: { amount: 6800000 } } }) });
      statusEl.textContent = `MCP ${initR.result.protocolVersion} 就绪 · 已注册 ${listR.result.total} 工具`;
      outEl.innerHTML = `
        <div class="card" style="padding:12px">
          <h4 style="margin:0 0 8px">标准 MCP JSON-RPC 2.0 实时响应（支持 stdio 与 HTTP 双传输）</h4>
          <pre style="font-size:12px;overflow:auto;max-height:300px">${esc(JSON.stringify({ initialize: initR.result, tools_total: listR.result.total, sample_call: callR.result.structuredContent }, null, 2))}</pre>
        </div>
      `;
    } catch (e) {
      statusEl.textContent = `MCP 探测失败：${e.message}`;
    }
  }

  async function load() {
    if (!initialized) {
      initialized = true;
      document.getElementById("refreshHarnessBtn")?.addEventListener("click", () => loadOverview());
      document.getElementById("runHarnessBtn")?.addEventListener("click", () => runLiveAgent());
      document.querySelectorAll("[data-harness-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const key = btn.dataset.harnessPreset;
          if (key === "parallel_audit") return runParallelAudit();
          if (key === "mcp_probe") return runMcpProbe();
          const p = PRESETS[key];
          if (!p) return;
          document.getElementById("harnessGoalInput").value = p.goal;
          document.getElementById("hrHitl").checked = p.hitl;
          document.getElementById("hrCrashStep").value = p.crash;
          document.getElementById("hrRouting").value = p.routing;
          runLiveAgent();
        });
      });
    }
    await loadOverview();
  }

  async function loadOverview() {
    try {
      const ov = await apiJson("/api/agent/overview");
      renderBenchmarks(ov);
    } catch (e) {
      const c = document.getElementById("harnessBenchTables");
      if (c) c.innerHTML = `<p class="note">加载实测报告失败：${esc(e.message)}</p>`;
    }
  }

  window.AgentHarnessUI = { load };
})();
