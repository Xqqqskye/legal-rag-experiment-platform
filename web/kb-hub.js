/**
 * Enterprise Multimodal & Private Knowledge Base Hub (Frontend Module)
 * Clean 3-view layout (Browse & Search / Ingest / Audit & Diagnostics)
 * synced seamlessly with Topbar Role Indicator and Chat Composer RBAC selector.
 */
(function () {
  "use strict";

  const ROLE_SHORT = {
    partner: "合伙人",
    senior_lawyer: "主办律师",
    legal_counsel: "企业法务",
    extern_client: "外部客户",
  };

  const kbState = {
    role: "senior_lawyer",
    tenantId: "default",
    collectionId: "",
    modality: "",
    selectedDocId: "",
    activeView: "browse",
    overview: null,
    documents: [],
    pendingFile: null,
  };

  function esc(text) {
    return String(text ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[ch]));
  }

  function renderMarkdownTableHtml(md) {
    const raw = String(md || "").trim();
    if (!raw) return "";
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.includes("|"));
    if (lines.length < 2) return "";
    const parseRow = (line) => line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    const headers = parseRow(lines[0]);
    const bodyRows = lines.slice(2).map(parseRow);
    const thead = `<thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>`;
    const tbody = `<tbody>${bodyRows.map((row) => `<tr>${headers.map((_, i) => `<td>${esc(row[i] || "")}</td>`).join("")}</tr>`).join("")}</tbody>`;
    return `<div class="kb-table-wrap"><table class="kb-md-table">${thead}${tbody}</table></div>`;
  }

  function modalityPill(mod, label) {
    const text = label || ({ text: "文本", table: "表格", image: "视觉图像", scan_page: "扫描页" }[mod] || mod);
    return `<span class="kb-pill mod-${esc(mod)}">${esc(text)}</span>`;
  }

  function clearancePill(level, label) {
    const text = label || level || "internal";
    return `<span class="kb-pill clr-${esc(level || "internal")}">${esc(text)}</span>`;
  }

  function setKbSubView(viewName) {
    kbState.activeView = viewName || "browse";
    document.querySelectorAll("[data-kb-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.kbView === kbState.activeView);
    });
    const map = { browse: "kbViewBrowse", ingest: "kbViewIngest", audit: "kbViewAudit" };
    Object.entries(map).forEach(([key, id]) => {
      const el = document.getElementById(id);
      if (el) el.classList.toggle("hidden", key !== kbState.activeView);
    });
  }

  function syncRoleAcrossUI(role, tenantId) {
    kbState.role = role;
    if (tenantId !== undefined) kbState.tenantId = tenantId;
    document.querySelectorAll("[data-kb-role]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.kbRole === kbState.role);
    });
    const kbTenantSel = document.getElementById("kbTenantSelect");
    if (kbTenantSel && kbTenantSel.value !== kbState.tenantId) kbTenantSel.value = kbState.tenantId;
    const chatRole = document.getElementById("chatKbRole");
    if (chatRole && chatRole.value !== kbState.role) chatRole.value = kbState.role;
    const chatTenant = document.getElementById("chatKbTenant");
    if (chatTenant && chatTenant.value !== kbState.tenantId) chatTenant.value = kbState.tenantId;
    const singleRole = document.getElementById("singleKbRole");
    if (singleRole && singleRole.value !== kbState.role) singleRole.value = kbState.role;
    const topLabel = document.getElementById("topRoleLabel");
    if (topLabel) topLabel.textContent = `${ROLE_SHORT[kbState.role] || kbState.role} · ${kbState.tenantId}`;
  }

  async function loadKbHub() {
    const statusEl = document.getElementById("kbHubStatus");
    if (statusEl) statusEl.textContent = "正在同步权限视图与多模态资产…";
    try {
      const qs = `role=${encodeURIComponent(kbState.role)}&tenant_id=${encodeURIComponent(kbState.tenantId)}`;
      const docQs = `${qs}${kbState.collectionId ? `&collection_id=${encodeURIComponent(kbState.collectionId)}` : ""}${kbState.modality ? `&modality=${encodeURIComponent(kbState.modality)}` : ""}`;
      const [ovRes, docsRes] = await Promise.all([
        window.apiFetch(`/api/kb/overview?${qs}`),
        window.apiFetch(`/api/kb/documents?${docQs}`),
      ]);
      const ov = await ovRes.json();
      const docsData = await docsRes.json();
      if (!ovRes.ok) throw new Error(ov.detail || "知识库概览读取失败");
      if (!docsRes.ok) throw new Error(docsData.detail || "知识库文档读取失败");
      kbState.overview = ov;
      kbState.documents = docsData.documents || [];
      renderOverview(ov, docsData);
      renderDocList(docsData);
      renderArchitecturePanel(ov.architecture_optimization || {});
      renderAuditLogs(ov.recent_audit_logs || []);
      if (statusEl) {
        const prof = docsData.role_profile || {};
        statusEl.textContent = `当前视图：${prof.label || kbState.role}（最高密级 ${prof.max_clearance || "—"}） · 租户 ${kbState.tenantId} · 可见 ${docsData.visible_count} 份 / 隔离 ${docsData.acl_hidden_count} 份`;
      }
      if (kbState.selectedDocId && kbState.documents.some((d) => d.id === kbState.selectedDocId)) {
        await inspectKbDocument(kbState.selectedDocId);
      } else if (kbState.documents.length) {
        await inspectKbDocument(kbState.documents[0].id);
      } else {
        const box = document.getElementById("kbChunkInspector");
        if (box) box.innerHTML = `<p class="note">当前权限视图下无匹配文档，可切换更高权限身份或上传文档。</p>`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `加载失败：${err.message}`;
    }
  }

  function renderOverview(ov, docsData) {
    const pub = ov.public_corpus || {};
    const opt = ov.architecture_optimization || {};
    const mods = ov.modality_distribution || {};
    const textCnt = Number(mods.text?.count || 0);
    const tableCnt = Number(mods.table?.count || 0);
    const imgCnt = Number(mods.image?.count || 0) + Number(mods.scan_page?.count || 0);

    const kpiGrid = document.getElementById("kbKpiGrid");
    if (kpiGrid) {
      kpiGrid.innerHTML = `
        <div class="kb-kpi-card">
          <div class="kb-kpi-label">公域法律底座</div>
          <div class="kb-kpi-val">${Number(pub.law_chunks || 0).toLocaleString()} + ${Number(pub.case_chunks || 0).toLocaleString()}</div>
          <div class="kb-kpi-sub">法条 + 案例 · ${esc(pub.lexical_backend || "local_bm25")}</div>
        </div>
        <div class="kb-kpi-card">
          <div class="kb-kpi-label">企业私域资产</div>
          <div class="kb-kpi-val">${Number(ov.total_active_documents || 0)} 份 / ${Number(ov.total_active_chunks || 0)} 块</div>
          <div class="kb-kpi-sub">文本 ${textCnt} · 表格 ${tableCnt} · 视觉 ${imgCnt}</div>
        </div>
        <div class="kb-kpi-card">
          <div class="kb-kpi-label">RBAC 权限视图</div>
          <div class="kb-kpi-val">${Number(docsData.visible_count || 0)} 可见 / ${Number(docsData.acl_hidden_count || 0)} 拦截</div>
          <div class="kb-kpi-sub">检索前硬过滤 · 0 越权泄露</div>
        </div>
        <div class="kb-kpi-card">
          <div class="kb-kpi-label">单图谱瘦身</div>
          <div class="kb-kpi-val">-${Number(opt.edge_reduction_pct || 0).toFixed(1)}%</div>
          <div class="kb-kpi-sub">裁剪 ${Number(opt.pruned_ghost_ontology_edges || 0).toLocaleString()} 条冗余本体边</div>
        </div>
      `;
    }

    const colBar = document.getElementById("kbCollectionFilterBar");
    if (colBar) {
      const cols = ov.collections || [];
      colBar.innerHTML =
        `<button type="button" class="wb-tab ${kbState.collectionId === "" ? "active" : ""}" data-kb-col="">全部 (${Number(ov.total_active_documents || 0)})</button>` +
        cols.map((c) => `<button type="button" class="wb-tab ${kbState.collectionId === c.id ? "active" : ""}" data-kb-col="${esc(c.id)}">${esc(c.name)} (${Number(c.doc_count || 0)})</button>`).join("");
      colBar.querySelectorAll("[data-kb-col]").forEach((btn) => {
        btn.addEventListener("click", () => {
          kbState.collectionId = btn.dataset.kbCol || "";
          loadKbHub();
        });
      });
    }
  }

  function renderDocList(docsData) {
    const list = document.getElementById("kbDocList");
    if (!list) return;
    const docs = docsData.documents || [];
    const canDelete = kbState.role === "partner" || kbState.role === "senior_lawyer";
    const aclNote = docsData.acl_hidden_count > 0
      ? `<div class="kb-acl-banner">当前身份（${esc((docsData.role_profile || {}).label || kbState.role)} · 租户 ${esc(kbState.tenantId)}）已自动隔离 <strong>${Number(docsData.acl_hidden_count)}</strong> 份越权或跨租户文档。切换「律所合伙人」可查看全库。</div>`
      : "";
    if (!docs.length) {
      list.innerHTML = aclNote + `<p class="note">当前筛选与权限下暂无可见文档。</p>`;
      return;
    }
    list.innerHTML = aclNote + docs.map((d) => {
      const mods = (d.modalities || []).map((m) => modalityPill(m)).join("");
      const pii = Number(d.pii_detected_count || 0) > 0
        ? `<span class="kb-pill">PII ${Number(d.pii_detected_count)}</span>`
        : "";
      const actions = canDelete
        ? `<button type="button" class="secondary-btn" data-kb-archive="${esc(d.id)}" style="height:26px;padding:0 8px;font-size:11px">归档</button>
           <button type="button" class="danger-btn" data-kb-delete="${esc(d.id)}" style="height:26px;padding:0 8px;font-size:11px">删除</button>`
        : `<span class="note" style="margin:0">只读</span>`;
      return `<div class="kb-doc-item ${d.id === kbState.selectedDocId ? "selected" : ""}" data-kb-doc="${esc(d.id)}">
        <div class="kb-item-head">
          <div class="kb-item-title">${esc(d.title)} <span class="kb-pill">v${Number(d.version || 1)}</span></div>
          <div class="kb-badges">${clearancePill(d.clearance_level, d.clearance_label)} ${mods} ${pii}</div>
        </div>
        <p class="note" style="margin:2px 0 6px">${esc(d.summary || "")}</p>
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px">
          <span class="note" style="margin:0">${esc(d.collection_name || d.collection_id)} · ${esc(d.tenant_id)} · ${Number(d.chunk_count || 0)} 块</span>
          <div style="display:flex;gap:6px;align-items:center">${actions}</div>
        </div>
      </div>`;
    }).join("");

    list.querySelectorAll("[data-kb-doc]").forEach((card) => {
      card.addEventListener("click", (ev) => {
        if (ev.target.closest("button")) return;
        inspectKbDocument(card.dataset.kbDoc);
      });
    });
    list.querySelectorAll("[data-kb-archive]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteKbDocument(btn.dataset.kbArchive, false);
      });
    });
    list.querySelectorAll("[data-kb-delete]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteKbDocument(btn.dataset.kbDelete, true);
      });
    });
  }

  async function inspectKbDocument(docId) {
    kbState.selectedDocId = docId;
    document.querySelectorAll(".kb-doc-item").forEach((el) => {
      el.classList.toggle("selected", el.dataset.kbDoc === docId);
    });
    const box = document.getElementById("kbChunkInspector");
    if (!box) return;
    box.innerHTML = `<p class="note">正在加载文档分块…</p>`;
    try {
      const res = await window.apiFetch(`/api/kb/documents/${encodeURIComponent(docId)}?role=${encodeURIComponent(kbState.role)}&tenant_id=${encodeURIComponent(kbState.tenantId)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "文档读取失败");
      const doc = data.document || {};
      const chunks = doc.chunks || [];
      const chunksHtml = chunks.map((c) => {
        const tableHtml = c.table_markdown ? renderMarkdownTableHtml(c.table_markdown) : "";
        const thumbHtml = c.thumbnail_data_uri
          ? `<div class="kb-thumb-box"><img src="${esc(c.thumbnail_data_uri)}" alt="${esc(c.section_path || doc.title)}">${c.bbox_hint ? `<div class="note" style="margin-top:4px">视觉区域：<code>${esc(c.bbox_hint)}</code></div>` : ""}</div>`
          : "";
        const bodyText = c.table_markdown ? String(c.text || "").split("\n\n|")[0] : (c.text || "");
        return `<div class="kb-chunk-card">
          <div class="kb-item-head">
            <strong>#${Number(c.chunk_index)} · ${esc(c.section_path || `Page ${c.page_no}`)}</strong>
            <div class="kb-badges">${modalityPill(c.modality, c.modality_label)} <span class="kb-pill">P${Number(c.page_no || 1)}</span></div>
          </div>
          ${thumbHtml}
          ${tableHtml}
          <p class="note" style="margin-top:6px;white-space:pre-wrap;color:var(--text)">${esc(bodyText)}</p>
        </div>`;
      }).join("");
      box.innerHTML = `
        <div class="kb-item-head">
          <div>
            <div class="kb-item-title">${esc(doc.title)}</div>
            <div class="note" style="margin:2px 0 0">${esc(doc.filename)} · v${Number(doc.version || 1)} · 授权：${esc((doc.allowed_roles || []).join(", "))}</div>
          </div>
          ${clearancePill(doc.clearance_level, doc.clearance_label)}
        </div>
        ${chunksHtml || '<p class="note">暂无块内容。</p>'}
      `;
    } catch (err) {
      box.innerHTML = `<div class="kb-acl-banner">${esc(err.message)}</div>`;
    }
  }

  async function deleteKbDocument(docId, hard) {
    const label = hard ? "确定性硬删除（清除文档与所有分块，不可恢复）" : "软归档（从检索中下线但保留版本历史）";
    if (!confirm(`确认执行「${label}」吗？`)) return;
    try {
      const res = await window.apiFetch(`/api/kb/documents/${encodeURIComponent(docId)}?hard=${hard ? "true" : "false"}&role=${encodeURIComponent(kbState.role)}`, {
        method: "DELETE",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "操作失败");
      if (kbState.selectedDocId === docId) kbState.selectedDocId = "";
      await loadKbHub();
    } catch (err) {
      alert(err.message);
    }
  }

  async function runKbSearch(overrideQuery) {
    const input = document.getElementById("kbSearchInput");
    const query = (overrideQuery !== undefined ? overrideQuery : (input ? input.value : "")).trim();
    if (overrideQuery !== undefined && input) input.value = query;
    const out = document.getElementById("kbSearchResults");
    if (!query || !out) return;
    out.innerHTML = `<p class="note">正在以「${esc(ROLE_SHORT[kbState.role] || kbState.role)}」身份执行 RBAC 预过滤检索…</p>`;
    try {
      const res = await window.apiFetch("/api/kb/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          role: kbState.role,
          tenant_id: kbState.tenantId,
          collection_ids: kbState.collectionId ? [kbState.collectionId] : [],
          modalities: kbState.modality ? [kbState.modality] : [],
          top_k: 6,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "检索失败");
      const blocked = Number(data.acl_filtered_count || 0);
      const hits = data.hits || [];
      const banner = blocked > 0
        ? `<div class="kb-acl-banner"><strong>RBAC 检索前拦截生效</strong>：已硬过滤 <strong>${blocked}</strong> 条当前身份（${esc((data.role_profile || {}).label || kbState.role)}）无权访问的机密块（密级：${esc((data.blocked_clearances || []).join(", "))}）。审计号：<code>${esc(data.audit_id || "")}</code></div>`
        : `<div class="kb-acl-banner ok">当前身份（${esc((data.role_profile || {}).label || kbState.role)} · 候选池 ${Number(data.authorized_chunk_pool || 0)} 块）命中 <strong>${hits.length}</strong> 条，无越权拦截。审计号：<code>${esc(data.audit_id || "")}</code></div>`;

      const hitsHtml = hits.map((h, i) => {
        const tableHtml = h.table_markdown ? renderMarkdownTableHtml(h.table_markdown) : "";
        const thumbHtml = h.thumbnail_data_uri
          ? `<div class="kb-thumb-box"><img src="${esc(h.thumbnail_data_uri)}" alt="${esc(h.title)}">${h.bbox_hint ? `<div class="note" style="margin-top:4px">视觉区域：<code>${esc(h.bbox_hint)}</code></div>` : ""}</div>`
          : "";
        const bodyText = h.table_markdown ? String(h.text || "").split("\n\n|")[0] : (h.text || "");
        return `<div class="kb-hit-card">
          <div class="kb-item-head">
            <div class="kb-item-title">#${i + 1} · ${esc(h.title)}</div>
            <div class="kb-badges">
              ${modalityPill(h.modality, h.modality_label)}
              ${clearancePill(h.clearance_level, h.clearance_label)}
              <span class="kb-pill">${esc(h.collection_name)}</span>
              <span class="kb-pill">BM25 ${Number(h.score || 0).toFixed(2)}</span>
            </div>
          </div>
          ${thumbHtml}
          ${tableHtml}
          <p class="note" style="margin-top:6px;color:var(--text);white-space:pre-wrap">${esc(bodyText.slice(0, 400))}${bodyText.length > 400 ? "…" : ""}</p>
        </div>`;
      }).join("") || `<p class="note" style="margin-top:8px">当前权限范围内未命中匹配块。</p>`;

      out.innerHTML = banner + `<div class="kb-hit-list">${hitsHtml}</div>`;
      window.apiFetch("/api/kb/audit-logs?limit=15").then((r) => r.json()).then((d) => renderAuditLogs(d.logs || [])).catch(() => {});
    } catch (err) {
      out.innerHTML = `<div class="kb-acl-banner">${esc(err.message)}</div>`;
    }
  }

  function renderArchitecturePanel(opt) {
    const box = document.getElementById("kbArchDiagnostics");
    if (!box) return;
    const items = opt.optimizations_applied || [];
    const active = opt.active_edge_breakdown || {};
    box.innerHTML = `
      <div class="kb-badges" style="margin-bottom:8px">
        <span class="kb-pill">法条槽位 ${Number(opt.statute_slots || 0).toLocaleString()}</span>
        <span class="kb-pill">类案节点 ${Number(opt.case_nodes || 0)}</span>
        <span class="kb-pill mod-table">INTERPRETS ${Number(active.interprets_edges || 0)}</span>
        <span class="kb-pill mod-image">SUPERSEDES ${Number(active.supersedes_edges || 0)}</span>
        <span class="kb-pill">旧法→民法典 ${Number(active.legacy_to_civil_code_edges || 0)}</span>
      </div>
      ${items.map((it) => `
        <div class="kb-opt-item">
          <div style="display:flex;justify-content:space-between;gap:8px;align-items:center">
            <strong>${esc(it.title)}</strong>
            <span class="kb-pill clr-public">${esc(it.impact)}</span>
          </div>
          <div class="note" style="margin-top:3px;color:var(--text)">${esc(it.detail)}</div>
        </div>
      `).join("")}
    `;
  }

  function renderAuditLogs(logs) {
    const box = document.getElementById("kbAuditLogBox");
    if (!box) return;
    if (!logs.length) {
      box.innerHTML = `<p class="note">暂无审计记录。</p>`;
      return;
    }
    box.innerHTML = `<table class="kb-audit-table">
      <thead><tr><th>时间</th><th>动作</th><th>角色/租户</th><th>命中/拦截</th><th>摘要</th></tr></thead>
      <tbody>${logs.map((l) => `<tr>
        <td>${esc(String(l.created_at || "").replace("T", " ").slice(5, 19))}</td>
        <td><code>${esc(l.action)}</code></td>
        <td>${esc(l.actor_role)} / ${esc(l.tenant_id)}</td>
        <td>${Number(l.returned_count || 0)} / <strong style="color:${Number(l.acl_filtered_count || 0) > 0 ? "var(--danger)" : "inherit"}">${Number(l.acl_filtered_count || 0)}</strong></td>
        <td>${esc(l.query_preview || "—")}</td>
      </tr>`).join("")}</tbody>
    </table>`;
  }

  function bindIngestForm() {
    const fileInput = document.getElementById("kbFileInput");
    const fileStatus = document.getElementById("kbFileSelectedNote");
    if (fileInput) {
      fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) {
          kbState.pendingFile = null;
          if (fileStatus) fileStatus.textContent = "未选择文件（也可直接粘贴下方 Markdown / 表格文本）";
          return;
        }
        const reader = new FileReader();
        reader.onload = () => {
          kbState.pendingFile = { name: file.name, dataUrl: String(reader.result || "") };
          if (fileStatus) fileStatus.textContent = `已就绪：${file.name}（${(file.size / 1024).toFixed(1)} KB）`;
          const titleInput = document.getElementById("kbDocTitle");
          if (titleInput && !titleInput.value.trim()) titleInput.value = file.name.replace(/\.[^.]+$/, "");
        };
        reader.readAsDataURL(file);
      });
    }

    const form = document.getElementById("kbIngestForm");
    if (form) {
      form.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const status = document.getElementById("kbIngestStatus");
        const submitBtn = document.getElementById("kbIngestSubmitBtn");
        const allowedRoles = [...form.querySelectorAll('input[name="kbAllowedRole"]:checked')].map((el) => el.value);
        const tagsRaw = (document.getElementById("kbDocTags")?.value || "").split(/[，,、\s]+/).map((x) => x.trim()).filter(Boolean);
        const payload = {
          title: (document.getElementById("kbDocTitle")?.value || "").trim(),
          collection_id: document.getElementById("kbDocCollection")?.value || "compliance_redlines",
          tenant_id: (document.getElementById("kbDocTenant")?.value || "global").trim() || "global",
          clearance_level: document.getElementById("kbDocClearance")?.value || "internal",
          allowed_roles: allowedRoles,
          effective_from: (document.getElementById("kbDocEffFrom")?.value || "").trim(),
          tags: tagsRaw,
          filename: kbState.pendingFile ? kbState.pendingFile.name : "",
          content_base64: kbState.pendingFile ? kbState.pendingFile.dataUrl : "",
          content_text: document.getElementById("kbDocContent")?.value || "",
          visual_caption_hint: document.getElementById("kbDocVisualHint")?.value || "",
          use_vlm: Boolean(document.getElementById("kbDocUseVlm")?.checked),
          use_dense_embedding: Boolean(document.getElementById("kbDocUseDense")?.checked),
          actor_role: kbState.role,
        };
        if (submitBtn) submitBtn.disabled = true;
        if (status) status.textContent = "正在执行多模态解析与 PII 扫描…";
        try {
          const res = await window.apiFetch("/api/kb/documents/ingest", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "入库失败");
          const doc = data.document || {};
          if (status) {
            status.textContent = `入库成功：《${doc.title}》v${doc.version} · ${doc.chunk_count} 个块（${(doc.modalities || []).join("/")}）`;
          }
          kbState.pendingFile = null;
          if (fileInput) fileInput.value = "";
          if (fileStatus) fileStatus.textContent = "未选择文件（也可直接粘贴下方 Markdown / 表格文本）";
          if (document.getElementById("kbDocContent")) document.getElementById("kbDocContent").value = "";
          if (document.getElementById("kbDocVisualHint")) document.getElementById("kbDocVisualHint").value = "";
          kbState.selectedDocId = doc.id || "";
          setKbSubView("browse");
          await loadKbHub();
        } catch (err) {
          if (status) status.textContent = `入库失败：${err.message}`;
        } finally {
          if (submitBtn) submitBtn.disabled = false;
        }
      });
    }
  }

  function initKbHubBindings() {
    document.querySelectorAll("[data-kb-view]").forEach((btn) => {
      btn.addEventListener("click", () => setKbSubView(btn.dataset.kbView));
    });
    const quickUpload = document.getElementById("kbQuickUploadBtn");
    if (quickUpload) quickUpload.addEventListener("click", () => setKbSubView("ingest"));

    document.querySelectorAll("[data-kb-role]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncRoleAcrossUI(btn.dataset.kbRole);
        loadKbHub();
        const q = (document.getElementById("kbSearchInput")?.value || "").trim();
        if (q) runKbSearch(q);
      });
    });
    const tenantSel = document.getElementById("kbTenantSelect");
    if (tenantSel) {
      tenantSel.addEventListener("change", () => {
        syncRoleAcrossUI(kbState.role, tenantSel.value);
        loadKbHub();
        const q = (document.getElementById("kbSearchInput")?.value || "").trim();
        if (q) runKbSearch(q);
      });
    }
    document.querySelectorAll("[data-kb-mod]").forEach((btn) => {
      btn.addEventListener("click", () => {
        kbState.modality = btn.dataset.kbMod || "";
        document.querySelectorAll("[data-kb-mod]").forEach((b) => b.classList.toggle("active", b === btn));
        loadKbHub();
      });
    });
    const searchBtn = document.getElementById("kbSearchBtn");
    if (searchBtn) searchBtn.addEventListener("click", () => runKbSearch());
    const searchInput = document.getElementById("kbSearchInput");
    if (searchInput) {
      searchInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          runKbSearch();
        }
      });
    }
    document.querySelectorAll("[data-kb-sample-q]").forEach((chip) => {
      chip.addEventListener("click", () => runKbSearch(chip.dataset.kbSampleQ));
    });
    const chatRole = document.getElementById("chatKbRole");
    if (chatRole) chatRole.addEventListener("change", () => syncRoleAcrossUI(chatRole.value));
    const chatTenant = document.getElementById("chatKbTenant");
    if (chatTenant) chatTenant.addEventListener("change", () => syncRoleAcrossUI(kbState.role, chatTenant.value));
    const singleRole = document.getElementById("singleKbRole");
    if (singleRole) singleRole.addEventListener("change", () => syncRoleAcrossUI(singleRole.value));

    syncRoleAcrossUI(kbState.role, kbState.tenantId);
    bindIngestForm();
  }

  window.EnterpriseKbHub = {
    load: loadKbHub,
    runSearch: runKbSearch,
    setSubView: setKbSubView,
    renderMarkdownTableHtml,
    state: kbState,
    init: initKbHubBindings,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initKbHubBindings);
  } else {
    initKbHubBindings();
  }
})();
