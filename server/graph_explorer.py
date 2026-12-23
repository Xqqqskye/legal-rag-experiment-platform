"""Interactive Graph Explorer backend serving BOTH:
1. The reproduced ACL 2026 LegalGraphRAG 3-layer HierarGraph (15,196 nodes / 73,349 edges)
   + paired w/o Auditor vs Full reproduction replay cases.
2. The platform's unified single LegalKnowledgeGraph (29,854 statutes + 723 SPC cases + 6 edge families).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from server.legal_graph import (
    LegalKnowledgeGraph,
    extract_references,
    normalize_law_key,
    parse_article_number,
)


_ENTRY_RE = re.compile(r"第?\s*(\d{1,4})\s*条?")


def _find_repro_root(platform_root: Path) -> Path | None:
    candidates = [
        platform_root.parents[2] / "repro_LegalGraphRAG",
        platform_root.parents[1] / "repro_LegalGraphRAG",
        platform_root / "repro_LegalGraphRAG",
    ]
    for p in candidates:
        if (p / "outputs" / "main_experiment" / "hierargraph_viz.json").exists():
            return p
    return None


class HierarGraphVizStore:
    """Lazy-loaded pure-JSON query engine for the built ACL 2026 HierarGraph."""

    def __init__(self, repro_root: Path | None) -> None:
        self.repro_root = repro_root
        self._loaded = False
        self.stats: dict[str, Any] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.out_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.in_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.cluster_members: dict[str, list[str]] = defaultdict(list)
        self.laws_by_entry: dict[int, list[str]] = defaultdict(list)
        self.repro_summary: dict[str, Any] = {}
        self.repro_cases: list[dict[str, Any]] = []
        self.repro_cases_by_id: dict[str, dict[str, Any]] = {}

    @property
    def available(self) -> bool:
        return self.repro_root is not None and (
            self.repro_root / "outputs" / "main_experiment" / "hierargraph_viz.json"
        ).exists()

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return bool(self.nodes)
        self._loaded = True
        if not self.available or self.repro_root is None:
            return False

        viz_path = self.repro_root / "outputs" / "main_experiment" / "hierargraph_viz.json"
        payload = json.loads(viz_path.read_text(encoding="utf-8"))
        self.stats = payload.get("stats") or {}
        self.nodes = payload.get("nodes") or {}
        self.edges = payload.get("edges") or []

        for e in self.edges:
            u, v, rel = e["source"], e["target"], e["relation"]
            self.out_edges[u].append(e)
            self.in_edges[v].append(e)
            if rel == "BELONGS_TO":
                self.cluster_members[v].append(u)

        for nid, n in self.nodes.items():
            if n.get("type") == "Laws" and n.get("entry"):
                self.laws_by_entry[int(n["entry"])].append(nid)

        self._load_repro_comparison()
        return bool(self.nodes)

    def _load_repro_comparison(self) -> None:
        repro_dir = None
        if self.repro_root is not None and (self.repro_root / "outputs" / "repro_run" / "repro_summary.json").exists():
            repro_dir = self.repro_root / "outputs" / "repro_run"
        else:
            bundled = Path(__file__).resolve().parents[1] / "data" / "acl2026_repro" / "repro_run"
            if (bundled / "repro_summary.json").exists():
                repro_dir = bundled
        if repro_dir is None:
            return
        sum_path = repro_dir / "repro_summary.json"
        a3_path = repro_dir / "arm3_wo_auditor_results.json"
        a4_path = repro_dir / "arm4_full_results.json"
        if sum_path.exists():
            self.repro_summary = json.loads(sum_path.read_text(encoding="utf-8"))
        if not (a3_path.exists() and a4_path.exists()):
            return

        a3 = json.loads(a3_path.read_text(encoding="utf-8"))
        a4 = json.loads(a4_path.read_text(encoding="utf-8"))

        def _norm_chg(vals: Any) -> list[str]:
            if vals is None:
                return []
            if not isinstance(vals, list):
                vals = [vals]
            out = []
            for v in vals:
                s = str(v).strip()
                if not s:
                    continue
                if s != "无罪" and not s.endswith("罪"):
                    s += "罪"
                out.append(s)
            return out

        def _norm_laws(vals: Any) -> list[int]:
            if vals is None:
                return []
            if not isinstance(vals, list):
                vals = [vals]
            out = []
            for v in vals:
                m = re.findall(r"\d+", str(v))
                if m:
                    out.append(int(m[0]))
            return sorted(set(out))

        items = []
        for c3, c4 in zip(a3, a4):
            cid = str(c3.get("id"))
            true_charges = _norm_chg(c3.get("true_charge"))
            true_laws = _norm_laws(c3.get("law_article"))
            j3_list = c3.get("judge_res") or []
            j4_list = c4.get("judge_res") or []
            if not j3_list or not j4_list:
                continue
            j3, j4 = j3_list[0], j4_list[0]
            jr3 = j3.get("judge_result") or {}
            jr4 = j4.get("judge_result") or {}
            pred3_chg = _norm_chg(jr3.get("charge_name"))
            pred4_chg = _norm_chg(jr4.get("charge_name"))
            pred3_laws = _norm_laws(jr3.get("law_article"))
            pred4_laws = _norm_laws(jr4.get("law_article"))
            ret_entries = sorted(set(int(x) for x in (j4.get("retrieved_law_entries") or [])))
            ver_entries = sorted(set(int(x) for x in (j4.get("verified_law_entries") or [])))
            pruned_entries = [x for x in ret_entries if x not in ver_entries]

            chg3_ok = set(pred3_chg) == set(true_charges)
            chg4_ok = set(pred4_chg) == set(true_charges)
            law3_ok = set(pred3_laws) == set(true_laws)
            law4_ok = set(pred4_laws) == set(true_laws)

            if not ver_entries:
                tag = "over_pruned_empty"
                tag_label = "Auditor 全部剪空"
                priority = 2
            elif (chg4_ok and not chg3_ok) or (law4_ok and not law3_ok):
                tag = "auditor_improved"
                tag_label = "Auditor 纠偏提分"
                priority = 0
            elif (chg3_ok and not chg4_ok) or (law3_ok and not law4_ok):
                tag = "auditor_overpruned"
                tag_label = "Auditor 过度裁剪"
                priority = 1
            else:
                tag = "same_outcome"
                tag_label = "结果一致"
                priority = 3

            rec = {
                "case_id": cid,
                "defendant": j4.get("name", "被告人"),
                "fact_preview": str(c3.get("fact", ""))[:260],
                "true_charges": true_charges,
                "true_laws": true_laws,
                "true_term": (c3.get("term_of_imprisonment") or {}).get("imprisonment"),
                "wo_auditor": {
                    "charges": pred3_chg,
                    "laws": pred3_laws,
                    "term": (jr3.get("term_of_imprisonment") or {}).get("imprisonment"),
                    "charge_ok": chg3_ok,
                    "law_ok": law3_ok,
                },
                "with_auditor": {
                    "charges": pred4_chg,
                    "laws": pred4_laws,
                    "term": (jr4.get("term_of_imprisonment") or {}).get("imprisonment"),
                    "charge_ok": chg4_ok,
                    "law_ok": law4_ok,
                },
                "retrieved_law_entries": ret_entries,
                "verified_law_entries": ver_entries,
                "pruned_law_entries": pruned_entries,
                "tag": tag,
                "tag_label": tag_label,
                "_priority": priority,
            }
            items.append(rec)
            self.repro_cases_by_id[cid] = rec

        items.sort(key=lambda r: (r["_priority"], -len(r["pruned_law_entries"]), int(r["case_id"]) if r["case_id"].isdigit() else 9999))
        for it in items:
            it.pop("_priority", None)
        self.repro_cases = items

    def overview(self) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"available": False, "error": "HierarGraph 离线快照尚未生成"}

        nc = self.stats.get("node_counts") or {}
        ec = self.stats.get("edge_counts") or {}

        clusters = []
        for nid, n in self.nodes.items():
            if n.get("type") != "Cluster":
                continue
            members = self.cluster_members.get(nid) or []
            clusters.append(
                {
                    "id": nid,
                    "label": n.get("label") or f"社区 #{nid}",
                    "summary": n.get("summary") or "",
                    "top_crimes": (n.get("top_crimes") or [])[:5],
                    "case_count": len(members),
                }
            )
        clusters.sort(key=lambda c: c["case_count"], reverse=True)

        top_laws = []
        seen_entries: set[int] = set()
        law_ranked = []
        for nid, n in self.nodes.items():
            if n.get("type") != "Laws" or not n.get("entry"):
                continue
            in_cnt = sum(1 for e in (self.in_edges.get(nid) or []) if e.get("relation") == "RELATES_TO_LAW")
            law_ranked.append((in_cnt, int(n["entry"]), nid, n))
        law_ranked.sort(key=lambda row: (-row[0], row[1]))
        for in_cnt, entry_num, nid, n in law_ranked:
            if entry_num in seen_entries:
                continue
            seen_entries.add(entry_num)
            crimes = [str(c) for c in (n.get("crimes") or []) if str(c).strip()]
            top_laws.append(
                {
                    "id": nid,
                    "entry": entry_num,
                    "label": f"刑法第{entry_num}条",
                    "crimes": crimes[:3],
                    "case_count": in_cnt,
                    "dep_count": len(n.get("judge_dep") or []),
                }
            )
            if len(top_laws) >= 32:
                break

        return {
            "available": True,
            "graph_id": "hierar",
            "title": "LegalGraphRAG · HierarGraph（ACL 2026 复现三层图谱）",
            "subtitle": "Ontology 本体社区层 + Fact 案情/法条/罪名层 + Rule 诊断清单层（14,047 真实刑事案例全量构建）",
            "stats": self.stats,
            "layers": [
                {
                    "id": "ontology_cluster",
                    "name": "Ontology 社区层",
                    "node_type": "Cluster",
                    "count": int(nc.get("Cluster", 0)),
                    "color": "#7c3aed",
                    "desc": "Louvain 社区检测聚出的 61 个主题案件社区 + LLM 摘要",
                },
                {
                    "id": "fact_case",
                    "name": "Fact 案例特征层",
                    "node_type": "Cases",
                    "count": int(nc.get("Cases", 0)),
                    "color": "#0f766e",
                    "desc": "四维本体对齐（被告/行为/对象/主观意图）案例节点 + kNN 相似边",
                },
                {
                    "id": "rule_law",
                    "name": "Fact + Rule 法条层",
                    "node_type": "Laws",
                    "count": int(nc.get("Laws", 0)),
                    "color": "#2563eb",
                    "desc": "刑法分则条文节点，附带构成要件清单与关联司法解释",
                },
                {
                    "id": "fact_crime",
                    "name": "Fact 罪名锚点层",
                    "node_type": "Crimes",
                    "count": int(nc.get("Crimes", 0)),
                    "color": "#d97706",
                    "desc": "刑法罪名节点，支持 Researcher 罪名锚定检索 R_chg",
                },
            ],
            "schema_links": [
                {
                    "from": "Cases",
                    "to": "Cluster",
                    "relation": "BELONGS_TO",
                    "label": "归属社区",
                    "count": int(ec.get("BELONGS_TO", 0)),
                    "color": "#8b5cf6",
                },
                {
                    "from": "Cases",
                    "to": "Cases",
                    "relation": "SIMILAR_TO",
                    "label": "kNN 语义相似 (Top-3)",
                    "count": int(ec.get("SIMILAR_TO", 0)),
                    "color": "#14b8a6",
                },
                {
                    "from": "Cases",
                    "to": "Laws",
                    "relation": "RELATES_TO_LAW",
                    "label": "案例适用法条",
                    "count": int(ec.get("RELATES_TO_LAW", 0)),
                    "color": "#3b82f6",
                },
                {
                    "from": "Laws",
                    "to": "Crimes",
                    "relation": "RELATED_CRIME",
                    "label": "法条规定罪名",
                    "count": int(ec.get("RELATED_CRIME", 0)),
                    "color": "#f59e0b",
                },
            ],
            "clusters": clusters,
            "top_laws": top_laws,
            "repro_cases": self.repro_cases[:30],
            "repro_summary": self.repro_summary,
        }

    def _pack_subgraph(
        self,
        node_ids: set[str],
        *,
        center_id: str | None = None,
        extra_nodes: list[dict[str, Any]] | None = None,
        extra_edges: list[dict[str, Any]] | None = None,
        title: str = "",
        subtitle: str = "",
        repro_detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        packed_nodes = []
        for nid in node_ids:
            n = self.nodes.get(nid)
            if not n:
                continue
            item = dict(n)
            item["is_center"] = (nid == center_id)
            packed_nodes.append(item)
        if extra_nodes:
            packed_nodes.extend(extra_nodes)

        packed_edges = []
        seen_e: set[tuple[str, str, str]] = set()
        for nid in node_ids:
            for e in self.out_edges.get(nid, []):
                if e["target"] in node_ids:
                    key = (e["source"], e["target"], e["relation"])
                    if key not in seen_e:
                        seen_e.add(key)
                        packed_edges.append(e)
        if extra_edges:
            for e in extra_edges:
                key = (e["source"], e["target"], e["relation"])
                if key not in seen_e:
                    seen_e.add(key)
                    packed_edges.append(e)

        return {
            "graph_id": "hierar",
            "title": title,
            "subtitle": subtitle,
            "center_id": center_id,
            "nodes": packed_nodes,
            "edges": packed_edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in packed_edges)),
            "repro_detail": repro_detail,
        }

    def cluster_subgraph(self, cluster_id: str, max_cases: int = 10) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "未加载"}
        cid = str(cluster_id)
        if cid not in self.nodes:
            return {"nodes": [], "edges": [], "title": f"未找到社区 {cid}"}

        members = list(self.cluster_members.get(cid) or [])
        members.sort(
            key=lambda m: (
                float(self.nodes[m].get("pagerank") or 0) * 0.7 + int(self.nodes[m].get("degree") or 0) * 0.3
            ),
            reverse=True,
        )
        chosen_cases = members[: max(4, min(18, max_cases))]
        node_ids: set[str] = {cid, *chosen_cases}

        # Pull connected Laws and Crimes for those cases
        law_freq: Counter[str] = Counter()
        for m in chosen_cases:
            for e in self.out_edges.get(m, []):
                if e["relation"] == "RELATES_TO_LAW":
                    law_freq[e["target"]] += 1
        top_laws = [lid for lid, _ in law_freq.most_common(8)]
        node_ids.update(top_laws)

        crime_ids: list[str] = []
        for lid in top_laws:
            for e in self.out_edges.get(lid, []):
                if e["relation"] == "RELATED_CRIME" and len(crime_ids) < 10:
                    crime_ids.append(e["target"])
        node_ids.update(crime_ids)

        cnode = self.nodes[cid]
        return self._pack_subgraph(
            node_ids,
            center_id=cid,
            title=f"社区 #{cid} · {cnode.get('summary', '')[:42]}",
            subtitle=f"该社区共 {len(members)} 件历史案例，展示 PageRank 最高的 {len(chosen_cases)} 案与关联法条/罪名",
        )

    def node_subgraph(self, node_id: str, max_neighbors: int = 20) -> dict[str, Any]:
        if not self.ensure_loaded() or node_id not in self.nodes:
            return {"nodes": [], "edges": [], "title": "节点不存在"}

        center = self.nodes[node_id]
        ctype = center.get("type")
        if ctype == "Cluster":
            return self.cluster_subgraph(node_id, max_cases=10)

        node_ids: set[str] = {node_id}
        out_e = self.out_edges.get(node_id, [])
        in_e = self.in_edges.get(node_id, [])

        # Prioritize balanced cross-layer neighbors
        by_rel: dict[str, list[str]] = defaultdict(list)
        for e in out_e:
            by_rel[e["relation"]].append(e["target"])
        for e in in_e:
            by_rel[f"IN_{e['relation']}"].append(e["source"])

        budget = max(8, min(32, max_neighbors))
        for rel, nlist in by_rel.items():
            cap = 8 if "Cases" in str(rel) or "RELATES_TO_LAW" in rel else 6
            for nid in nlist[:cap]:
                if len(node_ids) < budget:
                    node_ids.add(nid)

        # Bridge 2nd hop so all 3 layers are visible
        snapshot = list(node_ids)
        for nid in snapshot:
            nt = (self.nodes.get(nid) or {}).get("type")
            if nt == "Cases":
                for e in self.out_edges.get(nid, []):
                    if e["relation"] == "BELONGS_TO":
                        node_ids.add(e["target"])
                    elif e["relation"] == "RELATES_TO_LAW" and len(node_ids) < budget + 8:
                        node_ids.add(e["target"])
            elif nt == "Laws":
                for e in self.out_edges.get(nid, []):
                    if e["relation"] == "RELATED_CRIME" and len(node_ids) < budget + 12:
                        node_ids.add(e["target"])

        return self._pack_subgraph(
            node_ids,
            center_id=node_id,
            title=f"{center.get('label', node_id)}（{ctype} 层关系子图）",
            subtitle=f"展示节点「{center.get('label', node_id)}」跨层相邻节点与有向关系边",
        )

    def search_subgraph(self, query: str) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "图谱未就绪"}
        q = str(query or "").strip()
        if not q:
            # Default to largest community
            ov = self.overview()
            top = (ov.get("clusters") or [{}])[0].get("id")
            return self.cluster_subgraph(top) if top else {"nodes": [], "edges": [], "title": "空图"}

        # 1. Exact article number match (e.g. "266" or "第266条")
        m_art = _ENTRY_RE.fullmatch(q.replace("刑法", "").strip())
        if m_art:
            entry = int(m_art.group(1))
            lids = self.laws_by_entry.get(entry) or []
            if lids:
                return self.node_subgraph(lids[0], max_neighbors=22)

        # 2. Crime exact / substring match
        crime_hits = [nid for nid, n in self.nodes.items() if n.get("type") == "Crimes" and q in str(n.get("label", ""))]
        if crime_hits:
            crime_hits.sort(key=lambda nid: len(str(self.nodes[nid].get("label", ""))))
            return self.node_subgraph(crime_hits[0], max_neighbors=22)

        # 3. Cluster summary / top_crimes match
        for nid, n in self.nodes.items():
            if n.get("type") == "Cluster":
                blob = str(n.get("summary", "")) + " " + " ".join(n.get("top_crimes") or [])
                if q in blob:
                    return self.cluster_subgraph(nid, max_cases=10)

        # 4. Law description match
        for nid, n in self.nodes.items():
            if n.get("type") == "Laws" and q in str(n.get("description", "")):
                return self.node_subgraph(nid, max_neighbors=20)

        # 5. Case description match
        for nid, n in self.nodes.items():
            if n.get("type") == "Cases" and q in str(n.get("description", "")):
                return self.node_subgraph(nid, max_neighbors=18)

        return {"nodes": [], "edges": [], "title": f"未检索到包含「{q}」的节点"}

    def repro_case_subgraph(self, case_id: str) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "未加载"}
        rec = self.repro_cases_by_id.get(str(case_id))
        if not rec:
            return {"nodes": [], "edges": [], "title": f"未找到复现案例 #{case_id}"}

        qnode_id = f"repro_case_{rec['case_id']}"
        qnode = {
            "id": qnode_id,
            "type": "QueryCase",
            "label": f"测试案 #{rec['case_id']}（{rec['defendant']}）",
            "description": rec["fact_preview"],
            "true_charges": rec["true_charges"],
            "true_laws": rec["true_laws"],
            "is_center": True,
        }

        node_ids: set[str] = set()
        extra_edges: list[dict[str, Any]] = []
        law_status_override: dict[str, dict[str, Any]] = {}

        verified_set = set(rec["verified_law_entries"])
        gold_set = set(rec["true_laws"])
        all_entries = sorted(set(rec["retrieved_law_entries"]) | gold_set)

        for entry in all_entries[:10]:
            lids = self.laws_by_entry.get(entry) or []
            if not lids:
                continue
            lid = lids[0]
            node_ids.add(lid)
            in_ret = entry in rec["retrieved_law_entries"]
            in_ver = entry in verified_set
            if in_ret and in_ver:
                rel = "AUDITOR_VERIFIED"
                st = "verified"
            elif in_ret and not in_ver:
                rel = "AUDITOR_PRUNED"
                st = "pruned"
            else:
                rel = "GOLD_MISSED"
                st = "missed"
            law_status_override[lid] = {"auditor_status": st, "is_gold_law": entry in gold_set}
            extra_edges.append({"source": qnode_id, "target": lid, "relation": rel})

            # Attach connected crimes & 2 sample historical cases for context
            for e in self.out_edges.get(lid, []):
                if e["relation"] == "RELATED_CRIME":
                    node_ids.add(e["target"])
            added_c = 0
            for e in self.in_edges.get(lid, []):
                if e["relation"] == "RELATES_TO_LAW" and added_c < 2:
                    cid = e["source"]
                    node_ids.add(cid)
                    added_c += 1
                    for ce in self.out_edges.get(cid, []):
                        if ce["relation"] == "BELONGS_TO":
                            node_ids.add(ce["target"])

        sub = self._pack_subgraph(
            node_ids,
            center_id=qnode_id,
            extra_nodes=[qnode],
            extra_edges=extra_edges,
            title=f"复现回放 · 案 #{rec['case_id']}（{rec['tag_label']}）",
            subtitle=f"真实罪名：{'、'.join(rec['true_charges'])} | 绿实线=Auditor 放行，红虚线=Auditor 裁剪",
            repro_detail=rec,
        )
        for n in sub["nodes"]:
            if n["id"] in law_status_override:
                n.update(law_status_override[n["id"]])
        return sub


class UnifiedLegalGraphExplorer:
    """Visual subgraph explorer over the platform's own single LegalKnowledgeGraph."""

    CURATED_HUBS = [
        {"id": "statute:民法典:686", "label": "《民法典》第686条", "note": "保证方式推定反转（旧《担保法》第19条 + 时间效力规定）"},
        {"id": "statute:公司法:47", "label": "《公司法》第47条", "note": "2024 限期5年实缴制（替代旧第28条 + 时间效力）"},
        {"id": "statute:民法典:1087", "label": "《民法典》第1087条", "note": "离婚财产照顾无过错方（旧《婚姻法》39条 + 司法解释 + 类案）"},
        {"id": "statute:公司法:88", "label": "《公司法》第88条", "note": "未届期股权转让责任（替代旧第71条 + 过渡规则）"},
        {"id": "statute:民法典:577", "label": "《民法典》第577条", "note": "违约责任（高连接度母法 + 多件最高法案例）"},
        {"id": "statute:民法典:153", "label": "《民法典》第153条", "note": "合同无效（208条旧法映射核心枢纽 + 31件最高法类案）"},
        {"id": "statute:劳动合同法:38", "label": "《劳动合同法》第38条", "note": "被迫解除劳动合同与经济补偿"},
    ]

    def __init__(self, graph: LegalKnowledgeGraph | None) -> None:
        self.graph = graph

    def overview(self) -> dict[str, Any]:
        g = self.graph
        if g is None:
            return {"available": False, "error": "LegalKnowledgeGraph 尚未加载"}
        st = g.diagnostics()
        active = st.get("active_edge_breakdown") or {}
        edge_counts = {
            "SUPERSEDES": int(active.get("supersedes_edges", 0)),
            "INTERPRETS": int(active.get("interprets_edges", 0)),
            "REFERENCES": int(active.get("citation_edges", 0)),
            "CASE_APPLIES_STATUTE": int(active.get("case_to_article_edges", 0)),
            "LEGACY_MAP": int(active.get("legacy_to_civil_code_edges", 0)),
        }
        return {
            "available": True,
            "graph_id": "unified",
            "title": "本平台 · LegalKnowledgeGraph（统一异构单图谱）",
            "subtitle": "2 类实体（法条槽位 + 最高法案例）× 6 大高价值有向边，已裁剪 69,266 条闲置本体边（-50.5%）",
            "stats": {
                "total_nodes": int(st.get("statute_slots", 0)) + int(st.get("case_nodes", 0)),
                "total_edges": int(sum(edge_counts.values())),
                "node_counts": {
                    "Statute": int(st.get("statute_slots", 0)),
                    "Case": int(st.get("case_nodes", 0)),
                },
                "edge_counts": edge_counts,
                "pruned_ontology_edges": int(st.get("pruned_ghost_ontology_edges", 0)),
            },
            "layers": [
                {"id": "case", "name": "最高法案例层", "node_type": "Case", "count": int(st.get("case_nodes", 0)), "color": "#0f766e", "desc": "723 件指导性案例 & 公报案例（裁判要点 + 法院立场）"},
                {"id": "ji", "name": "司法解释 & 过渡规则", "node_type": "JudicialInterp", "count": int(active.get("interprets_edges", 0)), "color": "#7c3aed", "desc": "司法解释回挂母法（INTERPRETS）与时间效力过渡条款"},
                {"id": "statute", "name": "现行法条核心层", "node_type": "Statute", "count": int(st.get("statute_slots", 0)), "color": "#1d4ed8", "desc": "502 部法规、29,854 条精简 8 字段规范法条槽位"},
                {"id": "legacy", "name": "被替代旧法 / 反向罚则", "node_type": "LegacyStatute", "count": int(active.get("supersedes_edges", 0)), "color": "#d97706", "desc": "旧《担保法/合同法/婚姻法/公司法》替代边与反向责任规范"},
            ],
            "schema_links": [
                {"from": "Case", "to": "Statute", "relation": "CASE_APPLIES_STATUTE", "label": "案例适用核心法条", "count": int(active.get("case_to_article_edges", 0)), "color": "#14b8a6"},
                {"from": "JudicialInterp", "to": "Statute", "relation": "INTERPRETS", "label": "司法解释回挂母法", "count": int(active.get("interprets_edges", 0)), "color": "#8b5cf6"},
                {"from": "Statute", "to": "LegacyStatute", "relation": "SUPERSEDES", "label": "新法替代旧法 / 过渡衔接", "count": int(active.get("supersedes_edges", 0)), "color": "#f59e0b"},
                {"from": "Statute", "to": "Statute", "relation": "REFERENCES", "label": "显式法条引用", "count": int(active.get("citation_edges", 0)), "color": "#3b82f6"},
                {"from": "Statute", "to": "Statute", "relation": "REVERSE_LIABILITY", "label": "行为规范→反向罚则", "count": len(g.inbound_by_key), "color": "#ef4444"},
            ],
            "hubs": self.CURATED_HUBS,
        }

    def _statute_node(self, law_key: str, art_num: int, *, ntype: str = "Statute", is_center: bool = False) -> dict[str, Any]:
        g = self.graph
        doc = g.lookup(law_key, art_num) if g else None
        rnode = (g.rule_nodes.get((normalize_law_key(law_key), art_num)) or {}) if g else {}
        return {
            "id": f"statute:{normalize_law_key(law_key)}:{art_num}",
            "type": ntype,
            "label": f"《{normalize_law_key(law_key)}》第{art_num}条",
            "law_key": normalize_law_key(law_key),
            "article_number": art_num,
            "description": str((doc or {}).get("text") or "（旧法/映射节点，用于跨期对照）")[:600],
            "effective_date": str((doc or {}).get("effective_date") or rnode.get("effective_date") or rnode.get("valid_from") or ""),
            "norm_type": str(rnode.get("norm_type") or ""),
            "domain": str(rnode.get("domain") or ""),
            "temporal_status": str((doc or {}).get("temporal_status") or rnode.get("temporal_status") or ""),
            "is_center": is_center,
        }

    def subgraph(self, target: str) -> dict[str, Any]:
        g = self.graph
        if g is None:
            return {"nodes": [], "edges": [], "title": "图谱未加载"}

        raw = str(target or "").strip() or "statute:民法典:686"
        if raw.startswith("case:"):
            cid = raw[5:]
            return self._case_subgraph(cid)

        law_key, art_num = "", None
        if raw.startswith("statute:"):
            parts = raw.split(":")
            if len(parts) >= 3:
                law_key = normalize_law_key(parts[1])
                art_num = parse_article_number(parts[2])
        else:
            m_art = re.search(r"第?([零〇一二两三四五六七八九十百千0-9]+)条?", raw)
            if m_art:
                art_num = parse_article_number(m_art.group(1))
                law_part = raw[: m_art.start()].strip("《》 ")
                if law_part:
                    law_key = normalize_law_key(law_part)

        # Fallback search across statutes & cases
        if not (law_key and art_num):
            for (lk, an), doc in g.by_key.items():
                title = str(doc.get("title") or "")
                if raw in title or raw in lk:
                    law_key, art_num = lk, an
                    break
        if not (law_key and art_num):
            for c in g.cases:
                if raw in str(c.get("title") or "") or any(raw in str(t) for t in (c.get("tags") or [])):
                    return self._case_subgraph(c["case_id"])
            return {"nodes": [], "edges": [], "title": f"未找到与「{raw}」匹配的法条或案例"}

        key = (law_key, int(art_num))
        center_node = self._statute_node(law_key, int(art_num), is_center=True)
        center_id = center_node["id"]
        nodes_map: dict[str, dict[str, Any]] = {center_id: center_node}
        edges: list[dict[str, Any]] = []

        # 1. SUPERSEDES (modern -> legacy + transitional rule)
        for rec in (g.supersedes_by_modern.get(key) or [])[:4]:
            leg_law = normalize_law_key(rec.get("legacy_law") or "")
            leg_art = parse_article_number(rec.get("legacy_article"))
            if leg_law and leg_art:
                lnode = self._statute_node(leg_law, leg_art, ntype="LegacyStatute")
                lnode["change_summary"] = rec.get("change_summary", "")
                nodes_map[lnode["id"]] = lnode
                edges.append({"source": center_id, "target": lnode["id"], "relation": "SUPERSEDES", "note": rec.get("change_summary", "")})
            t_law = normalize_law_key(rec.get("transitional_law") or "")
            t_art = parse_article_number(rec.get("transitional_article"))
            if t_law and t_art:
                tnode = self._statute_node(t_law, t_art, ntype="JudicialInterp")
                nodes_map[tnode["id"]] = tnode
                edges.append({"source": tnode["id"], "target": center_id, "relation": "INTERPRETS", "note": "时间效力过渡规定"})

        # Also check reverse legacy -> modern
        for rec in (g.supersedes_by_legacy.get(key) or [])[:3]:
            mod_law = normalize_law_key(rec.get("modern_law") or "")
            mod_art = parse_article_number(rec.get("modern_article"))
            if mod_law and mod_art:
                mnode = self._statute_node(mod_law, mod_art, ntype="Statute")
                nodes_map[mnode["id"]] = mnode
                edges.append({"source": mnode["id"], "target": center_id, "relation": "SUPERSEDES", "note": rec.get("change_summary", "")})

        # 2. INTERPRETS (both outgoing if center is JI, and incoming JIs interpreting center)
        for tgt in (g.interprets_map.get(key) or [])[:4]:
            p_law = normalize_law_key(tgt.get("parent_law") or "")
            p_art = parse_article_number(tgt.get("parent_article"))
            if p_law and p_art:
                pnode = self._statute_node(p_law, p_art, ntype="Statute")
                nodes_map[pnode["id"]] = pnode
                edges.append({"source": center_id, "target": pnode["id"], "relation": "INTERPRETS"})

        ji_added = 0
        for (ji_law, ji_art), targets in g.interprets_map.items():
            if ji_added >= 5:
                break
            if any(normalize_law_key(t.get("parent_law") or "") == law_key and parse_article_number(t.get("parent_article")) == art_num for t in targets):
                jnode = self._statute_node(ji_law, ji_art, ntype="JudicialInterp")
                nodes_map[jnode["id"]] = jnode
                edges.append({"source": jnode["id"], "target": center_id, "relation": "INTERPRETS"})
                ji_added += 1

        # 3. REFERENCES (outgoing explicit citations)
        center_doc = g.lookup(law_key, int(art_num))
        if center_doc:
            for ref in extract_references(center_doc)[:5]:
                t_law, t_art = ref["target_law"], ref["target_article"]
                rnode = self._statute_node(t_law, t_art, ntype="Statute")
                nodes_map.setdefault(rnode["id"], rnode)
                edges.append({"source": center_id, "target": rnode["id"], "relation": "REFERENCES", "note": ref.get("relation_type", "")})

        # 4. REVERSE_LIABILITY (inbound citations)
        for src_law, src_art, rel_label in (g.inbound_by_key.get(key) or [])[:5]:
            snode = self._statute_node(src_law, src_art, ntype="LegacyStatute")
            nodes_map.setdefault(snode["id"], snode)
            edges.append({"source": center_id, "target": snode["id"], "relation": "REVERSE_LIABILITY", "note": rel_label})

        # 5. CASE_APPLIES_STATUTE (Supreme Court cases applying this statute)
        for c in (g.cases_by_provision.get(key) or [])[:6]:
            cid = f"case:{c['case_id']}"
            rules = c.get("ruling_rules") or []
            nodes_map[cid] = {
                "id": cid,
                "type": "Case",
                "label": str(c.get("title") or c["case_id"])[:28],
                "full_title": str(c.get("title") or ""),
                "case_type": "指导性案例" if c.get("case_type") == "guiding" else "公报案例",
                "stance": str(c.get("stance") or ""),
                "tags": (c.get("tags") or [])[:6],
                "description": str(rules[0].get("text") if rules else "")[:500],
            }
            edges.append({"source": cid, "target": center_id, "relation": "CASE_APPLIES_STATUTE"})

        return {
            "graph_id": "unified",
            "title": f"{center_node['label']} · 多维关系子图",
            "subtitle": f"共展开 {len(nodes_map)} 个关联节点、{len(edges)} 条有向边（新旧法过渡 / 司法解释 / 显式引用 / 最高法案例）",
            "center_id": center_id,
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in edges)),
        }

    def _case_subgraph(self, case_id: str) -> dict[str, Any]:
        g = self.graph
        c = g.case_by_id.get(case_id) if g else None
        if not c:
            return {"nodes": [], "edges": [], "title": f"未找到案例 {case_id}"}
        cid = f"case:{c['case_id']}"
        rules = c.get("ruling_rules") or []
        nodes_map: dict[str, dict[str, Any]] = {
            cid: {
                "id": cid,
                "type": "Case",
                "label": str(c.get("title") or c["case_id"])[:28],
                "full_title": str(c.get("title") or ""),
                "case_type": "指导性案例" if c.get("case_type") == "guiding" else "公报案例",
                "stance": str(c.get("stance") or ""),
                "tags": (c.get("tags") or [])[:6],
                "description": str(rules[0].get("text") if rules else "")[:500],
                "is_center": True,
            }
        }
        edges: list[dict[str, Any]] = []
        for prov in (c.get("core_provisions") or [])[:8]:
            lk = normalize_law_key(prov.get("law_key") or "")
            an = parse_article_number(prov.get("article_number"))
            if lk and an:
                snode = self._statute_node(lk, an, ntype="Statute")
                nodes_map[snode["id"]] = snode
                edges.append({"source": cid, "target": snode["id"], "relation": "CASE_APPLIES_STATUTE", "note": str(prov.get("mapped_from_legacy") or "")})
        return {
            "graph_id": "unified",
            "title": f"{c.get('title', case_id)} · 案法关系子图",
            "subtitle": f"关联 {len(edges)} 条核心法条（含旧法→《民法典》自动映射）",
            "center_id": cid,
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in edges)),
        }


class GraphExplorerService:
    def __init__(self, platform_root: Path, legal_graph_getter) -> None:
        self.hierar = HierarGraphVizStore(_find_repro_root(platform_root))
        self._legal_graph_getter = legal_graph_getter

    @property
    def unified(self) -> UnifiedLegalGraphExplorer:
        return UnifiedLegalGraphExplorer(self._legal_graph_getter())

    def overview(self, graph: str = "hierar") -> dict[str, Any]:
        if graph == "unified":
            return self.unified.overview()
        return self.hierar.overview()

    def subgraph(self, *, graph: str = "hierar", mode: str = "cluster", target_id: str = "", query: str = "", limit: int = 10) -> dict[str, Any]:
        if graph == "unified":
            return self.unified.subgraph(target_id or query or "statute:民法典:686")
        if mode == "repro_case" and target_id:
            return self.hierar.repro_case_subgraph(target_id)
        if mode == "node" and target_id:
            return self.hierar.node_subgraph(target_id, max_neighbors=max(12, limit * 2))
        if mode == "search" and query:
            return self.hierar.search_subgraph(query)
        if target_id:
            return self.hierar.cluster_subgraph(target_id, max_cases=limit)
        ov = self.hierar.overview()
        first_cid = (ov.get("clusters") or [{}])[0].get("id")
        return self.hierar.cluster_subgraph(first_cid, max_cases=limit) if first_cid else {"nodes": [], "edges": [], "title": "空图"}
