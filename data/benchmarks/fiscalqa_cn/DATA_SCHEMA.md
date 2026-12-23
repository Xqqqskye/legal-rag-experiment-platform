# FiscalQA-CN: Data Schema & Reproduction Specification

> Chinese Legal-Corpus Reproduction of **FiscalQA Pro** (*Temporal Misgrounding in Legal RAG: A Versioned-Corpus Benchmark for French Tax Law*, ICML AI4Law 2026, `arXiv:2608.09393`) and **Asking For An Old Friend** (ICAIL 2026), extended with **Condition D** (`Date-Conditioned Pre-Filter` + `LegalKnowledgeGraph` Cross-Code Transitional Bridge).

---

## 1. Versioned Corpus Schema (`versioned_corpus.jsonl`)

Each line represents one immutable temporal version of a Chinese statutory provision (`[valid_from, valid_to)` half-open interval), solving **article-number aliasing** without requiring a heavy ontology graph.

| Field | Type | Description |
| :--- | :--- | :--- |
| `version_uri` | `string` (PK) | Globally unique identifier for one temporal version, e.g. `IIT_art6_v2011-09-01`. |
| `law_code` | `string` | Normalized statute name, e.g. `个人所得税法`, `公司法`, `民法典`, `担保法`. |
| `article_label` | `string` | Logical article label stable across same-code revisions, e.g. `第6条`, `第47条`. |
| `article_number` | `int` | Integer article number for structured lookup and graph linkage. |
| `title` | `string` | Human-readable versioned title including enactment year/revision tag. |
| `text` | `string` | Authoritative statutory rule text valid during `[valid_from, valid_to)`. |
| `valid_from` | `YYYY-MM-DD` | Inclusive start date of statutory validity. |
| `valid_to` | `YYYY-MM-DD \| null` | Exclusive end date of statutory validity (`null` means currently in force / open-ended). |
| `is_active` | `bool` | Whether this version is active in the latest static snapshot (used for Condition B Static RAG). |
| `legacy_family` | `string` | Logical rule family ID linking superseded & superseding articles across revisions/codes (used to detect **Wrong-Version Leakage** in retrieval). |
| `is_transitional_rule` | `bool` | Whether this provision is an inter-temporal / transitional / retroactivity rule (e.g., 《民法典时间效力规定》, 国务院注册资本登记管理规定, 全国人大法工委批复). |
| `superseded_by_uri` | `string \| null` | Optional URI of the superseding version (for Condition D cross-code transition lookup). |
| `transitional_uris` | `list[string]` | Optional list of transitional rule URIs governing cross-period disputes on this provision. |
| `amendment_note` | `string` | Concise legislative change summary. |

### Hard Pre-Filter Invariant
For any query anchor date $T_{\text{query}}$:

$$\text{valid\_from} \le T_{\text{query}} \;\land\; (\text{valid\_to} > T_{\text{query}} \;\lor\; \text{valid\_to IS NULL})$$

Within the same `(law_code, article_label)`, intervals are strictly non-overlapping, guaranteeing that **at most one temporal version** of any article enters the retrieval candidate set.

---

## 2. Benchmark Questions & Atomic Nuggets Schema (`questions_nuggets.jsonl`)

Each benchmark item pairs a time-anchored Chinese legal question with **deterministic Atomic Information Nuggets** (eliminating circular LLM-as-Judge recency bias).

| Field | Type | Description |
| :--- | :--- | :--- |
| `question_id` | `string` | Unique benchmark ID (e.g. `FQCN-PRE-01`). |
| `split` | `string` | One of 4 evaluation splits: `pre_amendment_single`, `post_amendment_current`, `cross_period_transition`, `multi_provision_temporal`. |
| `regime` | `string` | FiscalQA Pro regime tag: `R2_computation`, `R3_temporal`, or `R4_synthesis`. |
| `question` | `string` | Natural-language Chinese legal question containing explicit/implicit fact dates. |
| `gold_anchor_date` | `YYYY-MM-DD` | Ground-truth temporal anchor date $T_{\text{query}}$ for retrieval slicing. |
| `gold_version_uris` | `list[string]` | Exact version URI(s) required to answer the question faithfully. |
| `transitional_version_uris` | `list[string]` | Additional transitional / retroactivity rule URIs required for `cross_period_transition` cases. |
| `nuggets` | `list[object]` | Deterministic grading units (`article_id`, `value_numeric`, `value_rule`). |
| `wrong_era_traps` | `list[object]` | Optional regex traps detecting affirmative **Recency Bias / Temporal Misgrounding** errors (e.g., applying new-law thresholds to historical facts). |
| `notes` | `string` | Legal ground-truth rationale. |

### Atomic Nugget Types
1. **`article_id`**: Regex matching the governing statute name and/or article number.
2. **`value_numeric`**: Deterministic numeric check with unit normalization (`万元`→`元`, `%`, `年`, `日`, `周岁`, `倍`) and relative/absolute tolerance.
3. **`value_rule`**: Deterministic regex verifying the exact legal polarity or operative rule active at `gold_anchor_date`.

---

## 3. Experimental Conditions (`scripts/run_fiscalqa_conditions.py`)

| Condition | Name | Description |
| :--- | :--- | :--- |
| **`A`** | `Vanilla (Closed-Book)` | Parametric LLM only; no external retrieval. Measures combined Post-Cutoff Staleness + Recency Bias. |
| **`B`** | `Static RAG` | Hybrid BM25 retrieval over **latest active-only** corpus (`is_active=True`). Mirrors traditional production RAG without version awareness. |
| **`C-prod`** | `Date-Conditioned Versioned RAG` | Graph-free FiscalQA Pro production pipeline: auto-extracts `fact_date` → hard pre-filter `[valid_from, valid_to)` → BM25 in filtered temporal slice. |
| **`D-graph`** | `Date-Conditioned + LegalKnowledgeGraph` | Extends `C-prod` with lightweight `SUPERSEDES` / transitional-rule attachment from `server/legal_graph.py` when a historical fact crosses a major statutory enactment boundary. |
| **`C-oracle`** | `Oracle-Version RAG` | Upper bound injecting exact `gold_version_uris` (+ `transitional_version_uris`), separating retrieval error from LLM faithfulness error. |
