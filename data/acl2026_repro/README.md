# ACL 2026 LegalGraphRAG Official Reproduction Assets

Bundled lightweight artifacts for the in-platform **ACL 2026 · LegalGraphRAG** live replication studio (`server/acl_legalgraphrag.py` & `web/acl-repro.js`):

- **Paper**: *LegalGraphRAG: Hierarchical Legal Graph Retrieval-Augmented Generation* (ACL 2026 Main Long, `DOI: 10.18653/v1/2026.acl-long.1738`)
- **Official Source Repository**: <https://github.com/XMUDeepLIT/LegalGraphRAG>

## Contents (~1.0 MB)
- `criminal_law_processed.json`: Official 451 Chinese Criminal Law articles with atomic `judge_dep` diagnostic checklists and `related_laws`.
- `crimes_by_part.json`: Official 4-part Criminal Law taxonomy.
- `SHA256SUMS` & `corpus_sources.json`: Upstream integrity checksums and provenance.
- `repro_run/`: Paired 4-arm official CAIL stratified evaluation outputs (`48` cases / `79` defendants across all 4 criminal-law parts) scored with the official `evaluation/evaluate_results.py`:
  - `arm1_direct_results.json` (Direct LLM)
  - `arm2_naive_rag_results.json` (Naive RAG)
  - `arm3_wo_auditor_results.json` (LegalGraphRAG w/o Auditor)
  - `arm4_full_results.json` (LegalGraphRAG Full)
  - `repro_summary.json`

## Full 15,196-Node Vector Graph (Optional Local Acceleration)
The full 196 MB pickled graph (`deepseek_hierargraph.pkl`, containing 14,047 CAIL case embeddings + 487 Law embeddings + 601 Crime embeddings + 61 Louvain Cluster embeddings) is excluded from Git for repository hygiene.
- When `repro_LegalGraphRAG/outputs/main_experiment/deepseek_hierargraph.pkl` is present alongside this repo, `server/acl_legalgraphrag.py` automatically loads it for exact 1024-dim cosine retrieval (`hierargraph_pkl_vector` mode).
- When absent (fresh clone), the studio automatically falls back to lexical BM25 retrieval over the bundled official Criminal Law checklists so all UI tabs, live 3-agent runs, and 48-case official CAIL replays remain immediately usable.
