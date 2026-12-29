# Criminal Hierarchical Graph Benchmark & Checklists

Bundled assets for the Four-Layer Criminal Hierarchical Knowledge Graph (`server/criminal_hierar_graph.py`):

## Contents (~1.0 MB)
- `criminal_law_processed.json`: 451 Chinese Criminal Law articles with atomic `judge_dep` diagnostic checklists and `related_laws`.
- `crimes_by_part.json`: 4-part Criminal Law charge taxonomy.
- `SHA256SUMS` & `corpus_sources.json`: Corpus checksums and provenance.
- `repro_run/`: Paired 4-arm CAIL stratified evaluation outputs (`48` cases / `79` defendants across 4 criminal-law parts):
  - `arm1_direct_results.json` (Direct LLM)
  - `arm2_naive_rag_results.json` (Naive Vector RAG)
  - `arm3_wo_auditor_results.json` (HierarGraph Direct w/o Hard-Prune Auditor)
  - `arm4_full_results.json` (HierarGraph w/ Per-Clause Hard-Prune Auditor)
  - `repro_summary.json`
