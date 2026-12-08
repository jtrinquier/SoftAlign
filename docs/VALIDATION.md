# Validation record — 2026-11-30

- Cloned `https://github.com/jtrinquier/SoftAlign` into a new local directory. No push or commit performed.
- 49 weight archives converted from complete campaign bundles after checksum verification, including all five annealed SW seeds. All source arrays match exactly across conversion under NumPy 1.26.4 and independent loading under NumPy 2.2.6.
- Four notebooks executed top to bottom using real Jupyter kernels on CPU, Python3.12, JAX0.6.2 and Haiku0.0.17. Execution manifest: `notebook_execution.json`.
- Fifteen unit/integration tests cover API failure/timeout/schema handling, chain selection, archive parsing without extraction, missing backbone rejection, reciprocal decoding, hard-SW agreement with the independent reference, NumPy 2 pickle compatibility, all 49 model archives, PLM projection shape, encoder/full-model agreement, padding/tie correspondence equality, batched DS and PLM search, cache reuse and indexed/dense geometry equivalence. All 15 pass on CPU and RTX 4090 (JAX 0.6.2).
- A real public Foldseek job using RCSB1CRN against `afdb-swissprot` completed and returned candidates. The first two exact-version AlphaFold targets were downloaded with verified sequence/length and reranked with `ds_main_seed2`.
- Example historical lDDT: AF-P01542-F1-model_v6 =0.9742233779; AF-P01541-F1-model_v6 =0.9563953488. These are functional-example scores, not benchmark estimates.
- The DS self-alignment example produced historical lDDT=1 and Cα-lDDT=1 for both reciprocal and rescued-SW decoders.

Limits: the four full notebook executions were local CPU runs; inference and search tests also passed on the local RTX 4090. Colab itself was not tested. The public service can change its databases/schema or availability; such changes produce visible errors. Model archives and outputs are separate from unfinished CATH/AFDB benchmark results. The tutorial does not reproduce the full paper training run.

The five annealed SW models also passed example inference using their learned SW penalties; each self-alignment scored lDDT=1. These are functional checks, not additional benchmark measurements. See `model_import_validation.json`.

The local search CLI, original `softalign/search.py`, and notebooks now share the batched DS kernel and native SW decoder. A short RTX 4090 test (3 queries × 32 real external structures, lengths 100–262 residues, selected within a predefined 100–350 range) compares against the previous dense pair loop. Target encoding and cold compilation are reported separately in `local_gpu_validation.json`; warm timings are not whole-benchmark throughput estimates. Search uses one SQLite embedding cache.

The multi-query CLI was executed twice: two newly encoded targets on the first run, two cache hits and no target encoding on the second. The optional TMscore executable was compiled from the existing campaign source and exercised on an annealed-SW pair; it returned 0.1737, separately from the Kabsch diagnostic (0.10588). This is a functional test, not a benchmark result.
