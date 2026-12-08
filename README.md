# SoftAlign

**Fast, accurate protein structure alignment and million-scale homology search with Double Softmax.**

[![Open 2.28M AFDB Search in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jtrinquier/SoftAlign/blob/main/Colab/SoftAlign_AFDB2M_Colab.ipynb)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24976945.svg)](https://doi.org/10.5281/zenodo.24976945)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset-softalign--afdb2m--index-blue)](https://huggingface.co/datasets/jeannetr/softalign-afdb2m-index)

## Quick start: Search 2.28M AlphaFoldDB in Google Colab (~3–8 s/query)

Open [`Colab/SoftAlign_AFDB2M_Colab.ipynb`](https://colab.research.google.com/github/jtrinquier/SoftAlign/blob/main/Colab/SoftAlign_AFDB2M_Colab.ipynb) directly in free Google Colab (GPU or CPU — no Google Drive needed):
- **Stage 1** downloads the 887 MB structural-vocabulary index from Zenodo ([`10.5281/zenodo.24976945`](https://doi.org/10.5281/zenodo.24976945)) and filters all **2,278,845 clustered AlphaFoldDB v4 representatives** in ~50–200 ms on CPU.
- **Stage 2** streams only the top-*k* candidate embeddings and Cα coordinates (~18 KB/candidate) via HTTP Range requests from [`jeannetr/softalign-afdb2m-index`](https://huggingface.co/datasets/jeannetr/softalign-afdb2m-index), ranks hits by exact reciprocal Double Softmax **LDDT**, and displays interactive 3D Kabsch superpositions (`py3Dmol`) + downloadable PyMOL sessions.

## Install and run

Python 3.10–3.12 is recommended. The checked environment uses JAX 0.6.2 and Haiku 0.0.17. Keep the repository checkout: model weights are provided under `models/revision2026`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
JAX_PLATFORMS=cpu python align.py examples/1CRN.pdb examples/1UBQ.pdb
```

For a compatible NVIDIA CUDA12 runtime, install `'.[notebook,cuda12]'` instead. Inference/search were checked on CPU and an NVIDIA RTX 4090 with JAX 0.6.2; other GPU/runtime combinations require their own validation. A C++ compiler accelerates hard SW; a slower reference fallback is available.

```bash
python align.py examples/1CRN.pdb examples/1UBQ.pdb --model ds_main_seed2 --mode rescued_sw
python structure_search.py --query examples/1CRN.pdb --targets examples --cache outputs/embeddings.sqlite --output outputs/search
```

The same two commands cover the revision models. Multiple queries reuse target embeddings:

```bash
python structure_search.py --query examples/1CRN.pdb examples/1UBQ.pdb --targets examples --cache outputs/embeddings.sqlite --output outputs/search
python align.py examples/1CRN.pdb examples/1UBQ.pdb --model sw_linear3to1_main_seed2 --mode trained_sw
# For PLM models, supply matching per-residue feature arrays (not newly generated implicitly):
python align.py query.pdb target.pdb --model prott5_ds128_main_seed2 --query-embedding query.npy --target-embedding target.npy
python structure_search.py --query query.pdb --targets pdbs --model prott5_ds128_main_seed2 --embedding-dir prott5_features --output outputs/prott5_search
```

`--embedding-dir` contains `<PDB stem>.npy` arrays in exact structure residue order. Features must come from the corresponding training PLM; dimensions alone do not establish provenance. Search ranks every supplied target and saves the first 100 by default (`--top-k 0` saves all). Self exclusion uses exact input paths; curated benchmarks must supply their own identifier-based exclusion. Search returns lDDT scores and coverage; use `align.py` for explicit correspondences and the Kabsch diagnostic. For many queries in Python, construct `softalign.search.SearchDatabase` once and reuse `.search(...)`. Target arrays reside in host memory; million-target use requires candidate retrieval or the cluster workflow.

For downloaded structures, use `python align.py 1CRN 1UBQ --source pdb`, or UniProt accessions with `--source af`. Multiple-chain files require explicit chain selection. Missing backbone atoms cause an explicit failure, rather than silent residue deletion. The revised CLI uses explicit query/target inputs; the old `--pdb1_id` and `--use_scope_database` interfaces are superseded by the examples above.

## Notebooks

| Notebook | Purpose | Colab |
|---|---|---|
| [2.28M AlphaFoldDB search](Colab/SoftAlign_AFDB2M_Colab.ipynb) | Interactive search of all 2.28M clustered AFDB v4 via SoftAlign-Index (Stage-1 CPU + Stage-2 HTTP Range streaming) + 3D `py3Dmol` + PyMOL export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jtrinquier/SoftAlign/blob/main/Colab/SoftAlign_AFDB2M_Colab.ipynb) |
| [Pairwise alignment](Colab/COLAB_SoftAlign.ipynb) | Pairwise SoftAlign-DS / SoftAlign-SW alignment, similarity matrix, LDDT, and 3D Kabsch superposition | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jtrinquier/SoftAlign/blob/main/Colab/COLAB_SoftAlign.ipynb) |
| [Local structure search](Colab/Structure_Search_SoftAlign.ipynb) | Exhaustive SoftAlign-DS search over a custom folder of `.pdb` / `.cif` structures with SQLite embedding caching | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jtrinquier/SoftAlign/blob/main/Colab/Structure_Search_SoftAlign.ipynb) |
| [Foldseek API](Foldseek_API.ipynb) | Rerank Foldseek server candidates with SoftAlign-DS | — |
| [Training tutorial](Colab/SoftAlign_training.ipynb) | Minimal 2-update software demonstration (not paper training) | — |

## Models and decoders

49 verified checkpoints are currently included: DS (5 main +4 robustness runs), row (5), column (5), SW fixed-temperature (5), SW annealed 3→1 (5), and ESM2/ProtT5 projections (64/128 dimensions, 5 seeds each). Each model has a source-checkpoint hash, selected validation checkpoint, architecture and NumPy archive checksum in [the registry](models/revision2026/registry.json). Weights load with `allow_pickle=False`.

All five annealed SW checkpoints are included. To refresh compact completed bundles from Jean Zay and regenerate the registry:

```bash
bash tools/fetch_models.sh
```

The default `ds_main_seed2` is a fixed example, not a checkpoint selected for best CATH/test results. Seed0 contributed to protocol development; it must not be described as a fully independent confirmatory run.

- `reciprocal`: reciprocal argmax of float32 embedding dot products.
- `rescued_sw`: hard SW on z-scored float64 similarities, fixed gap/open penalties −1/−3; reported separately.
- `trained_sw`: hard SW using learned penalties from an SW-trained checkpoint.
- `row` / `column`: directional correspondences for pairwise alignment; multiple residues may share a partner. Column geometry uses the target as its reference. For search with these encoders, select `reciprocal` or `rescued_sw` explicitly.

PLM checkpoints are **mappers**, not the foundation models. Use `Aligner('esm2_ds64_main_seed0').project_embeddings(features)` on the corresponding per-residue ESM2 features; ProtT5 models require their training-compatible ProtT5 features. Wrong feature dimensions are rejected. Generating foundation-model embeddings is a separate, potentially expensive step.

## Foldseek API behavior

The client checks available database names, reports failed/unknown jobs, bounds polling/downloads, and reuses saved tickets. A timed-out submission without a saved ticket is not automatically repeated. Archives are parsed without extracting arbitrary paths. Native results and target failures remain available.

The notebook resolves **exact AlphaFold model versions** and checks the full target sequence and residue count before scoring. It does not silently reconstruct a backbone from Cα-only coordinates. Unsupported identifiers are listed as failures. Candidate recall is limited by the Foldseek search and the selected candidate budget.

The implementation follows the [official API server](https://github.com/soedinglab/MMseqs2-App/blob/master/backend/server.go) and [result format](https://github.com/soedinglab/MMseqs2-App/blob/master/backend/worker.go). The live example was checked against `afdb-swissprot` on 2026-11-30 using public RCSB 1CRN and two candidates.

## Scores, time and reproducibility

Historical query-normalized lDDT is the search score. Cα-lDDT is reported under a separate name. `kabsch_tm_fixed` is a least-squares fixed-correspondence diagnostic, **not** the optimized TMscore/TM-align score used in the paper. For optimized fixed-correspondence TM-score, supply `align.py --tmscore-binary /path/to/TMscore`; the executable hash and full reference length are recorded. This optimizes superposition of the supplied alignment, rather than finding a new TM-align alignment. Undefined geometry is returned as `None`; many-to-one directional maps are not passed to a one-to-one metric.

Timing records include actual CPU/GPU hardware, thread settings, wall time and failures. Public API time combines queue and server execution and cannot be used as a hardware-controlled Foldseek benchmark. The CLI, local-search notebook and API reranking share the cluster DS scoring kernel (float32 similarities, float64 indexed geometry), length buckets and bounded batches. SW uses the native C++ traceback and indexed geometry. Target embeddings are reused in one content-addressed SQLite cache; models, source structures and feature changes invalidate cache entries. Actual throughput depends on hardware and query/target lengths; no 4090/V100 speed equivalence is assumed. Compilation, target preparation and query stages are recorded separately.

See [reproducibility details](docs/REPRODUCIBILITY.md), [notebook execution results](docs/notebook_execution.json), and [validation record](docs/VALIDATION.md).

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -v
```
