"""SoftAlign-Index: Million-scale structural homology search over AlphaFoldDB.

Two-stage native SoftAlign architecture (zero Foldseek/3Di dependency):
  - Stage 1 (CPU inverted index, ~1.9 GB in RAM / 887 MB download from Zenodo):
    K=8,192 structural-word k-means vocabulary over 64-D SoftAlign-DS residue
    embeddings with sublinear TF-IDF weighting, multi-domain windowing (>320 aa ->
    256-aa windows, stride 128), and top-2 soft query assignment. Runs in ~0.1-0.3 s
    across 2,278,845 clustered AlphaFoldDB v4 targets via an auto-compiled C kernel
    (with automatic pure-NumPy fallback).
  - Stage 2 (exact reciprocal Double Softmax alignment + LDDT scoring):
    * Portable mode (default, Colab / laptop friendly): downloads only the top-k
      Stage-1 candidate PDBs from EBI AlphaFoldDB on the fly (with v4/v6/API
      fallback and local caching), encodes them with SoftAlign-DS, and computes
      exact reciprocal Double Softmax alignments and Kabsch superpositions.
    * Offline mode (workstation / server): random-reads precomputed INT8/INT16
      Stage-2 shards (45.8 GB) with zero internet dependency.
"""
from __future__ import annotations

import csv
import ctypes
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from Bio.Data.PDBData import protein_letters_1to3

from .inference import Aligner
from .structures import Structure, download_structure, load_structure

AFDB2M_ZENODO_DOI = "10.5281/zenodo.24976945"
AFDB2M_ZENODO_RECORD_URL = "https://zenodo.org/records/24976945"
AFDB2M_STAGE1_URL = (
    "https://zenodo.org/api/records/24976945/files/"
    "softalign_afdb2m_stage1_index.tar.gz/content"
)
AFDB2M_STAGE1_SHA256 = (
    "89e19fda6aa0c00c9cad21cc4492d17c923544f1792acfce2fa29475eaf16941"
)
AFDB2M_HF_REPO = "jeannetr/softalign-afdb2m-index"
AFDB2M_HF_BASE_URL = (
    f"https://huggingface.co/datasets/{AFDB2M_HF_REPO}/resolve/main"
)
AFDB2M_STAGE1_MIRROR_URL = (
    f"{AFDB2M_HF_BASE_URL}/softalign_afdb2m_stage1_index.tar.gz"
)
_USER_AGENT = "SoftAlign/1.0 (https://github.com/jtrinquier/SoftAlign)"

WINDOW_TRIGGER = 320
WINDOW_SIZE = 256
WINDOW_STRIDE = 128
CA_SCALE = 0.05

_AF_EXACT_RE = re.compile(r"^AF-([A-Za-z0-9]+)-F(\d+)-model_v(\d+)$")
_PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")

_C_STAGE1_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

void accumulate_csc_max(
    const int64_t *col_ptr,
    const uint32_t *win_ids,
    const uint8_t *weights_u8,
    const uint32_t *win_to_target,
    const int64_t *q_words,
    const float *q_weights,
    int64_t n_qwords,
    int64_t n_windows,
    int64_t n_targets,
    float *win_scores,
    float *target_scores
) {
    memset(win_scores, 0, (size_t)n_windows * sizeof(float));
    for (int64_t i = 0; i < n_qwords; ++i) {
        int64_t wid = q_words[i];
        float qw = q_weights[i];
        int64_t lo = col_ptr[wid];
        int64_t hi = col_ptr[wid + 1];
        for (int64_t p = lo; p < hi; ++p) {
            win_scores[win_ids[p]] += (float)weights_u8[p] * qw;
        }
    }
    if (n_windows == n_targets) {
        memcpy(target_scores, win_scores, (size_t)n_targets * sizeof(float));
        return;
    }
    memset(target_scores, 0, (size_t)n_targets * sizeof(float));
    for (int64_t w = 0; w < n_windows; ++w) {
        float s = win_scores[w];
        if (s > 0.0f) {
            uint32_t t = win_to_target[w];
            if (s > target_scores[t]) {
                target_scores[t] = s;
            }
        }
    }
}
"""


def protein_windows(
    length: int,
    trigger: int = WINDOW_TRIGGER,
    size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> List[Tuple[int, int]]:
    """Return (start, end) residue intervals for multi-domain Stage-1 indexing."""
    if length <= trigger:
        return [(0, length)]
    windows: List[Tuple[int, int]] = []
    pos = 0
    while pos + size < length:
        windows.append((pos, pos + size))
        pos += stride
    if not windows or windows[-1][1] < length:
        windows.append((max(0, length - size), length))
    return windows


def dequantize_embeddings_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scale[:, None].astype(np.float32)


def dequantize_ca_int16(
    q: np.ndarray, center: np.ndarray, scale: float = CA_SCALE
) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale) + center[None, :]


def _safe_extract_tar_gz(archive: Path, dest_dir: Path) -> None:
    """Safely extract a tar.gz archive, blocking path traversal and symlinks."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink in archive: {member.name}")
            target = (dest_resolved / member.name).resolve()
            if dest_resolved != target and dest_resolved not in target.parents:
                raise ValueError(f"Unsafe path in archive: {member.name}")
        tf.extractall(dest_resolved)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_stage1_index(
    dest_dir: Path | str,
    url: str = AFDB2M_STAGE1_MIRROR_URL,
    expected_sha256: Optional[str] = AFDB2M_STAGE1_SHA256,
    archive_path: Optional[Path | str] = None,
    keep_archive: bool = False,
    progress_callback: Optional[Callable[[str], None]] = lambda msg: print(msg, flush=True),
) -> Path:
    """Ensure the 2.28M AFDB Stage-1 index exists in dest_dir/stage1_index.

    If archive_path is provided, verifies and extracts from that local tar.gz
    instead of downloading from Zenodo.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir = dest_dir / "stage1_index"
    required = ("centroids.npy", "col_ptr.npy", "idf.npy", "win_ids.npy", "weights_u8.npy")
    if all((stage1_dir / fn).exists() for fn in required):
        if progress_callback:
            progress_callback(f"Stage-1 index already present in {stage1_dir}")
        return stage1_dir

    if archive_path is not None:
        tar_path = Path(archive_path)
        if not tar_path.exists():
            raise FileNotFoundError(f"Local Stage-1 archive not found: {tar_path}")
        if expected_sha256:
            got = _sha256_file(tar_path)
            if got != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {tar_path}: got {got}, expected {expected_sha256}"
                )
        if progress_callback:
            progress_callback(f"Extracting local Stage-1 index from {tar_path} ...")
        _safe_extract_tar_gz(tar_path, dest_dir)
        return stage1_dir

    tar_path = dest_dir / "softalign_afdb2m_stage1_index.tar.gz"
    tmp_path = dest_dir / "softalign_afdb2m_stage1_index.tar.gz.part"
    if not tar_path.exists():
        urls_to_try = [url]
        for fallback in (AFDB2M_STAGE1_URL, AFDB2M_STAGE1_MIRROR_URL):
            if fallback not in urls_to_try:
                urls_to_try.append(fallback)
        last_err: Optional[Exception] = None
        for idx_u, dl_url in enumerate(urls_to_try):
            try:
                if progress_callback:
                    src_label = (
                        f"Hugging Face CDN ({AFDB2M_HF_REPO})"
                        if "huggingface.co" in dl_url
                        else f"Zenodo ({AFDB2M_ZENODO_DOI})"
                    )
                    progress_callback(
                        f"Downloading 2.28M AlphaFoldDB Stage-1 index (~887 MB) from {src_label}..."
                    )
                t0 = time.perf_counter()
                with requests.get(
                    dl_url, stream=True, timeout=120, headers={"User-Agent": _USER_AGENT}
                ) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0))
                    downloaded = 0
                    last_report = 0
                    last_mb = 0
                    h = hashlib.sha256()
                    with tmp_path.open("wb") as f:
                        for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            h.update(chunk)
                            downloaded += len(chunk)
                            if progress_callback:
                                if total > 0:
                                    pct = int(100 * downloaded / total)
                                    if pct >= last_report + 10 or downloaded == total:
                                        last_report = pct
                                        elapsed = max(time.perf_counter() - t0, 1e-3)
                                        mb_s = downloaded / 1e6 / elapsed
                                        progress_callback(
                                            f"  {pct:3d}% ({downloaded/1e6:.0f}/{total/1e6:.0f} MB, {mb_s:.1f} MB/s)"
                                        )
                                elif downloaded - last_mb >= 100_000_000:
                                    last_mb = downloaded
                                    elapsed = max(time.perf_counter() - t0, 1e-3)
                                    progress_callback(
                                        f"  {downloaded/1e6:.0f} MB ({downloaded/1e6/elapsed:.1f} MB/s)"
                                    )
                got = h.hexdigest()
                if expected_sha256 and got != expected_sha256:
                    tmp_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Downloaded archive SHA-256 mismatch: got {got}, expected {expected_sha256}"
                    )
                tmp_path.replace(tar_path)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp_path.unlink(missing_ok=True)
                if idx_u + 1 < len(urls_to_try) and progress_callback:
                    progress_callback(f"  Primary download failed ({exc}); retrying via mirror...")
        if last_err is not None:
            raise last_err
    elif expected_sha256:
        got = _sha256_file(tar_path)
        if got != expected_sha256:
            raise ValueError(
                f"Existing archive SHA-256 mismatch: got {got}, expected {expected_sha256}"
            )

    if progress_callback:
        progress_callback("Extracting Stage-1 index...")
    _safe_extract_tar_gz(tar_path, dest_dir)
    if not keep_archive:
        tar_path.unlink(missing_ok=True)
    if not all((stage1_dir / fn).exists() for fn in required):
        raise RuntimeError(f"Extraction succeeded but Stage-1 files missing in {stage1_dir}")
    if progress_callback:
        progress_callback(f"Stage-1 index ready in {stage1_dir}")
    return stage1_dir


class InvertedIndex:
    """Compact CSC structural-vocabulary inverted index (~1.97 GB for 2.28M AFDB)."""

    def __init__(
        self,
        centroids: np.ndarray,
        idf: np.ndarray,
        col_ptr: np.ndarray,
        win_ids: np.ndarray,
        weights_u8: np.ndarray,
        win_to_target: np.ndarray,
        target_names: List[str],
        target_ordinals: np.ndarray,
    ):
        self.centroids = centroids.astype(np.float32, copy=False)
        self.idf = idf.astype(np.float32, copy=False)
        self.col_ptr = col_ptr.astype(np.int64, copy=False)
        self.win_ids = win_ids.astype(np.uint32, copy=False)
        self.weights_u8 = weights_u8.astype(np.uint8, copy=False)
        self.win_to_target = win_to_target.astype(np.uint32, copy=False)
        self.target_names = target_names
        self.target_ordinals = target_ordinals.astype(np.int64, copy=False)
        self.n_clusters = int(self.centroids.shape[0])
        self.n_windows = int(len(self.win_to_target))
        self.n_targets = int(len(self.target_names))
        self._cn2 = np.sum(self.centroids * self.centroids, axis=1).astype(np.float32)

    @classmethod
    def build_from_postings(
        cls,
        centroids: np.ndarray,
        idf: np.ndarray,
        postings: Sequence[Tuple[int, np.ndarray, np.ndarray]],
        target_names: List[str],
        target_ordinals: np.ndarray,
    ) -> "InvertedIndex":
        K = int(centroids.shape[0])
        n_win = len(postings)
        win_to_target = np.empty(n_win, dtype=np.uint32)
        col_counts = np.zeros(K, dtype=np.int64)
        for wi, (t_idx, words, _) in enumerate(postings):
            win_to_target[wi] = t_idx
            col_counts[words] += 1
        col_ptr = np.zeros(K + 1, dtype=np.int64)
        col_ptr[1:] = np.cumsum(col_counts)
        nnz = int(col_ptr[-1])
        win_ids = np.empty(nnz, dtype=np.uint32)
        weights_u8 = np.empty(nnz, dtype=np.uint8)
        cursor = col_ptr[:-1].copy()
        for wi, (_, words, wq) in enumerate(postings):
            pos = cursor[words]
            win_ids[pos] = wi
            weights_u8[pos] = wq
            cursor[words] += 1
        return cls(
            centroids,
            idf,
            col_ptr,
            win_ids,
            weights_u8,
            win_to_target,
            target_names,
            target_ordinals,
        )

    @classmethod
    def load(cls, folder: Path | str, mmap: bool = True) -> "InvertedIndex":
        folder = Path(folder)
        mode = "r" if mmap else None
        centroids = np.load(folder / "centroids.npy", allow_pickle=False)
        idf = np.load(folder / "idf.npy", allow_pickle=False)
        col_ptr = np.load(folder / "col_ptr.npy", allow_pickle=False)
        win_ids = np.load(folder / "win_ids.npy", mmap_mode=mode, allow_pickle=False)
        weights_u8 = np.load(folder / "weights_u8.npy", mmap_mode=mode, allow_pickle=False)
        win_to_target = np.load(folder / "win_to_target.npy", allow_pickle=False)
        target_ordinals = np.load(folder / "target_ordinals.npy", allow_pickle=False)
        with gzip.open(folder / "target_names.txt.gz", "rt", encoding="utf-8") as f:
            target_names = [line.strip() for line in f if line.strip()]
        return cls(
            centroids,
            idf,
            col_ptr,
            win_ids,
            weights_u8,
            win_to_target,
            target_names,
            target_ordinals,
        )

    def encode_query_vector(
        self, q_emb: np.ndarray, top_words_per_res: int = 2
    ) -> Tuple[np.ndarray, np.ndarray]:
        sc = 2.0 * (q_emb.astype(np.float32) @ self.centroids.T) - self._cn2[None, :]
        if top_words_per_res == 1:
            ids = np.argmax(sc, axis=1)
            u, cnt = np.unique(ids, return_counts=True)
            tf = cnt.astype(np.float32)
        else:
            part = np.argpartition(-sc, top_words_per_res - 1, axis=1)[
                :, :top_words_per_res
            ]
            row_ix = np.arange(len(q_emb))[:, None]
            vals = sc[row_ix, part]
            ord_k = np.argsort(-vals, axis=1)
            top_ids = part[row_ix, ord_k]
            weights = np.tile(
                np.array(
                    [1.0 / (r + 1) for r in range(top_words_per_res)], dtype=np.float32
                ),
                len(q_emb),
            )
            u, inv = np.unique(top_ids.ravel(), return_inverse=True)
            tf = np.bincount(inv, weights=weights).astype(np.float32)
        w = np.log1p(tf) * self.idf[u]
        norm = float(np.linalg.norm(w))
        if norm > 0:
            w = w / norm
        return u.astype(np.int64), (w / 255.0).astype(np.float32)

    def query(
        self, q_emb: np.ndarray, top_k: int = 2000, top_words_per_res: int = 2
    ) -> Tuple[np.ndarray, np.ndarray]:
        q_words, q_weights = self.encode_query_vector(
            q_emb, top_words_per_res=top_words_per_res
        )
        win_scores = np.zeros(self.n_windows, dtype=np.float32)
        for wid, qw in zip(q_words, q_weights):
            lo, hi = int(self.col_ptr[wid]), int(self.col_ptr[wid + 1])
            if lo < hi:
                np.add.at(win_scores, self.win_ids[lo:hi], self.weights_u8[lo:hi] * qw)
        if self.n_windows == self.n_targets:
            t_scores = win_scores
        else:
            nz = np.flatnonzero(win_scores)
            t_scores = np.zeros(self.n_targets, dtype=np.float32)
            if len(nz):
                np.maximum.at(t_scores, self.win_to_target[nz], win_scores[nz])
        k = min(top_k, self.n_targets)
        if k < self.n_targets:
            cand = np.argpartition(-t_scores, k)[:k]
            cand = cand[np.argsort(-t_scores[cand], kind="mergesort")]
        else:
            cand = np.argsort(-t_scores, kind="mergesort")
        return cand.astype(np.int64), t_scores[cand]


def _load_c_stage1_kernel():
    """Compile once and cache the C CSC kernel via ctypes; returns callable or None."""
    if os.environ.get("SOFTALIGN_NO_C_KERNEL") == "1":
        return None
    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        return None
    h = hashlib.sha256(_C_STAGE1_SRC.encode()).hexdigest()[:12]
    cache_dir = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "softalign"
    )
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / f"softalign_{os.getuid()}"
        cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"stage1_csc_{h}.so"
    if not so_path.exists():
        c_path = cache_dir / f"stage1_csc_{h}.c"
        tmp_so = cache_dir / f"stage1_csc_{h}.{os.getpid()}.tmp.so"
        c_path.write_text(_C_STAGE1_SRC)
        res = subprocess.run(
            [gcc, "-O3", "-shared", "-fPIC", str(c_path), "-o", str(tmp_so)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            return None
        tmp_so.replace(so_path)
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.accumulate_csc_max
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        fn.restype = None
        return fn
    except OSError:
        return None


class FastInvertedIndex:
    """Accelerated Stage-1 inverted index using the auto-compiled C CSC kernel."""

    def __init__(self, base_index: InvertedIndex, preload_ram: bool = True):
        self.idx = base_index
        if preload_ram:
            self.col_ptr = np.ascontiguousarray(base_index.col_ptr, dtype=np.int64)
            self.win_ids = np.ascontiguousarray(base_index.win_ids, dtype=np.uint32)
            self.weights_u8 = np.ascontiguousarray(base_index.weights_u8, dtype=np.uint8)
            self.win_to_target = np.ascontiguousarray(
                base_index.win_to_target, dtype=np.uint32
            )
        else:
            self.col_ptr = base_index.col_ptr
            self.win_ids = base_index.win_ids
            self.weights_u8 = base_index.weights_u8
            self.win_to_target = base_index.win_to_target
        self._c_fn = _load_c_stage1_kernel()
        self._win_scores = np.zeros(base_index.n_windows, dtype=np.float32)
        self._target_scores = np.zeros(base_index.n_targets, dtype=np.float32)

    @property
    def backend(self) -> str:
        return "c_ctypes" if self._c_fn is not None else "numpy_fallback"

    def query(
        self, q_emb: np.ndarray, top_k: int = 2000, top_words_per_res: int = 2
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._c_fn is None:
            return self.idx.query(
                q_emb, top_k=top_k, top_words_per_res=top_words_per_res
            )
        q_words, q_weights = self.idx.encode_query_vector(
            q_emb, top_words_per_res=top_words_per_res
        )
        qw_i64 = np.ascontiguousarray(q_words, dtype=np.int64)
        qw_f32 = np.ascontiguousarray(q_weights, dtype=np.float32)
        self._c_fn(
            self.col_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.win_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self.weights_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.win_to_target.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            qw_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            qw_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(len(qw_i64)),
            ctypes.c_int64(self.idx.n_windows),
            ctypes.c_int64(self.idx.n_targets),
            self._win_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._target_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        t_scores = self._target_scores
        k = min(top_k, self.idx.n_targets)
        if k < self.idx.n_targets:
            cand = np.argpartition(-t_scores, k)[:k]
            cand = cand[np.argsort(-t_scores[cand], kind="mergesort")]
        else:
            cand = np.argsort(-t_scores, kind="mergesort")
        return cand.astype(np.int64), t_scores[cand].copy()


class FastShardStore:
    """Optional offline Stage-2 INT8/INT16 shard store (45.8 GB local disk)."""

    def __init__(self, root: Path | str, io_workers: int = 16):
        self.root = Path(root)
        self.s2_dir = self.root / "stage2_shards"
        self.bounds = np.load(self.root / "stage2_shard_bounds.npy", allow_pickle=False)
        self.n_shards = len(self.bounds) - 1
        self._shards = []
        for s in range(self.n_shards):
            sd = self.s2_dir / f"shard_{s:03d}"
            self._shards.append(
                (
                    np.load(sd / "offsets.npy", allow_pickle=False),
                    np.load(sd / "emb_i8.npy", mmap_mode="r", allow_pickle=False),
                    np.load(sd / "emb_sc.npy", mmap_mode="r", allow_pickle=False),
                    np.load(sd / "ca_i16.npy", mmap_mode="r", allow_pickle=False),
                    np.load(sd / "ca_ctr.npy", allow_pickle=False),
                )
            )
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, min(io_workers, self.n_shards))
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def _read_shard_batch(self, shard_id: int, items: List[Tuple[int, int]]):
        offsets, ei8, esc, ci16, cctr = self._shards[shard_id]
        items.sort(key=lambda x: x[1])
        out = []
        for pos, local in items:
            lo, hi = int(offsets[local]), int(offsets[local + 1])
            emb = dequantize_embeddings_int8(np.array(ei8[lo:hi]), np.array(esc[lo:hi]))
            ca = dequantize_ca_int16(np.array(ci16[lo:hi]), cctr[local])
            out.append((pos, emb, ca))
        return out

    def fetch(
        self, target_indices: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        n = len(target_indices)
        embs: List[Optional[np.ndarray]] = [None] * n
        cas: List[Optional[np.ndarray]] = [None] * n
        shard_ids = np.searchsorted(self.bounds, target_indices, side="right") - 1
        by_shard: Dict[int, List[Tuple[int, int]]] = {}
        for pos, (s, tidx) in enumerate(zip(shard_ids.tolist(), target_indices.tolist())):
            by_shard.setdefault(s, []).append((pos, tidx - int(self.bounds[s])))
        futures = [
            self._pool.submit(self._read_shard_batch, s, items)
            for s, items in by_shard.items()
        ]
        for fut in futures:
            for pos, emb, ca in fut.result():
                embs[pos] = emb
                cas[pos] = ca
        return embs, cas  # type: ignore[return-value]


def parse_packed_stage2_record(
    buf: bytes, length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode one packed Stage-2 binary record (12 + 72 * L bytes) -> (emb_fp32, ca_fp32)."""
    expected = 12 + 72 * length
    if len(buf) != expected:
        raise ValueError(f"Packed Stage-2 record size mismatch: got {len(buf)}, expected {expected}")
    ca_ctr = np.frombuffer(buf, dtype="<f4", count=3, offset=0)
    emb_i8 = np.frombuffer(buf, dtype=np.int8, count=length * 64, offset=12).reshape(length, 64)
    emb_sc = np.frombuffer(buf, dtype="<f2", count=length, offset=12 + 64 * length)
    ca_i16 = np.frombuffer(buf, dtype="<i2", count=length * 3, offset=12 + 66 * length).reshape(length, 3)
    return dequantize_embeddings_int8(emb_i8, emb_sc), dequantize_ca_int16(ca_i16, ca_ctr)


class RemoteStage2Store:
    """Zero-disk Stage-2 reader streaming ~18 KB/candidate via HTTP Range requests from Hugging Face.

    Downloads only the tiny `stage2_index.npz` (~2.5 MB) once, then fetches ONLY the exact
    top-k Stage-1 candidate byte ranges from `stage2_packed/shard_XXX.bin` in parallel.
    """

    def __init__(
        self,
        cache_dir: Path | str,
        base_url: str = AFDB2M_HF_BASE_URL,
        io_workers: int = 24,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url.rstrip("/")
        self.io_workers = max(1, io_workers)
        self.timeout = timeout
        self.max_retries = max_retries

        idx_path = self.cache_dir / "stage2_index.npz"
        if not idx_path.exists():
            tmp = idx_path.with_suffix(".part")
            url = f"{self.base_url}/stage2_index.npz"
            r = requests.get(url, timeout=120, headers={"User-Agent": _USER_AGENT})
            r.raise_for_status()
            tmp.write_bytes(r.content)
            tmp.replace(idx_path)

        with np.load(idx_path, allow_pickle=False) as z:
            self.shard_bounds = z["shard_bounds"].astype(np.int64)
            self.lengths = z["lengths"].astype(np.int64)
            self.shard_sizes = z["shard_sizes"].astype(np.int64)

        self.n_shards = len(self.shard_bounds) - 1
        self.n_targets = int(self.shard_bounds[-1])
        self.byte_offsets = np.empty(self.n_targets, dtype=np.int64)
        for s in range(self.n_shards):
            b0, b1 = int(self.shard_bounds[s]), int(self.shard_bounds[s + 1])
            rec_sizes = 12 + 72 * self.lengths[b0:b1]
            self.byte_offsets[b0] = 0
            if b1 - b0 > 1:
                self.byte_offsets[b0 + 1 : b1] = np.cumsum(rec_sizes[:-1])

        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=self.io_workers, pool_maxsize=self.io_workers
        )
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        self._pool = ThreadPoolExecutor(max_workers=self.io_workers)
        self._mem_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self._session.close()

    def _fetch_one(self, tidx: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        cached = self._mem_cache.get(tidx)
        if cached is not None:
            return cached
        s = int(np.searchsorted(self.shard_bounds, tidx, side="right") - 1)
        length = int(self.lengths[tidx])
        lo = int(self.byte_offsets[tidx])
        hi = lo + 12 + 72 * length - 1
        url = f"{self.base_url}/stage2_packed/shard_{s:03d}.bin"
        headers = {"User-Agent": _USER_AGENT, "Range": f"bytes={lo}-{hi}"}
        for attempt in range(self.max_retries):
            try:
                resp = self._session.get(url, headers=headers, timeout=self.timeout)
                if resp.status_code in (200, 206):
                    buf = resp.content
                    if resp.status_code == 200 and len(buf) > (hi - lo + 1):
                        buf = buf[lo : hi + 1]
                    parsed = parse_packed_stage2_record(buf, length)
                    if len(self._mem_cache) < 20000:
                        self._mem_cache[tidx] = parsed
                    return parsed
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.4 * (2 ** attempt))
                    continue
                return None
            except (requests.RequestException, ValueError):
                time.sleep(0.3 * (attempt + 1))
        return None

    def fetch(
        self, target_indices: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
        """Stream top-k target embeddings and CA coordinates in parallel."""
        tidxs = [int(i) for i in target_indices]
        results = list(self._pool.map(self._fetch_one, tidxs))
        embs: List[np.ndarray] = []
        cas: List[np.ndarray] = []
        kept: List[int] = []
        for pos, res in enumerate(results):
            if res is None:
                continue
            embs.append(res[0])
            cas.append(res[1])
            kept.append(pos)
        return embs, cas, kept


def reciprocal_pairs(q_emb: np.ndarray, t_emb: np.ndarray) -> np.ndarray:
    """Compute reciprocal argmax residue pairs (N_pairs, 2) from SoftAlign embeddings."""
    sim = q_emb.astype(np.float32, copy=False) @ t_emb.astype(np.float32, copy=False).T
    row = np.argmax(sim, axis=1)
    col = np.argmax(sim, axis=0)
    qi = np.flatnonzero(col[row] == np.arange(len(q_emb)))
    return np.column_stack((qi, row[qi])).astype(np.int32)


def score_candidates_numpy(
    q_emb: np.ndarray,
    q_ca: np.ndarray,
    cand_embs: Sequence[np.ndarray],
    cand_cas: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact reciprocal Double Softmax LDDT + Ca-LDDT + aligned pair count on CPU."""
    Lq = q_emb.shape[0]
    q_ca32 = q_ca.astype(np.float32)
    dmat = np.linalg.norm(q_ca32[:, None, :] - q_ca32[None, :, :], axis=-1)
    ei, ej = np.where(np.triu(dmat < 15.0, 1))
    qd = dmat[ei, ej].astype(np.float32)
    qo = np.sqrt(qd * qd + np.float32(1e-8))
    valid_q = qo <= 15.0
    denom = float(4.0 * np.sum(valid_q))
    q_arange = np.arange(Lq)

    lddt_out = np.zeros(len(cand_embs), dtype=np.float32)
    calddt_out = np.zeros(len(cand_embs), dtype=np.float32)
    npairs_out = np.zeros(len(cand_embs), dtype=np.int32)
    q32 = q_emb.astype(np.float32, copy=False)

    if denom == 0.0 or len(ei) == 0:
        return lddt_out, calddt_out, npairs_out

    for idx, (te, tca) in enumerate(zip(cand_embs, cand_cas)):
        sim = q32 @ te.astype(np.float32, copy=False).T
        row = np.argmax(sim, axis=1)
        col = np.argmax(sim, axis=0)
        recip = col[row] == q_arange
        npairs_out[idx] = int(np.sum(recip))
        mp = np.where(recip, row, -1)
        a, b = mp[ei], mp[ej]
        present = (a >= 0) & (b >= 0)
        if not np.any(present):
            continue
        pa, pb = a[present], b[present]
        t32 = tca.astype(np.float32, copy=False)
        sq = np.sum((t32[pa] - t32[pb]) ** 2, axis=-1)
        dist_t = np.sqrt(sq)
        diff_ca = np.abs(qd[present] - dist_t)
        calddt_out[idx] = sum(
            np.sum(diff_ca < th) for th in (0.5, 1.0, 2.0, 4.0)
        ) / float(4.0 * len(ei))
        to = np.sqrt(sq + np.float32(1e-8))
        qo_p = qo[present]
        v = (to >= 1e-4) & (to <= 15.0) & (qo_p <= 15.0)
        if np.any(v):
            err = np.sqrt((qo_p[v] - to[v]) ** 2 + np.float32(1e-8))
            s = 0.0
            for th in (0.5, 1.0, 2.0, 4.0):
                z = np.clip((th - err) / 1e-4, -40.0, 40.0)
                s += float(np.sum(1.0 / (1.0 + np.exp(-z))))
            lddt_out[idx] = s / denom
    return lddt_out, calddt_out, npairs_out


def score_candidates_cpu_parallel(
    q_emb: np.ndarray,
    q_ca: np.ndarray,
    cand_embs: Sequence[np.ndarray],
    cand_cas: Sequence[np.ndarray],
    workers: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(cand_embs)
    if workers <= 1 or n < 32:
        return score_candidates_numpy(q_emb, q_ca, cand_embs, cand_cas)
    chunks = []
    step = (n + workers - 1) // workers
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        if lo < hi:
            chunks.append((lo, hi))
    lddt = np.zeros(n, dtype=np.float32)
    calddt = np.zeros(n, dtype=np.float32)
    npairs = np.zeros(n, dtype=np.int32)
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [
            (
                lo,
                hi,
                ex.submit(
                    score_candidates_numpy,
                    q_emb,
                    q_ca,
                    cand_embs[lo:hi],
                    cand_cas[lo:hi],
                ),
            )
            for lo, hi in chunks
        ]
        for lo, hi, fut in futs:
            lh, ca, np_c = fut.result()
            lddt[lo:hi] = lh
            calddt[lo:hi] = ca
            npairs[lo:hi] = np_c
    return lddt, calddt, npairs


def fetch_afdb_structure(
    af_id: str,
    cache_dir: Path,
    session: Optional[requests.Session] = None,
    timeout: float = 30.0,
    max_retries: int = 3,
) -> Optional[Path]:
    """Download an AlphaFoldDB structure from EBI (v6 first -> v4 -> API) with 429 backoff."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = af_id.split(".")[0]
    out = cache_dir / f"{stem}.pdb"
    if out.exists() and out.stat().st_size > 100:
        return out

    sess = session or requests.Session()
    headers = {"User-Agent": _USER_AGENT}
    m = _AF_EXACT_RE.match(stem)
    acc = m.group(1) if m else None
    frag = m.group(2) if m else "1"
    urls: List[str] = []
    if acc is not None:
        # EBI AlphaFoldDB migrated files to v6; try v6 first to avoid wasted 404 requests.
        v6 = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F{frag}-model_v6.pdb"
        urls.append(v6)
    direct = f"https://alphafold.ebi.ac.uk/files/{stem}.pdb"
    if direct not in urls:
        urls.append(direct)

    def _get_with_backoff(url: str) -> Optional[requests.Response]:
        for attempt in range(max_retries):
            try:
                resp = sess.get(url, timeout=timeout, headers=headers)
            except requests.RequestException:
                time.sleep(0.5 * (attempt + 1))
                continue
            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", 1.5 * (2 ** attempt)))
                time.sleep(min(wait, 10.0))
                continue
            return resp
        return None

    text: Optional[str] = None
    for url in urls:
        resp = _get_with_backoff(url)
        if resp is not None and resp.status_code == 200 and "ATOM  " in resp.text[:4000]:
            text = resp.text
            break

    if text is None and acc is not None:
        api = _get_with_backoff(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}")
        if api is not None and api.status_code == 200:
            try:
                rows = api.json()
            except ValueError:
                rows = []
            if isinstance(rows, list) and rows:
                pdb_url = rows[0].get("pdbUrl", "")
                if pdb_url.startswith("https://alphafold.ebi.ac.uk/files/"):
                    resp = _get_with_backoff(pdb_url)
                    if resp is not None and resp.status_code == 200 and "ATOM  " in resp.text[:4000]:
                        text = resp.text

    if text is None:
        return None

    tmp = out.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        tmp.write_text(text)
        tmp.replace(out)
        return out
    except OSError:
        tmp.unlink(missing_ok=True)
        return None


def resolve_query_structure(
    query_input: Path | str,
    cache_dir: Path | str,
    chain: Optional[str] = None,
) -> Tuple[Structure, Path]:
    """Load a query structure from a local PDB/mmCIF file, PDB ID, AF ID, or UniProt accession."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = str(query_input).strip()
    local = Path(raw)
    if local.exists() and local.is_file():
        return load_structure(local, chain=chain), local

    if _AF_EXACT_RE.match(raw):
        p = fetch_afdb_structure(raw, cache_dir)
        if p is None:
            raise FileNotFoundError(f"Could not download AlphaFoldDB model: {raw}")
        return load_structure(p, chain=chain), p

    if _PDB_ID_RE.match(raw):
        p = download_structure(raw.upper(), cache_dir, source="pdb")
        return load_structure(p, chain=chain), p

    # Default: treat as UniProt accession (AlphaFoldDB)
    p = download_structure(raw, cache_dir, source="af")
    return load_structure(p, chain=chain), p


def kabsch_fit(target_ca: np.ndarray, query_ca: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rigid-body Kabsch superposition (rotation, translation) mapping target -> query."""
    t = np.asarray(target_ca, dtype=np.float64)
    q = np.asarray(query_ca, dtype=np.float64)
    if len(t) < 3 or t.shape != q.shape:
        raise ValueError("At least 3 paired CA atoms are required for Kabsch superposition")
    tc, qc = t.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((t - tc).T @ (q - qc))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1.0
    rot = u @ vt
    trans = qc - tc @ rot
    return rot, trans


def write_ca_pdb(xyz: np.ndarray, sequence: Optional[str] = None) -> str:
    """Serialize a CA trace to PDB format."""
    xyz = np.asarray(xyz, dtype=np.float64)
    seq = sequence or ("A" * len(xyz))
    lines = []
    for i, (pt, aa) in enumerate(zip(xyz, seq), 1):
        res = protein_letters_1to3.get(aa, "ALA").upper()
        x, y, z = pt
        lines.append(
            f"ATOM  {i:5d}  CA  {res:3s} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    for i in range(len(xyz) - 1):
        if np.linalg.norm(xyz[i + 1] - xyz[i]) < 4.5:
            lines.append(f"CONECT{i+1:5d}{i+2:5d}")
    return "\n".join(lines + ["END", ""])


def transform_pdb_text(
    pdb_path: Path,
    rotation: np.ndarray,
    translation: np.ndarray,
    chain: Optional[str] = None,
) -> str:
    """Apply Kabsch rotation+translation to all ATOM coordinates of a PDB file."""
    out_lines: List[str] = []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  "):
            if chain is not None and len(line) > 21 and line[21] != chain:
                continue
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=np.float64,
            )
            tx, ty, tz = xyz @ rotation + translation
            out_lines.append(
                f"{line[:30]}{tx:8.3f}{ty:8.3f}{tz:8.3f}{line[54:]}"
            )
        elif line.startswith(("TER", "END")):
            out_lines.append(line)
    if not out_lines or not out_lines[-1].startswith("END"):
        out_lines.append("END")
    return "\n".join(out_lines) + "\n"


def export_top_alignments(
    query_struct: Structure,
    query_path: Optional[Path],
    hits: Sequence[dict],
    out_dir: Path | str,
    count: int = 10,
    fetch_cartoon_cache: Optional[Path | str] = None,
    fetch_cartoon_limit: int = 3,
) -> List[dict]:
    """Export Kabsch-superposed PDBs, per-residue pair CSVs, and a PyMOL script.

    When hits come from Stage-2 compact shards (CA coordinates only), optionally makes
    at most `fetch_cartoon_limit` polite single-file EBI fetches so top hits render as
    full-atom cartoons, gracefully falling back to exact Stage-2 CA traces if offline.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save full-atom query PDB when available (else CA trace)
    q_full_out = out_dir / "query.pdb"
    if query_path is not None and Path(query_path).suffix.lower() == ".pdb" and Path(query_path).exists():
        # Filter to selected query chain so py3Dmol/PyMOL shows only the queried chain
        q_lines = []
        for line in Path(query_path).read_text().splitlines():
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM  ") and len(line) > 21 and line[21] == query_struct.chain:
                q_lines.append(line)
        q_lines.append("END")
        q_full_out.write_text("\n".join(q_lines) + "\n")
        is_full_atom = True
    else:
        q_full_out.write_text(write_ca_pdb(query_struct.ca, query_struct.sequence))
        is_full_atom = False

    # Save summary CSV of all ranked hits
    csv_cols = (
        "rank",
        "target",
        "lddt",
        "ca_lddt",
        "aligned_pairs",
        "coverage_query",
        "coverage_target",
        "kabsch_rmsd",
        "stage1_score",
        "alphafold_url",
    )
    with (out_dir / "top_hits.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for h in hits:
            w.writerow({c: h.get(c, "") for c in csv_cols})

    exported: List[dict] = []
    q_ca = np.asarray(query_struct.ca, dtype=np.float64)
    for h in hits[:count]:
        pairs = h.get("pairs")
        t_ca = h.get("target_ca")
        if pairs is None or t_ca is None or len(pairs) < 3:
            continue
        pairs_arr = np.asarray(pairs, dtype=np.int32)
        t_ca_arr = np.asarray(t_ca, dtype=np.float64)
        qi, ti = pairs_arr[:, 0], pairs_arr[:, 1]
        rot, trans = kabsch_fit(t_ca_arr[ti], q_ca[qi])
        t_ca_fit = t_ca_arr @ rot + trans
        rmsd = float(np.sqrt(np.mean(np.sum((q_ca[qi] - t_ca_fit[ti]) ** 2, axis=1))))

        stem = f"hit_{h['rank']:03d}_{h['target']}"
        out_pdb = out_dir / f"{stem}.pdb"
        t_path = h.get("target_path")
        if (
            t_path is None
            and fetch_cartoon_cache is not None
            and is_full_atom
            and len(exported) < fetch_cartoon_limit
            and _AF_EXACT_RE.match(str(h.get("target", "")))
        ):
            t_path = fetch_afdb_structure(
                h["target"], Path(fetch_cartoon_cache), timeout=8.0, max_retries=1
            )
        if t_path is not None and Path(t_path).exists() and is_full_atom:
            out_pdb.write_text(transform_pdb_text(Path(t_path), rot, trans))
            rep = "cartoon"
        else:
            out_pdb.write_text(write_ca_pdb(t_ca_fit, h.get("target_sequence")))
            rep = "ca_trace"

        t_res_ids = h.get("target_residue_ids")
        with (out_dir / f"{stem}_pairs.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                (
                    "query_index_0based",
                    "target_index_0based",
                    "query_residue",
                    "target_residue",
                    "ca_distance_A",
                )
            )
            for i, j in zip(qi.tolist(), ti.tolist()):
                qr = query_struct.residue_ids[i]
                tr = t_res_ids[j] if t_res_ids is not None else ("A", j + 1, "")
                dist = float(np.linalg.norm(q_ca[i] - t_ca_fit[j]))
                writer.writerow((i, j, f"{qr[0]}:{qr[1]}{qr[2]}", f"{tr[0]}:{tr[1]}{tr[2]}", f"{dist:.3f}"))

        exported.append(
            dict(
                rank=h["rank"],
                target=h["target"],
                file=out_pdb.name,
                pairs_csv=f"{stem}_pairs.csv",
                lddt=h["lddt"],
                aligned_pairs=h["aligned_pairs"],
                kabsch_rmsd=round(rmsd, 3),
                representation=rep,
            )
        )

    (out_dir / "alignments.json").write_text(
        json.dumps(
            dict(
                query=query_struct.name,
                query_pdb="query.pdb",
                note="Pure Kabsch superposition fitted on SoftAlign reciprocal residue pairs.",
                hits=exported,
            ),
            indent=2,
        )
        + "\n"
    )
    (out_dir / "render_pymol.py").write_text(
        """from pathlib import Path
import json
from pymol import cmd

root = Path.cwd()
meta = json.loads((root / "alignments.json").read_text())
for hit in meta["hits"]:
    cmd.reinitialize()
    cmd.load(str(root / meta["query_pdb"]), "query")
    cmd.load(str(root / hit["file"]), "target")
    cmd.hide("everything", "all")
    if hit.get("representation") == "cartoon":
        cmd.show("cartoon", "all")
        cmd.set("cartoon_transparency", 0.15, "target")
    else:
        cmd.show("sticks", "all")
        cmd.set("stick_radius", 0.20)
    cmd.color("0x1D4E89", "query")
    cmd.color("0xD94E34", "target")
    cmd.bg_color("white")
    cmd.orient("all")
    stem = Path(hit["file"]).stem
    cmd.png(str(root / f"{stem}.png"), width=1200, height=900, dpi=150, ray=1)
    cmd.save(str(root / f"{stem}.pse"))
"""
    )
    return exported


class SoftAlignAFDBSearcher:
    """High-level interface to search 2.28M clustered AlphaFoldDB structures.

    Modes:
      - ``remote`` (default, Colab / laptop): downloads only ~887 MB Stage-1 + ~2.5 MB
        Stage-2 byte index, then streams only the top-k candidate embeddings & CA coords
        via HTTP Range requests from Hugging Face (~2-6 s/query, zero EBI 429s).
      - ``offline`` (workstation / HPC): reads local 45.8 GB Stage-2 shards.
      - ``ebi_api`` (fallback): fetches candidate PDBs from EBI AlphaFoldDB.
    """

    def __init__(
        self,
        index_root: Path | str,
        model: str = "ds_main_seed2",
        mode: str = "remote",
        download_cache: Path | str = "/tmp/softalign_afdb_cache",
        hf_base_url: str = AFDB2M_HF_BASE_URL,
        preload_ram: bool = True,
        io_workers: int = 24,
    ):
        self.index_root = Path(index_root)
        self.mode = mode
        self.download_cache = Path(download_cache)
        self.download_cache.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        stage1_dir = (
            self.index_root / "stage1_index"
            if (self.index_root / "stage1_index").is_dir()
            else self.index_root
        )
        self.base_index = InvertedIndex.load(stage1_dir, mmap=not preload_ram)
        self.fast_index = FastInvertedIndex(self.base_index, preload_ram=preload_ram)
        self.store = None
        self.remote_store = None
        if mode == "offline":
            self.store = FastShardStore(self.index_root, io_workers=io_workers)
        elif mode == "remote":
            self.remote_store = RemoteStage2Store(
                cache_dir=self.index_root,
                base_url=hf_base_url,
                io_workers=io_workers,
            )
        elif mode not in ("ebi_api", "portable"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'remote', 'offline', or 'ebi_api'")
        self.aligner = Aligner(model=model)
        self.load_seconds = time.perf_counter() - t0

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
        if self.remote_store is not None:
            self.remote_store.close()

    def search(
        self,
        query_input: Path | str,
        chain: Optional[str] = None,
        stage1_k: int = 500,
        top_k: int = 25,
        download_workers: int = 6,
        cpu_workers: int = 8,
    ) -> dict:
        """Search a query structure against all 2,278,845 AlphaFoldDB representatives."""
        q_struct, q_path = resolve_query_structure(
            query_input, self.download_cache / "queries", chain=chain
        )
        t_enc0 = time.perf_counter()
        q_emb = np.asarray(self.aligner.encode(q_struct), dtype=np.float32)
        q_ca = np.asarray(q_struct.ca, dtype=np.float32)
        t_enc = time.perf_counter() - t_enc0

        # Stage 1: CPU inverted index (~50 ms for 2.28M targets)
        t_s10 = time.perf_counter()
        cand_idx, cand_s1 = self.fast_index.query(
            q_emb, top_k=stage1_k, top_words_per_res=2
        )
        t_s1 = time.perf_counter() - t_s10

        # Stage 2: stream candidate embeddings & CA coords
        t_io0 = time.perf_counter()
        cand_embs: List[np.ndarray] = []
        cand_cas: List[np.ndarray] = []
        kept_pos: List[int] = []
        cand_structs: Dict[int, Tuple[Structure, Path]] = {}
        skipped = 0

        if self.mode == "offline":
            assert self.store is not None
            cand_embs, cand_cas = self.store.fetch(cand_idx)
            kept_pos = list(range(len(cand_idx)))
        elif self.mode == "remote":
            assert self.remote_store is not None
            cand_embs, cand_cas, kept_pos = self.remote_store.fetch(cand_idx)
            skipped = len(cand_idx) - len(kept_pos)
        else:
            cand_names = [self.base_index.target_names[int(i)] for i in cand_idx]
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=download_workers, pool_maxsize=download_workers
            )
            sess.mount("https://", adapter)
            pdb_cache = self.download_cache / "targets"
            with ThreadPoolExecutor(max_workers=download_workers) as ex:
                paths = list(
                    ex.map(
                        lambda nm: fetch_afdb_structure(nm, pdb_cache, session=sess),
                        cand_names,
                    )
                )
            sess.close()
            for pos, p in enumerate(paths):
                if p is None:
                    skipped += 1
                    continue
                try:
                    st = load_structure(p)
                    if len(st.xyz) > 4096:
                        skipped += 1
                        continue
                    emb = np.asarray(self.aligner.encode(st), dtype=np.float32)
                except Exception:
                    skipped += 1
                    continue
                cand_embs.append(emb)
                cand_cas.append(np.asarray(st.ca, dtype=np.float32))
                kept_pos.append(pos)
                cand_structs[len(cand_embs) - 1] = (st, p)
        t_io = time.perf_counter() - t_io0

        # Stage 2: exact reciprocal Double Softmax LDDT scoring
        t_s20 = time.perf_counter()
        if not cand_embs:
            return dict(
                query=q_struct,
                query_path=q_path,
                query_embedding=q_emb,
                hits=[],
                timings=dict(
                    stage1_backend=self.fast_index.backend,
                    query_encode_s=t_enc,
                    stage1_s=t_s1,
                    stage2_fetch_encode_s=t_io,
                    stage2_score_s=0.0,
                    total_s=t_enc + t_s1 + t_io,
                    stage1_k=stage1_k,
                    scored_candidates=0,
                    skipped_candidates=skipped,
                ),
            )

        lddt, ca_lddt, npairs = score_candidates_cpu_parallel(
            q_emb, q_ca, cand_embs, cand_cas, workers=cpu_workers
        )
        t_s2 = time.perf_counter() - t_s20

        kept_idx = cand_idx[kept_pos]
        kept_s1 = cand_s1[kept_pos]
        order = np.lexsort((kept_idx, -lddt))[:top_k]

        hits: List[dict] = []
        for rank, i in enumerate(order.tolist(), 1):
            t_name = self.base_index.target_names[int(kept_idx[i])]
            m = _AF_EXACT_RE.match(t_name)
            uniprot = m.group(1) if m else t_name
            pairs = reciprocal_pairs(q_emb, cand_embs[i])
            rmsd = None
            if len(pairs) >= 3:
                rot, trans = kabsch_fit(cand_cas[i][pairs[:, 1]], q_ca[pairs[:, 0]])
                fit_ca = cand_cas[i][pairs[:, 1]] @ rot + trans
                rmsd = float(
                    np.sqrt(np.mean(np.sum((q_ca[pairs[:, 0]] - fit_ca) ** 2, axis=1)))
                )
            st_info = cand_structs.get(i)
            hits.append(
                dict(
                    rank=rank,
                    ordinal=int(kept_idx[i]),
                    target=t_name,
                    uniprot=uniprot,
                    alphafold_url=f"https://alphafold.ebi.ac.uk/entry/{uniprot}",
                    lddt=float(lddt[i]),
                    ca_lddt=float(ca_lddt[i]),
                    aligned_pairs=int(npairs[i]),
                    coverage_query=float(npairs[i]) / max(1, len(q_emb)),
                    coverage_target=float(npairs[i]) / max(1, len(cand_embs[i])),
                    kabsch_rmsd=round(rmsd, 3) if rmsd is not None else None,
                    stage1_score=float(kept_s1[i]),
                    pairs=pairs,
                    target_ca=cand_cas[i],
                    target_embedding=cand_embs[i],
                    target_path=st_info[1] if st_info else None,
                    target_sequence=st_info[0].sequence if st_info else None,
                    target_residue_ids=st_info[0].residue_ids if st_info else None,
                )
            )

        timings = dict(
            stage1_backend=self.fast_index.backend,
            query_encode_s=t_enc,
            stage1_s=t_s1,
            stage2_fetch_encode_s=t_io,
            stage2_score_s=t_s2,
            total_s=t_enc + t_s1 + t_io + t_s2,
            stage1_k=stage1_k,
            scored_candidates=len(cand_embs),
            skipped_candidates=skipped,
        )
        return dict(
            query=q_struct,
            query_path=q_path,
            query_embedding=q_emb,
            hits=hits,
            timings=timings,
        )
