import http.server
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path
import numpy as np

from softalign.index import (
    CA_SCALE,
    FastInvertedIndex,
    InvertedIndex,
    RemoteStage2Store,
    dequantize_ca_int16,
    dequantize_embeddings_int8,
    export_top_alignments,
    kabsch_fit,
    parse_packed_stage2_record,
    reciprocal_pairs,
    score_candidates_cpu_parallel,
    score_candidates_numpy,
)
from softalign.inference import Aligner
from softalign.structures import load_structure

ROOT = Path(__file__).resolve().parents[1]


class SoftAlignIndexTests(unittest.TestCase):
    def test_c_kernel_matches_numpy_fallback(self):
        rng = np.random.default_rng(123)
        K, D, N = 64, 16, 40
        centroids = rng.normal(size=(K, D)).astype(np.float32)
        idf = rng.uniform(1.0, 4.0, size=(K,)).astype(np.float32)
        postings = []
        names = [f"AF-TEST{i:04d}-F1-model_v4" for i in range(N)]
        for i in range(N):
            # Give some targets 2 windows
            n_win = 2 if i % 3 == 0 else 1
            for _ in range(n_win):
                w = np.sort(rng.choice(K, size=8, replace=False)).astype(np.uint16)
                wq = rng.integers(10, 255, size=8, dtype=np.uint8)
                postings.append((i, w, wq))
        idx = InvertedIndex.build_from_postings(
            centroids, idf, postings, names, np.arange(N)
        )
        fast = FastInvertedIndex(idx, preload_ram=True)
        q_emb = rng.normal(size=(25, D)).astype(np.float32)
        cand_np, sc_np = idx.query(q_emb, top_k=15, top_words_per_res=2)
        cand_c, sc_c = fast.query(q_emb, top_k=15, top_words_per_res=2)
        np.testing.assert_array_equal(cand_np, cand_c)
        np.testing.assert_allclose(sc_np, sc_c, rtol=1e-5, atol=1e-5)

    def test_stage2_scoring_matches_aligner_and_exports_kabsch(self):
        q = load_structure(ROOT / "examples/1CRN.pdb")
        t = load_structure(ROOT / "examples/1UBQ.pdb")
        aligner = Aligner("ds_main_seed2")
        qe = aligner.encode(q)
        te = aligner.encode(t)
        ref = aligner.compare(q, t, mode="reciprocal", query_embedding=qe, target_embedding=te)

        lddt, ca_lddt, npairs = score_candidates_numpy(qe, q.ca, [te], [t.ca])
        lddt_p, ca_p, np_p = score_candidates_cpu_parallel(qe, q.ca, [te], [t.ca], workers=2)
        self.assertAlmostEqual(float(lddt[0]), ref["historical_lddt"], places=4)
        self.assertAlmostEqual(float(ca_lddt[0]), ref["ca_lddt"], places=4)
        self.assertEqual(int(npairs[0]), ref["aligned_pairs"])
        np.testing.assert_allclose(lddt, lddt_p)
        np.testing.assert_allclose(ca_lddt, ca_p)
        np.testing.assert_array_equal(npairs, np_p)

        pairs = reciprocal_pairs(qe, te)
        self.assertEqual(len(pairs), ref["aligned_pairs"])
        rot, trans = kabsch_fit(t.ca[pairs[:, 1]], q.ca[pairs[:, 0]])
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=6)

        with tempfile.TemporaryDirectory() as d:
            hit = dict(
                rank=1,
                target="1UBQ",
                lddt=float(lddt[0]),
                ca_lddt=float(ca_lddt[0]),
                aligned_pairs=int(npairs[0]),
                coverage_query=len(pairs) / len(q.xyz),
                coverage_target=len(pairs) / len(t.xyz),
                kabsch_rmsd=0.0,
                stage1_score=1.0,
                alphafold_url="",
                pairs=pairs,
                target_ca=t.ca,
                target_path=ROOT / "examples/1UBQ.pdb",
                target_sequence=t.sequence,
                target_residue_ids=t.residue_ids,
            )
            exported = export_top_alignments(q, ROOT / "examples/1CRN.pdb", [hit], Path(d), count=1)
            self.assertEqual(len(exported), 1)
            self.assertEqual(exported[0]["representation"], "cartoon")
            self.assertTrue((Path(d) / "query.pdb").exists())
            self.assertTrue((Path(d) / exported[0]["file"]).exists())
            self.assertTrue((Path(d) / "render_pymol.py").exists())
            self.assertTrue((Path(d) / "top_hits.csv").exists())

    def test_remote_stage2_http_range_streaming(self):
        rng = np.random.default_rng(99)
        lens = [37, 112, 64, 19, 85]
        bounds = np.array([0, 3, 5], dtype=np.int64)
        expected = []

        with tempfile.TemporaryDirectory() as tmp:
            srv_root = Path(tmp) / "serve"
            packed_dir = srv_root / "stage2_packed"
            packed_dir.mkdir(parents=True)
            shard_sizes = []

            for s in range(2):
                b0, b1 = int(bounds[s]), int(bounds[s + 1])
                chunks = []
                for idx in range(b0, b1):
                    L = lens[idx]
                    ca_ctr = rng.normal(scale=10.0, size=(3,)).astype("<f4")
                    emb_i8 = rng.integers(-127, 128, size=(L, 64), dtype=np.int8)
                    emb_sc = rng.uniform(0.01, 0.2, size=(L,)).astype("<f2")
                    ca_i16 = rng.integers(-1000, 1000, size=(L, 3), dtype="<i2")
                    rec = ca_ctr.tobytes() + emb_i8.tobytes() + emb_sc.tobytes() + ca_i16.tobytes()
                    e_ref, c_ref = parse_packed_stage2_record(rec, L)
                    np.testing.assert_allclose(e_ref, dequantize_embeddings_int8(emb_i8, emb_sc))
                    np.testing.assert_allclose(c_ref, dequantize_ca_int16(ca_i16, ca_ctr, CA_SCALE))
                    expected.append((e_ref, c_ref))
                    chunks.append(rec)
                data = b"".join(chunks)
                (packed_dir / f"shard_{s:03d}.bin").write_bytes(data)
                shard_sizes.append(len(data))

            np.savez_compressed(
                srv_root / "stage2_index.npz",
                shard_bounds=bounds,
                lengths=np.array(lens, dtype=np.uint16),
                shard_sizes=np.array(shard_sizes, dtype=np.int64),
            )

            class RangeHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    fpath = (srv_root / self.path.lstrip("/")).resolve()
                    if not fpath.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    raw = fpath.read_bytes()
                    rng_hdr = self.headers.get("Range")
                    if rng_hdr and rng_hdr.startswith("bytes="):
                        lo_s, hi_s = rng_hdr[6:].split("-")
                        lo, hi = int(lo_s), int(hi_s)
                        part = raw[lo : hi + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(raw)}")
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers()
                        self.wfile.write(part)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)

                def log_message(self, *args):
                    pass

            httpd = socketserver.TCPServer(("127.0.0.1", 0), RangeHandler)
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                store = RemoteStage2Store(
                    cache_dir=Path(tmp) / "client",
                    base_url=f"http://127.0.0.1:{port}",
                    io_workers=4,
                )
                embs, cas, kept = store.fetch(np.array([4, 1, 0, 3]))
                self.assertEqual(kept, [0, 1, 2, 3])
                for pos, tidx in enumerate([4, 1, 0, 3]):
                    np.testing.assert_allclose(embs[pos], expected[tidx][0])
                    np.testing.assert_allclose(cas[pos], expected[tidx][1])
                store.close()
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
