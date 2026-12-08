"""Audited indexed historical/CA lDDT retrieval kernel; float32 dots, float64 geometry."""
import numpy as np
import jax
import jax.numpy as jnp

def neighbors(x,capacity=None):
    d=np.linalg.norm(x[:,None]-x[None,:],axis=-1);i,j=np.where(np.triu(d<15,1));n=len(i)
    assert n>0
    size=capacity or max(256,((n+255)//256)*256);assert size>=n
    return np.pad(i.astype(np.int32),(0,size-n)),np.pad(j.astype(np.int32),(0,size-n)),np.pad(d[i,j],(0,size-n)),np.arange(size)<n

@jax.jit
def evaluate(eq,et,target,lq,lt,ei,ej,qd,ev):
    sim=jnp.einsum('qd,btd->bqt',eq,et,precision=jax.lax.Precision.HIGHEST)
    vq=jnp.arange(eq.shape[0])<lq;vt=jnp.arange(et.shape[1])[None,:]<lt[:,None]
    sim=jnp.where(vq[None,:,None]&vt[:,None,:],sim,-jnp.inf)
    row=jnp.argmax(sim,2);col=jnp.argmax(sim,1)
    reciprocal=jnp.take_along_axis(col,row,axis=1)==jnp.arange(eq.shape[0])[None,:]
    index=jnp.where(vq[None,:]&reciprocal,row,-1)
    a=index[:,ei];b=index[:,ej];present=(a>=0)&(b>=0)&ev[None,:]
    xa=jnp.take_along_axis(target,jnp.maximum(a,0)[...,None],axis=1)
    xb=jnp.take_along_axis(target,jnp.maximum(b,0)[...,None],axis=1)
    sq=jnp.square(xa-xb).sum(-1);diff=jnp.abs(qd[None,:]-jnp.sqrt(sq))
    ca=sum(jnp.sum(present&(diff<th),axis=1) for th in (.5,1.,2.,4.))/(4*jnp.sum(ev))
    qo=jnp.sqrt(qd**2+1e-8);to=jnp.sqrt(sq+1e-8)
    valid=present&(to>=1e-4)&(to<=15)&(qo[None,:]<=15)
    error=jnp.sqrt((qo[None,:]-to)**2+1e-8)
    old=sum(jnp.sum(jnp.where(valid,jax.nn.sigmoid((th-error)/1e-4),0.),axis=1) for th in (.5,1.,2.,4.))/(4*jnp.sum(ev&(qo<=15)))
    return jnp.stack((old,ca)),index.astype(jnp.int16)


# Portable target cache and orchestration shared by CLI and notebooks.
import hashlib
import io
import json
import sqlite3
from pathlib import Path
from .structures import Structure, load_structure
from .timing import phase


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class TargetCache:
    """One SQLite file; content-addressed arrays, no pickle or per-protein files."""
    def __init__(self, path, aligner):
        self.connection = None
        self.hits = self.misses = 0
        implementation = b''.join((Path(__file__).parent / name).read_bytes() for name in (
            'inference.py', 'structures.py', 'validated/MPNN.py', 'validated/END_TO_END_MODELS.py'))
        self.binding = dict(model=aligner.card['sha256'], implementation=_sha(implementation),
                            jax=jax.__version__, device=jax.devices()[0].device_kind)
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(path, timeout=60)
            self.connection.execute('CREATE TABLE IF NOT EXISTS embeddings '
                                    '(key TEXT PRIMARY KEY, checksum TEXT NOT NULL, payload BLOB NOT NULL)')

    def get(self, path, aligner, features=None, chain=None):
        path = Path(path)
        if features is not None:
            features = np.load(features, allow_pickle=False) if isinstance(features, (str, Path)) else np.asarray(features)
        feature_hash = None if features is None else _sha(
            str((features.shape, features.dtype)).encode() + features.tobytes())
        binding = dict(self.binding, structure=_sha(path.read_bytes()), chain=chain, features=feature_hash)
        key = _sha(json.dumps(binding, sort_keys=True).encode())
        found = self.connection.execute('SELECT checksum,payload FROM embeddings WHERE key=?', (key,)).fetchone() if self.connection else None
        if found:
            checksum, payload = found
            if _sha(payload) != checksum:
                raise ValueError('Corrupt embedding cache entry; remove/rebuild the cache')
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                structure = Structure(path.stem, data['xyz'], str(data['sequence']),
                                      json.loads(str(data['residue_ids'])), str(data['chain']))
                embedding = data['embedding']
            self.hits += 1
            return structure, embedding
        structure = load_structure(path, chain)
        embedding = _encode(aligner, structure, features)
        if self.connection:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, embedding=embedding, xyz=structure.xyz,
                                sequence=structure.sequence, chain=structure.chain,
                                residue_ids=json.dumps(structure.residue_ids))
            payload = buffer.getvalue()
            self.connection.execute('INSERT OR REPLACE INTO embeddings VALUES (?,?,?)',
                                    (key, _sha(payload), payload))
            # Commit in bounded groups; interruption only repeats the current group.
            if self.misses % 32 == 31:
                self.connection.commit()
        self.misses += 1
        return structure, embedding

    def close(self):
        if self.connection:
            self.connection.commit()
            self.connection.close()


def _encode(aligner, structure, features=None):
    if isinstance(features, (str, Path)):
        features = np.load(features, allow_pickle=False)
    if aligner.card['kind'] == 'plm':
        if features is None:
            raise ValueError('PLM mapper requires matching per-residue features for every structure')
        embedding = aligner.project_embeddings(features)
    else:
        if features is not None:
            raise ValueError('Structural models consume backbone coordinates, not PLM features')
        embedding = aligner.encode(structure)
    if embedding.shape != (len(structure.xyz), aligner.card['dimension']) or not np.isfinite(embedding).all():
        raise ValueError('Embedding/structure residue count, dimension or finite-value mismatch')
    return embedding


class SearchDatabase:
    """Encode targets once; reuse across queries. DS uses the audited batched kernel.

    Target embeddings and coordinates stay in host memory. Only bounded padded
    batches are sent to the accelerator. For million-target collections use a
    candidate generator such as Foldseek, then rerank the retrieved candidates.
    """
    def __init__(self, targets, aligner, cache=None, target_embeddings=None, target_chain=None):
        self.aligner = aligner
        self.items, self.failures, self.groups = [], [], {}
        targets = list(targets)
        if len({name for name, _ in targets}) != len(targets):
            raise ValueError('Target identifiers must be unique')
        store = TargetCache(cache, aligner)
        try:
            for name, path in targets:
                try:
                    features = None if target_embeddings is None else target_embeddings[name]
                    structure, embedding = store.get(path, aligner, features, target_chain)
                    index = len(self.items)
                    self.items.append((name, structure, embedding))
                    bucket = (len(embedding) + 99) // 100 * 100
                    self.groups.setdefault(bucket, []).append(index)
                except (ValueError, OSError, KeyError) as error:
                    self.failures.append(dict(target=name, error=str(error)))
        finally:
            self.cache_hits, self.cache_misses = store.hits, store.misses
            store.close()

    def search(self, query, mode=None, query_features=None, exclude=(), cell_budget=2_000_000):
        mode = mode or self.aligner.default_mode()
        if mode not in ('reciprocal', 'rescued_sw', 'trained_sw'):
            raise ValueError('Search requires reciprocal, rescued_sw or trained_sw; row/column are pairwise modes')
        if cell_budget < 1:
            raise ValueError('cell_budget must be positive')
        a = _encode(self.aligner, query, query_features)
        rows, failures = [], list(self.failures)
        excluded = set(exclude)
        if not self.items:
            return rows, failures
        if mode != 'reciprocal':
            # C++ SW traceback; indexed geometry shared with pairwise alignment.
            for name, target, b in self.items:
                if name in excluded:
                    continue
                try:
                    result = self.aligner.compare(query, target, mode, query_embedding=a, target_embedding=b)
                    if result['historical_lddt'] is None:
                        raise ValueError('Query has no valid distance neighborhood; lDDT undefined')
                    rows.append(dict(target=name, **{k:v for k,v in result.items() if k not in ('pairs','similarity')}))
                except (ValueError, OSError) as error:
                    failures.append(dict(target=name, error=str(error)))
        else:
            try:
                edges = neighbors(query.ca)
            except AssertionError as error:
                raise ValueError('Query has no distance neighborhood below 15 Å; lDDT undefined') from error
            n = len(a)
            aq = (n + 99) // 100 * 100
            # Geometry must remain float64, while the encoder and dot products
            # retain the trained float32 protocol. Context does not alter encoding.
            with jax.experimental.enable_x64():
                av = jnp.asarray(np.pad(a, ((0, aq-n), (0, 0))), dtype=jnp.float32)
                edge_arrays = tuple(map(jnp.asarray, edges))
                for bt, indices in sorted(self.groups.items()):
                    size = max(1, min(32, cell_budget // max(aq*bt, 8*len(edges[0]))))
                    selected = [i for i in indices if self.items[i][0] not in excluded]
                    for off in range(0, len(selected), size):
                        ix = selected[off:off+size]
                        # Fixed final batch shape avoids an extra JIT compilation.
                        bv = np.zeros((size, bt, a.shape[1]), np.float32)
                        yv = np.zeros((size, bt, 3), np.float64)
                        lengths = np.zeros(size, np.int32)
                        for j, i in enumerate(ix):
                            _, target, b = self.items[i]
                            lengths[j] = len(b)
                            bv[j, :len(b)], yv[j, :len(b)] = b, target.ca
                        scores, maps = jax.device_get(evaluate(av, jnp.asarray(bv), jnp.asarray(yv),
                            np.int32(n), lengths, *edge_arrays))
                        if not np.isfinite(scores[:, :len(ix)]).all():
                            raise ValueError('Nonfinite batched search scores')
                        for j, i in enumerate(ix):
                            name, target, _ = self.items[i]
                            pairs = int((maps[j, :n] >= 0).sum())
                            rows.append(dict(target=name, model=self.aligner.card['id'], mode=mode,
                                historical_lddt=float(scores[0,j]), lddt_reference='query',
                                ca_lddt=float(scores[1,j]), aligned_pairs=pairs,
                                coverage_query=pairs/n, coverage_target=pairs/len(target.xyz)))
        # Stable target order for ties, as in the frozen cluster benchmark.
        order = {name:i for i,(name,_,_) in enumerate(self.items)}
        rows.sort(key=lambda r: (-r['historical_lddt'], order[r['target']]))
        return rows, failures
