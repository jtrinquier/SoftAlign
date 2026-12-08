"""Verified revision models and explicit decoding, shared by notebooks and CLI."""
import hashlib,json,os,time
from pathlib import Path
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from .validated.END_TO_END_MODELS import END_TO_END
from .validated.metric_checks import indexed_legacy_lddt,ca_lddt_explicit,kabsch_tm_fixed
from .decoding import decode
from .structures import load_structure

DEFAULT_MODELS=Path(__file__).resolve().parents[1]/'models/revision2026'

def registry(directory=None):
    root=Path(directory or os.environ.get('SOFTALIGN_MODELS',DEFAULT_MODELS))
    return root,json.loads((root/'registry.json').read_text())

def load_model(name='ds_main_seed2',directory=None):
    root,catalog=registry(directory)
    if name not in catalog:raise ValueError(f'Unknown model {name}; available: {list(catalog)}')
    card=catalog[name];path=root/card['file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=card['sha256']:raise ValueError('Model checksum mismatch')
    params={}
    with np.load(path,allow_pickle=False) as arrays:
        if set(arrays.files)!=set(card['layout']):raise ValueError('Weight archive layout mismatch')
        for key,(module,variable) in card['layout'].items():params.setdefault(module,{})[variable]=jnp.asarray(arrays[key])
    return params,card


def encoder_fn(x):
    return END_TO_END(64,64,64,num_encoder_layers=3,k_neighbors=64,augment_eps=0.,dropout=0.,affine=True,soft_max=True).MPNN(*x)
ENCODER=jax.jit(hk.transform(encoder_fn).apply)


def structure_inputs(structure,size=None):
    n=len(structure.xyz)
    if not n or n>4096:raise ValueError('Structural encoder supports 1–4096 residues per chain in this release')
    size=size or next(k for k in (300,600,1280,1536,2048,4096) if k>=n)
    if size<n:raise ValueError('Padding smaller than structure')
    x=np.pad(structure.xyz.astype(np.float32)[None],((0,0),(0,size-n),(0,0),(0,0)))
    mask=np.pad(np.ones((1,n),np.float32),((0,0),(0,size-n)))
    residues=np.pad(np.arange(n,dtype=np.int32)[None],((0,0),(0,size-n)))
    return x,mask,residues,mask.copy()


class Aligner:
    def __init__(self,model='ds_main_seed2',models_directory=None):
        jax.config.update('jax_enable_x64',False)
        jax.config.update('jax_threefry_partitionable',False)
        jax.config.update('jax_default_matmul_precision','highest')
        self.params,self.card=load_model(model,models_directory)
        self.key=jax.random.PRNGKey(0)

    def encode(self,structure):
        if self.card['kind']!='structural':raise ValueError('PLM mapper: use project_embeddings on matching per-residue PLM features')
        return np.asarray(ENCODER(self.params,self.key,structure_inputs(structure)))[0,:len(structure.xyz)]

    def project_embeddings(self,embeddings):
        if self.card['kind']!='plm':raise ValueError('This model expects backbone coordinates')
        p=self.params['projection'];x=np.asarray(embeddings,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=p['w'].shape[0] or not np.isfinite(x).all():raise ValueError('Wrong PLM embedding shape or nonfinite input')
        return np.asarray(jnp.dot(jnp.asarray(x),p['w'],precision=jax.lax.Precision.HIGHEST)+p['b'])

    def default_mode(self):
        group=self.card['group']
        return 'trained_sw' if group.startswith('sw_') else group if group in ('row','column') else 'reciprocal'

    def compare(self,query,target,mode=None,query_embedding=None,target_embedding=None):
        mode=mode or self.default_mode();start=time.perf_counter()
        a=self.encode(query) if query_embedding is None else query_embedding
        b=self.encode(target) if target_embedding is None else target_embedding
        if len(a)!=len(query.xyz) or len(b)!=len(target.xyz):raise ValueError('Embedding/structure residue mismatch')
        if len(a)*len(b)>16_000_000:raise ValueError('Pair too large for notebook dense geometry; use cluster search')
        gap,opening=-1.,-3.
        if mode=='trained_sw':
            if not self.card['group'].startswith('sw_'):raise ValueError('trained_sw requires an SW-trained checkpoint; use rescued_sw for DS')
            def scalar(key):
                values=[np.asarray(v[key]) for v in self.params.values() if key in v]
                if len(values)!=1 or values[0].size!=1:raise ValueError('Missing learned SW penalties')
                return float(values[0].ravel()[0])
            gap,opening=scalar('gap'),scalar('open')
        if mode in ('rescued_sw','trained_sw'):sim=a.astype(float)@b.astype(float).T
        else:sim=np.asarray(jnp.dot(jnp.asarray(a),jnp.asarray(b).T,precision=jax.lax.Precision.HIGHEST))
        pairs=decode(sim,mode,gap,opening)
        unique=len(set(pairs[:,0]))==len(pairs)==len(set(pairs[:,1]))
        reference,partner=(target,query) if mode=='column' else (query,target)
        indices=pairs[:,::-1] if mode=='column' else pairs
        finite=lambda v:float(v) if v is not None and np.isfinite(v) else None
        ca=ca_lddt_explicit(reference.ca,partner.ca,*indices.T) if unique else None
        tm=kabsch_tm_fixed(reference.ca,partner.ca,*indices.T,len(reference.ca)) if unique and len(pairs)>=3 else None
        return dict(model=self.card['id'],mode=mode,pairs=pairs,similarity=sim,
                    historical_lddt=finite(indexed_legacy_lddt(reference.ca,partner.ca,*indices.T)),
                    lddt_reference='target' if mode=='column' else 'query',
                    ca_lddt=finite(ca),kabsch_tm_fixed=finite(tm),aligned_pairs=len(pairs),
                    coverage_query=len(set(pairs[:,0]))/len(query.xyz),coverage_target=len(set(pairs[:,1]))/len(target.xyz),
                    seconds=time.perf_counter()-start)


def search(query,targets,aligner,mode=None,cache=None,query_features=None,target_embeddings=None,
           target_chain=None,exclude=(),cell_budget=2_000_000):
    """Shared batched search; use SearchDatabase directly to reuse across queries."""
    from .search import SearchDatabase
    database=SearchDatabase(targets,aligner,cache,target_embeddings,target_chain)
    return database.search(query,mode,query_features,exclude,cell_budget)
