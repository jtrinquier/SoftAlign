"""Explicit hard decoding; rescued SW is reported separately from reciprocal DS."""
import ctypes,hashlib,os,shutil,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np
from .validated.hard_sw_reference import decode_reference

@lru_cache(maxsize=1)
def native_sw():
    compiler=shutil.which('g++')
    if compiler is None:return decode_reference
    source=Path(__file__).parent/'validated/hard_sw_native.cpp'
    key=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    directory=Path(os.environ.get('SOFTALIGN_CACHE',Path.home()/'.cache/softalign'));directory.mkdir(parents=True,exist_ok=True)
    library=directory/f'hard_sw_{key}.so'
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            built=Path(temp)/'decoder.so'
            subprocess.run([compiler,'-O3','-std=c++11','-shared','-fPIC',str(source),'-o',str(built)],check=True,capture_output=True)
            built.replace(library)
    f=ctypes.CDLL(str(library)).decode
    f.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'),ctypes.POINTER(ctypes.c_double)]
    f.restype=ctypes.c_int
    def decode(x,gap,opening):
        x=np.ascontiguousarray(x,dtype=np.float64);pairs=np.empty((min(x.shape),2),np.int32);score=ctypes.c_double()
        k=f(x,*x.shape,gap,opening,pairs,ctypes.byref(score))
        if k<0:raise ValueError('Invalid SW input')
        return score.value,pairs[:k].copy()
    for x in (np.zeros((5,7)),np.random.default_rng(0).normal(size=(13,9))):
        a,p=decode(x,-1.,-3.);b,q=decode_reference(x,-1.,-3.)
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=0);np.testing.assert_array_equal(p,q)
    return decode


def decode(sim,mode='reciprocal',gap=-1.,opening=-3.):
    sim=np.asarray(sim)
    if sim.ndim!=2 or min(sim.shape)<1 or not np.isfinite(sim).all():raise ValueError('Invalid similarity matrix')
    if mode=='reciprocal':
        row=sim.argmax(1);i=np.flatnonzero(sim.argmax(0)[row]==np.arange(len(row)))
        return np.column_stack([i,row[i]])
    if mode=='row':return np.column_stack([np.arange(sim.shape[0]),sim.argmax(1)])
    if mode=='column':return np.column_stack([sim.argmax(0),np.arange(sim.shape[1])])
    if mode not in ('rescued_sw','trained_sw'):raise ValueError(mode)
    if min(sim.shape)<2:raise ValueError('SW requires two residues per structure')
    sim=sim.astype(np.float64)
    if mode=='rescued_sw':sim=(sim-sim.mean())/np.sqrt(np.mean((sim-sim.mean())**2)+1e-6)
    return native_sw()(sim,gap,opening)[1]
