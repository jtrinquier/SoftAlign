"""Pairwise inference with audited revision models; run --help for inputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from softalign.inference import Aligner
from softalign.structures import load_structure,download_structure

def main():
 p=argparse.ArgumentParser();p.add_argument('query',nargs='?',default='examples/1CRN.pdb');p.add_argument('target',nargs='?',default='examples/1UBQ.pdb')
 p.add_argument('--source',choices=['local','af','pdb'],default='local');p.add_argument('--query-chain');p.add_argument('--target-chain')
 p.add_argument('--model',default='ds_main_seed2');p.add_argument('--mode',choices=['reciprocal','rescued_sw','trained_sw','row','column'])
 p.add_argument('--query-embedding',type=Path,help='PLM per-residue .npy features in exact query residue order')
 p.add_argument('--target-embedding',type=Path,help='PLM per-residue .npy features in exact target residue order')
 p.add_argument('--tmscore-binary',type=Path,help='Optional TMscore executable: optimize superposition of the fixed matched residues')
 p.add_argument('--output',type=Path,default=Path('outputs/pair'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 paths=[Path(x) if a.source=='local' else download_structure(x,a.output/'structures',a.source) for x in (a.query,a.target)]
 q,t=[load_structure(x,c) for x,c in zip(paths,(a.query_chain,a.target_chain))]
 from softalign.search import _encode
 aligner=Aligner(a.model)
 if aligner.card['kind']=='plm' and not (a.query_embedding and a.target_embedding):
  p.error('PLM models require --query-embedding and --target-embedding')
 embeddings=[_encode(aligner,structure,features) for structure,features in ((q,a.query_embedding),(t,a.target_embedding))]
 r=aligner.compare(q,t,a.mode,query_embedding=embeddings[0],target_embedding=embeddings[1])
 if a.tmscore_binary:
  from softalign.validated.metric_checks import matched_tm
  reference,partner=(t,q) if r['mode']=='column' else (q,t)
  pairs=r['pairs'][:,::-1] if r['mode']=='column' else r['pairs']
  r['tm_score']=matched_tm(a.tmscore_binary.resolve(),reference.ca,partner.ca,*pairs.T)
  r['tm_score_reference_length']=len(reference.xyz)
  r['tm_score_binary_sha256']=hashlib.sha256(a.tmscore_binary.read_bytes()).hexdigest()
 np.savez_compressed(a.output/'alignment.npz',pairs=r.pop('pairs'),similarity=r.pop('similarity'))
 r['residue_ids_query']=q.residue_ids;r['residue_ids_target']=t.residue_ids
 (a.output/'scores.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
