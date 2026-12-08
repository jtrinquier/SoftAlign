"""Cached structure search with the campaign's batched DS / native SW kernels."""
import argparse,csv,json
from pathlib import Path
from softalign.inference import Aligner
from softalign.search import SearchDatabase
from softalign.structures import load_structure
from softalign.timing import phase


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--query',type=Path,nargs='+',required=True)
 p.add_argument('--targets',type=Path,required=True,help='Folder of single-chain .pdb targets')
 p.add_argument('--model',default='ds_main_seed2')
 p.add_argument('--mode',choices=['reciprocal','rescued_sw','trained_sw'])
 p.add_argument('--query-chain');p.add_argument('--target-chain')
 p.add_argument('--embedding-dir',type=Path,help='PLM only: <PDB stem>.npy features in exact residue order, for queries and targets')
 p.add_argument('--cache',type=Path,help='Shared SQLite embedding cache; default: OUTPUT/embeddings.sqlite')
 p.add_argument('--cell-budget',type=int,default=2_000_000,help='Bound DS batch size; one pair is the minimum')
 p.add_argument('--top-k',type=int,default=100,help='Save this many hits per query; 0 saves all. Ranking always searches every supplied target.')
 p.add_argument('--output',type=Path,default=Path('outputs/search'))
 a=p.parse_args()
 if a.top_k<0:p.error('--top-k must be >= 0')
 if len({q.stem for q in a.query})!=len(a.query):p.error('Query stems must be unique')
 a.output.mkdir(parents=True,exist_ok=True)
 targets=[(f.stem,f) for f in sorted(a.targets.glob('*.pdb'))]
 if not targets:p.error('No target .pdb files')
 aligner=Aligner(a.model)
 if (aligner.card['kind']=='plm') != (a.embedding_dir is not None):
  p.error('--embedding-dir is required for PLM mappers and must be omitted for structural models')
 features={name:a.embedding_dir/(name+'.npy') for name,_ in targets} if a.embedding_dir else None
 with phase(a.output,'target_preparation',dict(model=a.model,targets=len(targets),includes_encoding_and_JIT=True)):
  database=SearchDatabase(targets,aligner,a.cache or a.output/'embeddings.sqlite',features,a.target_chain)
 fields=['query','target','model','mode','historical_lddt','lddt_reference','ca_lddt','aligned_pairs','coverage_query','coverage_target']
 failures=[];counts=[]
 pending=a.output/'scores.csv.tmp'
 with pending.open('w') as handle:
  writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader()
  for path in a.query:
   exclude=[name for name,target in targets if target.resolve()==path.resolve()]
   with phase(a.output,'query_search',dict(query=path.stem,model=a.model,mode=a.mode or aligner.default_mode(),includes_query_encoding_and_JIT=True)):
    query=load_structure(path,a.query_chain)
    feature_path=a.embedding_dir/(path.stem+'.npy') if a.embedding_dir else None
    rows,bad=database.search(query,a.mode,feature_path,exclude,a.cell_budget)
   saved=rows[:a.top_k] if a.top_k else rows
   writer.writerows(dict(query=path.stem,**row) for row in saved);handle.flush()
   failures.extend(dict(query=path.stem,**row) for row in bad)
   counts.append(dict(query=path.stem,scored=len(rows),saved=len(saved),failed=len(bad),self_excluded=exclude))
   print(path.stem,'scored',len(rows),'saved',len(saved),'failed',len(bad),flush=True)
 pending.replace(a.output/'scores.csv')
 (a.output/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
 (a.output/'search.json').write_text(json.dumps(dict(model=a.model,model_sha256=aligner.card['sha256'],
   mode=a.mode or aligner.default_mode(),ranking='historical query-normalized lDDT',top_k=a.top_k,
   cache_hits=database.cache_hits,cache_misses=database.cache_misses,queries=counts),indent=2)+'\n')
 print('Cache hits:',database.cache_hits,'new embeddings:',database.cache_misses)
if __name__=='__main__':main()
