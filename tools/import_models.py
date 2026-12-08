"""Convert trusted campaign pickles to verified NumPy archives. Never load arbitrary pickles."""
import argparse,hashlib,io,json,pickle
from pathlib import Path
import numpy as np

class CampaignUnpickler(pickle.Unpickler):
 """Read trusted NumPy 2 array pickles with NumPy 1.26 as well.

 Only the array reconstruction symbol used by our bundles is remapped.
 This does not make pickle safe for untrusted files.
 """
 def find_class(self,module,name):
  try:
   return super().find_class(module,name)
  except ModuleNotFoundError:
   if (module,name)==('numpy._core.numeric','_frombuffer'):
    return super().find_class('numpy.core.numeric',name)
   raise

def load_campaign_params(data):
 return CampaignUnpickler(io.BytesIO(data)).load()

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def convert(source,output):
 registry={};output.mkdir(exist_ok=True,parents=True)
 for bundle in sorted(p for root in source for p in root.rglob('bundle.json')):
  meta=json.loads(bundle.read_text());folder=bundle.parent;p=folder/'best_params.pkl'
  if not meta.get('complete') or not p.exists():continue
  if sha(p)!=meta['files']['best_params.pkl']:raise ValueError(f'Weight checksum mismatch: {p}')
  config_path=folder/'configuration.json'
  if sha(config_path)!=meta['files']['configuration.json']:raise ValueError(f'Configuration checksum mismatch: {config_path}')
  config=json.loads(config_path.read_text())
  name=f"{config['group']}_{config['split']}_seed{config['seed']}"
  params=load_campaign_params(p.read_bytes());flat={};layout={}
  for module,values in params.items():
   for variable,value in values.items():
    key=f'p{len(flat):04d}';array=np.asarray(value)
    if not np.isfinite(array).all():raise ValueError(name)
    flat[key]=array;layout[key]=[module,variable]
  path=output/(name+'.npz');np.savez_compressed(path,**flat)
  kind=config['kind'];group=config['group']
  card=dict(id=name,kind=kind,group=group,seed=config['seed'],split=config['split'],dimension=config['dimension'],
       file=path.name,sha256=sha(path),layout=layout,source_weights_sha256=sha(p),
       source_bundle_sha256=sha(bundle),selection=meta.get('selection'),selected=meta.get('selected'),
       architecture='ProteinMPNN encoder: 3 layers, 64 hidden/features, 64 neighbors' if kind=='structural' else 'Frozen PLM per-residue embeddings + trained affine projection',
       expected_input='N/CA/C; reconstructed CB; one chain; sequential residue indices' if kind=='structural' else 'Per-residue ESM2/ProtT5 embeddings matching training',
       seed0_protocol_development=(kind=='structural' and group=='ds' and config['seed']==0))
  if kind=='plm':
   protocol=folder/'protocol.json'
   if protocol.exists():card['training_protocol_sha256']=sha(protocol)
  registry[name]=card
 missing=[f'sw_linear3to1_main_seed{i}' for i in range(5) if f'sw_linear3to1_main_seed{i}' not in registry]
 (output/'missing_models.json').write_text(json.dumps(dict(reason='Weights not present in imported complete bundles',ids=missing),indent=2)+'\n')
 (output/'registry.json').write_text(json.dumps(registry,indent=2)+'\n')
 print('EXPORTED',len(registry),'verified models',output)
 return registry
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path,nargs='+');p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'models/revision2026');a=p.parse_args();convert(a.source,a.output)
