"""Create a reviewable Colab ZIP, excluding Git internals, caches and runtime data."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
archive=ROOT.parent/'SoftAlign_release_notebooks.zip'
excluded={'.git','__pycache__','.ipynb_checkpoints','.venv','outputs','model_sources'}
files=[]
for path in sorted(ROOT.rglob('*')):
 rel=path.relative_to(ROOT)
 if not path.is_file() or any(p in excluded or p.endswith('.egg-info') for p in rel.parts) or path.name=='.DS_Store':continue
 files.append(path)
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
 for path in files:out.write(path,arcname=str(Path('SoftAlign_release')/path.relative_to(ROOT)))
with zipfile.ZipFile(archive) as check:
 assert check.testzip() is None
 required={'SoftAlign_release/Foldseek_API.ipynb','SoftAlign_release/models/revision2026/registry.json','SoftAlign_release/softalign/validated/hard_sw_native.cpp'}
 assert required<=set(check.namelist())
print(json.dumps(dict(archive=str(archive),files=len(files),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest()),indent=2))
