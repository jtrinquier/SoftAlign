"""Single-chain PDB inputs with explicit residue mapping and no silent deletions."""
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import requests
from Bio.PDB import MMCIFParser, PDBParser
from Bio.Data.PDBData import protein_letters_3to1_extended

@dataclass
class Structure:
    name: str
    xyz: np.ndarray
    sequence: str
    residue_ids: list
    chain: str

    @property
    def ca(self):return self.xyz[:,1]


def load_structure(path,chain=None):
    path=Path(path)
    is_cif=path.suffix.lower() in ('.cif','.mmcif')
    parser=MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    model=next(parser.get_structure(path.stem,path).get_models())
    chains=[c for c in model if any(r.resname in protein_letters_3to1_extended for r in c)]
    if chain is None:
        if len(chains)!=1:raise ValueError(f'{path.name}: select one of the protein chains {[c.id for c in chains]}')
        selected=chains[0]
    else:
        selected=next((c for c in chains if c.id==chain),None)
        if selected is None:raise ValueError(f'{path.name}: chain {chain!r} not found')
    residues=[r for r in selected if r.resname in protein_letters_3to1_extended]
    if not residues:raise ValueError('No protein residues')
    missing=[r.id for r in residues if not all(a in r for a in ('N','CA','C'))]
    if missing:raise ValueError(f'{path.name}: incomplete N/CA/C backbone at {missing[:8]}; provide a complete backbone')
    if is_cif:
        x=np.array([[np.asarray(r[a].get_coord(),dtype=np.float64) for a in ('N','CA','C')] for r in residues],dtype=np.float64)
    else:
        # Parse coordinates as float64 from PDB text rather than Bio.PDB's float32 coordinates.
        coords={}
        for line in path.read_text().splitlines():
            if line.startswith('ENDMDL'):break
            if not line.startswith(('ATOM  ','HETATM')) or line[21]!=selected.id:continue
            atom=line[12:16].strip()
            if atom not in ('N','CA','C'):continue
            key=(int(line[22:26]),line[26],atom,line[16])
            coords[key]=[float(line[i:i+8]) for i in (30,38,46)]
        x=np.array([[coords[(r.id[1],r.id[2],a,r[a].get_altloc())] for a in ('N','CA','C')] for r in residues],dtype=np.float64)
    def unit(v):return v/np.sqrt(np.square(v).sum(-1,keepdims=True)+1e-8)
    a,b,c=x[:,2],x[:,0],x[:,1];bc=unit(b-c);normal=unit(np.cross(b-a,bc))
    cb=c+1.522*np.cos(1.927)*bc+1.522*np.sin(1.927)*np.cos(-2.143)*np.cross(normal,bc)-1.522*np.sin(1.927)*np.sin(-2.143)*normal
    xyz=np.concatenate([x,cb[:,None]],axis=1)
    if not np.isfinite(xyz).all():raise ValueError('Nonfinite coordinates')
    return Structure(path.stem,xyz,''.join(protein_letters_3to1_extended[r.resname] for r in residues),
                     [(selected.id,r.id[1],r.id[2].strip()) for r in residues],selected.id)


def download_structure(identifier,directory,source='af',session=None):
    """Download original full-backbone structure; AF model version resolved via metadata."""
    session=session or requests.Session();directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    fallback_acc=None
    if source=='pdb':
        if not re.fullmatch(r'[0-9A-Za-z]{4}',identifier):raise ValueError('Expected a four-character PDB ID')
        url=f'https://files.rcsb.org/download/{identifier.upper()}.pdb'
    elif source=='af':
        exact=re.fullmatch(r'AF-([A-Za-z0-9]+)-F(\d+)-model_v(\d+)',identifier)
        if exact:
            url=f'https://alphafold.ebi.ac.uk/files/{identifier}.pdb'
            fallback_acc=exact.group(1)
        else:
            if not re.fullmatch(r'[A-Za-z0-9]+',identifier):raise ValueError('Expected a UniProt accession or exact AF model ID')
            r=session.get(f'https://alphafold.ebi.ac.uk/api/prediction/{identifier}',timeout=60);r.raise_for_status();rows=r.json()
            if not isinstance(rows,list) or not rows:raise ValueError('AF accession has no available model')
            url=rows[0]['pdbUrl']
            if not url.startswith('https://alphafold.ebi.ac.uk/files/'):raise ValueError('Unexpected AF download URL')
    else:raise ValueError('source must be af or pdb')
    path=directory/(identifier+'.pdb')
    if path.exists():
        PDBParser(QUIET=True).get_structure(path.stem,path)
        return path
    r=session.get(url,timeout=90)
    if r.status_code==404 and fallback_acc is not None:
        api=session.get(f'https://alphafold.ebi.ac.uk/api/prediction/{fallback_acc}',timeout=60)
        if api.ok:
            rows=api.json()
            if isinstance(rows,list) and rows and rows[0].get('pdbUrl','').startswith('https://alphafold.ebi.ac.uk/files/'):
                r=session.get(rows[0]['pdbUrl'],timeout=90)
    r.raise_for_status()
    if not any(line.startswith('ATOM  ') for line in r.text.splitlines()):raise ValueError('Download is not a PDB structure')
    tmp=path.with_suffix('.part');tmp.write_text(r.text)
    PDBParser(QUIET=True).get_structure(path.stem,tmp)
    tmp.replace(path)
    return path
