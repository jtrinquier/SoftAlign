"""Foldseek web API client. GET retries only; submissions are never retried implicitly."""
import csv
import io
import math
from pathlib import Path
import tarfile
import time
from urllib.parse import quote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

FIELDS = 'query,target,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,prob,evalue,bits,qlen,tlen,qaln,taln,tca,tseq'.split(',')

class FoldseekError(RuntimeError):
    pass

class FoldseekClient:
    BASE_URL = 'https://search.foldseek.com/api'

    def __init__(self, base_url=None, timeout=60, session=None):
        self.base_url = (base_url or self.BASE_URL).rstrip('/')
        self.timeout = timeout
        self.session = session or requests.Session()
        if session is None:
            retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504], allowed_methods=['GET'], respect_retry_after_header=True)
            self.session.mount('https://', HTTPAdapter(max_retries=retry))

    def _json(self, method, path, **kwargs):
        response = self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
        response.raise_for_status()
        try:
            return response.json()
        except ValueError as e:
            raise FoldseekError('Server returned non-JSON data: ' + response.text[:200]) from e

    def databases(self):
        data = self._json('GET', '/databases')
        rows = data.get('databases') if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise FoldseekError('Unrecognized database response')
        return [r for r in rows if r.get('status', 'COMPLETE') == 'COMPLETE']

    @staticmethod
    def _extract_atom_records(content, chain=None):
        atoms=[];chains=set()
        for line in content.splitlines():
            if line.startswith('ENDMDL'):break
            if line.startswith(('ATOM  ', 'HETATM')):
                if len(line)<54:raise ValueError('Truncated PDB atom record')
                if line.startswith('HETATM') and line[17:20]!='MSE':continue
                chains.add(line[21])
                if chain is None or line[21]==chain:atoms.append(line)
        if chain is None and len(chains)>1:raise ValueError('Multiple chains: choose query_chain explicitly')
        if not atoms:raise ValueError('No protein atoms found in selected chain')
        return '\n'.join(atoms)+'\nEND\n'

    def submit_search(self, pdb_file_path, databases, mode='3diaa', chain=None):
        if mode not in ('3diaa','3di','tmalign','lolalign'):raise ValueError('Unsupported mode')
        if not databases:raise ValueError('Select at least one database')
        available={r['path'] for r in self.databases() if not any(r.get(k,False) for k in ('motif','rna','complex'))}
        unknown=set(databases)-available
        if unknown:raise ValueError(f'Database unavailable for protein search: {sorted(unknown)}; available: {sorted(available)}')
        pdb=self._extract_atom_records(Path(pdb_file_path).read_text(),chain)
        data=[('q',pdb),('mode',mode)]+[('database[]',db) for db in databases]
        job=self._json('POST','/ticket',data=data)
        if not isinstance(job,dict) or not (job.get('id') or job.get('ticket')):raise FoldseekError(f'Missing ticket: {job}')
        return job

    def wait_for_job(self, ticket_id, interval=5, max_wait=1800, callback=None):
        if interval<=0 or max_wait<=0:raise ValueError('Positive poll interval and timeout required')
        deadline=time.monotonic()+max_wait
        while time.monotonic()<deadline:
            job=self._json('GET','/ticket/'+quote(str(ticket_id),safe=''))
            status=str(job.get('status','')).upper()
            if callback:callback(job)
            if status=='COMPLETE':return dict(job,id=job.get('id',ticket_id))
            if status in ('ERROR','FAILED','UNKNOWN','DELETED','CANCELLED','CANCELED'):raise FoldseekError(f'Ticket {ticket_id}: {job}')
            if status not in ('PENDING','RUNNING','QUEUED'):raise FoldseekError(f'Unknown ticket status: {job}')
            time.sleep(min(interval,max(0,deadline-time.monotonic())))
        raise TimeoutError(f'Ticket {ticket_id} still pending; reuse this ticket to resume, do not resubmit')

    def download_results(self,ticket_id,path,max_bytes=256*1024*1024):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.part')
        with self.session.get(self.base_url+'/result/download/'+quote(str(ticket_id),safe=''),timeout=self.timeout,stream=True) as response:
            response.raise_for_status();total=0
            with tmp.open('wb') as f:
                for chunk in response.iter_content(1024*1024):
                    total+=len(chunk)
                    if total>max_bytes:raise FoldseekError('Result archive exceeds configured download size')
                    f.write(chunk)
        tmp.replace(path)
        return path


def read_results(path,max_uncompressed_bytes=512*1024*1024):
    """Read regular .m8 members in memory; never extract arbitrary archive paths."""
    records=[];total=0;members=0
    with tarfile.open(path,mode='r:*') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.m8') or 'report' in Path(member.name).name.lower():continue
            members+=1;total+=member.size
            if total>max_uncompressed_bytes:raise FoldseekError('Uncompressed results exceed configured limit')
            with archive.extractfile(member) as handle:
                reader=csv.reader(io.TextIOWrapper(handle,encoding='utf-8'),delimiter='\t')
                for number,row in enumerate(reader,1):
                    if not row:continue
                    if len(row) not in (19,21,23):raise FoldseekError(f'{member.name}:{number}: unexpected {len(row)} columns; preserve archive for schema inspection')
                    record=dict(zip(FIELDS,row[:19]));record['database_file']=Path(member.name).name
                    record['native_rank']=number
                    if len(row)>=21:record.update(taxid=row[19],taxname=row[20])
                    for name in ('bits','evalue'):
                        record[name]=float(record[name])
                        if not math.isfinite(record[name]):raise FoldseekError(f'Nonfinite {name}')
                    for name in ('qlen','tlen'):record[name]=int(record[name])
                    records.append(record)
    if not members:raise FoldseekError('Archive has no recognized .m8 result file')
    return records
