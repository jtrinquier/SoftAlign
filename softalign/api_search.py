"""Resumable Foldseek candidate search and full-backbone SoftAlign reranking."""
import csv,hashlib,json,re
from pathlib import Path
import requests
from .foldseek_client import FoldseekClient,read_results
from .structures import load_structure,download_structure
from .timing import phase


def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def candidates(query_pdb,output,databases=('afdb50',),query_chain=None,max_hits=20,client=None,callback=print):
    if not 1<=max_hits<=1000:raise ValueError('max_hits must be 1–1000')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);client=client or FoldseekClient()
    query=load_structure(query_pdb,query_chain)
    binding=dict(query_sha256=hashlib.sha256(Path(query_pdb).read_bytes()).hexdigest(),chain=query.chain,
                 databases=list(databases),mode='3diaa',server=client.base_url)
    config=output/'query.json'
    if config.exists() and json.loads(config.read_text())!=binding:raise ValueError('Output contains another query/configuration; choose a new directory')
    save(config,binding);ticket_path=output/'ticket.json';archive=output/'results.tar.gz'
    if not archive.exists():
        if ticket_path.exists():job=json.loads(ticket_path.read_text())
        else:
            intent=output/'submission_intent.json'
            if intent.exists():
                raise RuntimeError('A previous submission has no saved ticket. Inspect submission_intent.json before submitting again; the server may already have accepted it.')
            # Persist the selected database versions/options for reproducibility.
            save(output/'databases.json',client.databases())
            with phase(output,'api_submission'):
                save(intent,dict(status='submitting',binding=binding))
                job=client.submit_search(query_pdb,list(databases),chain=query.chain);save(ticket_path,job)
                save(intent,dict(status='ticket_saved',ticket=job.get('id') or job.get('ticket')))
        ticket=job.get('id') or job.get('ticket')
        with phase(output,'api_queue_and_remote_execution',{'ticket':ticket,'note':'Public-server queue and compute cannot be separated; NOT local Foldseek benchmark time'}):
            client.wait_for_job(ticket,callback=lambda state:callback(f"Foldseek {ticket}: {state['status']}"))
        with phase(output,'api_download'):client.download_results(ticket,archive)
    rows=read_results(archive);seen=set();selected=[]
    # Preserve each database's native order, round robin across databases if >1 requested.
    databases_rows={}
    for row in rows:databases_rows.setdefault(row['database_file'],[]).append(row)
    for i in range(max((len(v) for v in databases_rows.values()),default=0)):
        for entries in databases_rows.values():
            if i>=len(entries):continue
            row=entries[i];identifier=row['target'].split()[0]
            if identifier in seen:continue
            seen.add(identifier);selected.append(row)
            if len(selected)>=max_hits:break
        if len(selected)>=max_hits:break
    save(output/'native_hits.json',rows)
    manifest=[];targets=[]
    with phase(output,'candidate_structure_downloads',{'selected_hits':len(selected)}):
        for row in selected:
            identifier=row['target'].split()[0];record=dict(target=identifier,native_rank=row['native_rank'],database_file=row['database_file'],bits=row['bits'],evalue=row['evalue'])
            try:
                exact=re.fullmatch(r'(AF-[A-Za-z0-9]+-F\d+-model_v\d+)(?:\.pdb)?(?:_[A-Za-z0-9])?',identifier)
                if not exact:raise ValueError('Not an AlphaFold model ID; full-backbone resolver not implemented for this database')
                path=download_structure(exact.group(1),output/'structures',source='af',session=client.session)
                structure=load_structure(path)
                if structure.sequence!=row['tseq']:raise ValueError('Downloaded sequence differs from Foldseek target sequence; not reranked')
                if len(structure.xyz)!=row['tlen']:raise ValueError('Downloaded residue count differs from search database')
                record.update(status='ready',path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),backbone='original AlphaFold model')
                targets.append((identifier,path))
            except (ValueError,OSError,requests.RequestException) as e:
                record.update(status='failed',error=str(e))
            manifest.append(record);save(output/'candidates.json',manifest)
            callback(f"Candidates {len(manifest)}/{len(selected)}: {identifier} {record['status']}")
    if not selected:save(output/'candidates.json',[])
    return query,targets,manifest


def rerank(query,targets,output,model='ds_main_seed2',mode=None):
    from .inference import Aligner
    from .search import SearchDatabase
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    aligner=Aligner(model)
    if aligner.card['kind']!='structural':
        raise ValueError('API reranking requires a structural model; use SearchDatabase with supplied features for PLM mappers')
    with phase(output,'softalign_target_preparation',{'model':model,'model_sha256':aligner.card['sha256'],'targets':len(targets),'includes_encoding_and_JIT':True}):
        database=SearchDatabase(targets,aligner,cache=output/'embeddings.sqlite')
    with phase(output,'softalign_query_and_rerank',{'model':model,'mode':mode or aligner.default_mode(),'includes_query_encoding_and_JIT':True}):
        results,failures=database.search(query,mode)
    fields=['target','model','mode','historical_lddt','lddt_reference','ca_lddt','kabsch_tm_fixed','aligned_pairs','coverage_query','coverage_target','seconds']
    with (output/'scores.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(results)
    save(output/'reranking_failures.json',failures)
    save(output/'reranking.json',dict(model=model,model_sha256=aligner.card['sha256'],requested_targets=len(targets),scored_targets=len(results),failures=len(failures),
         cache_hits=database.cache_hits,cache_misses=database.cache_misses,
         ranking='historical query-normalized lDDT',candidate_conditioned=True,
         tm_note='kabsch_tm_fixed is a least-squares diagnostic, not TM-align or optimized TMscore',
         throughput_note='Batched campaign DS kernel; native C++ SW; cached target embeddings. Hardware-specific throughput must be measured.'))
    return results,failures
