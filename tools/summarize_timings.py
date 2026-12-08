"""Export stage timings with actual hardware; preserve nested levels, do not sum them."""
import argparse,csv,json
from pathlib import Path

def rows(root):
 for path in sorted(root.rglob('timings/*.json')):
  record=json.loads(path.read_text());hardware=record.get('hardware',{});allocation=hardware.get('allocation',{})
  cpu=hardware.get('cpu',{}).get('stdout','');model=None
  try:
   fields={x['field'].rstrip(':'):x['data'] for x in json.loads(cpu).get('lscpu',[])};model=fields.get('Model name')
  except (ValueError,TypeError):pass
  seconds=record.get('wall_seconds');cpus=allocation.get('SLURM_CPUS_PER_TASK')
  gpu_text=hardware.get('gpu',{}).get('stdout','').strip();gpu_lines=gpu_text.splitlines() if gpu_text else []
  gpucount=allocation.get('SLURM_GPUS_ON_NODE')
  gpucount=int(gpucount) if gpucount and gpucount.isdigit() else None
  yield dict(record=str(path),stage=record['stage'],status=record['status'],wall_seconds=seconds,
    hostname=hardware.get('hostname'),architecture=hardware.get('architecture'),cpu_model=model,
    allocated_cpu_cores=cpus,visible_gpu_details='; '.join(gpu_lines),allocated_gpus=gpucount,
    allocated_cpu_hours=float(cpus)*seconds/3600 if cpus and seconds is not None else None,
    allocated_gpu_hours=gpucount*seconds/3600 if gpucount is not None and seconds is not None else None,
    job_id=allocation.get('SLURM_JOB_ID'),array_task=allocation.get('SLURM_ARRAY_TASK_ID'),
    metadata=json.dumps(record.get('metadata',{}),sort_keys=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,default=Path('timings.csv'));a=p.parse_args();data=list(rows(a.root))
 if not data:raise SystemExit('No timing records found')
 with a.output.open('w') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 print('Wrote',len(data),'attempts. Nested job/stage records are separate rows; do not add them together.')
