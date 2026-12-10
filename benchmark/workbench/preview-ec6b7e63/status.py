"""Read-only status probe, executed inside the confirmed remote run directory."""
import csv,json,sys,time
from pathlib import Path
B=Path('.')
def read(p): return json.loads(p.read_bytes()) if p.exists() else None
host=sys.argv[1]; m=read(B/'manifest.json'); exit_file=B/'role-exit.txt'
r=dict(epoch=time.time(),exit=int(exit_file.read_text()) if exit_file.exists() else None)
if host=='npu': r['state']=read(B/'cloud-state.json')
r['conditions']={}
for c in m['conditions']:
    d=B/'runs'/c['id']; q={};r['conditions'][c['id']]=q
    q['roles']={r['id']:read(d/r['id']/'live.json') for r in c['roles'] if r['host']==host}
    if host!='npu':continue
    for key,name in [('window','window'),('closed','status'),('blocked','blocked')]: q[key]=read(d/f'{name}.json')
    if not (d/'evidence.json').exists():q['closed']=None
    if (d/'runtime-error.txt').exists():q['error']=(d/'runtime-error.txt').read_text()[-1800:]
    q['power']={}
    for p in d.glob('power-*.csv'):
        with p.open() as f:
            row=next(reversed(list(csv.DictReader(f))),None)
            if row and row['query_s']: q['power'][p.stem.split('-')[1]]=row
    sched=read(d/'scheduler_metrics.json')
    q['kv']=None if sched is None else {k:v for k,v in sched['fastsd_scheduler'].items() if k in ('prefetch_copy_count','prefetch_ready_hit','prefetch_pending_hit','prefetch_demand_miss')}
print(json.dumps(r))
