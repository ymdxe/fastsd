"""One tmux pane per physical host, one isolated client role per planned slice."""
import subprocess,sys,time
from common import B,M
from commands import PYTHON

host=sys.argv[1]
roles=sorted({r['id'] for c in M['conditions'] for r in c['roles'] if r['host']==host})
jobs=[('cpu.py',r) for r in roles]
if host=='npu': jobs.append(('cloud.py',))
if not jobs: jobs.append(('cpu.py','relay-only'))  # Keep the CPU tunnel up until the campaign ends.
processes=[]
try:
    for job in jobs:
        with (B/('-'.join(job)+'.log')).open('xb') as log:
            processes.append(subprocess.Popen([PYTHON[host],'-u',*job],cwd=B,stdout=log,stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in processes):
        if any(p.poll() not in (None,0) for p in processes): raise RuntimeError(f'{host}: role failed, inspect role logs')
        time.sleep(.5)
    if any(p.returncode for p in processes): raise RuntimeError(f'{host}: role failed')
finally:
    if any(p.poll() is None for p in processes):
        (B/'dispatch.abort').touch()
        for p in processes:
            try:p.wait(25)
            except subprocess.TimeoutExpired:p.terminate();p.wait()
