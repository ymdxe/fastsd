"""Read-only Linux capacity sample. No accelerator context or model imports."""
import json,os,re,shutil,socket,subprocess,sys,time
from pathlib import Path


def cpu_capacity():
    affinity=os.sched_getaffinity(0); cap=float(len(affinity)); base=Path('/sys/fs/cgroup')
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _,controllers,rel=line.split(':',2)
        if controllers and 'cpu' not in controllers.split(','):continue
        roots=[base] if not controllers else [base/'cpu',base/'cpu,cpuacct',base/'cpuacct,cpu']
        for root in roots:
            folder=root/rel.lstrip('/')
            # Limit to the mounted cgroup tree (containers can report a namespace-relative path).
            if '..' in folder.parts or not folder.exists():folder=root
            if not root.exists():continue
            while True:
                p=folder/'cpu.max';q=folder/'cpu.cfs_quota_us'
                if p.is_file():
                    n,d=p.read_text().split()
                    if n!='max':cap=min(cap,int(n)/int(d))
                elif q.is_file():
                    n=int(q.read_text());d=int((folder/'cpu.cfs_period_us').read_text())
                    if n>0:cap=min(cap,n/d)
                if folder==root:break
                folder=folder.parent
    return affinity,cap


def snapshot(host,path):
    affinity,cap=cpu_capacity()
    def ticks():
        total=idle=0
        for row in Path('/proc/stat').read_text().splitlines():
            cols=row.split();name=cols[0]
            if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in affinity:
                v=list(map(int,cols[1:9]));total+=sum(v);idle+=v[3]
        return total,idle
    a,b=ticks();time.sleep(.35);c,d=ticks();ratio=(d-b)/(c-a) if c>a else None
    mem={k:int(v)*1024 for k,v in re.findall(r'^(MemTotal|MemAvailable):\s+(\d+)',Path('/proc/meminfo').read_text(),re.M)}
    usage=shutil.disk_usage(path)
    result=dict(hostname=socket.gethostname(),at=time.time(),affinity=len(affinity),capacity=cap,
                idle_threads=None if ratio is None else int(min(cap,len(affinity)*ratio)),load=os.getloadavg()[0],
                memory_available=mem['MemAvailable'],memory_total=mem['MemTotal'],disk_free=usage.free,disk_total=usage.total,path=path)
    if host=='npu':
        try:
            p=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=8)
            result['npu_info']=(p.stdout if not p.returncode else p.stderr)[:16000]
        except (OSError,subprocess.TimeoutExpired) as exc:result['npu_info']=str(exc)
    return result

if __name__=='__main__':print(json.dumps(snapshot(*sys.argv[1:])))
