"""Execute one CPU role; prove worker liveness throughout each registered window."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import requests
from commands import edge_command, PYTHON
from common import B, CONTROL, M, SERVICE, start, stop, write, seal_evidence


URL = f'http://127.0.0.1:{CONTROL}'
CONDS = {c['id']:c for c in M['conditions']}

HTTP = requests.Session()
HTTP.trust_env = False
RESERVE = 8*2**30


def data(path):
    return json.loads(path.read_text(encoding='utf8'))


def control(path, info=None):
    if (B/'dispatch.abort').exists():raise RuntimeError('dispatcher cancelled partial launch')
    for i in range(5):
        try:
            if info is None:
                response = HTTP.get(URL+path,timeout=4)
            else:
                response = HTTP.post(URL+path,json=info,timeout=7)
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout):
            if i==4:
                raise
            time.sleep(.4)


def note(op, k, role, info):
    return control(f'/{op}/{k}/{role}',info)


def clock():
    for attempt in range(6):
        samples = []
        for _ in range(7):
            a = time.time()
            t = control('/state')['clock']
            b = time.time()
            samples.append((b-a,t-(a+b)/2))
        rtt,offset = min(samples)
        if rtt<=.2:
            return dict(rtt=rtt,offset=offset,epoch=time.time())
        print(f'clock rtt={rtt*1000:.0f}ms; calibration attempt {attempt+1}/6',flush=True)
        time.sleep(3)
    raise RuntimeError('clock offset uncertainty exceeds 100ms')


def memory():
    return int(re.search(r'^MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text(),re.M)[1])*1024


def rapl(d, halt):
    packages = [p for p in sorted(Path('/sys/class/powercap').glob('intel-rapl:*')) if p.name.count(':')==1]
    readable = [p for p in packages if os.access(p/'energy_uj',os.R_OK)]
    write(d/'rapl-coverage.json',{'packages':[p.name for p in packages],
                                 'readable':{p.name:int((p/'max_energy_range_uj').read_text()) for p in readable}})
    if readable:
        with (d/'rapl.csv').open('x',buffering=1) as f:
            print('epoch,'+','.join(p.name for p in readable),file=f)
            while not halt.is_set():
                print(','.join([str(time.time())]+[(p/'energy_uj').read_text().strip() for p in readable]),file=f)
                halt.wait(1)


def share(c,r):
    return c['method']!='target_only' and (r['host']=='cpunode1' or 'fp8' in r['model'].lower())


def precheck(c,r):
    draft,target = Path(r['model']),Path(r['tokenizer']); group=M['cpu'][r['pool']-1]
    ar = c['method']=='target_only'
    weight = 0 if ar else sum(p.stat().st_size for p in draft.glob('*.safetensors')) or sum(p.stat().st_size for p in draft.glob('pytorch_model*.bin'))
    if 'fp8' in r['model'].lower() and not ar:
        weight *= 4  # E4M3 checkpoint, synthesized FP32 CPU reference weights.
    n = r['count']
    avail = memory()
    need = RESERVE + (2**30 if ar else n*(2**30+weight))
    pilot_ok = True
    pilot_error = None
    if r['card'] is not None: need = RESERVE+weight+n*2**30
    if share(c,r):
        need = RESERVE+2*2**30+weight+n*2**30
        pilot_root = B/'weight-pilot'
        pilot_root.mkdir(exist_ok=True)
        stem = pilot_root/f"c{c['config']}-{r['id']}"
        proof = stem.with_suffix('.pass.json')
        if not proof.is_file() and avail>=need and weight>0:
            env = dict(PILOT_THREADS=str(group['threads']),PYTHONPATH=str(B/'source'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                       FASTSD_DRAFT_FP8_CPU='1' if 'fp8' in r['model'].lower() else '0', CUDA_VISIBLE_DEVICES='')
            # No benchmark, service or CPU role is measuring while this private preflight runs.
            try:
                for mode in ('reference','fork'):
                    p = start([PYTHON[r['host']],str(B/'shared_cpu_pilot.py'),mode,str(draft),str(stem)],stem.with_suffix(f'.{mode}.log'),env)
                    try:
                        if p.wait(115):
                            raise ValueError(f'{mode} logits pilot failed')
                    finally:
                        stop(p)
            except (ValueError, subprocess.TimeoutExpired, FileExistsError) as exc:
                pilot_error = repr(exc)
        pilot_ok = proof.is_file()
        if pilot_ok:
            q = data(proof)
            children = q['children']
            pilot_ok = q['model']==str(draft) and len(children)==2 and all(child['threads']==group['threads'] and child['digest']==q['reference']['digest'] for child in children)
            need = RESERVE+2*2**30+weight+n*max(2**30,2*max(r['private_KiB']*1024 for r in children))
    avail = memory()
    disk = shutil.disk_usage(B).free
    models_ok = ar or (weight>0 and (draft/'config.json').is_file() and (target/'config.json').is_file())
    return dict(admit=pilot_ok and avail>=need and models_ok and disk>2*2**30,available_bytes=avail,
                required_bytes=need,model_files_ok=models_ok,disk_free=disk,shared_read_only=share(c,r),
                pilot_ok=pilot_ok,pilot_error=pilot_error,weight_bytes=weight,source_commit=M['base_commit'])


def run(c,r):
    k=c['id']; n=r['count']; first=r['first']; node=r['pool']; d=B/'runs'/k/r['id']
    d.mkdir(parents=True)
    ar = c['method']=='target_only'
    measure, drain = M['measure_s'], M['drain_s']
    trace = B/'traces'/f"{c['dataset']}.jsonl"
    if hashlib.sha256(trace.read_bytes()).hexdigest()!=c['trace_sha256']:
        raise ValueError('local paired trace differs from manifest')
    (d/'trace.jsonl').symlink_to(trace)
    plan = sorted((row for row in M['instances'] if row['node']==node and first<=row['worker']<first+n),
                  key=lambda row: row['worker'])
    write(d/'instance-plan.json',plan)
    with ExitStack() as stack:
        inputs = [stack.enter_context((d/f'inputs-{w}.jsonl').open('xb')) for w in range(n)]
        with trace.open('rb') as f:
            for line in f:
                row = json.loads(line)
                if row['node']==node and first<=row['local_draft']<first+n:
                    inputs[row['local_draft']-first].write(line)
    logic=None
    if r['card'] is not None:
        from src.gpu_device_mapping import npu_smi_chip_map
        logic, = [k for k,(card,_) in npu_smi_chip_map().items() if card==r['card']]
    job=edge_command(M,c,str(B),r,logic)
    command, env = job['argv'], job['env']
    write(d/'command.json',job)
    cc = []
    identities = {}
    halt = threading.Event()
    th = threading.Thread(target=rapl, args=(d,halt))
    th.start()

    offsets = [0]*n
    group_counts = {row['gamma']:{'tokens':0,'replies':0} for row in plan}
    origin = None
    def live():
        exhausted = 0
        for w,(pid,tid) in identities.items():
            if (d/f'exhausted-{w}').is_file():
                exhausted+=1
                continue
            try:
                state = Path(f'/proc/{pid}/task/{tid}/stat').read_text().rsplit(')',1)[1].split()[0]
            except FileNotFoundError:
                state = 'gone'
            if state in ('Z','X','gone'):
                if (d/f'exhausted-{w}').is_file():
                    exhausted+=1
                    continue
                raise RuntimeError(f'worker {w} pid {pid}/{tid} exited before exhausting its trace: {state}')
        if origin is not None and not ar:
            for w in range(n):
                path = d/f'tokens-{w}.jsonl'
                if not path.exists(): continue
                with path.open('rb') as stream:
                    stream.seek(offsets[w])
                    while line := stream.readline():
                        if not line.endswith(b'\n'): break
                        event = json.loads(line)
                        if origin<=event['epoch']<origin+measure and event['delta']>0:
                            group = group_counts[plan[w]['gamma']]
                            group['tokens'] += event['delta']; group['replies'] += 1
                        offsets[w] = stream.tell()
        write(d/'live.json',dict(epoch=time.time(),live=n-exhausted,configured=n,
                                 gamma=group_counts if origin is not None and not ar else None))
        with (d/'worker-liveness.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=time.time(),live=n-exhausted,exhausted=exhausted)),file=f)
        if any(p.poll() not in (None,0) for p in cc):
            raise RuntimeError('local issuer or worker parent exited with error')
        if memory()<RESERVE:
            raise RuntimeError('CPU memory reserve breached; stopping only owned workers')
        state = control('/state')
        if state['id']!=k or state['stage']=='failed':
            raise RuntimeError(f'Cloud aborted {k}: {state["stage"]}')
        return state

    try:
        cc.append(start([PYTHON[r['host']],'-u',str(B/'workload.py'),'issue'],d/'issue.log',env))
        cc.append(start(command,d/'edge.log',env))
        deadline = time.monotonic()+650
        while len(list(d.glob('ready-[0-9]*')))!=n or not (d/'ready-issuer').is_file():
            if (B/'dispatch.abort').exists():raise RuntimeError('dispatcher cancelled warmup')
            failure = next(d.glob('warmup-failed-*'),None)
            if failure:
                raise RuntimeError(f'{failure.name}: {failure.read_text()}')
            if any(p.poll() is not None for p in cc) or time.monotonic()>deadline:
                raise RuntimeError('warmup did not reach the complete barrier')
            time.sleep(1)
        for w in range(n):
            row = data(d/f'instance-{w}.json')
            identities[w] = row['pid'],row['tid']
        if len(set(identities.values()))!=n:
            raise RuntimeError('worker identities are not independent')
        before = clock()
        write(d/'clock-before.json',before)
        live()
        note('ready',k,r['id'],dict(workers=n))
        while (state:=live())['stage']!='measure':
            time.sleep(.5)
        t = state['t0']-before['offset']
        if time.time()>=t:
            raise RuntimeError('lost synchronized origin before first arrival')
        origin = t
        write(d/'origin.json',dict(t0=t))
        print('measurement armed',k,t,flush=True)
        while time.time()<t+measure+drain:
            live()
            time.sleep(2)
        live()
        after = clock()
        write(d/'clock-after.json',after)
        if abs(before['offset']-after['offset'])>.1:
            raise RuntimeError('cross-host clock drift exceeded 100 ms')
        if cc[0].poll()!=0:
            raise RuntimeError('issuer did not finish the registered trace')
    finally:
        for p in reversed(cc):
            stop(p)
        halt.set(); th.join()
    summary = dict(issued=sum(1 for _ in (d/'issued.jsonl').open()),workers=n,epoch=time.time())
    write(d/'finish-summary.json',summary)
    seal_evidence(d)
    note('done',k,r['id'],summary)
    print('window closed',k,flush=True)


def main(role):
    assigned={c['id']:r for c in M['conditions'] for r in c['roles'] if r['id']==role}
    tested = last = None
    connected = False
    connect_deadline = time.monotonic()+500
    print('armed; waiting for the NPU controller',flush=True)
    while True:
        try:
            s = control('/state')
        except (requests.ConnectionError,requests.Timeout):
            if connected or time.monotonic() > connect_deadline:
                raise
            time.sleep(3)
            continue
        if s['run_id']!=M['id']: raise ValueError('control port belongs to another campaign')
        connected = True
        k = s['id']
        if s['stage']=='finished':
            return
        if s['stage'] in ('failed','blocked'):
            raise RuntimeError(f'cloud aborted {k}')
        try:
            if k in assigned and s['stage']=='precheck' and k!=tested:
                note('check',k,role,precheck(CONDS[k],assigned[k]))
                tested=k
            if k in assigned and s['stage']=='warmup' and k!=last:
                run(CONDS[k],assigned[k])
                last=k
        except Exception as exc:
            (B/f'{role}-error.txt').write_text(traceback.format_exc(),encoding='utf8')
            note('error', k, role, dict(error=repr(exc)))
            raise
        time.sleep(.5)


if __name__=='__main__':
    main(sys.argv[1])
