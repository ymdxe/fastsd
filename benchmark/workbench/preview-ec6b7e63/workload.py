"""Nonblocking per-node ingress and client-observed token events."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path


def ids_hash(ids):
    return hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest()


def root():
    return Path(os.environ['FORMAL_DIR'])


def log(stem, obj):
    with (root()/f'{stem}.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(obj,separators=(',', ':')),file=f)


def register(worker, ar=False):
    row = json.loads((root()/'instance-plan.json').read_text())[worker]
    record = dict(row, pid=os.getpid(), tid=threading.get_native_id(), gamma=None if ar else row['gamma'])
    with (root()/f'instance-{worker}.json').open('x') as f:
        json.dump(record,f)
    return record['gamma']


def worker_rows(worker):
    return [json.loads(line) for line in (root()/f'inputs-{worker}.jsonl').read_bytes().splitlines()]


def ready(worker):
    (root()/f'ready-{worker}').touch()


def failed(worker, exc):
    (root()/f'warmup-failed-{worker}').write_text(repr(exc),encoding='utf8')


def epoch():
    gate = root()/'origin.json'
    while not gate.exists():
        time.sleep(.025)
    return json.loads(gate.read_text())['t0']


def receive(worker, rows):
    lookup = {row['global_index']:row for row in rows}
    ready(worker)
    origin = epoch()
    with (root()/f'queue-{worker}').open() as f:
        while True:
            line = f.readline()
            if not line:
                time.sleep(.012)
                continue
            if line == 'END\n':
                (root()/f'exhausted-{worker}').touch()
                return
            i = int(line)
            row = lookup[i]
            log(f'start-{worker}',{'id':row['sample_id'],'epoch':time.time(),'worker':worker,
                                  'scheduled_epoch':origin+row['scheduled_arrival_s']})
            yield i,row


def token(worker, req, count, when=None):
    if count:
        log(f'tokens-{worker}',{'id':req,'epoch':time.time() if when is None else when,'delta':int(count)})


def issue():
    # This process has no model and never waits for completions to issue the next arrival.
    node = int(os.environ['FORMAL_NODE'])
    n = int(os.environ['FORMAL_WORKERS'])
    first = int(os.environ['FORMAL_FIRST'])
    samples = [row for line in (root()/'trace.jsonl').open('rb') if (row:=json.loads(line))['node']==node and first<=row['local_draft']<first+n]
    streams = [(root()/f'queue-{w}').open('x',buffering=1) for w in range(n)]
    ready('issuer')
    t0 = epoch()
    anchor = time.monotonic()+(t0-time.time())
    with (root()/'issued.jsonl').open('x',buffering=1) as f:
        for sample in samples:
            plan = sample['scheduled_arrival_s']
            delay = anchor+plan-time.monotonic()
            if delay > 0:
                time.sleep(delay)
            stamp = time.time()
            worker = sample['local_draft']
            streams[worker-first].write(f"{sample['global_index']}\n")
            print(json.dumps(dict(id=sample['sample_id'],worker=worker,scheduled_epoch=t0+plan,
                                  issued_epoch=stamp,enqueue_done_epoch=time.time()),separators=(',', ':')),file=f)
    for f in streams:
        f.write('END\n')
        f.close()


def ar():
    import requests
    n = int(os.environ['FORMAL_WORKERS'])
    cap = int(os.environ['FORMAL_OUTPUT'])
    deadline = float(os.environ['FORMAL_TIMEOUT'])
    url = f"http://127.0.0.1:{os.environ['FORMAL_PORT']}/generate/stream"

    def worker(w):
        rows = worker_rows(w)
        register(w, ar=True)
        with requests.Session() as sess:
            sess.trust_env = False

            def generate(req,prompt,limit,measure):
                with sess.post(url,json={'task_id':req,'prompt':prompt,'max_tokens':limit},stream=True,timeout=deadline) as result:
                    result.raise_for_status()
                    first_id = terminal = None
                    for line in result.iter_lines(chunk_size=None):
                        observed = time.time()
                        row = json.loads(line)
                        if row['event']=='ar_first_token':
                            first_id = row['token_id']
                            if measure:
                                token(w,req,1,observed)
                        elif row['event']=='done':
                            terminal = row['result']
                            if terminal['status']!='ok':
                                raise RuntimeError(str(terminal))
                            ids = terminal['output_token_ids']
                            if not ids or ids[0]!=first_id:
                                raise ValueError('first and final tokens disagree')
                            if measure:
                                token(w,req,len(ids)-1,observed)
                        else:
                            raise ValueError(f'unexpected AR stream event: {row}')
                if terminal is None:
                    raise ValueError('missing AR stream completion')
                return dict(id=req,status='completed',end_epoch=time.time(),output_token_ids=ids,
                            generated_tokens=len(ids),sampling=terminal['sampling'],
                            max_tokens=terminal['max_tokens'],input_token_count=terminal['input_token_count'],input_ids_sha256=terminal['input_ids_sha256'])

            try:
                generate(f"warm-{os.environ['FORMAL_NODE']}-{w}",rows[0]['prompt'],1,False)
            except (requests.RequestException,RuntimeError,ValueError) as exc:
                failed(w,exc)
                raise
            for _,row in receive(w,rows):
                try:
                    out = generate(row['sample_id'],row['prompt'],cap,True)
                except (requests.RequestException,RuntimeError) as exc:
                    out = dict(id=row['sample_id'],status='failed',error=repr(exc),end_epoch=time.time())
                log(f'records-{w}',out)

    with ThreadPoolExecutor(n) as pool:
        list(pool.map(worker,range(n)))


if __name__=='__main__':
    {'issue':issue,'ar':ar}[sys.argv[1]]()
