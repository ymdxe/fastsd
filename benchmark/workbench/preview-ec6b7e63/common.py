import json
import os
import signal
import subprocess
from pathlib import Path

B = Path(__file__).resolve().parent
M = json.loads((B/'manifest.json').read_text(encoding='utf8'))
from commands import SERVICE, CONTROL


def write(path, obj):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj)+'\n',encoding='utf8')
    tmp.replace(path)


def start(cmd, log, env):
    print('exec', cmd, flush=True)
    merged = {**os.environ, **env}
    if env.get('PYTHONPATH') and os.environ.get('PYTHONPATH'):
        merged['PYTHONPATH'] = env['PYTHONPATH'] + ':' + os.environ['PYTHONPATH']
    with log.open('xb') as f:
        return subprocess.Popen(cmd,cwd=B/'source',env=merged,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(8)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def seal_evidence(d):
    import hashlib
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()
              if p.is_file() and not p.is_symlink() and not p.name.startswith(('inputs-', 'queue-', 'warmup-slot-'))}
    write(d/'evidence.json',dict(run_id=M['id'],manifest_sha256=hashlib.sha256((B/'manifest.json').read_bytes()).hexdigest(),files=hashes))
