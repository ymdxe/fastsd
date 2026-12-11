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
    hashes = {}
    for path in d.iterdir():
        if not path.is_file() or path.is_symlink() or path.name.startswith(('inputs-', 'queue-', 'warmup-slot-')):
            continue
        if path.suffix == '.log':
            # A descendant can retain its stdout descriptor after the process exits.
            # Seal a fixed prefix on a separate inode to keep late writes out of the bundle.
            with path.open('rb') as stream:
                content = stream.read(os.fstat(stream.fileno()).st_size)
            snapshot = path.with_name(path.name + '.snapshot')
            snapshot.write_bytes(content)
            snapshot.replace(path)
        else:
            content = path.read_bytes()
        hashes[path.name] = hashlib.sha256(content).hexdigest()
    write(d/'evidence.json',dict(run_id=M['id'],manifest_sha256=hashlib.sha256((B/'manifest.json').read_bytes()).hexdigest(),files=hashes))
