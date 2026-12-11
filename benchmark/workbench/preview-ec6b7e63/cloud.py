"""Run Config 2 FastSD with a dual-NPU HCCL target."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import subprocess
import sys
import threading
import time
import traceback

import requests
from commands import cloud_command
from common import B, CONTROL, M, SERVICE, start, stop, write, seal_evidence
from npu_energy import integrate
from cloud_metrics import events, kv_summary, load, measure
from pathlib import Path
from src.gpu_device_mapping import npu_smi_chip_map

STATE = dict(id='', stage='boot', t0=None)
CHECKS, FAULTS, FINISH = {}, {}, {}
READY = set()
ROLES={c['id']:{r['id'] for r in c['roles']} for c in M['conditions']}
LOCK = threading.Lock()
LOCAL = f'http://127.0.0.1:{SERVICE}'
HTTP = requests.Session()
HTTP.trust_env = False


class Control(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def reply(self, value):
        import json
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != '/state':
            return self.send_error(404)
        with LOCK:
            result = dict(STATE,clock=time.time(),run_id=M['id'])
        self.reply(result)

    def do_POST(self):
        import json
        parts = self.path.strip('/').split('/')
        if len(parts)!=3 or parts[0] not in ('ready','done','error','check') or parts[2] not in ROLES.get(parts[1],set()):
            return self.send_error(400)
        op, ident, node = parts
        n = int(self.headers['Content-Length'])
        info = json.loads(self.rfile.read(n)) if n else None
        with LOCK:
            if ident != STATE['id']:
                return self.send_error(409)
            if op == 'error':
                FAULTS[node] = info
            elif op == 'check' and STATE['stage'] == 'precheck':
                CHECKS[node] = info
            elif op == 'ready':
                READY.add(node)
            elif op == 'done':
                FINISH[node] = info
        self.reply({'ok':True})


def stage(name, **details):
    with LOCK:
        STATE.update(stage=name, **details)
        snapshot = dict(STATE, updated_epoch=time.time(), ready=sorted(READY), done=sorted(FINISH))
    write(B/'cloud-state.json',snapshot)
    print(time.strftime('%Y-%m-%d %H:%M:%S %z'), name, snapshot['id'], snapshot['t0'], flush=True)


def idle_cards(path, cards):
    text = subprocess.check_output(['npu-smi','info'],text=True,timeout=20)
    path.write_text(text,encoding='utf8')
    return [i for i in cards if re.search(rf'No running processes found in NPU {i}(?=[ \t|])',text)]


def one(c):
    ident = c['id']
    d = B/'runs'/ident
    d.mkdir(parents=True)
    write(d/'condition.json',c)
    with LOCK:
        CHECKS.clear(); FAULTS.clear(); READY.clear(); FINISH.clear()
    stage('precheck',id=ident,t0=None)
    processes = []
    duration,drain = M['measure_s'],M['drain_s']

    def wait(predicate, seconds, *, check_worker=False):
        deadline = time.monotonic()+seconds
        while True:
            if (B/'dispatch.abort').exists():raise RuntimeError('dispatcher cancelled partial launch')
            if FAULTS:
                raise RuntimeError(f'CPU role fault: {FAULTS}')
            if any(p.poll() is not None for p in processes):
                raise RuntimeError(f'{ident}: owned service or meter exited')
            lifecycle = d/'worker_lifecycle.jsonl'
            if lifecycle.is_file():
                for row in events(lifecycle):
                    if row['event']=='worker_error':
                        raise RuntimeError(f"{ident}: {row['error']}")
            if check_worker and not (d/'worker_ready').is_file():
                raise RuntimeError(f'{ident}: NPU worker not alive')
            if predicate():
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f'{ident}: {STATE["stage"]} timed out')
            time.sleep(.3)

    try:
        wait(lambda:CHECKS.keys()==ROLES[ident],480)
        write(d/'host-preflight.json',CHECKS)
        allocation = c['cards']
        free = idle_cards(d/'npu-before.txt',c['meter_cards'])
        missing = [n for n, report in CHECKS.items() if not report['admit']]
        if missing or c['meter_cards']!=free or not (Path(c['target'])/'config.json').is_file():
            write(d/'blocked.json',dict(unready_cpus=missing, idle_cards=free, requested_cards=c['meter_cards'],
                                        target_exists=(Path(c['target'])/'config.json').is_file()))
            stage('blocked')
            raise RuntimeError(f'Resource preflight blocked: {missing}, requested {allocation}, free {free}')
        stage('loading')
        dual = len(allocation)==2
        card_to_logic = {card: logic for logic, (card, chip) in npu_smi_chip_map().items()}
        mask = ','.join(str(card_to_logic[card]) for card in allocation)
        write(d/'npu-card-map.json',dict(physical_cards=allocation, ascend_visible_logical_ids=mask,
                                          card_to_system_logical=card_to_logic))
        job = cloud_command(M,c,str(B),mask)
        env = job['env']
        if c['method']=='fastsd':
            p = start([sys.executable,str(B/'kv_pilot.py'),str(d/'kv-pilot.json')],d/'kv-pilot.log',env)
            try:
                if p.wait(90):
                    raise RuntimeError('Ascend KV roundtrip failed')
            finally:
                stop(p)
        for card in c['meter_cards']:
            processes.append(start([sys.executable,str(B/'npu_energy.py'),'sample',str(card),str(d/f'power-{card}.csv')],d/f'meter-{card}.log',env))
            processes.append(start([sys.executable,str(B/'npu_energy.py'),'utilization',str(card),str(d/f'util-{card}.csv')],d/f'util-{card}.log',env))
        cmd = job['argv']
        write(d/'command.json',job)
        processes.append(start(cmd,d/'service.log',env))
        wait(lambda:(d/'worker_ready').is_file() and all((d/f'power-{i}.csv').stat().st_size>85 for i in c['meter_cards']),480)
        h = HTTP.get(LOCAL+'/health',timeout=8)
        h.raise_for_status()
        if h.json()['status']!='ok':
            raise RuntimeError(f'Target health: {h.text}')
        write(d/'health-before.json',h.json())
        if dual:
            layout = load(d/'target-layout.json')
            if layout['backend']!='hccl' or [r['physical_card'] for r in layout['ranks']]!=allocation:
                raise RuntimeError('requested TP layout not realized')
        stage('warmup')
        wait(lambda:READY==ROLES[ident],720,check_worker=True)
        if c['method']!='target_only':
            verified = {e['id'] for e in events(d/'cloud-tokens.jsonl') if e['kind']=='verify' and e['id'].startswith('warmup-')}
            if len(verified)!=sum(c['workers']):
                raise RuntimeError('not all speculative clients completed a real warmup Verify')
        t = time.time()+12
        end, cutoff = t+duration,t+duration+drain
        write(d/'window.json',dict(begin=t,end=end,cutoff=cutoff))
        stage('measure',t0=t)
        wait(lambda:time.time()>=end,duration+25,check_worker=True)
        stage('drain')
        wait(lambda:time.time()>=cutoff,drain+10,check_worker=True)
        stage('closing')
        wait(lambda:FINISH.keys()==ROLES[ident],150,check_worker=True)
        if sum(row['issued'] for row in FINISH.values()) != c['requests']:
            raise ValueError('issued count differs from registered trace')
        energy = {str(i):integrate(d/f'power-{i}.csv',t,end) for i in c['meter_cards']}
        write(d/'npu-energy.json',energy)
        write(d/'cpu-counts.json',FINISH)
        response = HTTP.post(LOCAL+'/exit',timeout=55)
        response.raise_for_status()
        # The AR worker serially drains already-admitted requests after the measured cutoff.
        exit_timeout = max(1200, 5 * duration) if c['method'] == 'target_only' else 90
        wait(lambda:any(row['event']=='worker_exit' for row in events(d/'worker_lifecycle.jsonl')),exit_timeout)
        if dual and load(d/'target-tp-rank1.json')['status'] != 'complete':
            raise RuntimeError('TP rank 1 did not complete shutdown')
        stop(processes.pop())
        c_trace = {row['sample_id'] for row in events(B/'traces'/f"{c['dataset']}.jsonl")}
        measured, _ = measure(d, dict(begin=t,end=end), c_trace, ar=c['method']=='target_only',
                              cap=M['max_tokens'],duration=duration,bucket=M['bucket_s'],decode_pct=M['decode_pct'])
        measured['kv_prefetch'] = kv_summary(d, c['method']=='fastsd' and M['fastsd_prefetch'])
        write(d/'cloud-throughput.json',measured)
        print(ident, f"{measured['throughput_tok_s']:.3f} cloud output tok/s (diagnostic, not completed-request throughput)",flush=True)
        write(d/'status.json',dict(status='window_closed',validity='pending raw log audit',epoch=time.time()))
    except Exception:
        (d/'runtime-error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        for p in reversed(processes):
            stop(p)
    seal_evidence(d)
    stage('closed')


def main():
    ids = [c['id'] for c in M['conditions']]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-condition', choices=ids, default=ids[0],
                        help='Resume at the first condition without a run directory')
    start_at = ids.index(parser.parse_args().from_condition)
    with ThreadingHTTPServer(('127.0.0.1',CONTROL),Control) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            for cond in M['conditions'][start_at:]:
                one(cond)
        except Exception:
            if STATE['stage']!='blocked': stage('failed')
            raise
        else:
            stage('finished',id='',t0=None)
            time.sleep(15)


if __name__=='__main__':
    main()
