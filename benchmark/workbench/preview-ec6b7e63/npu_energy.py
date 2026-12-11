"""Power sampling, CPU/NPU clock calibration and same-window energy accounting."""
import csv
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean


def sample(card, path):
    command = ['npu-smi', 'info', '-t', 'power', '-i', card, '-c', '0']
    with path.open('x', buffering=1) as out:
        out.write('epoch_s,power_w,query_s\n')
        while True:
            start, epoch = time.monotonic(), time.time()
            text = subprocess.check_output(command, text=True, timeout=4)
            seconds = time.monotonic() - start
            value = re.search(r'^\s*NPU Real-time Power\(W\)\s*:\s*(\d+(?:\.\d+)?)\s*$', text, re.M)
            if not value or float(value[1]) <= 0:
                raise ValueError(f'Invalid card {card} power reading: {text!r}')
            out.write(f'{epoch + seconds/2:.6f},{value[1]},{seconds:.4f}\n')
            time.sleep(max(0, 1 - seconds))


def utilization(card, path):
    names = ("NPU Utilization", "Aicore Usage Rate", "Aivector Usage Rate", "Aicube Usage Rate")
    with path.open("x", buffering=1) as out:
        writer = csv.writer(out)
        writer.writerow(("epoch_s", "npu_pct", "aicore_pct", "aivector_pct", "aicube_pct", "query_s"))
        while True:
            before, epoch = time.monotonic(), time.time()
            raw = subprocess.check_output(["npu-smi", "info", "-t", "usages", "-i", card, "-c", "0"],
                                          text=True, timeout=4)
            elapsed = time.monotonic() - before
            values = dict(re.findall(r"^\s*([^:\n]+?)\(%\)\s*:\s*(\d+(?:\.\d+)?)\s*$", raw, re.M))
            writer.writerow([epoch + elapsed / 2, *(float(values[name]) for name in names), elapsed])
            time.sleep(max(0, 1 - elapsed))


def clock(url):
    from edge.edge import EdgeClient
    client = EdgeClient(url, timeout=5, clock_uncertainty_limit_ms=50)
    print(json.dumps(client.synchronize_clock(samples=7)))


def integrate(path, begin, end):
    with path.open() as f:
        samples = [(float(r['epoch_s']), float(r['power_w']), float(r['query_s'])) for r in csv.DictReader(f)]
    if not samples or samples[0][0] > begin or samples[-1][0] < end:
        raise ValueError(f'{path}: samples do not bracket both measurement boundaries')
    joules = max_gap = 0.0
    intervals = 0
    for (a, p, q0), (b, r, q1) in zip(samples, samples[1:]):
        if b <= a or not all(map(math.isfinite, (a,b,p,r,q0,q1))) or min(p,r) <= 0:
            raise ValueError(f'{path}: invalid readings or non-increasing sample clock')
        lo, hi = max(a, begin), min(b, end)
        if hi <= lo:
            continue
        gap = b-a
        if gap > 3 or max(q0,q1) > 2:
            raise ValueError(f'{path}: telemetry gap {gap:.3f}s or slow query in measurement window')
        left, right = p+(r-p)*(lo-a)/gap, p+(r-p)*(hi-a)/gap
        joules += (left+right)*(hi-lo)/2
        max_gap = max(gap, max_gap)
        intervals += 1
    return dict(joules=joules, avg_w=joules/(end-begin), intervals=intervals, max_gap_s=max_gap)


def report(d):
    def read(name):
        return json.loads((d/name).read_text())
    rows = [json.loads(s) for f in sorted(d.glob('edge_metrics_proc*.jsonl')) for s in f.read_text().splitlines()]
    ids = [json.loads(s)['task_id'] for s in (d/'input.jsonl').read_text().splitlines()]
    summary = read('edge_metrics_summary.json')
    if not ids or len(set(ids)) != len(ids) or Counter(r['task_id'] for r in rows) != Counter(ids):
        raise ValueError('Input and completed task IDs do not match exactly')
    if any(r['last_error'] or not r['target_session_released'] or len(r['output_token_ids']) != r['generated_tokens'] for r in rows):
        raise ValueError('Incomplete request, token log or unreleased session')
    tokens = sum(r['generated_tokens'] for r in rows)
    if tokens != summary['total_generated_tokens'] or not tokens:
        raise ValueError('Invalid delivered-token count')
    warm = summary['num_drafts'] * summary['warmup_requests_per_process']
    rounds = sum(r['verify_steps'] for r in rows)
    routes = Counter(re.findall(r'"POST (/[^ ]+) HTTP/1\.1" 200 ', (d/'cloud/server.log').read_text()))
    if any(routes[route] != expected for route,expected in [('/session/init',len(ids)+warm),('/session/release',len(ids)+warm),('/prefill',len(ids)+warm),('/verify',rounds+warm)]):
        raise ValueError(f'Server RPC counts disagree with edge and warmup records: {routes}')
    probes = []
    for side in ['before','after']:
        c = read(f'clock-{side}.json')
        best = min(c['samples'], key=lambda s:s['rtt_ns'])
        probes.append(((best['edge_before_ns']+best['edge_after_ns'])/2e9, c['clock_offset_ns']/1e9))
    (t0,o0),(t1,o1) = probes
    begin = min(r['processing_start_epoch_s'] for r in rows)
    end = max(r['completion_epoch_s'] for r in rows)
    if not t0 <= begin < end <= t1 or abs(o1-o0) > .1 or abs((end-begin)-summary['active_window_s']) > .1:
        raise ValueError('Clock probes fail to bracket run, or clocks changed by >100 ms')
    def on_npu(t):
        return t + o0 + (o1-o0)*(t-t0)/(t1-t0)
    start, stop = on_npu(begin), on_npu(end)
    cards = (d/'cloud/cards.txt').read_text().split()
    if not cards or len(cards)!=len(set(cards)):
        raise ValueError('No physical NPU or duplicate card ID in allocation')
    energy = {i:integrate(d/f'cloud/power-{i}.csv',start,stop) for i in cards}
    total = sum(v['joules'] for v in energy.values())
    result = dict(tasks=len(rows), tokens=tokens, warmups=warm, verify_rounds=rounds,
                  retries=sum(r['retry_count'] for r in rows), accepted=summary['total_accepted_tokens'],
                  drafted=summary['total_drafted_tokens'], accept_rate=summary['accept_rate'],
                  ttft_p50_ms=summary['ttft_ms_p50'], ttft_p95_ms=summary['ttft_ms_p95'],
                  tpot_p50_ms=summary['tpot_ms_p50'], tpot_p95_ms=summary['tpot_ms_p95'],
                  active_s=summary['active_window_s'], active_tok_s=summary['active_window_tok_per_s'],
                  wall_s=summary['wallclock_s'], wall_tok_s=summary['system_tok_per_s'],
                  npu_start_epoch_s=start,npu_stop_epoch_s=stop,npu_kj=total/1000,
                  npu_avg_w=total/(stop-start),npu_j_per_output_token=total/tokens,per_card=energy)
    text = json.dumps(result, indent=2, allow_nan=False)
    (d/'result.json').write_text(text+'\n'); print(text)


if __name__ == '__main__':
    if sys.argv[1] == 'sample': sample(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == 'utilization': utilization(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == 'clock': clock(sys.argv[2])
    elif sys.argv[1] == 'report': report(Path(sys.argv[2]))
    else: sys.exit('expected sample, clock or report')
