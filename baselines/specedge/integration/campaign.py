"""Run the pinned SpecEdge single-chain method with the runall_five job and workload layout."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from client_host import INTEGRATION_ROOT, SPECEDGE_ROOT, _client_environment
from settings import OFFLOAD, check_official_checkout, validate_config
from src.experiment_gamma import worker_gammas
from src.experiment_datasets import worker_dataset
from src.experiment_devices import configured_worker_devices


def dimensions(depth=None):
    if depth is None:
        depth = int(os.environ['GAMMA'])
    if depth < 1:
        raise ValueError('SpecEdge single-chain gamma must be positive')
    return dict(draft_structure='single_chain', max_beam_len=depth, max_n_beams=1,
                max_branch_width=1, max_budget=depth,
                proactive=dict(type='disabled', max_beam_len=depth, max_n_beams=1,
                               max_branch_width=1, max_budget=depth))


def dtype(name):
    return {'float16': 'fp16', 'bfloat16': 'bf16', 'float32': 'fp32'}.get(name, name)


def configuration(directory, *, target):
    env = os.environ
    backend = env.get('TARGET_BACKEND', 'cuda')
    total = int(env['SPECEDGE_CAMPAIGN_CLIENTS'])
    batch = int(env['BATCH_SIZE'])
    model = env['TARGET_MODEL_NODE2'] if target else env['TARGET_MODEL']
    draft_model = env['DRAFT_MODEL']
    max_len = int(env.get('SPECEDGE_MAX_CONTEXT', '2048'))
    depth = int(env['GAMMA'])
    if not target and env.get('FASTSD_WORKER_GAMMAS'):
        depth = max(worker_gammas(depth, int(env['INSTANCES'])))
    return dict(
        version=1, opt=2,
        base=dict(result_path=str(directory.parent), exp_name=directory.name,
                  dtype=dtype(env.get('TARGET_DTYPE', 'bfloat16')), max_len=max_len, seed=int(env['SEED'])),
        server=dict(target_model=model, device=f'{backend}:0',
                    target_devices=[f'{backend}:{rank}' for rank in range(int(env.get('TARGET_TP_SIZE', '1')))],
                    num_clients=total, max_batch_size=batch, batch_type='dynamic', cache_prefill=False,
                    offload=True, offload_policy='lru', kv_budget_bytes=int(env.get('KV_RESIDENCY_BUDGET_MB', '0')) * 2**20,
                    kv_layout='paged', kv_block_tokens=int(env.get('SPECEDGE_KV_BLOCK_TOKENS', '16')),
                    verify_method=env.get('VERIFY_METHOD', 'rejection'), temperature=float(env['TEMPERATURE']), top_p=float(env['TOP_P']), top_k=int(env['TOP_K'])),
        client=dict(**dimensions(depth), draft_top_k=int(env.get('DRAFT_TOP_K', '64')), dataset=env['DATASET'], draft_model=draft_model, process_name='edge',
                    req_offset=0, sample_req_cnt=1, threads=int(env.get('EDGE_THREADS', '1')),
                    max_new_tokens=int(env['MAX_TOKENS'])),
        integration=dict(method=OFFLOAD, dataset=env['DATASET'], canonical_prompt=True, campaign=True,
                         workload_hash=env['SPECEDGE_CAMPAIGN_WORKLOAD'], arrival_distribution='campaign',
                         dataset_file='', completion_dir=str(directory),
                         warmup_requests=int(env.get('WARMUP_REQUESTS', '0')),
                         mt_bench_turn_policy='first_turn_only' if env.get('MT_BENCH_TURNS') == '1' else 'multi_turn'),
    )


def read_records(path, dataset, node, worker, count, assignment):
    from src.arrival import replica_request_id, source_sample_id

    rows = [json.loads(line) for line in (path / f'{dataset}.jsonl').read_text().splitlines() if line.strip()]
    if assignment == 'replicate':
        schedule = json.loads((path / f'arrivals-{worker}.json').read_text())
        owned = (dict(row, sample_id=replica_request_id(dataset, node, worker, index),
                      source_index=index, source_sample_id=source_sample_id(row, index),
                      campaign_index=key, scheduled_arrival_s=arrival)
                 for index, (row, (key, arrival)) in enumerate(zip(rows, schedule, strict=True)))
    elif assignment == 'shard':
        owned = rows[worker::count]
    else:
        raise ValueError(f'SpecEdge does not support dataset assignment {assignment!r}')
    for row in owned:
        record = dict(row, global_index=row['campaign_index'], dataset=dataset)
        if dataset == 'mt_bench':
            record.update(prompt=row['turns'][0], reference={'turns': row['turns']})
        elif dataset in {'gsm8k', 'mgsm'}:
            record['prompt'] = row['question'].strip()
        yield record


def run_edges(directory, config):
    env = os.environ
    client = config['client']
    client['host'] = urlsplit(env['TARGET_URL']).netloc
    count = int(env['INSTANCES'])
    depths = worker_gammas(int(env['GAMMA']), count)
    offset = int(env['SPECEDGE_CLIENT_OFFSET'])
    data = Path(env['DATA_PATH'])
    cards = env['EDGE_NPU_DEVICES'].split(',') if env.get('EDGE_DRAFT_BACKEND') == 'npu' else []
    devices = configured_worker_devices(count, visible_cards=cards)
    processes = []
    sampler = subprocess.Popen([sys.executable, "-m", "src.final_metrics", str(directory), str(os.getpid())])
    try:
        for worker, depth in enumerate(depths):
            client.update(dimensions(depth))
            dataset = worker_dataset(data, env['DATASET'], worker, count)
            client['dataset'] = dataset
            if devices is not None:
                device = devices[worker]
            else:
                device = f'npu:{worker % len(cards)}' if cards else 'cpu'
            client['dtype'] = 'fp32' if device == 'cpu' else dtype(env.get('DRAFT_DTYPE', 'bfloat16'))
            path = directory / f'workload-{worker}.jsonl'
            with path.open('x') as stream:
                for row in read_records(data, dataset, env['FASTSD_FINAL_NODE'], worker, count, env['DATASET_ASSIGNMENT']):
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            config['integration']['dataset_file'] = str(path)
            process_env = {**env, **_client_environment(config, offset + worker, device, 0),
                           'FASTSD_SPECEDGE_CAMPAIGN_WORKER': str(worker), 'SPECEDGE_MAX_BATCH_SIZE': str(config['server']['max_batch_size'])}
            if cards and device != 'cpu':
                process_env['ASCEND_RT_VISIBLE_DEVICES'] = ','.join(cards)
            processes.append(subprocess.Popen([sys.executable, str(INTEGRATION_ROOT / 'client.py')], env=process_env))
        failed = False
        waiting = dict(enumerate(processes))
        while waiting:
            for worker, process in list(waiting.items()):
                result = process.poll()
                if result is None:
                    continue
                if result != 0:
                    ready = (directory / f"ready-{worker}").is_file()
                    print(f"SpecEdge worker failed: worker={worker} client_id={offset + worker} "
                          f"exit_code={result} ready={ready}", file=sys.stderr, flush=True)
                    # A missing worker prevents release of the shared gate.
                    if env.get("FASTSD_FINAL_METRICS") == "1" and not (directory / "measurement-start").is_file():

                        return 1
                    failed = True
                del waiting[worker]
            if waiting:
                time.sleep(.2)
        return int(failed)
    finally:
        sampler.terminate()
        for process in processes:
            if process.poll() is None:
                process.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=['target', 'edge'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    check_official_checkout(SPECEDGE_ROOT)
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration(directory, target=args.role == 'target')
    validate_config(config)
    if args.role == 'edge':
        return run_edges(directory, config)
    path = directory / 'specedge_config.yaml'
    path.write_text(json.dumps(config, indent=2) + '\n')  # JSON is a subset of YAML.
    os.execv(sys.executable, [sys.executable, str(INTEGRATION_ROOT / 'server.py'),
                             '--config', str(path), '--host', os.environ.get('CLOUD_SERVICE_HOST', '127.0.0.1'),
                             '--port', os.environ['CLOUD_SERVICE_PORT']])


if __name__ == '__main__':
    raise SystemExit(main())
