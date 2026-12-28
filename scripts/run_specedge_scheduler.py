"""Launch the existing cloud or edge entry point for a matched comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment_methods import METHODS, canonical_method


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', choices=['cloud', 'edge'], required=True)
    p.add_argument('--method', type=canonical_method, choices=METHODS, default="fastsd")
    p.add_argument('--config', type=Path, default=ROOT/'configs/baselines/specedge_sched.example.json')
    p.add_argument('--target-model', type=Path, required=True)
    p.add_argument('--draft-model', type=Path, required=True)
    p.add_argument('--workload', type=Path, required=True, help='same canonical JSONL on both machines')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--server-url', default='http://127.0.0.1:8001')
    p.add_argument('--bind', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8001)
    p.add_argument('--gamma', type=int, help='fixed draft depth (positive integer)')
    p.add_argument('--instances', '--clients', type=int, dest='instances')
    p.add_argument('--kv-budget-mb', type=int)
    p.add_argument('--draft-top-k', type=int, help='complete sparse draft support for rejection sampling')
    p.add_argument('--target-device', help='override target_device in the shared config')
    p.add_argument('--print-only', action='store_true')
    a = p.parse_args()
    opts = json.loads(a.config.read_text(encoding='utf-8'))
    if 'instances' in opts:
        if 'num_drafts' in opts and opts['num_drafts'] != opts['instances']:
            p.error('instances and num_drafts disagree')
        opts['num_drafts'] = opts.pop('instances')
    ar = a.method == "ar"
    specedge = a.method == "specedge_validate"
    baseline = ar or specedge or a.method == "standard_sd"
    validate = not baseline or specedge
    prefetch = not baseline and not a.method.endswith("_noprefetch")
    fifo = baseline or a.method == "fastsd_fifo"
    lru = a.method.startswith("fastsd_lru")
    directory = a.run_dir.resolve()/a.method/a.role
    workload = a.workload.resolve()
    data = workload.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    if not rows or any('sample_id' not in r or 'prompt' not in r for r in rows):
        p.error('supply canonical JSONL containing sample_id and prompt for every request')
    if len({r['sample_id'] for r in rows}) != len(rows):
        p.error('sample_id values must be unique')
    for key, override in [('gamma', a.gamma), ('num_drafts', a.instances),
                          ('draft_top_k', a.draft_top_k), ('kv_residency_budget_mb', a.kv_budget_mb)]:
        if override is not None:
            opts[key] = override
    if a.target_device is not None:
        opts['target_device'] = a.target_device
    elif opts.get('target_device', 'cuda:0') == 'cuda:0':
        opts['target_device'] = os.environ.get('FASTSD_TARGET_DEVICE', 'cuda:0')
    if type(opts['gamma']) is not int or opts['gamma'] < 1 or opts['num_drafts'] < 1:
        p.error('comparison requires a positive integer gamma and a positive client count')
    if opts['kv_residency_budget_mb'] < 0:
        p.error('KV budget must be nonnegative')
    if opts['kv_residency_budget_mb'] > 0 and opts['kv_residency_activation'] == 'bypass':
        p.error('positive KV budgets require eager activation')
    if opts.get('verify_method', 'rejection') != 'rejection' or opts['draft_top_k'] < 1:
        p.error('matched comparisons require rejection sampling and positive draft_top_k')
    if 'validate_chain' in opts:
        p.error('select Validate via --method, not the shared configuration')
    if opts['kv_batch_mode'] != 'varlen' or opts['token_budget'] < (2 if not validate else opts['gamma'] + 1):
        p.error('use varlen KV batching and enough tokens for the bridge and proposal')
    if lru and not opts['kv_residency_budget_mb']:
        p.error('LRU requires a positive KV budget')
    mode = {"ar": "vanilla", "specedge_validate": "specedge", "standard_sd": "standard_sd"}.get(a.method, "fastsd")
    opts.update(target_model=str(a.target_model.resolve()), draft_model=str(a.draft_model.resolve()),
        dataset_file=str(workload), workload_hash=hashlib.sha256(data).hexdigest(), exp_name=str(directory),
        profile='custom', server_sched_mode=mode, verify_method='rejection',
        scheduler_policy='fifo' if fifo and not specedge else 'legacy', enable_latency_priority=not baseline,
        enable_pipeline=validate, enable_proactive_draft=validate,
        overlap_prefill_first_draft=False, pipeline_gamma_adapt=False, kv_prefetch=prefetch,
        kv_prefetch_implementation='h1',
        kv_residency_victim_policy='lru' if baseline or lru else 'cost_minus_idle_descending')
    opts.pop('predicted_pool', None)
    opts.pop('specedge_max_context', None)
    if validate:
        opts['validate_chain'] = True
    if not baseline:
        opts['predicted_pool'] = True
    if a.role == 'edge':
        opts.update(server_url=a.server_url, request_timeout=120.0, case='ar' if ar else 'sd')
    module = 'cloud.cloud_service' if a.role == 'cloud' else 'edge.edge'
    command = [sys.executable, '-m', module]
    for key, value in opts.items():
        if isinstance(value, bool):
            command.append(('--' if value else '--no-') + key)
        else:
            command.extend(['--' + key, str(value)])
    env = dict(os.environ, CLOUD_SERVICE_HOST=a.bind, CLOUD_SERVICE_PORT=str(a.port),
               FASTSD_TARGET_MODE='ar' if ar else 'speculative', FASTSD_COMPARISON_METHOD=a.method,
               FASTSD_TARGET_DEVICE=opts['target_device'])
    print(json.dumps({'argv': command, 'bind': a.bind, 'port': a.port, 'method': a.method,
        'workload_sha256': opts['workload_hash'], 'expected_requests': len(rows),
        'instances': opts['num_drafts']}, indent=2), flush=True)
    if a.print_only:
        return 0
    import torch
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(method=a.method, role=a.role, git_sha=subprocess.check_output(
        ['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(), implementation='fastsd_shared_backend',
        draft_structure=None if ar else 'single_chain', gamma_adaptation=False,
        prefill_protocol=None if ar else 'validate_chain' if validate else 'separate_rpc', verify_method=None if ar else 'rejection',
        predictive_kv_prefetch=prefetch and opts['kv_residency_budget_mb'] > 0,
        effective_token_budget=opts['token_budget'], tokenizer=opts['draft_model'],
        expected_requests=len(rows), instances=opts['num_drafts'], effective_options=opts, argv=command, bind=a.bind, port=a.port,
        host=platform.node(), cpu=platform.processor(), torch_version=torch.__version__,
        requested_compute_device=opts['target_device'] if a.role == 'cloud' else (
            'cpu' if opts.get('edge_use_cpu') else opts.get('draft_device', 'cuda:1')),
        diagnostics_dir=env.get('FASTSD_DIAGNOSTIC_DIR'), workload_sha256=opts['workload_hash'],
        arrival_seed=opts.get('arrival_seed', 1234))
    manifest.update(scheduler='fifo' if fifo else 'wrr', admission_limit='batch_tokens_kv',
                    phase_order='mixed_prefill_decode' if ar else 'serial_cache_only_then_batched_verify' if specedge else 'mixed_prefill_verify' if baseline else 'fused_validate',
                    continuous_batching=True, predicted_pool=not baseline)
    (directory/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    result = subprocess.run(command, cwd=ROOT, env=env)
    if a.role == 'edge':
        def indices(pattern):
            return {json.loads(line)['global_sample_index'] for f in directory.glob(pattern)
                    for line in f.read_text(encoding='utf-8').splitlines()}
        completed = indices('edge_metrics_proc*.jsonl')
        failed = indices('failed_requests_proc*.jsonl')
        missing = sorted(set(range(len(rows))) - completed - failed)
        coverage = dict(expected=len(rows), completed=len(completed), failed=len(failed),
            unfinished_sample_ids=[rows[i]['sample_id'] for i in missing], exit_code=result.returncode)
        (directory/'coverage.json').write_text(json.dumps(coverage, indent=2), encoding='utf-8')
        if failed or missing:
            return result.returncode or 1
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
