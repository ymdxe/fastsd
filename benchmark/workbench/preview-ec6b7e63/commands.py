"""Command builders shared by the preview, the four roles, and the close-window audit."""
from pathlib import PurePosixPath
from shlex import join, quote

HOSTS = ('npu', 'cpunode1', 'cpunode2', 'cpunode3')
REMOTE_BASE = '/home/zhangh/workspace/notes/fastsd/exp'
PYTHON = dict(zip(HOSTS, (
    '/home/zhangh/venvs/fastsd_npu/bin/python',
    '/home/zhangh/miniconda3/envs/fastsd/bin/python',
    '/home/zhangh/venvs/fastsd_cpu/bin/python',
    '/home/zhangh/envs/fastsd_cpu_py314/bin/python314_glibc',
)))
SERVICE, CONTROL = 28670, 28671
SPECEDGE_IMPLEMENTATION = 'specedge_validate_chain_v1'
METHODS = {'fastsd': 'FastSD', 'specedge': 'SpecEdge（单链）',
           'standard_sd': 'Standard SD', 'target_only': 'Target-only'}


def decode_cap(input_tokens, ceiling, percent):
    return min(ceiling, max(1, (input_tokens * percent + 99) // 100)) if percent else ceiling


def flag(name, enabled):
    return '--' + ('' if enabled else 'no-') + name


def flags(m, method):
    verify_method = 'target_match' if method == 'specedge' else 'rejection'
    base = (f'--gamma 4 --no-pipeline_gamma_adapt --verify_method {verify_method} --stop_policy eos '
            '--kv_batch_mode varlen --target_attention_backend sdpa_per_sequence').split()
    args = {'batch_size': m['batch_size'], 'token_budget': m['token_budget'], 'max_tokens': m['max_tokens'],
            'seed': m['seed'], 'target_dtype': m['dtype'], 'draft_dtype': m['dtype'],
            'temp': m['temperature'], 'top_p': m['top_p'], 'top_k': m['top_k'],
            'draft_top_k': m['draft_top_k'], 'kv_residency_budget_mb': m['kv_budget_mib'],
            'target_tp_size': len(m['cards'])}
    for key, value in args.items():
        base.extend((f'--{key}', str(value)))
    if len(m['cards']) == 2:
        base.extend(('--target_tp_gpus','0,1'))
    profiles = {
        'target_only': '--profile vanilla --server_sched_mode vanilla --no-enable_latency_priority --no-kv_prefetch',
        'standard_sd': '--profile vanilla --server_sched_mode vanilla --scheduler_policy fcfs --no-enable_pipeline --no-enable_proactive_draft --no-enable_latency_priority --no-overlap_prefill_first_draft --no-kv_prefetch --kv_residency_victim_policy lru',
        'specedge': '--profile custom --server_sched_mode specedge --enable_pipeline --enable_proactive_draft --no-enable_latency_priority --no-overlap_prefill_first_draft --no-kv_prefetch --kv_residency_victim_policy lru --kv_residency_activation lazy',
        'fastsd': '--profile custom --server_sched_mode fastsd --scheduler_policy legacy --enable_pipeline --enable_proactive_draft --overlap_prefill_first_draft',
    }
    base += profiles[method].split()
    if method == 'fastsd':
        base += [flag('enable_latency_priority', m['fastsd_priority']), flag('kv_prefetch', m['fastsd_prefetch'])]
    return base


def cloud_command(m, c, root, logic):
    root = PurePosixPath(root)
    out = str(root/'runs'/c['id'])
    ar = c['method'] == 'target_only'
    env = dict(PYTHONPATH=str(root/'source'), FORMAL_DIR=out, CLOUD_SERVICE_HOST='127.0.0.1',
               CLOUD_SERVICE_PORT=str(SERVICE), ASCEND_RT_VISIBLE_DEVICES=str(logic),
               FASTSD_TARGET_MODE='ar' if ar else 'speculative')
    if m.get('decode_pct'):
        env.update(FASTSD_DECODE_PCT=str(m['decode_pct']), PYTHONPATH=f"{root}:{root/'source'}")
    env['FASTSD_TARGET_PHYSICAL_CARDS'] = ','.join(map(str,c['cards']))
    if len(c['cards']) == 2:
        env.update(FASTSD_TP_IMPL='local_hccl', TARGET_TP_SIZE='2', TARGET_TP_GPUS='0,1')
    argv = [PYTHON['npu'], '-u', 'cloud/cloud_service.py', '--target_model', c['target'],
            '--draft_model', c['target'] if ar else m['cloud_draft_tokenizer'],
            '--target_device', 'npu:0', '--num_drafts', str(sum(c['workers'])),
            '--exp_name', out, *flags(m, c['method'])]
    return dict(argv=argv, env=env, physical_npu_cards=c['cards'])


def edge_command(m, c, root, role, logic=None):
    root = PurePosixPath(root)
    node=role['pool']; n=role['count']; card=role['card']; host=role['host']
    threads = str(m['cpu'][node-1]['threads'])
    python = PYTHON[host]
    out = str(root/'runs'/c['id']/role['id'])
    trace = str(root/'traces'/f"{c['dataset']}.jsonl")
    ar = c['method'] == 'target_only'
    fp8 = 'fp8' in role['model'].lower() and not ar
    cow = (host == 'cpunode1' or fp8) and not ar
    blas = '1' if cow else threads
    env = dict(PYTHONPATH=f"{root}:{root/'source'}", FORMAL_DIR=out, FORMAL_NODE=str(node),
               FORMAL_WORKERS=str(n), FORMAL_PORT=str(SERVICE), FORMAL_OUTPUT=str(m['max_tokens']),
               FORMAL_TIMEOUT=str(m['request_timeout_s']), PYTHON_BIN=python, OMP_NUM_THREADS=blas,
               MKL_NUM_THREADS=blas, OPENBLAS_NUM_THREADS=blas, CUDA_VISIBLE_DEVICES='',
               HF_HUB_DISABLE_PROGRESS_BARS='1')
    if m.get('decode_pct'): env['FASTSD_DECODE_PCT']=str(m['decode_pct'])
    env['FORMAL_FIRST']=str(role['first'])
    if card is not None:
        env.update(FASTSD_DRAFT_NPU='1', ASCEND_RT_VISIBLE_DEVICES=str(logic) if logic is not None else f'$DRAFT_LOGICAL_{card}')
    if fp8:
        env['FASTSD_DRAFT_FP8_CPU'] = '1'
    if cow:
        env['FASTSD_COW_DRAFT'] = '1'
    if ar:
        argv = [python, '-u', str(root/'workload.py'), 'ar']
    else:
        env.update(FORMAL_WARMUP_LANES='2', FORMAL_REQUEST_ISOLATION='1')
        argv = [python, '-u', 'edge/edge.py', *(['--edge_use_cpu'] if card is None else []), '--edge_threads', threads,
                '--edge_gpus', '1', '--num_drafts', str(n), '--dataset', c['dataset'], '--dataset_file', trace,
                '--arrival_distribution', 'immediate', '--warmup_requests', '1',
                '--request_timeout', str(m['request_timeout_s']), '--server_url', f'http://127.0.0.1:{SERVICE}',
                '--timing_max_clock_uncertainty_ms', '100', '--draft_model', role['model'],
                '--target_model', role['tokenizer'], '--workload_hash', c['trace_sha256'],
                '--exp_name', out, *flags(m, c['method'])]
    return dict(argv=argv, env=env)


def ports_guard(host):
    ports = '28670|28671|28680|28681' if host == 'cpunode1' else '28670|28671'
    return ("listeners=$(PATH=\"$PATH:/usr/sbin:/sbin\" ss -H -ltn) || exit 1; if printf '%s\n' \"$listeners\" | awk '{print $4}' | "
            f"grep -Eq ':({ports})$'; then echo 'FastSD ports already in use'; exit 1; fi;")


def tmux_command(root, host):
    is_cloud = host == 'npu'
    inside = ('bash run.sh' if is_cloud else f'EXPPY={PYTHON[host]} bash cpu.sh {host[-1]}')
    # Hold a host-specific lock until the role has stopped; keep a result even if its pane closes.
    script = (f'set -eu; umask 077; cd {quote(root)}; '
              'trap \'rc=$?; printf "%s\\n" "$rc" > role-exit.tmp; mv role-exit.tmp role-exit.txt\' EXIT; '
              f'exec 8>{REMOTE_BASE}/.console-{host}.lock; flock -n 8; {ports_guard(host)} '
              'touch pane-ready; deadline=$((SECONDS+240)); while test ! -f dispatch.go; do '
              'test ! -f dispatch.abort && test $SECONDS -lt $deadline || exit 1; sleep 1; done; '
              f'test ! -f dispatch.abort; {inside}')
    name = 'fsd-'+root.rsplit('/',1)[1]
    start = join(['tmux','new-session','-s',name,'-n',host,'-d',join(['bash','-c',script])])
    return start + ' && ' + join(['tmux','list-panes','-t',name,'-F','#{pane_id}'])


def shell_command(cmd):
    env = [f'{k}={quote(v)}' if not (k=='ASCEND_RT_VISIBLE_DEVICES' and v.startswith('$')) else f'{k}="{v}"' for k, v in cmd['env'].items()]
    return ' \\\n  '.join([' '.join(env), join(cmd['argv'])])
