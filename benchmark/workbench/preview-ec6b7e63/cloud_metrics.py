"""Audit cloud token events and integrate them over the registered window."""
from collections import Counter, defaultdict
import json


def load(path):
    return json.loads(path.read_bytes())


def events(path):
    with path.open('rb') as f:
        yield from map(json.loads, f)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def measure(root, window, trace, *, ar, cap, duration, bucket, decode_pct=0):
    start = round(window['begin'] * 1e9)
    end = round(window['end'] * 1e9)
    require(end-start == duration * 10**9, 'cloud token window length mismatch')
    eos = None if ar else load(root/'cloud-token-meta.json')['eos']
    rows = [Counter() for _ in range(duration//bucket)]
    prompts, output = {}, defaultdict(list)
    for event in events(root/'cloud-tokens.jsonl'):
        rid, epoch, kind = event['id'], event['epoch_ns'], event['kind']
        if rid.startswith(('warm-', 'warmup-')):
            require(epoch < start, f'warmup inside formal window: {rid}')
            continue
        require(rid in trace, f'unregistered cloud task: {rid}')
        bin_id = (epoch-start)//(bucket*10**9) if start <= epoch < end else None
        if kind in ('prefill','ar_prefill'):
            require((ar == (kind == 'ar_prefill')) and rid not in prompts and event['prompt_len'] > 0, f'invalid prefill event: {rid}')
            prompts[rid] = event['prompt_len']
        elif kind == 'draft_received':
            require(not ar and event['proposed'] > 0, f'invalid draft payload: {rid}')
            if bin_id is not None:
                rows[bin_id]['received_draft'] += event['proposed']
        else:
            from commands import decode_cap
            limit = decode_cap(prompts[rid], cap, decode_pct) if decode_pct else cap
            so_far = output[rid]
            new = event['tokens']
            if kind == 'ar':
                require(ar and event['position'] == len(so_far) and len(new) == 1, f'invalid AR position: {rid}')
                draft = 0
            else:
                require(kind == 'verify' and not ar and event['prefix_len'] == prompts[rid] + len(so_far)
                        and len(new) == event['accepted'] + 1, f'invalid Verify sequence: {rid}')
                new = new[:limit-len(so_far)]
                if eos in new:
                    new = new[:new.index(eos)+1]
                draft = min(event['accepted'], len(new))
            require(0 < len(new) <= limit-len(so_far) and (not so_far or eos is None or so_far[-1] != eos),
                    f'output past EOS or limit: {rid}')
            so_far.extend(new)
            if bin_id is not None:
                rows[bin_id].update(output=len(new), accepted_draft=draft, target=len(new)-draft)
    total = sum(rows, Counter())
    summary = dict(measured_s=duration, output_tokens=total['output'], throughput_tok_s=total['output']/duration,
                   accepted_draft_tokens=total['accepted_draft'], target_sampled_tokens=total['target'],
                   received_draft_tokens=total['received_draft'], received_draft_tok_s=total['received_draft']/duration,
                   cloud_progress_requests=len(output), windows=[dict(q) for q in rows])
    return summary, output


def kv_summary(root, enabled):
    if not enabled:
        return {'enabled': False}
    sched = load(root/'scheduler_metrics.json')['fastsd_scheduler']
    r = sched['kv_residency']
    keys = ('prefetch_refresh_count', 'prefetch_no_verify_candidates', 'prefetch_intents_issued',
            'prefetch_candidates_created', 'prefetch_copy_count', 'prefetch_bytes',
            'prefetch_ready_hit', 'prefetch_pending_hit', 'prefetch_demand_miss', 'prefetch_wasted',
            'prefetch_fallback_to_demand', 'prefetch_allocation_oom', 'prefetch_async_failed',
            'prefetch_async_last_error', 'prefetch_skipped_no_memory', 'prefetch_skipped_stale',
            'prefetch_skipped_horizon', 'prefetch_skipped_on_gpu')
    return dict(enabled=True, scope='latest cumulative scheduler snapshot; includes warmup and possibly drain',
                mode=r['mode'], high_watermark_bytes=r['high_watermark_bytes'],
                peak_gpu_kv_bytes=sched['max_gpu_resident_kv_bytes'],
                evictions=r['residency_evictions'], restores=r['residency_restores'],
                triggered=sched['lazy_activation_triggered'], reason=sched['lazy_activation_reason'],
                async_copy_pilot=load(root/'kv-pilot.json'),
                **{k:sched.get(k,0) for k in keys})
