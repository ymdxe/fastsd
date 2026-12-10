"""Audit the sealed launch evidence, then account from raw request and token records."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import statistics
from commands import SPECEDGE_IMPLEMENTATION, cloud_command, edge_command, decode_cap
from cloud_metrics import measure
from npu_energy import integrate


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(root, pattern):
    for p in sorted(root.glob(pattern)):
        for line in p.read_bytes().splitlines():
            if line:
                yield json.loads(line)


def index(iterable, key):
    out = {}
    for row in iterable:
        rid = key(row)
        if rid in out:
            raise ValueError(f'duplicate request id: {rid}')
        out[rid] = row
    return out


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def csv_out(path, data):
    if not data:
        return
    temp = path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)
    temp.replace(path)


def percentile(values, q):
    return sorted(values)[max(0,math.ceil(len(values)*q)-1)] if values else None


def package_energy(d, begin, end):
    meta = read(d/'rapl-coverage.json')
    limits = meta['readable']
    if not limits or len(limits)!=len(meta['packages']):
        return None
    with (d/'rapl.csv').open() as f:
        points = list(csv.DictReader(f))
    if not points or float(points[0]['epoch'])>begin or float(points[-1]['epoch'])<end:
        return None
    joules = 0.
    for a,b in zip(points,points[1:]):
        x,y = float(a['epoch']),float(b['epoch'])
        dt = min(y,end)-max(x,begin)
        if dt>0:
            if not 0<y-x<=3:
                return None
            joules += sum((int(b[k])-int(a[k]))%limit for k,limit in limits.items())*dt/(y-x)/1e6
    return joules


def analyze(M,c,d,trace_path):
    dur,drain,bucket = M['measure_s'],M['drain_s'],M['bucket_s']
    manifest_sha=hashlib.sha256((trace_path.parent/'manifest.json').read_bytes()).hexdigest()
    for folder in [d/'npu',*(d/r['host']/r['id'] for r in c['roles'])]:
        host=str(folder);receipt=read(folder/'evidence.json')
        require(receipt['run_id']==M['id'] and receipt['manifest_sha256']==manifest_sha,f'{host}: foreign evidence')
        for filename,digest in receipt['files'].items():
            p=folder/filename
            require(p.parent==folder and p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,f'{host}: missing or changed {filename}')
    npu = d/'npu' 
    window = read(npu/'window.json')
    t0,t1,t2 = (window[k] for k in ('begin','end','cutoff'))
    require(t1-t0==dur and t2-t1==drain, 'formal window or drain changed')
    require(read(npu/'condition.json')==c,'condition provenance mismatch')
    require(read(npu/'status.json')['status']=='window_closed','not closed')
    server = read(npu/'command.json')
    require(server['physical_npu_cards']==c['cards'],'physical NPU selection changed')
    require(server['argv'][server['argv'].index('--max_tokens')+1]==str(M['max_tokens']),'wrong server output cap')
    start_health = read(npu/'health-before.json')
    require(start_health['status']=='ok','invalid health gate')
    lifecycle = list(rows(npu,'worker_lifecycle.jsonl'))
    require(not any(r['event']=='worker_error' for r in lifecycle),'target worker reported runtime error')
    ar = c['method']=='target_only'
    mapping = read(npu/'npu-card-map.json')
    mask = ','.join(str(mapping['card_to_system_logical'][str(i)]) for i in c['cards'])
    require(mapping['physical_cards']==c['cards'] and mask==mapping['ascend_visible_logical_ids'],'wrong card mapping')
    require(server==cloud_command(M,c,M['remote'],mask),'cloud command or environment mismatch')
    sched = read(npu/'scheduler_metrics.json')['fastsd_scheduler']
    require(sched['metrics_status']=='complete' and any(r['event']=='worker_exit' for r in lifecycle),'missing clean target exit')
    if c.get('implementation')==SPECEDGE_IMPLEMENTATION:
        budget = M['kv_budget_mib']*2**20//len(c['cards'])
        require(sched['implementation']==SPECEDGE_IMPLEMENTATION and sched['prefill_protocol']=='first_validate'
                and sched['scheduler']=='dynamic_fifo' and sched['verify_method']=='target_match'
                and 0 < sched['max_validate_batch_size'] <= M['batch_size']
                and 0 < sched['max_actual_round_tokens'] <= M['token_budget']
                and 0 < sched['max_projected_resident_kv_bytes'] <= sched['kv_budget_bytes_per_rank']==budget
                and sched['prefetch_bytes']==0, 'SpecEdge Validate flow or shared cloud budget mismatch')
    if len(c['cards'])==2:
        check_ranks(npu,c,M,mask,sched)
    if not ar:
        kv = read(npu/'kv-backend.json')
        require(kv['device']=='npu:0' and kv['async_transfer'] and kv['prefetch']==(c['method']=='fastsd' and M['fastsd_prefetch']), 'KV backend mismatch')
    if c['method']=='fastsd':
        pilot = read(npu/'kv-pilot.json')['ranks']
        require([r['physical_card'] for r in pilot]==c['cards'] and all(r['roundtrip_equal'] for r in pilot),'KV pilot mismatch')
    power = sorted(int(p.stem.split('-')[-1]) for p in npu.glob('power-*.csv'))
    require(power==sorted(c['meter_cards']),'missing or foreign NPU power series')
    trace = load_trace(c,trace_path)
    _, cloud_ids = measure(npu,window,trace,ar=ar,cap=M['max_tokens'],duration=dur,bucket=bucket,decode_pct=M.get('decode_pct',0))
    for r in c['roles']:
        folder=d/r['host']/r['id'];mask=None
        if r['card'] is not None:
            mask=str(mapping['card_to_system_logical'][str(r['card'])])
            for i in range(r['count']):
                proof=read(folder/f'device-{i}.json');worker=read(folder/f'instance-{i}.json')
                require(proof==dict(pid=worker['pid'],device='npu:0',mask=mask),f"{r['id']}: missing NPU weight placement proof")
        require(read(folder/'command.json')==edge_command(M,c,M['remote'],r,mask),f"{r['id']}: command or environment mismatch")
    return account(M,c,d,trace,cloud_ids,d)


def load_trace(c,trace_path):
    raw_trace = trace_path.read_bytes()
    require(hashlib.sha256(raw_trace).hexdigest()==c['trace_sha256'],'local trace digest differs from manifest')
    trace = index(map(json.loads,raw_trace.splitlines()), lambda r:r['sample_id'])
    require(len(trace)==c['requests'],'wrong number of registered arrivals')
    return trace


def account(M,c,d,trace,cloud_ids,output_dir):
    """Shared with read-only archive replay; replay never issues a qualification."""
    dur,drain,bucket = M['measure_s'],M['drain_s'],M['bucket_s']
    ar=c['method']=='target_only';npu=d/'npu';window=read(npu/'window.json')
    t0,t1=window['begin'],window['end'];power=c.get('meter_cards',c['cards'])
    board_j={i:integrate(npu/f'power-{i}.csv',t0,t1)['joules'] for i in power};j=sum(board_j.values())
    require(abs(j-sum(q['joules'] for q in read(npu/'npu-energy.json').values()))<.1,'energy reintegration mismatch')
    instance_map = {(r['node'],r['worker']):r for r in M['instances']}
    gamma = {k:v['gamma'] for k,v in instance_map.items()}
    end_info = read(npu/'cpu-counts.json')
    cohort = []
    conditional = Counter()
    completed_buckets = [Counter() for _ in range(dur//bucket)]
    pkg = {}
    warm_verified, formal_verified = set(), set()
    if not ar:
        for rid,g in rows(npu,'verify-gamma.jsonl'):
            warm = rid.startswith('warmup-')
            if warm:
                # Each independent warmup uses the ID of its own first scheduled input.
                rid = rid.split('-',3)[3]
            require(rid in trace,f'foreign verify request {rid}')
            sr = trace[rid]
            key = (sr['node'],sr['local_draft'])
            require(1<=g<=gamma[key],f'cloud gamma {g} exceeds plan for {key}')
            if g==gamma[key]:
                (warm_verified if warm else formal_verified).add(key)
        require(warm_verified|formal_verified==set(gamma),'missing server-side gamma proof for at least one draft')

    if 'roles' in c:
        shards=[(r['pool'],r['first'],r['count'],r['id'],d/r['host']/r['id'],r['host']) for r in c['roles']]
    else:  # Historical read-only replay has one contiguous shard per CPU.
        shards=[(i,0,n,str(i),d/f'cpunode{i}',f'cpunode{i}') for i,n in enumerate(c['workers'],1)]
    covered=[(node,w) for node,first,n,*_ in shards for w in range(first,first+n)]
    require(len(covered)==len(set(covered)) and set(covered)==set(instance_map),'worker partition overlaps or is incomplete')
    for node,first,n,role,root,host in shards:
        role_closed=0
        origin = read(root/'origin.json')['t0']
        cal = read(root/'clock-before.json'); close = read(root/'clock-after.json')
        require(abs(origin+cal['offset']-t0)<1e-4 and abs(close['offset']-cal['offset'])<=.1 and max(cal['rtt'],close['rtt'])<=.2,
                f'node {node}: clock mismatch')
        require(len(list(root.glob('ready-[0-9]*')))==n and not list(root.glob('warmup-failed-*')),
                f'node {node}: incomplete warmup')
        identity = set()
        for worker in range(n):
            record = read(root/f'instance-{worker}.json')
            require(record['node']==node and record['worker']==worker+first and record['gamma']==(None if ar else gamma[node,worker+first]),
                    f'node {node} worker {worker}: incorrect gamma or worker id')
            identity.add((record['pid'],record['tid']))
        require(len(identity)==n,f'node {node} lacks {n} independent worker identities')
        health = list(rows(root,'worker-liveness.jsonl'))
        require(health and health[0]['epoch']<=origin and health[-1]['epoch']>=origin+dur+drain and
                all(q['live']+q['exhausted']==n for q in health) and all(0<b['epoch']-a['epoch']<15 for a,b in zip(health,health[1:])),
                f'node {node}: liveness gaps or worker loss')
        issued = index(rows(root,'issued.jsonl'),lambda r:r['id'])
        require(set(issued)=={rid for rid,r in trace.items() if r['node']==node and first<=r['local_draft']<first+n} and end_info[role]['issued']==len(issued),
                f'node {node}: issued request ids differ from trace')
        begun = index(rows(root,'start-*.jsonl'),lambda r:r['id'])
        terminal = index((r for pattern in ('records-*.jsonl','edge_metrics_proc*.jsonl','failed_requests_proc*.jsonl') for r in rows(root,pattern)),
                         lambda r:r['id'] if 'id' in r else r['task_id'])
        events = defaultdict(list)
        for r in rows(root,'tokens-*.jsonl'):
            events[r['id']].append((r['epoch'],r['delta']))
        require(set(terminal)|set(events)<=set(begun)<=set(issued),f'node {node}: foreign request records')
        if host!='npu' and host not in pkg: pkg[host]=package_energy(root,origin,origin+dur)
        for rid,item in issued.items():
            plan = trace[rid]
            planned = plan['scheduled_arrival_s']
            release = item['issued_epoch']-origin
            worker = item['worker']
            require(worker==plan['local_draft'] and abs(item['scheduled_epoch']-origin-planned)<1e-5,
                    f'{rid}: arrival or draft mapping differs from trace')
            require(0<=release<dur+drain, f'{rid}: release outside window and drain')
            if rid in begun:
                active = begun[rid]['epoch']
                require(active>=item['issued_epoch']-.001,f'{rid}: began before release')
            else:
                active = None
            target = terminal.get(rid)
            completed = False
            ttft=tpot=first=last=end=error=fp=None
            length = 0
            state = 'unfinished'
            if target is not None:
                end = target.get('end_epoch',target.get('completion_epoch_s'))
                require(end is not None,f'{rid}: terminal record without timestamp')
                if end<=origin+dur+drain:
                    if 'error' in target or target.get('status')=='failed':
                        state='failed'
                        error=target['error']
                    else:
                        if cloud_ids is not None: require(cloud_ids[rid]==target['output_token_ids'],f'{rid}: target/client output mismatch')
                        length=len(target['output_token_ids'])
                        limit=decode_cap(target['input_token_count'],M['max_tokens'],M['decode_pct']) if M.get('decode_pct') else M['max_tokens']
                        if M.get('decode_pct'): require(target['max_tokens']==limit,f'{rid}: request decode budget differs from manifest')
                        require(0<length<=limit and length==target['generated_tokens'] and
                                (ar or target['target_session_released']),f'{rid}: invalid completion or token cap')
                        token_obs=sorted(events[rid])
                        require(token_obs and sum(n for _,n in token_obs)==length and all(n>0 for _,n in token_obs),
                                f'{rid}: token delivery proof differs from final output')
                        first,last=token_obs[0][0],token_obs[-1][0]
                        require(active-.001<=first<=last<=end+.001,f'{rid}: malformed event clock sequence')
                        ttft=(first-active)*1000
                        tpot=(last-first)*1000/(length-1) if length>1 else None
                        completed=True
                        state='completed'
                        fp=target['input_ids_sha256']
            conditional[state]+=1
            if release<dur: completed_buckets[int(release//bucket)]['issued']+=1
            done_s=end-origin if end is not None else None
            if completed and 0<=done_s<dur:
                group=completed_buckets[int(done_s//bucket)]
                group['completed']+=1
                role_closed+=1
                group['tokens']+=length
            cohort.append(dict(id=rid,node=node,worker=worker,gamma=None if ar else gamma[node,worker],plan_s=planned,
                               released_s=release,client_queue_ms=None if active is None else (active-item['issued_epoch'])*1000,
                               done_s=done_s,state=state,tokens=length,ttft_ms=ttft,tpot_ms=tpot,
                               input_ids_sha256=fp,error=error,
                               prefill_tokens=target.get('input_token_count') if completed else None,
                               decode_cap=limit if completed else None))
        if M.get('purpose')=='smoke' and host!=f'cpunode{node}':
            require(role_closed>0,f'{role}: no in-window completed request on the migrated role')
    tokens = sum(r['tokens'] for r in completed_buckets)
    total = len(cohort)
    closed = sum(r['completed'] for r in completed_buckets)
    ttft = [r['ttft_ms'] for r in cohort if r['state']=='completed' and 0<=r['done_s']<dur]
    tpot = [r['tpot_ms'] for r in cohort if r['tpot_ms'] is not None and 0<=r['done_s']<dur]
    metrics = dict(config=c['config'],dataset=c['dataset'],method=c['method'],condition=c['id'],
                   measured_s=dur,released=total,completed_in_window=closed,completed_by_cutoff=conditional['completed'],
                   failed=conditional['failed'],unfinished=conditional['unfinished'],output_tokens=tokens,throughput_tok_s=tokens/dur,
                   board_j=board_j, npu_j=j,npu_j_per_token=j/tokens if tokens else None,
                   cpu1_package_j=pkg.get('cpunode1'),cpu2_package_j=pkg.get('cpunode2'),cpu3_package_j=pkg.get('cpunode3'),
                   ttft_mean_ms=statistics.mean(ttft) if ttft else None,ttft_p95_ms=percentile(ttft,.95),
                   tpot_mean_ms=statistics.mean(tpot) if tpot else None,tpot_p95_ms=percentile(tpot,.95),
                   issue_lag_p99_ms=percentile([(r['released_s']-r['plan_s'])*1000 for r in cohort],.99),
                   workers_cloud_gamma_warmup=len(warm_verified),workers_cloud_gamma_formal=len(formal_verified))
    if M.get('decode_pct'):
        finished=[r for r in cohort if r['state']=='completed' and 0<=r['done_s']<dur]
        metrics['length_groups']=[]
        for label,lo,hi in [('≤64',0,64),('65–256',64,256),('>256',256,float('inf'))]:
            group=[r for r in finished if lo<r['prefill_tokens']<=hi]
            metrics['length_groups'].append(dict(prefill=label,count=len(group),
                mean_cap=statistics.mean(r['decode_cap'] for r in group) if group else None,
                mean_output=statistics.mean(r['tokens'] for r in group) if group else None))
    if output_dir is not None:
        csv_out(output_dir/'requests.csv',cohort)
        csv_out(output_dir/'windows-30s.csv',[dict(start_s=i*bucket,end_s=(i+1)*bucket,released=q['issued'],
                                       completed=q['completed'],throughput_tok_s=q['tokens']/bucket,
                                       npu_j=sum(integrate(npu/f'power-{card}.csv',t0+i*bucket,t0+(i+1)*bucket)['joules'] for card in power))
                                   for i,q in enumerate(completed_buckets)])
    return metrics



def check_ranks(npu,c,m,mask,sched):
    layout = read(npu/'target-layout.json'); peer = read(npu/'target-tp-rank1.json')
    primary = sched['target_tp']; proof = read(npu/'tp-output-proof.json')
    require(layout['backend']=='hccl' and layout['implementation']=='local_hccl' and layout['size']==2
            and layout['ascend_mask']==mask and [r['physical_card'] for r in layout['ranks']]==c['cards']
            and [r['rank'] for r in layout['ranks']]==[0,1] and len({r['pid'] for r in layout['ranks']})==2
            and layout['kv_budget_bytes_per_rank']*2==m['kv_budget_mib']*2**20, 'HCCL layout mismatch')
    require(peer['status']=='complete' and peer['pid']==layout['ranks'][1]['pid'] and primary['ranks']==layout['ranks']
            and primary['metrics']['prefill_batches']>1 and primary['metrics']['decode_batches' if c['method']=='target_only' else 'verify_batches']>0
            and all(peer['metrics'][k]==v for k,v in primary['metrics'].items()),'missing two-rank execution/exit evidence')
    require(proof['reference']=='native_tp' and proof['same_top1'] and proof['cosine']>=.999,'native TP parity failed')


if __name__=='__main__':
    import sys
    from pathlib import Path
    root=Path(sys.argv[1]);m=read(root/'manifest.json');c=next(c for c in m['conditions'] if c['id']==sys.argv[2])
    result=analyze(m,c,root/'results'/c['id'],root/'trace.jsonl')
    print(json.dumps(result,allow_nan=False))
