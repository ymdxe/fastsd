"""Admission before tmux. Role owners recheck volatile resources at use time."""
import json,os,sys,subprocess
from pathlib import Path
from common import B,M
host=sys.argv[1]
if host=='npu':
    from cloud import idle_cards
    from src.gpu_device_mapping import npu_smi_chip_map
    cards=sorted({i for c in M['conditions'] for i in c['meter_cards']}); mapping=npu_smi_chip_map()
    if not set(cards)<=set(p for p,chip in mapping.values()) or idle_cards(B/'npu-admission.txt',cards)!=cards:
        raise ValueError(f'requested physical NPUs {cards} unavailable')
    paths=[M['target']]+([M['cloud_draft_tokenizer']] if any(c['method']!='target_only' for c in M['conditions']) else [])
    for p in paths:
        if not (Path(p)/'config.json').is_file():raise ValueError(f'model/tokenizer missing: {p}')
    to_logic={}
    for card in cards:
        to_logic[card],=[k for k,(phys,_) in mapping.items() if phys==card]
    cards=M['cards']
    if len(cards)==2:
        env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=','.join(str(to_logic[c]) for c in cards))
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',str(B/'hccl_check.py')],env=env,timeout=120,check=True)
    print(json.dumps({'physical':cards,'mapping':mapping}))
from cpu import precheck,RESERVE,memory
from resources import cpu_capacity
for c in M['conditions']:
    roles=[r for r in c['roles'] if r['host']==host]
    if not roles: continue
    _,capacity=cpu_capacity()
    total=RESERVE; hbm={}
    planned=sum(r['count']*M['cpu'][r['pool']-1]['threads'] for r in roles if c['method']!='target_only')
    if planned>capacity: raise ValueError(f'{host}: requested {planned} Draft threads, affinity/quota permits {capacity:g}')
    for r in roles:
        if M['cpu'][r['pool']-1]['threads']>len(os.sched_getaffinity(0)): raise ValueError(f"{r['id']}: threads exceed affinity")
        result=precheck(c,r);print(c['id'],r['id'],result,flush=True)
        if not result['admit']:raise ValueError(f"{r['id']}: model or memory admission denied: {result}")
        total+=result['required_bytes']-RESERVE
        if r['card'] is not None:
            card=r['card'];hbm[card]=hbm.get(card,0)+r['count']*(result['weight_bytes']+2**30)
    if total>memory():raise ValueError(f'{host}: combined roles require {total} bytes RAM')
    for card,need in hbm.items():
        env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(to_logic[card]))
        free=int(subprocess.check_output([sys.executable,'-c','import torch,torch_npu; print(torch.npu.mem_get_info(0)[0])'],env=env,timeout=60).splitlines()[-1])
        if free<need:raise ValueError(f'NPU {card}: Draft requires at least {need} HBM bytes; available {free}')
