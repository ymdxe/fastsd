"""Pre-tmux collective check on the two explicitly requested physical cards."""
from datetime import timedelta
import os
import torch
import torch.distributed as dist
import torch_npu
rank=int(os.environ['LOCAL_RANK']);torch.npu.set_device(rank)
dist.init_process_group('hccl',timeout=timedelta(seconds=60))
try:
    x=torch.full((1024,),rank+1,device=f'npu:{rank}',dtype=torch.bfloat16);dist.all_reduce(x)
    if dist.get_world_size()!=2 or not (x==3).all().item():raise RuntimeError(f'rank {rank}: HCCL admission failed')
finally:dist.destroy_process_group()
