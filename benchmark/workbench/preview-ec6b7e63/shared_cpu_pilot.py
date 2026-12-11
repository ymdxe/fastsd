"""Check forked CPU draft workers against an independent load before formal 128-client runs."""
import hashlib, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM


def load(path):
    if os.environ.get('FASTSD_DRAFT_FP8_CPU') == '1':
        from src.config2_devices import load_cpu_fp8
        return load_cpu_fp8(path)
    return AutoModelForCausalLM.from_pretrained(path, device_map={'': 'cpu'}, torch_dtype=torch.bfloat16, local_files_only=True, trust_remote_code=True).eval()


def sample(model,barrier=None):
    torch.set_num_threads(int(os.environ['PILOT_THREADS']))
    x = torch.arange(256).unsqueeze(0) + 100
    with torch.inference_mode():
        y = model(x,use_cache=True)
        z = model(y.logits[:,-1].argmax(-1,keepdim=True),past_key_values=y.past_key_values)
        digest=hashlib.sha256(z.logits[0,-1].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    if barrier is not None:barrier.wait(timeout=60)
    private=sum(int(x.split()[1]) for x in Path('/proc/self/smaps').read_text().splitlines() if x.startswith(('Private_Dirty:', 'Private_Clean:')))
    if barrier is not None:barrier.wait(timeout=60)
    return dict(digest=digest,private_KiB=private,threads=torch.get_num_threads(),pid=os.getpid())


def child(model,out,barrier):
    out.write_text(json.dumps(sample(model,barrier)))


if __name__=='__main__':
    mode,path,stem=sys.argv[1:]; base=Path(stem); torch.set_num_threads(1)
    model=load(path)
    if mode=='reference':
        base.with_suffix('.ref.json').write_text(json.dumps(sample(model)))
    elif mode=='fork':
        paths=[base.with_suffix(f'.child{i}.json') for i in range(2)]
        ctx=mp.get_context('fork');barrier=ctx.Barrier(2)
        children=[ctx.Process(target=child,args=(model,p,barrier)) for p in paths]
        for p in children:p.start()
        for p in children:p.join();assert p.exitcode==0,p.exitcode
        ref=json.loads(base.with_suffix('.ref.json').read_text()); rows=[json.loads(p.read_text()) for p in paths]; assert all(r['digest']==ref['digest'] and r['threads']==int(os.environ['PILOT_THREADS']) for r in rows)
        base.with_suffix('.pass.json').write_text(json.dumps(dict(model=path,reference=ref,children=rows)))
