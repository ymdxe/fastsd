import asyncio,ssl,sys
from pathlib import Path
# Only two fixed loopback services on the NPU; peer connections on the CPU fabric must present the run certificate.
async def run(mode,d):
    server=mode=='server'; ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_cert_chain(d/'relay.crt',d/'relay.key');ctx.load_verify_locations(cafile=str(d/'peers.pem'));ctx.verify_mode=ssl.CERT_REQUIRED
    async def pipe(r,w):
        while data:=await r.read(65536):w.write(data);await w.drain()
    async def bridge(r,w,port):
        other=None; tasks=[]
        try:
            host='127.0.0.1' if server else '10.66.0.3'
            rr,other=await asyncio.wait_for(asyncio.open_connection(host,port if server else port+10,**({} if server else dict(ssl=ctx,server_hostname='fastsd-exp-relay'))),8)
            tasks=[asyncio.create_task(pipe(r,other)),asyncio.create_task(pipe(rr,w))];await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        except (OSError,asyncio.TimeoutError):pass
        finally:
            for t in tasks:t.cancel()
            if tasks:await asyncio.gather(*tasks,return_exceptions=True)
            if other:other.close()
            w.close()
    listeners=[]
    for p in (28670,28671):listeners.append(await asyncio.start_server(lambda r,w,p=p:bridge(r,w,p),'10.66.0.3' if server else '127.0.0.1',p+10 if server else p,ssl=ctx if server else None))
    print('authenticated experiment relay ready',flush=True);await asyncio.gather(*(s.serve_forever() for s in listeners))
asyncio.run(run(sys.argv[1],Path(sys.argv[2])))
