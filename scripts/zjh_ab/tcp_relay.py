#!/usr/bin/env python3
import asyncio, socket, sys
LISTEN_HOST, LISTEN_PORT, TARGET_PORT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
async def relay(reader, writer):
    peer_reader, peer_writer = await asyncio.open_connection('127.0.0.1', TARGET_PORT)
    for sock in (writer.transport.get_extra_info('socket'), peer_writer.transport.get_extra_info('socket')):
        if sock is not None: sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    async def pipe(src, dst):
        while True:
            data = await src.read(65536)
            if not data: break
            dst.write(data); await dst.drain()
    tasks = [asyncio.create_task(pipe(reader, peer_writer)), asyncio.create_task(pipe(peer_reader, writer))]
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    writer.close(); peer_writer.close()
async def main():
    server = await asyncio.start_server(relay, LISTEN_HOST, LISTEN_PORT)
    async with server: await server.serve_forever()
loop = asyncio.get_event_loop()
loop.run_until_complete(main())
