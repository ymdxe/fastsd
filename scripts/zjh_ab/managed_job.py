#!/usr/bin/env python3
"""Small Linux job supervisor for runall; no third-party dependencies.

A random, persisted environment marker identifies descendants even if timeout
or multiprocessing creates another process group. No port/name-based killing.
"""
import argparse
import contextlib
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

MARKER = 'FASTSD_MANAGED_JOB'


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + '.lock', 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def identity(pid):
    try:
        raw = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return raw[19] if raw[0] != 'Z' else None  # field 22: starttime
    except (OSError, IndexError):
        return None


def owned_pids(token):
    key = (MARKER + '=' + token).encode()
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            if key in (entry / 'environ').read_bytes().split(b'\0') and identity(int(entry.name)):
                found.append(int(entry.name))
        except (OSError, ProcessLookupError):
            pass
    return found


def signal_owned(token, sig):
    for pid in owned_pids(token):
        # Recheck membership just before signalling; never use a saved PID alone.
        try:
            key = (MARKER + '=' + token).encode()
            if key in Path('/proc', str(pid), 'environ').read_bytes().split(b'\0'):
                os.kill(pid, sig)
        except (OSError, ProcessLookupError):
            pass


def drain(token, grace):
    signal_owned(token, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while owned_pids(token) and time.monotonic() < deadline:
        time.sleep(.1)
    deadline = time.monotonic() + 3
    while owned_pids(token) and time.monotonic() < deadline:
        signal_owned(token, signal.SIGKILL)
        time.sleep(.1)
    return not owned_pids(token)


def start(args):
    path = Path(args.state).resolve()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        raise ValueError('missing command')
    with locked(path):
        if path.exists():
            raise ValueError('job state already exists; use a new RUN_TAG: ' + str(path))
        data = dict(token=uuid.uuid4().hex, command=command, cwd=args.cwd,
                    phase='starting', stop_requested=False, created=time.time())
        if args.deadline_epoch is not None:
            data['deadline_epoch'] = args.deadline_epoch
        if args.deadline_file is not None:
            data['deadline_file'] = str(Path(args.deadline_file).resolve())
        write(path, data)
        log = Path(args.log).resolve()
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('ab', buffering=0) as output:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                     'supervise', str(path)],
                                    env=dict(os.environ, **{MARKER: data['token']}),
                                    stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                    start_new_session=True, close_fds=True)
        data.update(supervisor_pid=proc.pid, supervisor_start=identity(proc.pid))
        write(path, data)
    print(proc.pid)
    return 0


def supervise(args):
    path = Path(args.state)
    stopping = [False]
    def stop_signal(signum, frame):
        stopping[0] = True
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    child = None
    code = 143
    token = os.environ[MARKER]
    try:
        with locked(path):
            data = read(path)
            expires = data.get('deadline_epoch')
            deadline = time.monotonic() + max(0.0, expires - time.time()) if expires is not None else math.inf
            deadline_file = Path(data['deadline_file']) if data.get('deadline_file') else None
            if not data['stop_requested'] and not stopping[0] and time.monotonic() < deadline:
                child = subprocess.Popen(data['command'], cwd=data['cwd'], close_fds=True)
                data.update(phase='running', child_pid=child.pid)
                write(path, data)
        if child:
            while child.poll() is None and not stopping[0] and time.monotonic() < deadline:
                if deadline_file is not None:
                    try:
                        requested = float(deadline_file.read_text())
                        if math.isfinite(requested):
                            deadline = min(deadline, time.monotonic() + (requested - time.time()))
                            deadline_file = None
                    except (OSError, ValueError):
                        pass
                time.sleep(.1)
            if not stopping[0]:
                code = child.returncode if child.returncode is not None else 124
    except BaseException as exc:
        print('managed job failed:', repr(exc), flush=True)
        code = 1
    finally:
        clean = drain(token, 0 if code == 124 else 5)
        if child:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                clean = False
        with locked(path):
            data = read(path)
            data.update(phase='finished' if clean else 'cleanup_failed', exit_code=code,
                        finished=time.time())
            write(path, data)
    return 0 if clean else 1


def stop(args):
    path = Path(args.state)
    with locked(path):
        if not path.exists():
            # A cancelled launch may still be in flight over SSH. A tombstone
            # prevents that delayed start from creating an untracked process.
            write(path, dict(token=uuid.uuid4().hex, phase='finished',
                             stop_requested=True, exit_code=143))
            return 0
        data = read(path)
        data['stop_requested'] = True
        write(path, data)
    if 'token' in data:
        clean = drain(data['token'], args.grace)
        with locked(path):
            data = read(path)
            if clean and data['phase'] != 'finished':
                data.update(phase='finished', exit_code=143, finished=time.time())
                write(path, data)
        if not clean:
            print(f'managed job cleanup failed: host={socket.gethostname()} state={path} '
                  f'owned_pids={sorted(owned_pids(data["token"]))}', file=sys.stderr)
        return 0 if clean else 1
    # Controller shell: PID + kernel starttime prevents reuse killing.
    pid, birth = data['pid'], data['start']
    if birth and identity(pid) == birth:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + args.grace
        while identity(pid) == birth and time.monotonic() < deadline:
            time.sleep(.1)
        if identity(pid) == birth:
            os.kill(pid, signal.SIGKILL)
    return 0


def status(args):
    data = read(Path(args.state))
    if data['phase'] == 'finished':
        print(data.get('exit_code', 1))
    elif owned_pids(data['token']):
        print('running')
    else:
        print('lost')  # not success: supervisor was killed before recording exit
    return 0


def register(args):
    path = Path(args.state)
    with locked(path):
        if path.exists():
            raise ValueError('controller state already exists')
        write(path, dict(pid=args.pid, start=identity(args.pid)))
    return 0


def port_sockets(port):
    entries = set()
    for table in ('/proc/net/tcp', '/proc/net/tcp6'):
        try:
            rows = Path(table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) > 9 and int(fields[1].rsplit(':', 1)[1], 16) == port:
                entries.add((fields[3], fields[9]))
    return entries


def socket_owners(inodes, pids):
    if not inodes:
        return
    targets = {f'socket:[{inode}]': inode for inode in inodes}
    for pid in pids:
        try:
            matches = set()
            for fd in Path('/proc', str(pid), 'fd').iterdir():
                try:
                    inode = targets.get(os.readlink(fd))
                    if inode is not None:
                        matches.add(inode)
                except OSError:
                    pass
            for inode in matches:
                yield pid, inode
        except OSError:
            pass


def parent_pid(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[1])
    except (OSError, IndexError, ValueError):
        return None


def process_command(pid):
    try:
        raw = Path('/proc', str(pid), 'cmdline').read_bytes().replace(b'\0', b' ').strip()
        return raw.decode(errors='replace') or Path('/proc', str(pid), 'comm').read_text().strip()
    except OSError:
        return '?'


def current_ancestor_pids():
    protected = set()
    pid = os.getpid()
    while pid and pid > 1 and pid not in protected:
        protected.add(pid)
        pid = parent_pid(pid)
    return protected


def port_owner_chain(port):
    entries = port_sockets(port)
    listeners = {inode for state, inode in entries if state == '0A'}
    if not listeners:
        return [], entries
    pids = (int(entry.name) for entry in Path('/proc').iterdir() if entry.name.isdigit())
    owners = {pid for pid, _ in socket_owners(listeners, pids)}
    chain = set(owners)
    for owner in tuple(owners):
        pid = owner
        while pid and pid > 1:
            pid = parent_pid(pid)
            if not pid or pid <= 1:
                break
            try:
                if Path('/proc', str(pid), 'status').read_text().split('Uid:', 1)[1].split()[0] != str(os.getuid()):
                    break
            except (OSError, IndexError):
                break
            chain.add(pid)
    return sorted(chain), entries


def report_port_owners(port):
    entries = port_sockets(port)
    listeners = {(state, inode) for state, inode in entries if state == '0A'}
    entries = listeners or entries
    inodes = {inode for _, inode in entries if inode != '0'}
    pids = (int(entry.name) for entry in Path('/proc').iterdir() if entry.name.isdigit())
    owners = sorted(socket_owners(inodes, pids))
    for pid, inode in owners:
        try:
            name = Path('/proc', str(pid), 'comm').read_text().strip()
        except OSError:
            name = '?'
        print(f'  port={port} pid={pid} process={name!r} socket_inode={inode}', file=sys.stderr)
    if listeners and (not inodes or inodes.difference(inode for _, inode in owners)):
        print(f'  port={port} LISTEN owner PID not visible (permissions or process exited)', file=sys.stderr)
    if not listeners:
        state = 'TIME_WAIT present' if any(state == '06' for state, _ in entries) else 'no LISTEN socket visible'
        print(f'  port={port} {state}', file=sys.stderr)


def kill_port(args):
    if not 1 <= args.port <= 65535 or not math.isfinite(args.wait) or args.wait < 0:
        raise ValueError('kill-port requires port 1..65535 and a finite non-negative --wait')
    pids, entries = port_owner_chain(args.port)
    listeners = {inode for state, inode in entries if state == '0A'}
    if not listeners:
        return 0
    protected = current_ancestor_pids()
    targets = [pid for pid in pids if pid not in protected and pid > 1]
    if not targets:
        print(f'kill-port refused to signal only protected/current ancestors: port={args.port}',
              file=sys.stderr)
        report_port_owners(args.port)
        return 1
    print(f'kill-port port={args.port} pids={targets}', file=sys.stderr)
    for pid in sorted(targets, reverse=True):
        try:
            print(f'  SIGTERM pid={pid} ppid={parent_pid(pid)} cmd={process_command(pid)!r}',
                  file=sys.stderr)
            os.kill(pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
    deadline = time.monotonic() + args.wait
    while time.monotonic() < deadline:
        remaining, _ = port_owner_chain(args.port)
        if not remaining:
            return 0
        time.sleep(.1)
    remaining, _ = port_owner_chain(args.port)
    for pid in sorted(remaining, reverse=True):
        if pid in protected or pid <= 1:
            continue
        try:
            print(f'  SIGKILL pid={pid} ppid={parent_pid(pid)} cmd={process_command(pid)!r}',
                  file=sys.stderr)
            os.kill(pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        remaining, _ = port_owner_chain(args.port)
        if not remaining:
            return 0
        time.sleep(.1)
    print(f'kill-port failed: port={args.port} remaining_pids={remaining}', file=sys.stderr)
    report_port_owners(args.port)
    return 1


def check_port(args):
    if not math.isfinite(args.wait) or args.wait < 0 or not 1 <= args.port <= 65535:
        raise ValueError('check-port requires port 1..65535 and a finite non-negative --wait')
    deadline = time.monotonic() + args.wait
    while True:
        try:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((args.bind_address, args.port))
                sock.listen(1)
            return 0
        except OSError as exc:
            remaining = deadline - time.monotonic()
            if exc.errno == errno.EADDRINUSE and remaining > 0:
                time.sleep(min(.2, remaining))
                continue
            print(f'port {args.port} unavailable on {socket.gethostname()}: {exc}', file=sys.stderr)
            if exc.errno == errno.EADDRINUSE:
                report_port_owners(args.port)
            return 1


def owns_port(args):
    data = read(Path(args.state))
    inodes = {inode for state, inode in port_sockets(args.port) if state == '0A'}
    return 0 if next(socket_owners(inodes, owned_pids(data['token'])), None) else 1


def print_owned_pids(args):
    data = read(Path(args.state))
    for pid in sorted(owned_pids(data['token'])):
        print(pid)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('start')
    p.add_argument('--state', required=True)
    p.add_argument('--log', required=True)
    p.add_argument('--cwd', required=True)
    p.add_argument('--deadline-epoch', type=float)
    p.add_argument('--deadline-file', help='optional file with an earlier deadline in epoch seconds')
    p.add_argument('command', nargs=argparse.REMAINDER)
    for name in ('supervise', 'status', 'stop', 'register'):
        p = sub.add_parser(name)
        p.add_argument('state')
        if name == 'stop':
            p.add_argument('--grace', type=float, default=10)
        if name == 'register':
            p.add_argument('--pid', type=int, required=True)
    p = sub.add_parser('owned-pids')
    p.add_argument('state')
    p = sub.add_parser('check-port')
    p.add_argument('port', type=int)
    p.add_argument('--wait', type=float, default=0)
    p.add_argument('--bind-address', default='127.0.0.1')
    p = sub.add_parser('kill-port')
    p.add_argument('port', type=int)
    p.add_argument('--wait', type=float, default=5)
    p = sub.add_parser('owns-port')
    p.add_argument('state')
    p.add_argument('port', type=int)
    args = parser.parse_args()
    if args.action == 'owned-pids':
        return print_owned_pids(args)
    return globals()[args.action.replace('-', '_')](args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print('managed_job:', exc, file=sys.stderr)
        sys.exit(2)
