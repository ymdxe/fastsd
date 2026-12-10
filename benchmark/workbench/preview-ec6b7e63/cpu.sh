#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
node=$1
case $node in
  1) export EXPPY=$HOME/miniconda3/envs/fastsd/bin/python ;;
  2) export EXPPY=$HOME/venvs/fastsd_cpu/bin/python ;;
  3) export EXPPY=$HOME/envs/fastsd_cpu_py314/bin/python314_glibc ;;
  *) exit 2 ;;
esac
exec 9>cpu.lock
flock -n 9
export TZ=Asia/Shanghai TMPDIR="$PWD/tmp" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
mkdir -p "$TMPDIR"
exec > >(tee -a role.log) 2>&1
relay=; tunnel=
trap 'rc=$?; for p in "$relay" "$tunnel"; do if [[ -n $p ]]; then kill "$p" 2>/dev/null || :; fi; done; echo "edge exit=$rc"' EXIT
if [[ $node == 1 ]]; then
    (
        child=
        trap 'if [[ -n $child ]]; then kill "$child" 2>/dev/null || :; fi; exit 0' TERM INT
        while :; do
            ssh -nNT -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ExitOnForwardFailure=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -L 127.0.0.1:28670:127.0.0.1:28670 -L 127.0.0.1:28671:127.0.0.1:28671 npu & child=$!
            wait "$child" || echo "tunnel exited: $?"; child=; sleep 3
        done
    ) >>ssh.log 2>&1 & tunnel=$!
    side=server
else
    side=client
fi
"$EXPPY" -u relay.py "$side" "$PWD" >relay.log 2>&1 & relay=$!
sleep 2
kill -0 "$relay"
"$EXPPY" -u host.py "cpunode$node"
