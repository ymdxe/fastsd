#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>cloud.lock
flock -n 9
exec > >(tee -a campaign.log) 2>&1
trap 'rc=$?; echo "cloud exit=$rc at $(date -Is)"; echo "$rc" > role-exit.tmp; mv role-exit.tmp role-exit.txt' EXIT
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$HOME/venvs/fastsd_npu/bin/activate"
export PYTHONPATH="$PWD/source${PYTHONPATH:+:$PYTHONPATH}" TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
python -u host.py npu
