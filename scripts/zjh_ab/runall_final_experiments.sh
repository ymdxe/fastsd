#!/usr/bin/env bash
# All final stages dispatch through runall_five.sh.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
npu_wrapper="$(cd "$here/../.." && pwd)/run_npu_python.sh"
if [[ -z "${RUNALL_CONTROLLER:-}" && -x "$npu_wrapper" ]]; then
  export RUNALL_CONTROLLER=npu
fi
if [[ "${RUNALL_CONTROLLER:-}" == npu ]]; then
  export LOCAL_PY="${LOCAL_PY:-${N4_PY:-$npu_wrapper}}"
fi
exec "${LOCAL_PY:-python3}" "$here/final_campaign.py" "$@"
