#!/usr/bin/env bash
# All final stages dispatch through runall_five.sh.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${LOCAL_PY:-python3}" "$here/final_campaign.py" "$@"
