#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUNALL_SUITE=fastsd_abba
export RUN_TAG="${RUN_TAG:-fastsd_abba_$(date +%Y%m%d_%H%M%S)}"

exec bash "$HERE/runall_humaneval_128.sh" "$@"
