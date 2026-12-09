#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ARRIVAL_DISTRIBUTION="${ARRIVAL_DISTRIBUTION:-poisson}"
ARRIVAL_RATE="${ARRIVAL_RATE:-${AR_ARRIVAL_RATE:-0.05}}"
export ARRIVAL_DISTRIBUTION ARRIVAL_RATE

exec bash "$HERE/client.sh" "${1:-ar}"
