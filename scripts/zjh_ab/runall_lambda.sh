#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${LAMBDA_PYTHON:-${ARRIVAL_PYTHON:-python3}}" -B "$script_dir/runall_lambda.py" "$@"
