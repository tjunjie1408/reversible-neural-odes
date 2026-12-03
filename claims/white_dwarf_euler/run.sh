#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd -- "$(dirname -- "$(dirname -- "$PWD")")"
export JAX_ENABLE_X64=1
export PYTHONUNBUFFERED=1
exec python claims/white_dwarf_euler/src/benchmark_white_dwarf.py "$@"
