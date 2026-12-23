#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${DNAO_BUILD_PYTHON:-python}"
exec "$python_bin" "$script_dir/build_tools.py" build desktop "$@"
