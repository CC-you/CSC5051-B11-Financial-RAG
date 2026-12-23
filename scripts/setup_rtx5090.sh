#!/usr/bin/env bash
# Run on Linux x86_64 with an RTX 5090 32 GB and a current NVIDIA driver.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "This GPU environment is for Linux x86_64, not macOS or Windows." >&2
    exit 1
fi
if [ -z "${PYTHON_BIN:-}" ]; then
    PYTHON_BIN=""
    for candidate in python3.11 python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; assert sys.version_info[:2] in ((3,11),(3,12))' 2>/dev/null; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi
if [ -z "$PYTHON_BIN" ]; then
    echo "Python 3.11 or 3.12 is required. Set PYTHON_BIN to the supported interpreter." >&2
    exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] in ((3,11),(3,12)), sys.version'
"$PYTHON_BIN" -m venv .venv5090
source .venv5090/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-rtx5090.txt
python -m pip check
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python scripts/check_rtx5090.py

