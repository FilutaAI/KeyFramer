#!/bin/bash

set -euo pipefail

find_python() {
    local candidates=(
        python3.15
        python3.14
        python3.13
        python3
        python
    )

    for cmd in "${candidates[@]}"; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            continue
        fi

        if "$cmd" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)' >/dev/null 2>&1; then
            command -v "$cmd"
            return 0
        fi
    done

    return 1
}

PYTHON_EXE="$(find_python)" || {
    echo "Python 3.13 or newer was not found on PATH."
    echo "Install Python 3.13+ and try again."
    exit 1
}

echo "Using Python: $PYTHON_EXE"

rm -rf VENV
if ! "$PYTHON_EXE" -m venv VENV; then
    echo
    echo "Failed to create the virtual environment."
    echo "On Ubuntu/Debian, this usually means the matching venv package is missing for $PYTHON_EXE."
    echo "Install it and try again. Example:"
    echo "  sudo apt install python3.13-venv"
    exit 1
fi
source ./VENV/bin/activate

python -m pip install wheel
python -m pip install -r requirements.txt

