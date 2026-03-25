#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f "VENV/bin/activate" ]; then
    echo "Virtual environment not found at VENV/bin/activate"
    echo "Run ./install.sh first."
    exit 1
fi

source "VENV/bin/activate"
python app.py
