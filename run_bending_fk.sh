#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="${1:-$SCRIPT_DIR}"

python3 "$SCRIPT_DIR/compute_bending_Fk.py" --result-dir "$RESULT_DIR" "${@:2}"
