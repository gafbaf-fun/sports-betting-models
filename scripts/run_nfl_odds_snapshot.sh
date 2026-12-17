#!/bin/bash
# Daily pre-game NFL odds snapshot. launchd calls this on the market schedule.
# Live/in-game prices are filtered out by model.nfl.clv_tracker.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT"

PYTHON_BIN=""
for candidate in ".venv/bin/python3" "/usr/bin/python3" "python3"; do
    if [ -x "$candidate" ] || command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c "import pandas, numpy" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    fi
done

LOG_DIR="${ROOT}/data/logs"
LOG_FILE="${LOG_DIR}/nfl_odds_tracker.log"
mkdir -p "$LOG_DIR"

if [ -z "$PYTHON_BIN" ]; then
    echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ) =====" >> "$LOG_FILE"
    echo "ERROR: No Python with pandas and numpy. Checked .venv/bin/python3, /usr/bin/python3, python3" >> "$LOG_FILE"
    exit 1
fi

# Rotate once the log passes 5 MB. Keep a single previous copy.
if [ -f "$LOG_FILE" ]; then
    bytes=$(stat -f%z "$LOG_FILE" 2>/dev/null || echo 0)
    if [ "$bytes" -gt 5242880 ]; then
        mv "$LOG_FILE" "${LOG_FILE}.1"
    fi
fi

{
    echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
    echo "Using Python: $PYTHON_BIN"
    "$PYTHON_BIN" -m model.nfl.clv_tracker --capture --with-props --quiet
} >> "$LOG_FILE" 2>&1
