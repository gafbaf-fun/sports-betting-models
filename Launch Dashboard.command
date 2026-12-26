#!/bin/bash
# Betting Dashboard Launcher
# Double-click this file to open the dashboard in your browser

cd "$(dirname "$0")"

echo "========================================"
echo "   Betting Dashboard Launcher"
echo "========================================"
echo ""

# Pick the first Python interpreter that has the dashboard's dependencies
PYTHON_BIN=""
for candidate in ".venv/bin/python3" "/usr/bin/python3" "python3"; do
    if [ -x "$candidate" ] || command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c "import streamlit, numpy, xgboost" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "ERROR: No Python interpreter with streamlit, numpy and xgboost was found."
    echo "Checked: .venv/bin/python3, /usr/bin/python3, python3"
    echo "Install dependencies with:  python3 -m pip install -r requirements.txt"
    echo ""
    read -r -p "Press Enter to close..." _
    exit 1
fi
echo "Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
echo ""

# Stop an earlier copy of this dashboard, not other Streamlit apps
echo "Stopping any existing dashboard processes..."
pkill -9 -f "streamlit run .*dashboard/app\.py" 2>/dev/null
sleep 1

# Start Streamlit in background
echo "Starting dashboard server..."
"$PYTHON_BIN" -m streamlit run dashboard/app.py --server.headless true &
SERVER_PID=$!

# Wait for server to be ready (up to 30 seconds)
echo "Waiting for server to start..."
for i in {1..30}; do
    if curl -s http://localhost:8501 > /dev/null 2>&1; then
        echo ""
        echo "Server is ready!"
        echo "Opening browser..."
        open http://localhost:8501
        break
    fi
    printf "."
    sleep 1
done

echo ""
echo "========================================"
echo "Dashboard running at http://localhost:8501"
echo "Press Ctrl+C to stop the server"
echo "========================================"
echo ""

# Keep script running so Streamlit stays alive
wait $SERVER_PID
