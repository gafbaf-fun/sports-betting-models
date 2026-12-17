#!/bin/bash
# Install, remove, or inspect the NFL odds snapshot launchd agent.
# Local times are US/Eastern (this Mac's timezone). Weekday 0 = Sunday.

set -euo pipefail

PLIST="${HOME}/Library/LaunchAgents/com.bettingapp.nfl-odds-tracker.plist"
LABEL="com.bettingapp.nfl-odds-tracker"
DOMAIN="gui/$(id -u)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNNER="${ROOT}/scripts/run_nfl_odds_snapshot.sh"

usage() {
    echo "Usage: $0 [--install|--uninstall|--status]"
    exit 2
}

write_plist() {
    mkdir -p "${HOME}/Library/LaunchAgents"
    mkdir -p "${ROOT}/data/logs"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>/bin/bash</string>
        <string>${RUNNER}</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${ROOT}</string>
    <key>StandardOutPath</key>
    <string>${ROOT}/data/logs/nfl_odds_tracker.launchd.out.log</string>
    <key>StandardErrorPath</key>
    <string>${ROOT}/data/logs/nfl_odds_tracker.launchd.err.log</string>
    <key>RunAtLoad</key>
    <false/>
    <key>StartCalendarInterval</key>
    <array>
        <dict>
            <key>Hour</key>
            <integer>9</integer>
            <key>Minute</key>
            <integer>0</integer>
        </dict>
        <dict>
            <key>Hour</key>
            <integer>16</integer>
            <key>Minute</key>
            <integer>30</integer>
        </dict>
        <dict>
            <key>Weekday</key>
            <integer>0</integer>
            <key>Hour</key>
            <integer>12</integer>
            <key>Minute</key>
            <integer>30</integer>
        </dict>
        <dict>
            <key>Weekday</key>
            <integer>0</integer>
            <key>Hour</key>
            <integer>15</integer>
            <key>Minute</key>
            <integer>45</integer>
        </dict>
        <dict>
            <key>Weekday</key>
            <integer>0</integer>
            <key>Hour</key>
            <integer>19</integer>
            <key>Minute</key>
            <integer>45</integer>
        </dict>
        <dict>
            <key>Weekday</key>
            <integer>1</integer>
            <key>Hour</key>
            <integer>19</integer>
            <key>Minute</key>
            <integer>45</integer>
        </dict>
        <dict>
            <key>Weekday</key>
            <integer>4</integer>
            <key>Hour</key>
            <integer>19</integer>
            <key>Minute</key>
            <integer>45</integer>
        </dict>
    </array>
</dict>
</plist>
EOF
}

install_agent() {
    if [ ! -x "$RUNNER" ]; then
        chmod +x "$RUNNER"
    fi
    write_plist
    launchctl bootout "${DOMAIN}" "$PLIST" 2>/dev/null || true
    launchctl bootstrap "${DOMAIN}" "$PLIST"
    echo "${LABEL}: installed and loaded (${PLIST})"
}

uninstall_agent() {
    launchctl bootout "${DOMAIN}" "$PLIST" 2>/dev/null || true
    if [ -f "$PLIST" ]; then
        rm -f "$PLIST"
    fi
    echo "${LABEL}: uninstalled"
}

status_agent() {
    if launchctl print "${DOMAIN}/${LABEL}" >/dev/null 2>&1; then
        echo "${LABEL}: loaded in launchd"
        launchctl print "${DOMAIN}/${LABEL}" | sed -n '1,40p'
        exit 0
    fi
    echo "${LABEL}: not loaded"
    exit 1
}

mode="${1:---install}"
case "$mode" in
    --install) install_agent ;;
    --uninstall) uninstall_agent ;;
    --status) status_agent ;;
    *) usage ;;
esac
