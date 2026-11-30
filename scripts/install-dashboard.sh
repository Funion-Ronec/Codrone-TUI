#!/usr/bin/env bash
# Run the live dashboard (codrone_tui/dashboard) on this computer as a systemd user service, on port 8780, starting
# with the computer. Re-run it after moving the repo or changing the camera.
#
#   scripts/install-dashboard.sh [camera] [fps]   camera: /dev/video0 (default), a phone camera URL, or "" for none;
#                                                fps: frames a second to viewers (default 30)
#
# On this computer: http://127.0.0.1:8780/ . From a phone or another computer: the link with the key in
# ~/.config/codrone-tui/dashboard-url.txt (written when the dashboard starts).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CAMERA="${1-/dev/video0}"
FPS="${2:-30}"
FFMPEG="$(command -v ffmpeg || ls -1 "$HOME"/.hermes/tools/ffmpeg-*/bin/ffmpeg 2>/dev/null | tail -1 || true)"
ARGS="--port 8780"
[ -n "$CAMERA" ] && ARGS="$ARGS --camera $CAMERA --camera-fps $FPS"
[ -n "$FFMPEG" ] && ARGS="$ARGS --ffmpeg $FFMPEG"

mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/codrone-dashboard.service" <<EOF
[Unit]
Description=Codrone-TUI live dashboard (port 8780)
After=network-online.target

[Service]
WorkingDirectory=$ROOT
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart=/usr/bin/python3 -m codrone_tui.dashboard $ARGS
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable codrone-dashboard.service >/dev/null 2>&1
systemctl --user restart codrone-dashboard.service
sleep 2
systemctl --user is-active codrone-dashboard.service
curl -s -o /dev/null -w "dashboard answers: HTTP %{http_code}\n" http://127.0.0.1:8780/
echo "open http://127.0.0.1:8780/ here; other devices: the link in ~/.config/codrone-tui/dashboard-url.txt"
