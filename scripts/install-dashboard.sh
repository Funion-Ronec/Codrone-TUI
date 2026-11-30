#!/usr/bin/env bash
# Run the live dashboard (codrone_tui/dashboard) on this computer as a systemd user service, on port 8780, starting
# with the computer. Re-run it after moving the repo or changing the camera.
#
#   scripts/install-dashboard.sh [camera] [fps]   camera: /dev/video0 (default), a phone camera URL, or "" for the
#                                                camera_url in config.toml [bot] (none if that isn't set either);
#                                                fps: frames a second to viewers (default 30)
#
# A camera with a login (http://user:password@..., or a password or key in the URL's query) goes in config.toml
# [bot] camera_url, and this runs with "" for the camera: the unit file and the process list are readable by
# everyone on this computer, so the script refuses to put a login there.
#
# On this computer: http://127.0.0.1:8780/ . From a phone or another computer: the link with the key in
# ~/.config/codrone-tui/dashboard-url.txt (written when the dashboard starts).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CAMERA="${1-/dev/video0}"
FPS="${2:-30}"
FFMPEG="$(command -v ffmpeg || ls -1 "$HOME"/.hermes/tools/ffmpeg-*/bin/ffmpeg 2>/dev/null | tail -1 || true)"

if [[ "$CAMERA$FFMPEG$ROOT" == *[[:cntrl:]]* ]]; then
  echo "the camera, the ffmpeg path and the repo path can't have line breaks or other control characters" >&2
  exit 2
fi
if [[ "$CAMERA" == -* ]]; then
  echo "the camera is /dev/videoN or a URL" >&2
  exit 2
fi
if [[ ! "$FPS" =~ ^[0-9]{1,3}$ ]] || (( 10#$FPS < 1 || 10#$FPS > 240 )); then
  echo "fps must be a number from 1 to 240" >&2
  exit 2
fi
FPS="$((10#$FPS))"

# a login in the camera URL: user:password@ (or just user@) before the host, or a password, key or token in the query
AUTHORITY="${CAMERA#*://}"
AUTHORITY="${AUTHORITY%%[/?#]*}"
LOGIN_RE='[?&;](user|usr|username|login|pass|passwd|password|passcode|pwd|pw|key|apikey|api_key|access_key|token|access_token|auth|secret|sig|signature|credential|credentials|session|sid)='
LOWER="${CAMERA,,}"
if [[ "$AUTHORITY" == *@* || "$LOWER" =~ $LOGIN_RE ]]; then
  {
    echo "that camera URL has a login in it, and this script would write it into the systemd unit, which everyone"
    echo "on this computer can read. Put the URL in config.toml under [bot] as camera_url = \"...\" instead, then"
    echo "run: scripts/install-dashboard.sh \"\" $FPS   (with no camera given, the dashboard uses camera_url)"
  } >&2
  exit 2
fi

# one ExecStart= word the way systemd reads it: plain if it's only safe characters, else in "..." with \ and "
# escaped; % and $ doubled either way, or systemd would expand them (a URL's %20, a $USER in it)
unit_word() {
  local w="$1" plain='^[A-Za-z0-9_./:=,+@%$-]+$'
  w="${w//%/%%}"
  w="${w//\$/\$\$}"
  if [[ "$w" =~ $plain ]]; then
    printf '%s' "$w"
  else
    w="${w//\\/\\\\}"
    w="${w//\"/\\\"}"
    printf '"%s"' "$w"
  fi
}

WORDS=(/usr/bin/python3 -m codrone_tui.dashboard --port 8780)
if [ -n "$CAMERA" ]; then
  WORDS+=(--camera "$CAMERA" --camera-fps "$FPS")
fi
if [ -n "$FFMPEG" ]; then
  WORDS+=(--ffmpeg "$FFMPEG")
fi
EXEC=""
for w in "${WORDS[@]}"; do
  EXEC+="${EXEC:+ }$(unit_word "$w")"
done

mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/codrone-dashboard.service" <<EOF
[Unit]
Description=Codrone-TUI live dashboard (port 8780)
After=network-online.target

[Service]
WorkingDirectory=${ROOT//%/%%}
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart=$EXEC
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
