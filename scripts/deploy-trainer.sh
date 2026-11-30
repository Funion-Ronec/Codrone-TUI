#!/usr/bin/env bash
# Put the trainer service (codrone_tui/bot/trainer_service.py) on another computer and (re)start it there as a
# systemd user service. Run it again after changing the bot's code. Needs ssh to the host with a key (no password
# prompts), and Python 3.11+ there; nothing gets installed.
#
#   scripts/deploy-trainer.sh [ssh-host] [port]          default: bebian 8765
#
# First time it also makes the token the app and the trainer share: it goes into this computer's
# ~/.config/codrone-tui/keys.toml (`trainer`) and the host's ~/codrone-trainer/token.env, both private (0600),
# and is never printed. Then set trainer_url in config.toml [bot] to http://<host address>:<port>.
set -euo pipefail

HOST="${1:-bebian}"
PORT="${2:-8765}"
# the port goes into the remote shell's command line and the unit, the host to ssh: a number and a name only
if [[ ! "$PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
  echo "port must be a number from 1 to 65535" >&2
  exit 2
fi
PORT="$((10#$PORT))"
if [[ ! "$HOST" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]]; then
  echo "ssh host must be a name like bebian or user@10.0.0.87 (an alias from ~/.ssh/config works too)" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"

# the token: the one in keys.toml, or a new one
TOKEN="$(cd "$ROOT" && PYTHONDONTWRITEBYTECODE=1 "$PY" - <<'EOF'
import secrets
from codrone_tui.bot.llm import KeyStore
from codrone_tui.bot.trainer_client import TOKEN_ENV
keys = KeyStore()
token, _ = keys.lookup("trainer", TOKEN_ENV)
if not token:
    token = secrets.token_urlsafe(32)
    keys.set("trainer", token, save=True)
print(token)
EOF
)"

echo "shipping codrone_tui to $HOST:~/codrone-trainer/app"
tar -C "$ROOT" --exclude=__pycache__ --exclude='*.pyc' -czf - codrone_tui | ssh "$HOST" '
  set -e
  mkdir -p ~/codrone-trainer/data ~/.config/systemd/user
  rm -rf ~/codrone-trainer/app.new && mkdir ~/codrone-trainer/app.new
  tar -xzf - -C ~/codrone-trainer/app.new
  rm -rf ~/codrone-trainer/app.old
  if [ -d ~/codrone-trainer/app ]; then mv ~/codrone-trainer/app ~/codrone-trainer/app.old; fi
  mv ~/codrone-trainer/app.new ~/codrone-trainer/app
  rm -rf ~/codrone-trainer/app.old'

# the token, over ssh's stdin (never on a command line, where `ps` would show it)
printf 'CODRONE_TRAINER_TOKEN=%s\n' "$TOKEN" | ssh "$HOST" \
  'umask 077 && cat > ~/codrone-trainer/token.env.new && mv ~/codrone-trainer/token.env.new ~/codrone-trainer/token.env'
unset TOKEN

ssh "$HOST" "cat > ~/.config/systemd/user/codrone-trainer.service" <<EOF
[Unit]
Description=Codrone-TUI bot trainer (calibrates the drone model from real flights, trains in simulation)
After=network-online.target

[Service]
WorkingDirectory=%h/codrone-trainer/app
EnvironmentFile=%h/codrone-trainer/token.env
Environment=PYTHONDONTWRITEBYTECODE=1
ExecStart=/usr/bin/python3 -m codrone_tui.bot.trainer_service --data %h/codrone-trainer/data --port $PORT
# below the LLM (Ollama) and everything interactive
Nice=10
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

ssh "$HOST" 'systemctl --user daemon-reload && systemctl --user enable codrone-trainer.service >/dev/null 2>&1 &&
  systemctl --user restart codrone-trainer.service && sleep 2 && systemctl --user is-active codrone-trainer.service &&
  python3 -c "import urllib.request,json; print(json.load(urllib.request.urlopen(\"http://127.0.0.1:'"$PORT"'/health\", timeout=5)))"'
echo "trainer running on $HOST, port $PORT (logs: ssh $HOST journalctl --user -u codrone-trainer -f)"
