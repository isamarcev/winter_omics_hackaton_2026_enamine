#!/usr/bin/env bash
# Public link to the read-only dashboard: local server + ngrok tunnel.
#
#   make share                         — static address from NGROK_DOMAIN in .env.share
#   NGROK_DOMAIN=<domain> make share   — another static address (ngrok Dashboard → Domains)
#   NGROK_DOMAIN= make share           — random address, changes on every start
#
# The dashboard shows results on the organizers' data, so it is password-protected
# and read-only. Nothing is uploaded anywhere: ngrok only forwards requests to
# this machine while the script is running. Settings are read from .env.share
# (gitignored); no domain, password or token lives in the repository.

set -euo pipefail

cd "$(dirname "$0")/.."

# Values already in the environment win over the file, so `NGROK_DOMAIN= make share` works.
if [ -f .env.share ]; then
  while IFS='=' read -r key value; do
    case "$key" in
      NGROK_DOMAIN | SHARE_PASSWORD | SHARE_PORT)
        [ -n "${!key+set}" ] || export "$key=$value"
        ;;
    esac
  done < <(grep -E '^[A-Z_]+=' .env.share)
fi

UV="${UV:-uv}"
PORT="${SHARE_PORT:-8787}"
[ -n "$PORT" ] || PORT=8787
export SHARE_PORT="$PORT"
DOMAIN="${NGROK_DOMAIN:-}"
LOG="${TMPDIR:-/tmp}/cellpainting-share-tunnel.log"
SERVER_PID=""
TUNNEL_PID=""

die() {
  echo "✗ $1" >&2
  [ $# -gt 1 ] && echo "  $2" >&2
  exit 1
}

cleanup() {
  [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null || true
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

command -v ngrok >/dev/null 2>&1 ||
  die "ngrok не встановлено." "brew install ngrok"
ngrok config check >/dev/null 2>&1 ||
  die "ngrok не налаштовано." "ngrok config add-authtoken <токен> — Dashboard → Your Authtoken"

alive() { curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/login"; }

if alive; then
  echo "  Сервер на :$PORT вже працює — пароль дивись у його терміналі або в runs/_share/secret.json."
else
  # The server logs its password to this terminal.
  "$UV" run cellpainting serve --port "$PORT" &
  SERVER_PID=$!
  for _ in $(seq 1 40); do
    sleep 0.5
    kill -0 "$SERVER_PID" 2>/dev/null || die "Сервер не запустився (лог вище)."
    alive && break
  done
  alive || die "Сервер не відповів на :$PORT за 20 с."
fi

# A previous tunnel holds both the port and the local API on :4040
pkill -f "ngrok http $PORT" 2>/dev/null && sleep 1 || true
if [ -n "$DOMAIN" ]; then
  ngrok http "$PORT" --domain "$DOMAIN" >"$LOG" 2>&1 &
else
  echo "  NGROK_DOMAIN не задано (.env.share) — адреса буде випадковою і зміниться після перезапуску."
  ngrok http "$PORT" >"$LOG" 2>&1 &
fi
TUNNEL_PID=$!

URL=""
for _ in $(seq 1 40); do
  sleep 0.5
  kill -0 "$TUNNEL_PID" 2>/dev/null || { cat "$LOG" >&2; die "Тунель завершився з помилкою (лог вище)."; }
  URL=$(curl -s --max-time 2 http://localhost:4040/api/tunnels 2>/dev/null |
    sed -n 's/.*"public_url":"\(https:[^"]*\)".*/\1/p' | head -1)
  [ -n "$URL" ] && break
done
[ -n "$URL" ] || { cat "$LOG" >&2; die "Тунель не піднявся за 20 с (лог вище)."; }

echo
echo "  Дашборд доступний за посиланням (потрібен пароль):"
echo
echo "      $URL"
echo
command -v qrencode >/dev/null 2>&1 && qrencode -t ANSIUTF8 "$URL" && echo
echo "  Безкоштовний ngrok показує сторінку-попередження — «Visit Site» один раз."
echo "  Лише перегляд і коментарі; дані лишаються на цьому комп'ютері."
echo "  Коментарі: make comments · Зупинити: Ctrl+C"
echo

wait "$TUNNEL_PID"
