#!/bin/bash
# Start (or report) the Agent-dedicated Chrome on 9223.
# Does not touch the user's main Chrome on 9222.
set -euo pipefail
STATE_DIR="${REASONSPACE_CDP_STATE_DIR:-$HOME/Library/Application Support/ReasonSpace/chatgpt-cdp}"
PROFILE="$STATE_DIR/chrome-profile"
LOG="$STATE_DIR/chrome-9223.log"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT=9223

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "already listening on 127.0.0.1:${PORT}"
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN
  exit 0
fi

mkdir -p "$PROFILE"
# Detach completely so the instance survives the launching shell.
nohup "$CHROME" \
  --user-data-dir="$PROFILE" \
  --remote-debugging-port="$PORT" \
  --remote-debugging-address=127.0.0.1 \
  --no-first-run \
  --no-default-browser-check \
  "https://chatgpt.com/" \
  >"$LOG" 2>&1 < /dev/null &
echo $! > "${PROFILE}.pid"
disown || true
echo "started pid=$(cat "${PROFILE}.pid") log=$LOG"
