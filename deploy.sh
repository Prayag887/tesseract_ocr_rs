#!/usr/bin/env bash
# Deploy the OCR stack: the server holds a root-owned git checkout, so this
# SSHes in, `git pull`s the branch, and runs `docker compose up -d --build`.
# Server-side .env (ports, flags) is left untouched.
#
# Usage:
#   ./deploy.sh [branch]                   # default: dev; push your commits first
#   DEPLOY_PASSWORD='...' ./deploy.sh      # no prompts (also used for sudo)
#
# Overridable env: DEPLOY_HOST, DEPLOY_PORT, DEPLOY_USER, DEPLOY_DIR, DEPLOY_PASSWORD
# The password is NEVER stored in this file. Do not commit it.
set -euo pipefail

HOST="${DEPLOY_HOST:-172.16.16.142}"
PORT="${DEPLOY_PORT:-41447}"
USER_NAME="${DEPLOY_USER:-lms-dev}"
REMOTE_DIR="${DEPLOY_DIR:-/var/www/html/ocr/tesseract_ocr_rs}"
BRANCH="${1:-dev}"

cd "$(dirname "$0")"

# Refuse to deploy commits the server cannot fetch.
git fetch -q origin "$BRANCH"
if [[ "$(git rev-parse HEAD)" != "$(git rev-parse "origin/$BRANCH")" ]]; then
  echo "local HEAD differs from origin/$BRANCH - push (or checkout $BRANCH) first" >&2
  exit 1
fi

ASKPASS=""
cleanup() { [[ -n "$ASKPASS" ]] && rm -f "$ASKPASS"; return 0; }
trap cleanup EXIT

SSH_ENV=()
if [[ -n "${DEPLOY_PASSWORD:-}" ]]; then
  # Password reaches ssh via an askpass helper reading an env var; never on disk or argv.
  ASKPASS="$(mktemp)"; chmod 700 "$ASKPASS"
  printf '#!/bin/sh\nprintf "%%s" "$DEPLOY_PASSWORD"\n' > "$ASKPASS"
  export DEPLOY_PASSWORD
  SSH_ENV=(env SSH_ASKPASS="$ASKPASS" SSH_ASKPASS_REQUIRE=force DISPLAY=none)
fi

echo ">> deploy origin/${BRANCH} -> ${USER_NAME}@${HOST}:${REMOTE_DIR}"

# sudo password goes over ssh stdin (not argv). `sudo -v` caches it for the later sudo calls.
PW="${DEPLOY_PASSWORD:-}"
if [[ -z "$PW" ]]; then read -rsp "sudo password for ${USER_NAME}: " PW; echo; fi

# Script travels as an argument so stdin stays free for the sudo password.
REMOTE_SCRIPT="$(cat <<'REMOTE'
set -euo pipefail
dir="$1"; branch="$2"
sudo -S -p '' -v
cd "$dir"
sudo git config --global --add safe.directory "$dir" 2>/dev/null || true
echo ">> git pull ($branch)"
sudo git fetch origin "$branch"
sudo git checkout "$branch"
sudo git merge --ff-only "origin/$branch"
git log --oneline -1

echo ">> build + start (slow if Dockerfiles/deps changed)"
docker compose up -d --build --remove-orphans

# nginx conf is a mounted directory: `up` does not restart the gateway when only
# the conf changes, so reload it (test first; a bad conf keeps the old one live).
docker compose exec -T gateway nginx -t </dev/null
docker compose exec -T gateway nginx -s reload </dev/null

port="$(grep -E '^GATEWAY_HOST_PORT=' .env | cut -d= -f2 | tr -d '[:space:]')"
port="${port:-3002}"
echo ">> wait for gateway on :$port"
for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null "http://localhost:${port}/"; then
    docker compose ps
    echo ">> up"
    exit 0
  fi
  sleep 5
done
echo "gateway not healthy after 5 min" >&2
docker compose ps; docker compose logs --tail=50
exit 1
REMOTE
)"

printf '%s\n' "$PW" | ${SSH_ENV[@]+"${SSH_ENV[@]}"} ssh -p "$PORT" -o StrictHostKeyChecking=accept-new \
  "${USER_NAME}@${HOST}" "bash -c $(printf '%q' "$REMOTE_SCRIPT") _ $(printf '%q' "$REMOTE_DIR") $(printf '%q' "$BRANCH")"
