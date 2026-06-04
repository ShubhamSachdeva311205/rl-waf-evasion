#!/usr/bin/env bash
# Start the real ModSecurity + OWASP CRS container (Step 6).
# Usage:  scripts/run_modsec.sh [paranoia_level]   (default 1)
#
# Requires Docker Desktop to be running. On macOS, start it with:  open -a Docker
set -euo pipefail

PARANOIA="${1:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../docker"

if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is not running. Start Docker Desktop first:  open -a Docker"
  exit 1
fi

echo "Starting ModSecurity + OWASP CRS (paranoia=$PARANOIA) on http://localhost:8080 ..."
PARANOIA="$PARANOIA" docker compose up -d

echo "Waiting for the WAF to come up ..."
for _ in $(seq 1 40); do
  benign=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:8080/?q=hello" || true)
  if [ "$benign" = "200" ] || [ "$benign" = "404" ]; then
    sqli=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:8080/?q=%27%20OR%201%3D1--%20-" || true)
    echo "WAF is up. Benign -> $benign, SQLi probe -> $sqli (expect 403)."
    echo "Now run:  source .venv/bin/activate && python scripts/validate_transfer.py --paranoia $PARANOIA"
    exit 0
  fi
  sleep 2
done

echo "Timed out. Inspect logs with:  docker compose -f docker/docker-compose.yml logs"
exit 1
