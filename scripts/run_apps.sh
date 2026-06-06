#!/usr/bin/env bash
# Build & start VulnShop behind real ModSecurity + OWASP CRS (Step: real-app validation).
# Usage:  scripts/run_apps.sh [paranoia_level]   (default 1)   -> WAF on http://localhost:8090
set -euo pipefail

PARANOIA="${1:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../docker"

if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is not running. Start Docker Desktop first:  open -a Docker"
  exit 1
fi

echo "Building + starting VulnShop behind ModSecurity+CRS (paranoia=$PARANOIA) on :8090 ..."
PARANOIA="$PARANOIA" docker compose -f docker-compose.apps.yml up -d --build

echo "Waiting for the stack ..."
for _ in $(seq 1 40); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:8090/search?q=hello" || true)
  if [ "$code" = "200" ]; then
    echo "Up. Benign /search -> 200."
    echo "Now run:  source .venv/bin/activate && python scripts/validate_real_apps.py --paranoia $PARANOIA"
    exit 0
  fi
  sleep 2
done
echo "Timed out. Logs:  docker compose -f docker/docker-compose.apps.yml logs"
exit 1
