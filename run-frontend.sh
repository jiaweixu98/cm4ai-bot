#!/usr/bin/env bash
# Run Next.js frontend the same way as systemd.
set -e
cd "$(dirname "$0")/frontend"

# Ensure dependencies are present
if [ ! -d "node_modules" ]; then
  npm ci
fi

# Match run-backend.sh; an explicit MATRIX_BACKEND_URL still takes precedence.
export MATRIX_BACKEND_PORT="${MATRIX_BACKEND_PORT:-8000}"

# Ensure production build exists
if [ ! -f ".next/BUILD_ID" ]; then
  npm run build
fi

echo "Starting frontend on port 3000 ..."
exec npm run start -- -p 3000
