#!/bin/sh
# Run after a production Next build and before switching the frontend upstream.
set -eu
if [ "$#" -ne 1 ]; then
    echo 'Usage: archive-next-assets.sh PATH_TO_FRONTEND/.next' >&2
    exit 2
fi
build=$1
test -s "$build/BUILD_ID"
test -s "$build/static/$(cat "$build/BUILD_ID")/_buildManifest.js"
archive=/var/www/bridge2ai-immutable-next/static
install -d -m 0755 "$archive"
rsync -a --ignore-existing --chmod=D755,F644 "$build/static/" "$archive/"
