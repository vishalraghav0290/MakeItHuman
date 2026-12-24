#!/bin/sh
# Launch from Finder or a shell without changing the user's working folder.
if ! command -v python3 >/dev/null 2>&1; then
    echo 'Install Python 3 from https://www.python.org/downloads/ and open Start.command again.'
    exit 1
fi
exec python3 "$(dirname "$0")/start.py" "$@"
