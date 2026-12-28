#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -sm) != 'Darwin arm64' ]]; then
    echo 'Artery requires an Apple Silicon Mac running natively (not under Rosetta).' >&2
    exit 1
fi
exec /usr/bin/caffeinate -i python3 -u bench/home.py "$@"
