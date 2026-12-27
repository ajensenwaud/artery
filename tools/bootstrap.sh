#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
[ "$(uname -sm)" = 'Darwin arm64' ] || { echo 'Requires Apple Silicon and Xcode' >&2; exit 1; }
xcrun -f metal >/dev/null
version=0.0.25
sha=d480f13c805a11a829297fd5dcc9cb0cef71fbcbbacae87725dd3edaabdbe566
dir=.tools/blood-$version
if [ ! -x "$dir/blood" ]; then
    mkdir -p .tools
    tmp=$(mktemp -d .tools/download.XXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    if [ -n "${BLOOD_ARCHIVE:-}" ]; then
        cp "$BLOOD_ARCHIVE" "$tmp/archive"
    else
        curl -fLsS --retry 3 "https://github.com/anomalyco/blood/releases/download/v$version/blood-$version-macos-arm64.tar.gz" -o "$tmp/archive"
    fi
    echo "$sha  $tmp/archive" | shasum -a 256 -c -
    mkdir "$tmp/dist"
    tar xzf "$tmp/archive" -C "$tmp/dist"
    mv "$tmp/dist" "$dir"
fi
"$dir/blood" --version
