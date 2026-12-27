#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
path=share/tensorfold/tokenizers/qwen4-ultra
source=${TOKENIZER_DIR:-${TENSORFOLD:-../TensorFold}/zig-out/native/$path}
mkdir -p build/bin "build/$path"
version=1.5.0
release=tensorfold-$version-macos-arm64
if [ -z "${TOKENIZER_DIR:-}" ] && [ ! -d "$source" ]; then
    source="$HOME/.cache/tensorfold-release/$release/$path"
    if [ ! -d "$source" ]; then
        tmp=$(mktemp -d build/tokenizer.XXXXXX)
        trap 'rm -rf "$tmp"' EXIT
        url=https://github.com/ashhart/TensorFold/releases/download/v$version
        curl -fLsS --retry 3 "$url/$release.tar.gz" -o "$tmp/archive"
        echo "3bd4eadafbeb5686bb3448cbdf863cdcc8e0368138f417c65d91f99757a6c81b  $tmp/archive" | shasum -a 256 -c -
        tar -xzf "$tmp/archive" -C "$tmp" "$release/$path"
        source="$tmp/$release/$path"
    fi
fi
for file in tokenizer.json chat_template.jinja LICENSE.qwen-tokenizer provenance.json; do
    cp "$source/$file" "build/$path/"
done
(cd "build/$path" && shasum -a 256 -c -) <<'PINS'
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  tokenizer.json
33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  chat_template.jinja
bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a  LICENSE.qwen-tokenizer
4dd2585c73d0ee8b1640dd6c6524cb9265ca2b0f8a30d3726173df7f5dc861a1  provenance.json
PINS
