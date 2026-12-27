#!/bin/bash
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: $0 TENSORFOLD_ROOT" >&2; exit 2; }
stock=$(cd "$1/zig" && pwd -P)
cd "$(dirname "$0")/.."
out=build/operator-check
mkdir -p "$out"
export TMPDIR="$PWD/$out"

# Keep the stock src/ and kernels/ paths together for @embedFile.
ln -sfn "$stock" "$out/stock"
cp bench/operator_source.zig "$out/"
(cd "$out" && zig run --cache-dir cache --global-cache-dir global operator_source.zig)
# The upstream projection adapters substitute these headers at a single marker.
python3 - "$stock/kernels/metal/core" "$out" <<'PY'
from pathlib import Path
import sys
src, out = map(Path, sys.argv[1:])
for name in ('weight_only', 'weight_only_wide'):
    headers = (src / 'weight_only.h').read_text()
    if name.endswith('_wide'):
        headers += (src / 'weight_only_wide.h').read_text()
    wrapper = (src / (name + '.metal')).read_text()
    assert wrapper.count('// TF_WEIGHT_ONLY_HEADER') == 1
    (out / (name + '.metal')).write_text(wrapper.replace('// TF_WEIGHT_ONLY_HEADER', headers))
PY
xcrun clang -mmacosx-version-min=15.0 -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework Metal \
    bench/operator_check.m -o "$out/operator-check"
"$out/operator-check" "$out" build/bin/bloodflow.metallib
