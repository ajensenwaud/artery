#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=ae383da624835d750abc82bdc3c37031de1b83e8
source=${TENSORFOLD:-../TensorFold}
case ${1:-} in reference|bloodflow) tree=build/$1 ;; *) exit 2 ;; esac
[ "$(zig version)" = 0.17.0 ] || { echo 'Zig 0.17.0 required' >&2; exit 1; }
mkdir -p "$tree"
# Re-export pristine tracked files; never apply patches in a user checkout.
if ! git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null; then
    source=build/tensorfold.git
    git init -q --bare "$source"
    git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null ||
        git -C "$source" fetch --depth=1 https://github.com/ashhart/TensorFold.git "$rev"
fi
git -C "$source" archive "$rev" | tar -xf - -C "$tree"
if [ "$1" = bloodflow ]; then
    for p in patches/*.patch; do patch -s -F 0 -p1 -d "$tree" < "$p"; done
    cp native/forward.zig "$tree/zig/src/families/qwen4/bloodflow.zig"
    cp build/libbloodflow.a "$tree/"
fi
(cd "$tree" && zig build native -Dcpu=native)
