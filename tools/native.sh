#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=ae383da624835d750abc82bdc3c37031de1b83e8
source=${TENSORFOLD:-../TensorFold}
[ "${1:-}" = reference ] || exit 2
tree=build/reference
[ "$(zig version)" = 0.17.0 ] || { echo 'Zig 0.17.0 required' >&2; exit 1; }
mkdir -p "$tree"
# Only the comparison target needs the unmodified TensorFold tree.
if ! git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null; then
    source=build/tensorfold.git
    git init -q --bare "$source"
    git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null ||
        git -C "$source" fetch --depth=1 https://github.com/ashhart/TensorFold.git "$rev"
fi
git -C "$source" archive "$rev" | tar -xf - -C "$tree"
(cd "$tree" && zig build native -Dcpu=native)
