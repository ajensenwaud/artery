#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=ae383da624835d750abc82bdc3c37031de1b83e8
source=${TENSORFOLD:-../TensorFold}
case "${1:-}" in
    reference) tree=build/reference ;;
    matched) tree=build/matched/upstream ;;
    *) exit 2 ;;
esac
[ "$(zig version)" = 0.17.0 ] || { echo 'Zig 0.17.0 required' >&2; exit 1; }
mkdir -p "$tree"
# Only the comparison target needs the unmodified TensorFold tree.
if ! git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null; then
    source=build/tensorfold.git
    git init -q --bare "$source"
    git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null ||
        git -C "$source" fetch --depth=1 https://github.com/ashhart/TensorFold.git "$rev"
fi
if [ "$1" = matched ]; then
    git -C "$source" archive "$rev" zig/src/core zig/src/families/flashnext/forward_graph.zig \
        zig/src/families/qwen4 | tar -xf - -C "$tree"
    echo "$rev" > "$tree/revision"
    exit
fi
git -C "$source" archive "$rev" | tar -xf - -C "$tree"
(cd "$tree" && zig build native -Dcpu=native)
