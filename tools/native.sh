#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=ea4b16a53f07c0dd73359d3e87319e9beb49281e
upstream=https://github.com/ashhart/TensorFold.git
source=${TENSORFOLD:-../TensorFold}
case "${1:-}" in
    status)
        head=$(git ls-remote --exit-code "$upstream" refs/heads/main | cut -f1)
        printf 'Pinned: %s\nUpstream main: %s\n' "$rev" "$head"
        [[ "$rev" == "$head" ]]
        exit ;;
    reference) tree=build/reference/$rev ;;
    matched) tree=build/matched/upstream/$rev ;;
    *) exit 2 ;;
esac
[ "$(zig version)" = 0.17.0 ] || { echo 'Zig 0.17.0 required' >&2; exit 1; }
mkdir -p "$tree"
# Only the comparison target needs the unmodified TensorFold tree.
if ! git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null; then
    source=build/tensorfold.git
    git init -q --bare "$source"
    git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null ||
        git -C "$source" fetch --depth=1 "$upstream" "$rev"
fi
if [ "$1" = matched ]; then
    git -C "$source" archive "$rev" zig/src/core zig/src/families/flashnext/forward_graph.zig \
        zig/src/families/qwen4 | tar -xf - -C "$tree"
    echo "$rev" > build/matched/upstream/revision
    exit
fi
# Upstream's source archive omits zig/tests, which the native build imports.
# Export all tracked files without touching the source checkout or its index.
(
    export GIT_WORK_TREE="$PWD/$tree"
    export GIT_INDEX_FILE="$GIT_WORK_TREE/.export-index"
    trap 'rm -f "$GIT_INDEX_FILE"' EXIT
    git -C "$source" read-tree "$rev"
    git -C "$source" checkout-index --all --force
)
(cd "$tree" && zig build native -Dcpu=native)
binary=build/bin/tensorfold-native
mkdir -p build/bin
cp "$tree/zig-out/native/bin/tensorfold-native" "$binary"
printf '%s %s\n' "$rev" "$(shasum -a 256 "$binary" | cut -d' ' -f1)" > "$binary.revision"
