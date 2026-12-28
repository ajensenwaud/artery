#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/control
root=$PWD/$out/upstream
mkdir -p "$root" "$out/host" "$out/bin"
export PATH="$PWD/.tools/zig-0.17.0:$PATH"
[[ $(zig version) == 0.17.0 ]]
rev=$(cut -d' ' -f1 build/bin/tensorfold-native.revision)
[[ $rev == ea4b16a53f07c0dd73359d3e87319e9beb49281e ]]
source=build/tensorfold.git
if ! git -C "$source" cat-file -e "$rev^{commit}" 2>/dev/null; then source=${TENSORFOLD:-../TensorFold}; fi
(
    export GIT_WORK_TREE=$root GIT_INDEX_FILE=$root/.control-index
    trap 'rm -f "$GIT_INDEX_FILE"' EXIT
    git -C "$source" read-tree "$rev"
    git -C "$source" checkout-index --all --force
    python3 control/prepare.py
    git -C "$source" diff --no-ext-diff "$rev" -- > "$out/host.diff"
    git -C "$source" diff --exit-code "$rev" -- zig/kernels '*.metal' '*.h'
)
cp control/host.blood src/policy.blood "$out/host/"
cat > "$out/host/package.blood" <<'PKG'
Package {
    name: "artery"
    toolchain: "0.0.25"
    ffi: Ffi { symbols: ["control_*"] }
}
PKG
blood=$PWD/.tools/blood-0.0.25/blood
(cd "$out/host" && "$blood" build artery --release --emit staticlib --emit-header ../control.h -o ../upstream/control.a)
xcrun clang -std=c11 -Wall -Wextra -Werror -O3 -c control/trace.c -o "$root/trace.o"
(cd "$root" && zig build native -Dcpu=native)
cp "$root/zig-out/native/bin/tensorfold-native" "$out/bin/control"
ln -sfn ../share "$out/share"
shasum -a 256 "$out/bin/control" "$out/host.diff" control/{bridge.zig,trace.c,host.blood,prepare.py,build.sh} src/policy.blood > "$out/SHA256SUMS"
cat "$out/SHA256SUMS"
