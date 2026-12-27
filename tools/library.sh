#!/bin/sh
# Static archives cannot include the diagnostic executable's Apple framework flags.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build/core
cat > build/core/package.blood <<'PKG'
Package {
    name: "bloodflow"
    toolchain: "0.0.25"
    ffi: Ffi { symbols: ["bf_*"] }
}
PKG
cp "$@" build/core/
cd build/core
../../.tools/blood-0.0.25/blood build bloodflow --release --emit staticlib \
    --emit-header ../bloodflow.h -o ../libbloodflow.a
