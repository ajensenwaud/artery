#!/bin/bash
# Independent of ./benchmark.sh: no Artery kernels are linked in this experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then exec python3 bench/control.py --help; fi
export PATH="$PWD/.tools/zig-0.17.0:$PATH"
PYTHONPATH=bench python3 -c 'import home; home.prepare_zig()'
make all reference
out=build/control
if ! shasum -a 256 -c "$out/SHA256SUMS" >/dev/null 2>&1; then
    control/build.sh
fi
xcrun clang -std=c11 -Wall -Wextra -Werror control/host_check.c "$out/upstream/control.a" -o "$out/host-check"
"$out/host-check"
exec /usr/bin/caffeinate -s python3 -u bench/control.py "$@"
