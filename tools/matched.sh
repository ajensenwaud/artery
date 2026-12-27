#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/matched
blood=$PWD/.tools/blood-0.0.25/blood
mkdir -p "$out"/{original,pair,package/lib,package/src}
tools/native.sh matched
src=$out/upstream/$(cat "$out/upstream/revision")/zig/src

# The original is the existing Bloodflow operator ABI, not the stock TensorFold GPU backend.
cp build/bin/bloodflow.metallib "$out/original/"
xcrun metal -fno-fast-math -DBF_PAIR_TILE=1 -c native/dense.metal -o "$out/dense.air"
xcrun metallib "$out/dense.air" build/air/{draft,gdn,indexed,moe,ple}.air -o "$out/pair/bloodflow.metallib"

xcrun clang -O3 -mmacosx-version-min=15.0 -fobjc-arc -Wall -Wextra -Werror -DBF_MATCHED -c native/device.m -o "$out/device.o"
xcrun libtool -static -o "$out/package/lib/libmatched.a" "$out/device.o"
cp shared/package.blood "$out/package/"
cp shared/driver.blood src/{checkpoint,dense,device,gdn,generate,graph,indexed,moe,pipelines,plan,ple,policy,state,weights}.blood "$out/package/src/"
(cd "$out/package" && BLOOD_CPU=native "$blood" build --release --opt 3 --lto thin -o ../original/bloodflow)

# Derive the slot ABI, not the execution sequence. Zig schedules the graph independently.
python3 - "$out/slots.zig" <<'PY'
from pathlib import Path
import re, sys
slots = re.findall(r'Kernel \{ slot: (\d+), name: "(\w+)" \}', Path('src/pipelines.blood').read_text())
if sorted(int(i) for i, _ in slots) != list(range(30)):
    raise SystemExit('unexpected pipeline inventory')
Path(sys.argv[1]).write_text('pub const Kernel = enum(u32) {\n' + ''.join(
    f'    {name} = {i},\n' for i, name in slots) + '};\n')
PY
# Limit the module roots to the upstream code we actually use, not every CUDA/Metal test.
cat >"$src/families/qwen4/matched.zig" <<'ZIG'
pub const config = @import("config.zig");
pub const graph = @import("graph.zig");
pub const mtp = @import("mtp_config.zig");
ZIG
cat >"$src/core/matched.zig" <<'ZIG'
pub const safetensors = @import("safetensors.zig");
pub const draft_metadata = @import("draft_metadata.zig");
pub const quant = struct { pub const keys = @import("quant/keys.zig"); };
ZIG
zig build-exe -O ReleaseSafe -mcpu=native -lc -lobjc -framework Foundation -framework Metal \
    "$out/package/lib/libmatched.a" --dep slots --dep hybrid_graph --dep qwen4 --dep core --dep accept --dep tfq6_format \
    -Mroot=shared/main.zig -Mslots="$out/slots.zig" \
    --dep hybrid_graph --dep core -Mqwen4="$src/families/qwen4/matched.zig" \
    -Mhybrid_graph="$src/families/flashnext/forward_graph.zig" -Maccept="$src/core/lanes/accept.zig" \
    -Mcore="$src/core/matched.zig" -Mtfq6_format="$src/core/tfq6_format.zig" \
    -femit-bin="$out/original/tensorfold"
cp "$out/original/"{bloodflow,tensorfold} "$out/pair/"
