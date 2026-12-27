#include <metal_stdlib>
using namespace metal;

// 2048 unsigned codes, then 32 BF16 scales and 32 BF16 zero-point biases.
kernel void lookup(device const uchar *data [[buffer(0)]],
                   device ushort *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    device const uchar *row = data + 2176 * (i / 2048);
    device const ushort *params = (device const ushort *)(row + 2048);
    uint col = i % 2048, group = col / 64;
    float scale = as_type<float>(uint(params[group]) << 16);
    float bias = as_type<float>(uint(params[group + 32]) << 16);
    uint bits = as_type<uint>(fma(float(row[col]), scale, bias));
    out[i] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
