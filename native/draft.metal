#include <metal_stdlib>
using namespace metal;

// The target embedding lookup broadcasts each row into four residual streams.
// Only the first copy is normalised and projected by the draft head.
kernel void draft_compact(device const float4 *wide [[buffer(0)]],
                          device float4 *single [[buffer(1)]],
                          uint2 p [[thread_position_in_grid]]) {
    single[p.y * 512 + p.x] = wide[p.y * 2048 + p.x];
}

kernel void draft_add(device float4 *streams [[buffer(0)]],
                      device const float4 *embedding [[buffer(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 2048 + p.x;
    streams[i] = float4(bfloat4(streams[i] + embedding[p.y * 512 + (p.x % 512)]));
}
