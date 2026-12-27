#include <metal_stdlib>
using namespace metal;

struct DenseQ8 {
    device const uchar4 *codes;
    device const bfloat *scales;
    device const bfloat *biases;

    float4 load(uint i) const {
        // i indexes vectors, so each group spans 16 loads. Dequantize in FP32.
        return fma(float4(codes[i]), float4(scales[i / 16]), float4(biases[i / 16]));
    }
};

struct DenseBF16 {
    device const bfloat4 *values;
    float4 load(uint i) const { return float4(values[i]); }
};

inline float dense_gate(float value, uint mode) {
    float x = float(bfloat(value));
    if (mode == 0) return x;
    x *= 0.25f;
    float e = precise::exp(-abs(x));
    float numerator = x < 0 ? e : 1.0f;
    if (mode == 1) return float(bfloat((x * numerator) / (1.0f + e)));
    return 2.0f * float(bfloat(numerator / (1.0f + e)));
}

// Decode two output channels together. Each activation load serves both dot
// products; each decoded weight serves up to eight consecutive tokens.
template<uint Tile, typename Matrix>
inline void dense_tile(Matrix w, device const float4 *x, device float *y,
                       constant uint *args, uint2 group, uint tid, threadgroup float *partial) {
    uint rows = args[0], k4 = args[1] / 4, n = args[2];
    uint lane = tid % 32, simd = tid / 32, base = group.y * Tile;
    if (n > 256 && n % 2 == 0) {
        uint col = group.x * 8 + simd * 2;
        if (col >= n) return;
        float2 sums[Tile] = {};
        for (uint i = lane; i < k4; i += 32) {
            float4 a = w.load(col * k4 + i);
            float4 b = w.load((col + 1) * k4 + i);
            #pragma unroll
            for (uint r = 0; r < Tile; ++r) {
                float4 v = x[min(base + r, rows - 1) * k4 + i];
                sums[r] += float2(dot(v, a), dot(v, b));
            }
        }
        #pragma unroll
        for (uint r = 0; r < Tile; ++r) {
            float2 sum = simd_sum(sums[r]);
            if (lane == 0 && base + r < rows) {
                uint out = (base + r) * n + col;
                y[out] = float(bfloat(sum.x));
                y[out + 1] = float(bfloat(sum.y));
            }
        }
        return;
    }

    // For narrow matrices, partition K across eight SIMD groups.
    float sums[Tile] = {};
    for (uint i = tid; i < k4; i += 256) {
        float4 weight = w.load(group.x * k4 + i);
        #pragma unroll
        for (uint r = 0; r < Tile; ++r) {
            sums[r] += dot(x[min(base + r, rows - 1) * k4 + i], weight);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Tile; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane == 0) partial[r * 8 + simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    #pragma unroll
    for (uint r = 0; r < Tile; ++r) {
        float sum = simd_sum(lane < 8 ? partial[r * 8 + lane] : 0.0f);
        if (lane == 0 && base + r < rows) {
            y[(base + r) * n + group.x] = dense_gate(sum, args[3]);
        }
    }
}

template<typename Matrix>
inline void dense_batch(Matrix w, device const float4 *x, device float *y,
                        constant uint *args, uint2 group, uint tid, threadgroup float *partial) {
    if (args[0] == 1) dense_tile<1>(w, x, y, args, group, tid, partial);
#if defined(BF_PAIR_TILE)
    // MTP verifies two real rows. Do not load and reduce the second row three times.
    else if (args[0] == 2) dense_tile<2>(w, x, y, args, group, tid, partial);
#endif
    else if (args[0] <= 4) dense_tile<4>(w, x, y, args, group, tid, partial);
    else dense_tile<8>(w, x, y, args, group, tid, partial);
}

kernel void dense_q8(device const float4 *x [[buffer(0)]], device float *y [[buffer(1)]],
                     device const uchar4 *codes [[buffer(2)]], device const bfloat *scales [[buffer(3)]],
                     device const bfloat *biases [[buffer(4)]], constant uint *args [[buffer(30)]],
                     uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[64];
    dense_batch(DenseQ8{codes, scales, biases}, x, y, args, group, tid, partial);
}

kernel void dense_bf16(device const float4 *x [[buffer(0)]], device float *y [[buffer(1)]],
                       device const bfloat4 *values [[buffer(2)]], constant uint *args [[buffer(30)]],
                       uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[64];
    dense_batch(DenseBF16{values}, x, y, args, group, tid, partial);
}

kernel void dense_embed(device const uint *ids [[buffer(0)]], device float4 *h [[buffer(1)]],
                        device const uchar4 *codes [[buffer(2)]], device const bfloat *scales [[buffer(3)]],
                        device const bfloat *biases [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    DenseQ8 w{codes, scales, biases};
    uint token = ids[p.y];
    float4 v = token < 248320 ? float4(bfloat4(w.load(token * 512 + p.x))) : 0.0f;
    for (uint s = 0; s < 4; ++s) h[(p.y * 4 + s) * 512 + p.x] = v;
}

// Independent RMS per stream; the checkpoint stores gamma relative to one.
kernel void dense_norm(device const float4 *h [[buffer(0)]], device const bfloat4 *gamma [[buffer(1)]],
                       device float4 *norm [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]]) {
    threadgroup float squares[8];
    uint start = group.x * 512 + tid;
    uint src = group.y * grid.x * 512 + start;
    float4 a = h[src], b = h[src + 256];
    float sum = simd_sum(dot(a, a) + dot(b, b));
    if (tid % 32 == 0) squares[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(tid % 32 < 8 ? squares[tid % 32] : 0.0f);
    float inv = precise::rsqrt(total / 2048.0f + 1.0e-6f);
    norm[src] = float4(bfloat4(a * inv * (1.0f + float4(gamma[start]))));
    norm[src + 256] = float4(bfloat4(b * inv * (1.0f + float4(gamma[start + 256]))));
}

kernel void dense_mix(device const float *norm [[buffer(0)]], device const float *up [[buffer(1)]],
                      device float *mixed [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint s = 0; s < 4; ++s) {
        uint i = (p.y * 4 + s) * 2048 + p.x;
        float x = up[i];
        float e = precise::exp(-abs(x));
        float gate = float(bfloat((x < 0 ? e : 1.0f) / (1.0f + e)));
        sum += float(bfloat(gate * norm[i]));
    }
    mixed[p.y * 2048 + p.x] = float(bfloat(sum * 0.25f));
}

kernel void dense_residual(device float4 *h [[buffer(0)]], device const float4 *branch [[buffer(1)]],
                           device const float *inject [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 2048 + p.x;
    float4 delta = branch[p.y * 512 + p.x % 512] * inject[i / 512];
    h[i] = float4(bfloat4(h[i] + float4(bfloat4(delta))));
}

// Both reduction passes compare rounded logits and break ties by smaller ID.
struct DenseWinner { float score; uint id; };

inline DenseWinner dense_best(DenseWinner candidate) {
    float peak = simd_max(candidate.score);
    uint token = simd_min(candidate.score == peak ? candidate.id : UINT_MAX);
    return {peak, token};
}

kernel void dense_leaders(device const float *logits [[buffer(0)]], device DenseWinner *leaders [[buffer(1)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    DenseWinner best{-INFINITY, UINT_MAX};
    bool invalid = false;
    for (uint i = lane; i < 512; i += 32) {
        uint id = group.x * 512 + i;
        float score = logits[group.y * 248320 + id];
        invalid |= isnan(score);
        if (score > best.score) best = {score, id};
    }
    DenseWinner winner = dense_best(best);
    if (simd_any(invalid)) winner = {INFINITY, UINT_MAX};
    if (lane == 0) leaders[group.y * 485 + group.x] = winner;
}

kernel void dense_argmax(device const DenseWinner *leaders [[buffer(0)]], device uint *picks [[buffer(1)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    DenseWinner best{-INFINITY, UINT_MAX};
    bool invalid = false;
    for (uint i = lane; i < 485; i += 32) {
        DenseWinner candidate = leaders[row * 485 + i];
        invalid |= candidate.score == INFINITY;
        if (candidate.score > best.score) best = candidate;
    }
    DenseWinner winner = dense_best(best);
    if (simd_any(invalid)) winner.id = UINT_MAX;
    if (lane == 0) picks[row] = winner.id;
}
