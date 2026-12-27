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

// The projection and HC activation seams round to nearest even, keeping NaNs.
inline float dense_round(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return as_type<float>((bits & 0xffff0000u) | 0x00400000u);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

inline float4 dense_round(float4 x) {
    return float4(dense_round(x.x), dense_round(x.y), dense_round(x.z), dense_round(x.w));
}

inline float dense_gate(float value, uint mode) {
    float x = dense_round(value);
    if (mode == 0) return x;
    x = dense_round(x * 0.25f);
    float e = precise::exp(-abs(x));
    if (mode == 1) return dense_round((x < 0 ? x * e : x) / (1.0f + e));
    float gate = dense_round((x < 0 ? e : 1.0f) / (1.0f + e));
    return dense_round(2.0f * gate);
}

struct DenseInput {
    device const float4 *values;
    float4 load(uint i) const { return values[i]; }
};

// Eight lanes represent 32 scalar accumulators. Each sees the same four
// positions in both halves of a 64-weight group, including short BF16 tails.
struct DenseHalves { float4 lo, hi; };

template<typename Matrix>
inline DenseHalves dense_load(Matrix m, uint row, uint k4, uint i) {
    uint start = row * k4 + i;
    return {i < k4 ? m.load(start) : float4(0),
            i + 8 < k4 ? m.load(start + 8) : float4(0)};
}

inline float dense_group(DenseHalves x, DenseHalves w) {
    float4 v = fma(x.hi, w.hi, fma(x.lo, w.lo, float4(0)));
    // Scalar XOR offsets 16, 8, 4, 2, 1. Only add groups after this tree.
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return (v.x + v.z) + (v.y + v.w);
}

// Decode two output channels together. Each activation load serves both dot
// products; each decoded weight serves up to eight consecutive tokens.
template<uint Tile, typename Matrix>
inline void dense_tile(Matrix w, device const float4 *x, device float *y,
                       constant uint *args, uint2 group, uint tid, threadgroup float *partial) {
    uint rows = args[0], k4 = args[1] / 4, n = args[2];
    uint lane = tid % 32, simd = tid / 32, base = group.y * Tile;
    uint groups = (k4 + 15) / 16;
    DenseInput input{x};
    if (n > 256 && n % 2 == 0) {
        uint col = group.x * 8 + simd * 2;
        if (col >= n) return;
        float2 sums[Tile] = {};
        for (uint first = 0; first < groups; first += 4) {
            uint i = (first + lane / 8) * 16 + lane % 8;
            DenseHalves a = dense_load(w, col, k4, i);
            DenseHalves b = dense_load(w, col + 1, k4, i);
            #pragma unroll
            for (uint r = 0; r < Tile; ++r) {
                DenseHalves v = dense_load(input, min(base + r, rows - 1), k4, i);
                float2 pair = float2(dense_group(v, a), dense_group(v, b));
                for (uint g = 0; g < min(4u, groups - first); ++g)
                    sums[r] += simd_shuffle(pair, ushort(g * 8));
            }
        }
        if (lane == 0) {
            for (uint r = 0; r < Tile && base + r < rows; ++r) {
                uint out = (base + r) * n + col;
                y[out] = dense_round(sums[r].x);
                y[out + 1] = dense_round(sums[r].y);
            }
        }
        return;
    }

    // Narrow projections share one channel. Keep the group sums separate:
    // adding a SIMD subtotal here would change rounding before the HC gate.
    float sum = 0;
    for (uint first = 0; first < groups; first += 128) {
        uint count = min(128u, groups - first);
        if (first != 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid / 8; g < count; g += 32) {
            uint i = (first + g) * 16 + lane % 8;
            DenseHalves weight = dense_load(w, group.x, k4, i);
            #pragma unroll
            for (uint r = 0; r < Tile; ++r) {
                DenseHalves v = dense_load(input, min(base + r, rows - 1), k4, i);
                float value = dense_group(v, weight);
                if (lane % 8 == 0) partial[r * 128 + g] = value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Tile) {
            for (uint g = 0; g < count; ++g) sum += partial[tid * 128 + g];
        }
    }
    if (tid < Tile && base + tid < rows)
        y[(base + tid) * n + group.x] = dense_gate(sum, args[3]);
}

template<typename Matrix>
inline void dense_batch(Matrix w, device const float4 *x, device float *y,
                        constant uint *args, uint2 group, uint tid, threadgroup float *partial) {
    if (args[0] == 1) dense_tile<1>(w, x, y, args, group, tid, partial);
#if defined(ARTERY_PAIR_TILE)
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
    threadgroup float partial[8 * 128];
    dense_batch(DenseQ8{codes, scales, biases}, x, y, args, group, tid, partial);
}

kernel void dense_bf16(device const float4 *x [[buffer(0)]], device float *y [[buffer(1)]],
                       device const bfloat4 *values [[buffer(2)]], constant uint *args [[buffer(30)]],
                       uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8 * 128];
    dense_batch(DenseBF16{values}, x, y, args, group, tid, partial);
}

kernel void dense_embed(device const uint *ids [[buffer(0)]], device float4 *h [[buffer(1)]],
                        device const uchar4 *codes [[buffer(2)]], device const bfloat *scales [[buffer(3)]],
                        device const bfloat *biases [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    DenseQ8 w{codes, scales, biases};
    uint token = ids[p.y];
    float4 v = token < 248320 ? dense_round(w.load(token * 512 + p.x)) : 0.0f;
    for (uint s = 0; s < 4; ++s) h[(p.y * 4 + s) * 512 + p.x] = v;
}

// HC sums 32 consecutive squares per SIMD, then eight SIMD sums per
// 256-element block, then eight blocks per stream. The order matters.
kernel void dense_norm(device const float *h [[buffer(0)]], device const bfloat *gamma [[buffer(1)]],
                       device float *norm [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]],
                       uint2 shape [[threads_per_threadgroup]]) {
    uint threads = shape.x;
    threadgroup float blocks[8];
    uint width = grid.x * 2048, row = group.y * width, start = group.x * 2048;
    float inv;
    if (threads == 32) {
        // MTP's host norm sums the full row in order. Parallelise the loads,
        // not the additions: a reduction tree changes the BF16 result.
        float total = 0;
        for (uint i = 0; i < width; i += 32) {
            float v = h[row + i + tid];
            float square = v * v;
            #pragma unroll
            for (ushort lane = 0; lane < 32; ++lane)
                total += simd_shuffle(square, lane);
        }
        inv = 1.0f / precise::sqrt(total / float(width) + 1.0e-6f);
    } else {
        uint simd = tid / 32, lane = tid % 32;
        float block = 0;
        for (uint i = 0; i < 256; i += 32) {
            float v = h[row + start + simd * 256 + i + lane];
            block += simd_sum(v * v);
        }
        if (lane == 0) blocks[simd] = block;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint i = 0; i < 8; ++i) total += blocks[i];
        inv = fast::rsqrt(total / 2048.0f + 1.0e-6f);
    }
    for (uint i = start + tid; i < start + 2048; i += threads)
        norm[row + i] = dense_round((h[row + i] * inv) * (1.0f + float(gamma[i])));
}

kernel void dense_mix(device const float *norm [[buffer(0)]], device const float *up [[buffer(1)]],
                      device float *mixed [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint s = 0; s < 4; ++s) {
        uint i = (p.y * 4 + s) * 2048 + p.x;
        float gate = dense_round(1.0f / (1.0f + fast::exp(-up[i])));
        sum += dense_round(gate * norm[i]);
    }
    mixed[p.y * 2048 + p.x] = dense_round(sum * 0.25f);
}

kernel void dense_residual(device float4 *h [[buffer(0)]], device const float4 *branch [[buffer(1)]],
                           device const float *inject [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 2048 + p.x;
    float4 delta = branch[p.y * 512 + p.x % 512] * inject[i / 512];
    h[i] = dense_round(h[i] + dense_round(delta));
}

// Both reduction passes compare rounded logits and break ties by smaller ID.
struct DenseWinner { float score; uint id; };

// Order BF16 subnormals by their bits, with both zeros tied. Keep the
// invalid-row sentinel rather than letting a NaN become a token.
inline int dense_rank(float score) {
    uint bits = as_type<uint>(score) >> 16;
    int magnitude = int(bits & 0x7fff);
    return bits & 0x8000 ? -magnitude : magnitude;
}

inline DenseWinner dense_best(DenseWinner candidate) {
    int rank = dense_rank(candidate.score);
    int peak = simd_max(rank);
    uint token = simd_min(rank == peak ? candidate.id : UINT_MAX);
    uint bits = uint(abs(peak)) | (peak < 0 ? 0x8000u : 0u);
    return {as_type<float>(bits << 16), token};
}

kernel void dense_leaders(device const float *logits [[buffer(0)]], device DenseWinner *leaders [[buffer(1)]],
                          uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    DenseWinner best{-INFINITY, UINT_MAX};
    bool invalid = false;
    for (uint i = lane; i < 512; i += 32) {
        uint id = group.x * 512 + i;
        float score = logits[group.y * 248320 + id];
        invalid |= isnan(score);
        if (dense_rank(score) > dense_rank(best.score)) best = {score, id};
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
        if (dense_rank(candidate.score) > dense_rank(best.score)) best = candidate;
    }
    DenseWinner winner = dense_best(best);
    if (simd_any(invalid)) winner.id = UINT_MAX;
    if (lane == 0) picks[row] = winner.id;
}
